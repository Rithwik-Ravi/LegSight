"""Rolling robot-centred terrain grid that joins depth geometry with semantic classes."""
from dataclasses import dataclass

import cv2
import numpy as np

from .classes import BLOCKING, COLORS, ID, NAMES, UNKNOWN, WALKABLE

UNSEEN, FREE, CAUTION, BLOCKED = 0, 1, 2, 3


@dataclass
class TerrainConfig:
    size_m: float = 3.0
    cell_m: float = 0.05
    step_limit_m: float = 0.04
    robot_height_m: float = 0.40
    max_below_m: float = 1.0
    min_points: int = 2
    min_class_points: int = 2
    clear_frames: int = 3
    max_age_s: float = 15.0
    height_blend: float = 0.3
    class_decay: float = 0.8
    start_radius_m: float = 1.0      # ground this close, at foot level, counts as reachable
    immediate_fraction: float = 0.3  # share of a cell's points that is enough to block it


class TerrainGrid:
    """All arrays are indexed [ix, iy]; both increase with world x and y. The world frame is gravity-level."""

    def __init__(self, cfg: TerrainConfig):
        self.cfg = cfg
        self.n = int(round(cfg.size_m / cfg.cell_m))
        self.origin = None  # integer cell index of [0, 0]
        self.robot_xy = np.zeros(2)
        self.ground_z = 0.0
        self._alloc()

    def _alloc(self):
        n = self.n
        self.height = np.full((n, n), np.nan, np.float32)
        self.votes = np.zeros((n, n, len(NAMES)), np.float32)
        self.seen = np.full((n, n), -np.inf, np.float64)
        self.clear = np.zeros((n, n), np.int16)

    def origin_m(self):
        return self.origin * self.cfg.cell_m

    def recenter(self, x, y):
        self.robot_xy = np.array([x, y], float)
        want = np.floor(np.array([x, y]) / self.cfg.cell_m).astype(int) - self.n // 2
        if self.origin is None:
            self.origin = want
            return
        shift = want - self.origin
        if not shift.any():
            return
        self.origin = want
        if (np.abs(shift) >= self.n).any():
            self._alloc()
            return
        for name, empty in (("height", np.nan), ("votes", 0), ("seen", -np.inf), ("clear", 0)):
            old = getattr(self, name)
            new = np.full_like(old, empty)
            src = [slice(max(0, s), min(self.n, self.n + s)) for s in shift]
            dst = [slice(max(0, -s), min(self.n, self.n - s)) for s in shift]
            new[dst[0], dst[1]] = old[src[0], src[1]]
            setattr(self, name, new)

    def _index(self, xy):
        i = np.floor(xy / self.cfg.cell_m).astype(int) - self.origin
        ok = ((i >= 0) & (i < self.n)).all(axis=1)
        return i, ok

    def update(self, points, labels, ground_z, t, extra_blocked_xy=None):
        """Add one frame. `points` are in the world frame, `labels` holds class IDs or 255."""
        self.ground_z = ground_z
        c, n = self.cfg, self.n
        keep = (points[:, 2] < ground_z + c.robot_height_m) & (points[:, 2] > ground_z - c.max_below_m)
        points, labels = points[keep], labels[keep]
        idx, ok = self._index(points[:, :2])
        idx, z, labels = idx[ok], points[ok, 2], labels[ok]
        flat = idx[:, 0] * n + idx[:, 1]

        count = np.bincount(flat, minlength=n * n)
        observed = (count >= c.min_points).reshape(n, n)

        # Height: near the top of the points in each cell, ignoring single flying pixels.
        new_h = np.full(n * n, np.nan, np.float32)
        if len(flat):
            order = np.lexsort((z, flat))
            f, zs = flat[order], z[order]
            cells, start, num = np.unique(f, return_index=True, return_counts=True)
            new_h[cells] = zs[start + (0.8 * (num - 1)).astype(int)]
        new_h = new_h.reshape(n, n)
        old = self.height
        blend = np.where(np.isnan(old) | (new_h > old + c.step_limit_m / 2), new_h,
                         old + c.height_blend * (new_h - old))
        self.height = np.where(observed, blend, old).astype(np.float32)

        known = labels != UNKNOWN
        frame_votes = np.zeros((n * n, len(NAMES)), np.float32)
        np.add.at(frame_votes, (flat[known], labels[known]), 1.0)
        frame_votes = frame_votes.reshape(n, n, -1)
        total = frame_votes.sum(-1)
        has_class = total >= c.min_class_points
        share = frame_votes / np.maximum(total, 1)[..., None]
        self.votes[has_class] = self.votes[has_class] * c.class_decay + share[has_class]

        blocked_now = has_class & (share[..., list(BLOCKING)].sum(-1) >= c.immediate_fraction)
        walk_now = has_class & ~blocked_now & (share[..., list(WALKABLE)].sum(-1) > 0.5)
        self.seen[observed] = t

        if extra_blocked_xy is not None and len(extra_blocked_xy):
            i, ok = self._index(np.asarray(extra_blocked_xy))
            i = i[ok]
            glass = np.zeros((n, n), bool)
            glass[i[:, 0], i[:, 1]] = True
            blocked_now |= glass
            walk_now &= ~glass
            self.seen[glass] = t
            self.votes[glass] *= c.class_decay
            self.votes[glass, ID["glass_mirror"]] += 1.0

        # Blocked at once; walkable only after several frames in a row agree.
        self.clear[blocked_now] = 0
        self.clear[walk_now] = np.minimum(self.clear[walk_now] + 1, 1000)

    def step_height(self):
        """Largest height difference to any of the 8 neighbours."""
        h = np.pad(self.height, 1, constant_values=np.nan)
        centre = h[1:-1, 1:-1]
        out = np.zeros_like(centre)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    other = h[1 + dx:h.shape[0] - 1 + dx, 1 + dy:h.shape[1] - 1 + dy]
                    out = np.fmax(out, np.abs(centre - other))
        out[np.isnan(centre)] = np.nan
        return out

    def _reachable(self, state):
        """Walkable cells joined to the ground at the robot's feet without crossing a gap or a tall step.

        Without this, the floor below a table edge or the far side of a gap would look walkable.
        """
        walk = ((state == FREE) | (state == CAUTION)).astype(np.uint8)
        centres = [(self.origin[k] + np.arange(self.n) + 0.5) * self.cfg.cell_m - self.robot_xy[k] for k in (0, 1)]
        near = np.hypot(centres[0][:, None], centres[1][None, :]) <= self.cfg.start_radius_m
        level = np.abs(np.nan_to_num(self.height, nan=np.inf) - self.ground_z) <= self.cfg.step_limit_m + 0.03
        _, parts = cv2.connectedComponents(walk, connectivity=4)
        start = np.unique(parts[(walk > 0) & near & level])
        return np.isin(parts, start[start > 0])

    def result(self, t):
        """Return dict of layers: height, step, class_id, state, age."""
        c = self.cfg
        age = t - self.seen
        fresh = age <= c.max_age_s
        step = self.step_height()
        voted = self.votes.sum(-1) > 0
        cls = np.where(voted, self.votes.argmax(-1), UNKNOWN).astype(np.uint8)

        state = np.full((self.n, self.n), UNSEEN, np.uint8)
        geometry_blocks = np.nan_to_num(step, nan=0.0) > c.step_limit_m
        class_blocks = voted & (self.clear == 0) & (cls != ID["background"])
        class_walks = np.isin(cls, WALKABLE) & (self.clear >= c.clear_frames)
        has_geometry = ~np.isnan(self.height)
        slow = (cls != ID["hard_ground"]) | (np.nan_to_num(step, nan=0.0) > c.step_limit_m / 2)
        state[class_walks & has_geometry & ~slow] = FREE
        state[class_walks & has_geometry & slow] = CAUTION
        state[class_blocks | (geometry_blocks & has_geometry)] = BLOCKED
        state[~fresh] = UNSEEN
        state[~self._reachable(state) & ((state == FREE) | (state == CAUTION))] = UNSEEN
        return {"height": self.height, "step": step, "class_id": cls, "state": state,
                "age": np.where(np.isfinite(age), age, np.nan).astype(np.float32)}


def occupancy(state):
    """State layer -> nav_msgs/OccupancyGrid values, in its row-major (y, x) order."""
    return np.array([-1, 0, 40, 100], np.int8)[state].T.reshape(-1)


def lookup_labels(points_color, mask, fx, fy, cx, cy):
    """Class of each point (given in the color optical frame). 255 where color does not see it."""
    out = np.full(len(points_color), UNKNOWN, np.uint8)
    z = points_color[:, 2]
    front = z > 0.05
    u = np.full(len(z), -1.0)
    v = np.full(len(z), -1.0)
    u[front] = points_color[front, 0] / z[front] * fx + cx
    v[front] = points_color[front, 1] / z[front] * fy + cy
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    h, w = mask.shape
    ok = front & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out[ok] = mask[vi[ok], ui[ok]]
    return out


def glass_contacts(mask, fx, fy, cx, cy, T_world_color, ground_z, stride=4, max_range=2.5):
    """Where glass meets the floor.

    Stereo depth looks through glass, so the pane's position is found from the image instead:
    take the lowest glass pixel in each column and follow its ray to the ground plane. Only used
    when ground is directly below that pixel, so windows high on a wall are left out.
    """
    glass = mask[:, ::stride] == ID["glass_mirror"]
    h = mask.shape[0]
    cols = np.flatnonzero(glass.any(axis=0))
    if not cols.size:
        return np.zeros((0, 2))
    v = h - 1 - np.argmax(glass[::-1, cols], axis=0)
    below = np.minimum(v + 3, h - 1)
    ground_below = np.isin(mask[below, cols * stride], WALKABLE)
    cols, v = cols[ground_below], v[ground_below]
    rays = np.stack([(cols * stride - cx) / fx, (v - cy) / fy, np.ones(len(v))], axis=1)
    T = np.asarray(T_world_color)
    d = rays @ T[:3, :3].T
    down = d[:, 2] < -1e-3
    d = d[down]
    s = (ground_z - T[2, 3]) / d[:, 2]
    xy = T[:2, 3] + d[:, :2] * s[:, None]
    near = np.linalg.norm(xy - T[:2, 3], axis=1) < max_range
    return xy[near]


def colorize(mask):
    lut = np.full((256, 3), 255, np.uint8)
    lut[: len(COLORS)] = COLORS
    return lut[mask]
