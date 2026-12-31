"""Depth-only stop decision. No neural network, SLAM or map is involved.

The corridor in front of the robot is cut into cells. The robot may continue only if every row
up to the stop distance is *confirmed ground*. A box, a drop-off and missing depth all stop it.
"""
from dataclasses import dataclass, field

import numpy as np

from .geometry import blind_zone_m, level_rotation


@dataclass
class StopConfig:
    camera_height_m: float = 0.25       # above the ground, robot standing
    camera_pitch_down_deg: float = 20.0
    camera_to_front_m: float = 0.05     # how far the robot's front sticks out past the camera
    camera_left_offset_m: float = 0.0   # +ve if the camera is left of the robot's centre line
    camera_vfov_deg: float = 58.0
    camera_min_depth_m: float = 0.28
    robot_width_m: float = 0.35         # widest point, legs included
    robot_height_m: float = 0.40        # things higher than this are passed under
    side_margin_m: float = 0.05
    step_limit_m: float = 0.04          # anything taller is an obstacle
    drop_limit_m: float = 0.04          # anything lower is a drop-off
    max_speed_mps: float = 0.3
    latency_s: float = 0.15             # replace with your measured value
    decel_mps2: float = 0.5
    margin_m: float = 0.10
    lookahead_m: float = 2.0
    cell_m: float = 0.10
    min_obstacle_points: int = 4
    min_ground_points: int = 2
    max_unknown_fraction: float = 0.34  # of a row, before the row counts as unseen
    clear_frames: int = 5               # clear frames needed before a stop is released
    min_valid_fraction: float = 0.15    # below this the camera is covered, broken or blinded


@dataclass
class StopResult:
    stop: bool
    valid: bool
    nearest_m: float  # from the robot's front; inf if nothing was found
    reason: str       # clear, obstacle, dropoff, unseen, blind_latch, releasing, invalid_*
    debug: dict = field(default_factory=dict)


class ObstacleStop:
    def __init__(self, cfg: StopConfig):
        self.cfg = cfg
        c = cfg
        self.blind_m = max(
            0.0,
            blind_zone_m(c.camera_height_m, c.camera_pitch_down_deg, c.camera_vfov_deg, c.camera_min_depth_m),
        )
        if not np.isfinite(self.blind_m) or self.blind_m >= c.lookahead_m - c.cell_m:
            raise ValueError("the camera cannot see the ground ahead: check height, tilt and field of view")
        braking = c.max_speed_mps * c.latency_s + c.max_speed_mps ** 2 / (2 * c.decel_mps2) + c.margin_m
        # Distances below are measured from the camera. Never stop so late that the obstacle is
        # already inside the blind zone.
        self.stop_from_camera = max(braking + c.camera_to_front_m, self.blind_m + 2 * c.cell_m)
        if self.stop_from_camera > c.lookahead_m:
            raise ValueError("stop distance is longer than lookahead: lower the speed or raise lookahead_m")
        half = c.robot_width_m / 2 + c.side_margin_m
        self.n_cols = max(1, int(np.ceil(2 * half / c.cell_m)))
        self.half_width = half
        self.first = np.ceil(self.blind_m / c.cell_m) * c.cell_m
        self.n_rows = int(np.ceil((c.lookahead_m - self.first) / c.cell_m))
        self._clear = 0
        self._latched = False
        self._last_near = np.inf
        self._edge_frames = 0

    @property
    def stop_distance_m(self):
        """Stop distance measured from the robot's front."""
        return self.stop_from_camera - self.cfg.camera_to_front_m

    def reset_latch(self):
        self._latched = False
        self._last_near = np.inf
        self._edge_frames = 0

    def invalid(self, reason):
        self._clear = 0
        return StopResult(True, False, float("inf"), "invalid_" + reason)

    def update(self, points_optical, valid_fraction, up_optical):
        c = self.cfg
        if valid_fraction < c.min_valid_fraction:
            return self.invalid("low_depth")
        try:
            R = level_rotation(up_optical)
        except ValueError:
            return self.invalid("tilt")
        p = points_optical @ R.T.astype(np.float32)
        x, y, z = p[:, 0], p[:, 1] + c.camera_left_offset_m, p[:, 2] + c.camera_height_m
        lane = (np.abs(y) < self.half_width) & (x >= self.first) & (x < c.lookahead_m)
        x, y, z = x[lane], y[lane], z[lane]

        # The body bobs while walking, so correct the ground height from the nearest strip.
        near = (x < self.first + 0.4) & (np.abs(z) < max(c.step_limit_m, 0.03))
        shift = float(np.median(z[near])) if near.sum() >= 20 else 0.0
        z = z - shift

        row = np.minimum(((x - self.first) / c.cell_m).astype(int), self.n_rows - 1)
        col = np.clip(((y + self.half_width) / (2 * self.half_width) * self.n_cols).astype(int), 0, self.n_cols - 1)
        flat, size, shape = row * self.n_cols + col, self.n_rows * self.n_cols, (self.n_rows, self.n_cols)

        def count(mask):
            return np.bincount(flat[mask], minlength=size).reshape(shape)

        tall = count((z > c.step_limit_m) & (z < c.robot_height_m))
        low = count(z < -c.drop_limit_m)
        ground = count(np.abs(z) <= max(c.step_limit_m, c.drop_limit_m))

        obstacle_row = (tall >= c.min_obstacle_points).any(axis=1)
        drop_row = ((low >= c.min_obstacle_points) & (low > ground)).any(axis=1)
        unseen_row = (ground < c.min_ground_points).mean(axis=1) > c.max_unknown_fraction

        dist = self.first + np.arange(self.n_rows) * c.cell_m
        must_be_clear = dist < self.stop_from_camera

        def first_of(rows):
            hit = np.flatnonzero(rows)
            return float(dist[hit[0]]) if hit.size else np.inf

        near_obstacle = first_of(obstacle_row)
        near_drop = first_of(drop_row & must_be_clear)
        near_unseen = first_of(unseen_row & must_be_clear)
        nearest, reason = min((near_obstacle, "obstacle"), (near_drop, "dropoff"), (near_unseen, "unseen"),
                              key=lambda item: item[0])
        blocked = nearest < self.stop_from_camera

        # An obstacle that vanishes at the edge of the blind zone is probably now under the camera.
        if near_obstacle <= self.first + c.cell_m:
            self._edge_frames += 1
            if self._edge_frames >= 2:  # one noisy frame must not latch a stop
                self._last_near = near_obstacle
        elif np.isfinite(self._last_near):
            if np.isfinite(near_obstacle) and near_obstacle < self._last_near + 3 * c.cell_m:
                self._latched = False  # still visible, just a little further away
            else:
                self._latched = True
            self._last_near, self._edge_frames = np.inf, 0
        else:
            self._edge_frames = 0

        front = nearest - c.camera_to_front_m if np.isfinite(nearest) else np.inf
        debug = {"ground_shift_m": shift, "tall": tall, "low": low, "ground": ground}
        if blocked:
            self._clear = 0
            return StopResult(True, True, max(0.0, front), reason, debug)
        if self._latched:
            return StopResult(True, True, 0.0, "blind_latch", debug)
        self._clear += 1
        if self._clear < c.clear_frames:
            return StopResult(True, True, front, "releasing", debug)
        return StopResult(False, True, front, "clear", debug)
