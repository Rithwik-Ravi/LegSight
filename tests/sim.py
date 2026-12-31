"""Tiny ray caster: renders depth and class images of simple scenes for a tilted camera."""
import numpy as np
from legged_perception.core.classes import ID
from legged_perception.core.geometry import level_rotation, up_from_pitch

W, H = 424, 240
FX = FY = (W / 2) / np.tan(np.radians(87 / 2))
CX, CY = W / 2, H / 2


def box(x0, x1, y0, y1, z0, z1, cls="obstacle"):
    return dict(lo=np.array([x0, y0, z0], float), hi=np.array([x1, y1, z1], float), cls=ID[cls])


def render(boxes=(), height=0.25, pitch=20.0, roll=0.0, drop=None, ground="hard_ground", noise=0.0,
           max_m=6.0, seed=0, position=(0.0, 0.0), see_through_glass=True):
    """`drop=(x, depth)` lowers the floor by depth for all points beyond x. Returns depth, classes, up."""
    up = up_from_pitch(pitch)
    a = np.radians(roll)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    up = Rz @ up
    R = level_rotation(up)
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u, float)], -1).reshape(-1, 3) @ R.T
    o = np.array([position[0], position[1], height])
    best = np.full(len(rays), np.inf)
    shown = np.full(len(rays), np.inf)
    cls = np.full(len(rays), ID["background"], np.uint8)

    def hit(t, ok, c):
        m = ok & (t > 0) & (t < shown)
        shown[m] = t[m]
        cls[m] = c
        if c != ID["glass_mirror"] or not see_through_glass:
            n = ok & (t > 0) & (t < best)
            best[n] = t[n]

    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[2] / rays[:, 2]
        x = o[0] + t * rays[:, 0]
        hit(t, (rays[:, 2] < 0) & (True if drop is None else x < drop[0]), ID[ground])
        if drop is not None:
            t = (-drop[1] - o[2]) / rays[:, 2]
            x = o[0] + t * rays[:, 0]
            hit(t, (rays[:, 2] < 0) & (x >= drop[0]), ID[ground])
        for b in boxes:
            t0, t1 = (b["lo"] - o) / rays, (b["hi"] - o) / rays
            tn, tf = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
            hit(tn, tn < tf, b["cls"])
    depth = np.where(np.isfinite(best) & (best < max_m), best, 0.0)  # ray z is 1, so t equals depth
    if noise:
        rng = np.random.default_rng(seed)
        depth = np.where(depth > 0, depth + rng.normal(0, noise, depth.shape) * depth ** 2, 0)
    return depth.reshape(H, W).astype(np.float32), cls.reshape(H, W), up
