"""Camera geometry helpers. NumPy only, no ROS, so everything here can be unit tested on a PC."""
import numpy as np

GRAVITY = 9.80665


def deproject(depth_m, fx, fy, cx, cy, stride=4, min_m=0.1, max_m=4.0):
    """Turn every `stride`-th depth pixel into a point.

    Returns (points Nx3 in the depth optical frame, fraction of sampled pixels that were valid).
    """
    d = depth_m[::stride, ::stride]
    valid = np.isfinite(d) & (d >= min_m) & (d <= max_m)
    v, u = np.nonzero(valid)
    z = d[v, u].astype(np.float32)
    x = (u * stride - cx) * z / fx
    y = (v * stride - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32), float(valid.mean())


def transform(points, T):
    """Apply a 4x4 transform to Nx3 points."""
    T = np.asarray(T, dtype=np.float32)
    return points @ T[:3, :3].T + T[:3, 3]


def quat_to_matrix(x, y, z, w, tx=0.0, ty=0.0, tz=0.0):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), tx],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), ty],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), tz],
        [0, 0, 0, 1],
    ], dtype=np.float64)


def up_from_pitch(pitch_down_deg):
    """World 'up' in the optical frame (x right, y down, z forward) for a camera tilted down."""
    a = np.radians(pitch_down_deg)
    return np.array([0.0, -np.cos(a), -np.sin(a)])


def level_rotation(up_optical):
    """Rotation from the optical frame to a gravity-level frame: x forward, y left, z up."""
    up = np.asarray(up_optical, dtype=np.float64)
    up = up / np.linalg.norm(up)
    forward = np.array([0.0, 0.0, 1.0])
    forward = forward - forward.dot(up) * up
    n = np.linalg.norm(forward)
    if n < 0.17:  # camera points within ~10 degrees of straight up or down
        raise ValueError("camera is almost vertical, forward direction is undefined")
    forward /= n
    left = np.cross(up, forward)
    return np.stack([forward, left, up])


class GravityFilter:
    """Complementary filter that tracks 'up' in a sensor frame from an accelerometer and gyro.

    It works without SLAM. Leg impacts disturb the accelerometer, so samples whose size is far
    from 1 g are given less weight.
    """

    def __init__(self, initial_up=None, time_constant_s=1.0):
        self.up = None if initial_up is None else np.asarray(initial_up, float) / np.linalg.norm(initial_up)
        self.tau = time_constant_s
        self.last_t = None
        self.n = 0

    def update(self, t, accel, gyro):
        accel = np.asarray(accel, float)
        norm = np.linalg.norm(accel)
        if not np.isfinite(norm) or norm < 1e-3:
            return self.up
        if self.last_t is None or self.up is None:
            self.up, self.last_t = accel / norm, t
            return self.up
        dt = t - self.last_t
        self.last_t = t
        if dt <= 0:
            return self.up
        if dt > 0.5:  # long gap: the gyro cannot be integrated, start again
            self.up, self.n = accel / norm, 0
            return self.up
        up = self.up - np.cross(np.asarray(gyro, float), self.up) * dt
        trust = max(0.0, 1.0 - abs(norm - GRAVITY) / (0.3 * GRAVITY))
        # Average the first second of samples, so one foot strike cannot set a wrong start value.
        self.n += 1
        k = trust * max(dt / (self.tau + dt), 1.0 / (self.n + 1))
        up = (1 - k) * up + k * accel / norm
        self.up = up / np.linalg.norm(up)
        return self.up


def blind_zone_m(camera_height, pitch_down_deg, vfov_deg, min_depth_m):
    """Nearest ground distance ahead of the camera that it can see. inf if it never sees the ground."""
    lowest = np.radians(pitch_down_deg + vfov_deg / 2)
    if lowest <= 0:
        return float("inf")
    if lowest >= np.pi / 2:
        by_view = 0.0
    else:
        by_view = camera_height / np.tan(lowest)
    # Ground at horizontal distance d has optical depth d*cos(p) + h*sin(p); it must reach min depth.
    p = np.radians(pitch_down_deg)
    by_depth = (min_depth_m - camera_height * np.sin(p)) / max(np.cos(p), 1e-3)
    return float(max(by_view, by_depth, 0.0))
