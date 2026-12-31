import numpy as np
import pytest
import sim
from legged_perception.core.geometry import GRAVITY, GravityFilter, blind_zone_m, deproject, up_from_pitch
from legged_perception.core.obstacle_stop import ObstacleStop, StopConfig


FAST = dict(max_speed_mps=0.7)  # stop distance about 0.7 m, so scenes at 0.6 m matter


def run(frames=8, stopper=None, up=None, **scene):
    s = stopper or ObstacleStop(StopConfig(**FAST))
    for i in range(frames):
        depth, _, true_up = sim.render(seed=i, **scene)
        pts, frac = deproject(depth, sim.FX, sim.FY, sim.CX, sim.CY, stride=2)
        r = s.update(pts, frac, true_up if up is None else up)
    return r


def test_flat_floor_is_clear():
    r = run()
    assert not r.stop and r.valid and r.reason == "clear"


def test_flat_floor_with_sensor_noise_is_clear():
    assert not run(noise=0.01).stop


@pytest.mark.parametrize("roll,pitch", [(10, 20), (-10, 20), (0, 12), (0, 30), (8, 28)])
def test_tilted_body_on_flat_floor_is_clear(roll, pitch):
    assert not run(roll=roll, pitch=pitch).stop


@pytest.mark.parametrize("bob", [-0.03, 0.03])
def test_body_height_bobbing_is_clear(bob):
    assert not run(height=0.25 + bob).stop


def test_box_stops_with_correct_distance():
    r = run(boxes=[sim.box(0.6, 0.8, -0.1, 0.1, 0, 0.2)])
    assert r.stop and r.reason == "obstacle"
    assert r.nearest_m == pytest.approx(0.55, abs=0.11)


def test_thin_table_leg_stops():
    assert run(boxes=[sim.box(0.6, 0.63, -0.015, 0.015, 0, 0.7)], noise=0.005).stop


def test_far_box_is_reported_but_does_not_stop():
    r = run(boxes=[sim.box(1.6, 1.8, -0.2, 0.2, 0, 0.3)])
    assert not r.stop and r.nearest_m == pytest.approx(1.55, abs=0.15)


def test_box_beside_the_corridor_is_ignored():
    assert not run(boxes=[sim.box(0.5, 0.8, 0.45, 0.7, 0, 0.3)]).stop


def test_table_top_above_robot_is_ignored():
    assert not run(boxes=[sim.box(0.5, 1.2, -1, 1, 0.6, 0.65)]).stop


def test_low_step_passes_and_high_step_stops():
    assert not run(boxes=[sim.box(0.6, 3, -1, 1, 0, 0.02)]).stop
    assert run(boxes=[sim.box(0.6, 3, -1, 1, 0, 0.10)]).stop


@pytest.mark.parametrize("depth", [0.08, 0.2, 5.0])
def test_drop_off_stops(depth):
    r = run(drop=(0.6, depth))
    assert r.stop and r.reason in ("dropoff", "unseen")


def test_no_depth_is_invalid_and_stops():
    r = ObstacleStop(StopConfig(**FAST)).update(np.zeros((0, 3), np.float32), 0.0, up_from_pitch(20))
    assert r.stop and not r.valid


def test_black_object_that_returns_no_depth_stops():
    s = ObstacleStop(StopConfig(**FAST))
    for i in range(8):
        depth, cls, up = sim.render(boxes=[sim.box(0.55, 0.8, -0.15, 0.15, 0, 0.25)])
        depth[cls == 10] = 0
        r = s.update(*deproject(depth, sim.FX, sim.FY, sim.CX, sim.CY, stride=2), up)
    assert r.stop and r.reason == "unseen"


def test_stop_is_immediate_but_release_needs_several_clear_frames():
    s = ObstacleStop(StopConfig(**FAST))
    assert not run(stopper=s).stop
    assert run(frames=1, stopper=s, boxes=[sim.box(0.6, 0.8, -0.1, 0.1, 0, 0.2)]).stop
    r = run(frames=1, stopper=s)
    assert r.stop and r.reason == "releasing"
    assert not run(frames=6, stopper=s).stop


def test_object_entering_blind_zone_keeps_the_stop_until_reset():
    s = ObstacleStop(StopConfig(**FAST))
    x = s.first + 0.02
    assert run(stopper=s, boxes=[sim.box(x, x + 0.05, -0.1, 0.1, 0, 0.15)]).stop
    r = run(frames=20, stopper=s)
    assert r.stop and r.reason == "blind_latch"
    s.reset_latch()
    assert not run(stopper=s).stop


def test_stop_distance_grows_with_speed_and_covers_blind_zone():
    slow, fast = (ObstacleStop(StopConfig(max_speed_mps=v)) for v in (0.1, 0.9))
    assert fast.stop_distance_m > slow.stop_distance_m
    assert slow.stop_from_camera > slow.blind_m


def test_camera_that_cannot_see_the_ground_is_rejected():
    with pytest.raises(ValueError):
        ObstacleStop(StopConfig(camera_pitch_down_deg=-40))


def test_blind_zone():
    assert blind_zone_m(0.25, 20, 58, 0.0) == pytest.approx(0.25 / np.tan(np.radians(49)))
    assert blind_zone_m(0.25, 20, 58, 0.28) >= blind_zone_m(0.25, 20, 58, 0.0)


def test_gravity_filter_tracks_tilt_through_impacts():
    rng = np.random.default_rng(0)
    f, dt, err = GravityFilter(), 1 / 200, []
    for i in range(2000):
        t = i * dt
        pitch = 20 + 5 * np.sin(2 * np.pi * t)
        rate = np.radians(5 * 2 * np.pi * np.cos(2 * np.pi * t))
        up = up_from_pitch(pitch)
        accel = up * GRAVITY + rng.normal(0, 0.3, 3)
        if i % 60 < 3:
            accel += rng.normal(0, 12, 3)  # foot strike
        # Finite-difference sign: pitching down rotates the camera by -rate about optical x.
        est = f.update(t, accel, [-rate, 0, 0])
        if i > 200:
            err.append(np.degrees(np.arccos(np.clip(est @ up, -1, 1))))
    assert max(err) < 3.0


def test_gravity_filter_beats_wrong_fixed_tilt():
    depth_kwargs = dict(pitch=28)
    assert run(up=up_from_pitch(18), **depth_kwargs).stop  # 10 degrees wrong: false stop, never a false clear
