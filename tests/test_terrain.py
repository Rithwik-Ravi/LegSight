import numpy as np
import pytest
import sim
from legged_perception.core.classes import ID, UNKNOWN
from legged_perception.core.geometry import deproject, level_rotation, transform
from legged_perception.core.terrain import (BLOCKED, CAUTION, FREE, UNSEEN, TerrainConfig, TerrainGrid,
                                            glass_contacts, lookup_labels, occupancy)


def pose(up, height, position=(0, 0)):
    T = np.eye(4)
    T[:3, :3] = level_rotation(up)
    T[:3, 3] = [*position, height]
    return T


def feed(grid, frames=5, t0=0.0, relabel=None, **scene):
    for i in range(frames):
        depth, cls, up = sim.render(**scene)
        if relabel:
            cls = relabel(cls)
        pts, _ = deproject(depth, sim.FX, sim.FY, sim.CX, sim.CY, stride=2)
        T = pose(up, scene.get("height", 0.25), scene.get("position", (0, 0)))
        labels = lookup_labels(pts, cls, sim.FX, sim.FY, sim.CX, sim.CY)
        glass = glass_contacts(cls, sim.FX, sim.FY, sim.CX, sim.CY, T, 0.0)
        grid.recenter(*T[:2, 3])
        grid.update(transform(pts, T), labels, 0.0, t0 + i * 0.1, glass)
    return grid.result(t0 + frames * 0.1)


def at(grid, layer, x, y):
    i = np.floor(np.array([x, y]) / grid.cfg.cell_m).astype(int) - grid.origin
    return layer[i[0], i[1]]


@pytest.fixture
def grid():
    return TerrainGrid(TerrainConfig())


def test_flat_floor_is_free_and_unseen_stays_unknown(grid):
    r = feed(grid)
    assert at(grid, r["state"], 0.7, 0) == FREE
    assert at(grid, r["state"], -0.7, 0) == UNSEEN
    seen = r["state"][r["state"] != UNSEEN]
    assert (seen == BLOCKED).sum() == 0


def test_grass_is_caution(grid):
    assert at(grid, feed(grid, ground="soft_ground")["state"], 0.7, 0) == CAUTION


def test_water_is_blocked_although_it_is_flat(grid):
    assert at(grid, feed(grid, ground="water")["state"], 0.7, 0) == BLOCKED


def test_box_is_blocked_even_if_the_network_calls_it_floor(grid):
    r = feed(grid, boxes=[sim.box(0.7, 0.9, -0.1, 0.1, 0, 0.2)],
             relabel=lambda c: np.full_like(c, ID["hard_ground"]))
    assert at(grid, r["state"], 0.72, 0) == BLOCKED


def test_step_limit(grid):
    low = TerrainGrid(TerrainConfig(step_limit_m=0.12))
    scene = dict(boxes=[sim.box(0.7, 1.4, -1, 1, 0, 0.08, "step_stairs")])
    edge = lambda g, r: max(at(g, r["state"], x, 0) for x in (0.67, 0.72))
    assert edge(grid, feed(grid, **scene)) == BLOCKED
    assert edge(low, feed(low, **scene)) == CAUTION


def test_one_bad_frame_cannot_make_a_blocked_cell_walkable(grid):
    feed(grid, ground="water")
    r = feed(grid, frames=1, t0=1.0, ground="hard_ground")
    assert at(grid, r["state"], 0.7, 0) != FREE


def test_new_obstacle_appears_in_one_frame(grid):
    assert at(grid, feed(grid)["state"], 0.72, 0) == FREE
    r = feed(grid, frames=1, t0=1.0, boxes=[sim.box(0.7, 0.9, -0.1, 0.1, 0, 0.2)])
    assert at(grid, r["state"], 0.72, 0) == BLOCKED


def test_glass_pane_is_blocked_although_depth_sees_through_it(grid):
    r = feed(grid, boxes=[sim.box(0.8, 0.82, -0.6, 0.6, 0, 1.0, "glass_mirror")])
    near = [at(grid, r["state"], x, 0.0) for x in (0.72, 0.77, 0.82, 0.87)]
    assert BLOCKED in near


def test_depth_without_color_is_not_given_a_class(grid):
    r = feed(grid, relabel=lambda c: np.full_like(c, UNKNOWN))
    assert at(grid, r["state"], 0.7, 0) == UNSEEN
    assert not np.isnan(at(grid, r["height"], 0.7, 0))


def test_map_stays_fixed_in_the_world_while_robot_walks(grid):
    b = [sim.box(1.0, 1.2, -0.1, 0.1, 0, 0.2)]
    for k in range(5):
        r = feed(grid, frames=2, t0=k * 0.2, boxes=b, position=(0.1 * k, 0.0))
    assert at(grid, r["state"], 1.02, 0) == BLOCKED
    assert at(grid, r["state"], 0.8, 0) == FREE


def test_old_cells_expire(grid):
    feed(grid)
    assert (grid.result(100.0)["state"] == UNSEEN).all()


def test_large_jump_resets(grid):
    feed(grid)
    grid.recenter(50, 50)
    assert (grid.result(1.0)["state"] == UNSEEN).all()


def test_occupancy_is_row_major_y_then_x():
    s = np.zeros((3, 3), np.uint8)
    s[2, 0] = BLOCKED  # x=2, y=0
    assert occupancy(s)[2] == 100


def test_labels_outside_the_color_view_are_unknown():
    mask = np.full((10, 10), 1, np.uint8)
    out = lookup_labels(np.array([[0, 0, 1], [5, 0, 1], [0, 0, -1]], np.float32), mask, 10, 10, 5, 5)
    assert list(out) == [1, UNKNOWN, UNKNOWN]


@pytest.mark.parametrize("depth", [0.12, 0.3, 0.5])
def test_lower_floor_beyond_an_edge_is_not_walkable(grid, depth):
    r = feed(grid, drop=(0.8, depth))
    i0 = int(np.floor(0.85 / grid.cfg.cell_m)) - grid.origin[0]
    beyond = r["state"][i0:]
    assert not np.isin(beyond, (FREE, CAUTION)).any()
    assert at(grid, r["state"], 0.6, 0) == FREE


def test_descending_ramp_stays_walkable(grid):
    """A gentle slope is connected ground, so it must not be mistaken for a drop."""
    x, y = np.meshgrid(np.arange(0.3, 1.4, 0.02), np.arange(-0.3, 0.3, 0.02))
    z = -np.maximum(0, x - 0.6) * np.tan(np.radians(12))
    pts = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    grid.recenter(0, 0)
    for i in range(4):
        grid.update(pts, np.full(len(pts), ID["hard_ground"], np.uint8), 0.0, i * 0.1)
    assert at(grid, grid.result(0.4)["state"], 1.2, 0) == FREE
