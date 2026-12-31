"""Name-based mapping from public datasets to our 12 classes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/src/legged_perception"))
from legged_perception.core.classes import COLORS, ID, NAMES  # noqa: E402,F401

IGNORE = 255
OBSTACLE = ID["obstacle"]

ADE = {
    "background": "sky|ceiling",
    "hard_ground": "floor|road|sidewalk|path|runway|rug|pier|bridge",
    "soft_ground": "grass|earth|field|sand|dirt track|land|hill",
    "step_stairs": "stairs|stairway|step|escalator",
    "vegetation": "tree|plant|palm|flower",
    "water": "water|sea|river|lake|swimming pool|waterfall|fountain",
    "person": "person",
    "animal": "animal",
    "vehicle": "car|bus|truck|van|minibike|bicycle|boat|ship|airplane",
    "glass_mirror": "windowpane|mirror|screen door",
}
GOOSE = {
    "background": "sky",
    "hard_ground": "asphalt|cobble|bikeway|pedestrian_crossing|road_marking|sidewalk|bridge",
    "soft_ground": "gravel|soil|snow|low_grass|leaves|moss",
    "step_stairs": "curb",
    "vegetation": "bush|crops|forest|hedge|high_grass|scenery_vegetation|tree_crown|tree_trunk|tree_root",
    "water": "water",
    "person": "person|rider",
    "animal": "animal",
    "vehicle": "bicycle|bus|car|caravan|heavy_machinery|kick_scooter|motorcycle|on_rails|trailer|truck",
}
GOOSE_IGNORE = "ego_vehicle|outlier|undefined"


def lookup(groups, ignore=""):
    out = {n: IGNORE for n in ignore.split("|") if n}
    for group, members in groups.items():
        for name in members.split("|"):
            if name in out:
                raise ValueError(f"{name} is mapped twice")
            out[name] = ID[group]
    return out


def ade_lut(names):
    """Ultralytics ADE20K class index -> our class. Raises if an expected name is missing."""
    table = lookup(ADE)
    missing = set(table) - set(names.values())
    if missing:
        raise ValueError(f"not ADE20K names: {sorted(missing)}")
    return [table.get(names[i], OBSTACLE) for i in range(len(names))]
