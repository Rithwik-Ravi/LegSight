"""The fixed 12-class list. IDs are part of the ROS interface: never reorder them."""

NAMES = [
    "background", "hard_ground", "soft_ground", "step_stairs", "vegetation", "water",
    "person", "animal", "vehicle", "glass_mirror", "obstacle", "floor_hazard",
]
ID = {name: i for i, name in enumerate(NAMES)}
UNKNOWN = 255

WALKABLE = (ID["hard_ground"], ID["soft_ground"], ID["step_stairs"])
BLOCKING = tuple(i for i in range(len(NAMES)) if i not in WALKABLE and i != ID["background"])

# RGB, used for overlays and CVAT import/export.
COLORS = [
    (0, 0, 0), (128, 200, 128), (170, 130, 80), (255, 200, 0), (0, 110, 40), (0, 90, 255),
    (255, 0, 80), (255, 120, 200), (120, 60, 220), (0, 230, 230), (150, 150, 150), (255, 90, 0),
]
