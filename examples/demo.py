"""Try the project on any PC. No robot, camera, ROS or GPU needed.

pip install -r requirements-demo.txt
python examples/demo.py photo.jpg          # segment your own photo -> demo_out.jpg
python examples/demo.py --sim              # simulated walk towards obstacles -> demo_sim.gif
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ros2_ws/src/legged_perception"), str(ROOT / "tests")]
from legged_perception.core.classes import COLORS, NAMES  # noqa: E402
from legged_perception.core.geometry import deproject, level_rotation, transform  # noqa: E402
from legged_perception.core.terrain import TerrainConfig, TerrainGrid, colorize, glass_contacts, lookup_labels  # noqa: E402

FONT, INK, BG = cv2.FONT_HERSHEY_SIMPLEX, (235, 235, 235), (24, 24, 28)


def photo(path, model, out):
    from legged_perception.core.inference import SegModel
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"cannot read {path}")
    mask = SegModel(model)(img[..., ::-1])
    mask = cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(out, cv2.addWeighted(img, 0.45, colorize(mask)[..., ::-1], 0.55, 0))
    for i in np.argsort(-np.bincount(mask.ravel(), minlength=len(NAMES))):
        share = 100 * float((mask == i).mean())
        if share >= 0.5:
            print(f"{NAMES[i]:14s}{share:5.1f}%  rgb{COLORS[i]}")
    print("wrote", out)


def text(img, s, xy, scale=0.5, color=INK, thick=1):
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def simulate(out):
    from PIL import Image

    import sim
    from legged_perception.core.obstacle_stop import ObstacleStop, StopConfig
    scenes = [
        ("Box on the floor", dict(boxes=[sim.box(1.7, 1.9, -0.12, 0.12, 0, 0.22), sim.box(0.9, 1.1, 0.5, 0.8, 0, 0.5)])),
        ("Edge of a drop", dict(drop=(1.7, 0.5))),
        ("Person ahead", dict(boxes=[sim.box(1.7, 1.85, -0.12, -0.02, 0, 0.8, "person"), sim.box(1.7, 1.85, 0.04, 0.14, 0, 0.8, "person")])),
    ]
    frames, k = [], 0
    for title, scene in scenes:
        stop, grid = ObstacleStop(StopConfig(max_speed_mps=0.5)), TerrainGrid(TerrainConfig())
        x, held = 0.0, 0
        while held < 12:
            k += 1
            sway, bob = 3 * np.sin(k * 0.9), 0.008 * np.sin(k * 1.8)
            h = 0.25 + bob
            depth, cls, up = sim.render(height=h, pitch=20 + sway / 3, roll=sway, noise=0.004, seed=k, position=(x, 0.0), **scene)
            pts, valid = deproject(depth, sim.FX, sim.FY, sim.CX, sim.CY, stride=2)
            r = stop.update(pts, valid, up)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = level_rotation(up), (x, 0, h)
            grid.recenter(x, 0)
            grid.update(transform(pts, T), lookup_labels(pts, cls, sim.FX, sim.FY, sim.CX, sim.CY), 0.0, k * 0.1,
                        glass_contacts(cls, sim.FX, sim.FY, sim.CX, sim.CY, T, 0.0))
            state = grid.result(k * 0.1)["state"]

            canvas = np.full((330, 900, 3), BG, np.uint8)
            near = np.clip(1 - depth / 4, 0, 1) * (depth > 0)
            heat = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
            heat[depth == 0] = 0
            canvas[50:238, 16:348] = cv2.resize(colorize(cls), (332, 188), interpolation=cv2.INTER_NEAREST)
            canvas[50:238, 364:696] = cv2.resize(heat, (332, 188), interpolation=cv2.INTER_NEAREST)
            shades = np.array([(48, 48, 54), (70, 170, 110), (235, 180, 60), (215, 70, 70)], np.uint8)
            top = shades[state][::-1, ::-1]  # forward up, left on the left
            n = state.shape[0]
            top = cv2.resize(top[: int(n * 0.62)], (180, 188 * 180 // 188), interpolation=cv2.INTER_NEAREST)
            canvas[50:230, 712:892] = top
            cv2.circle(canvas, (802, 50 + int(180 * 0.5 / 0.62)), 5, (255, 255, 255), -1)
            for s, u in (("Terrain classes", 16), ("Depth", 364), ("Walkable map (top view)", 712)):
                text(canvas, s, (u, 38), 0.45)
            go = not r.stop
            cv2.rectangle(canvas, (16, 262), (126, 306), (45, 140, 85) if go else (200, 50, 50), -1)
            text(canvas, "GO" if go else "STOP", (48 if go else 35, 292), 0.8, (255, 255, 255), 2)
            dist = f"{r.nearest_m:.2f} m" if np.isfinite(r.nearest_m) else "nothing near"
            text(canvas, f"{title}   |   reason: {r.reason}   |   distance: {dist}", (144, 290), 0.5)
            frames.append(Image.fromarray(canvas))
            x += 0.05 if go else 0.0
            held += int(r.stop and r.reason != "releasing")
    frames = [f.quantize(96, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
    print("wrote", out, f"({len(frames)} frames)")
    return frames


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", nargs="?")
    p.add_argument("--sim", action="store_true")
    p.add_argument("--model", default=str(ROOT / "models/baseline_ade.onnx"))
    p.add_argument("--out")
    a = p.parse_args()
    if a.sim:
        simulate(a.out or "demo_sim.gif")
    elif a.image:
        photo(a.image, a.model, a.out or "demo_out.jpg")
    else:
        p.print_help()
