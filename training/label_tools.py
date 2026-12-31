"""Pre-label robot images for CVAT, then turn corrected labels into a dataset split by session.

1. python training/label_tools.py prelabel --images data/robot_raw --out data/cvat
   In CVAT: create a task from the images of one session, then upload its zip as "Segmentation mask 1.1".
2. Correct the labels by hand. Draw floor_hazard (cables, toys, small clutter): no public data has it.
3. Export every task as "Segmentation mask 1.1" and unzip to data/corrected/SESSION/
4. python training/label_tools.py build --images data/robot_raw --labels data/corrected --out data/robot12 \
       --val SESSION_A --test SESSION_B SESSION_C
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy import COLORS, NAMES, ade_lut  # noqa: E402


def write_cvat(folder, items):
    (folder / "SegmentationClass").mkdir(parents=True, exist_ok=True)
    (folder / "ImageSets/Segmentation").mkdir(parents=True, exist_ok=True)
    (folder / "labelmap.txt").write_text("# label:color_rgb:parts:actions\n" + "".join(
        f"{n}:{r},{g},{b}::\n" for n, (r, g, b) in zip(NAMES, COLORS)))
    colors = np.array(COLORS, np.uint8)
    for stem, ids in items:
        cv2.imwrite(str(folder / "SegmentationClass" / f"{stem}.png"), colors[ids][..., ::-1])
    (folder / "ImageSets/Segmentation/default.txt").write_text("".join(f"{s}\n" for s, _ in items))


def read_cvat(folder):
    """Yield (stem, ids). Uses the colors in the export's own labelmap. Unlabelled colors raise an error."""
    colors = {}
    for line in (folder / "labelmap.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, rgb = line.split(":")[:2]
            if name in NAMES:
                r, g, b = map(int, rgb.split(","))
                colors[(r << 16) | (g << 8) | b] = NAMES.index(name)
    for f in sorted((folder / "SegmentationClass").glob("*.png")):
        rgb = cv2.imread(str(f))[..., ::-1].astype(np.int64)
        code = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        ids = np.full(code.shape, 254, np.uint8)
        for c, i in colors.items():
            ids[code == c] = i
        if (ids == 254).any():
            raise ValueError(f"{f}: colors that are not in labelmap.txt")
        yield f.stem, ids


def prelabel(a):
    from ultralytics import YOLO
    model = YOLO(a.model)
    lut = np.array(ade_lut(model.names) if len(model.names) == 150 else range(len(NAMES)), np.uint8)
    for session in sorted(d for d in Path(a.images).iterdir() if d.is_dir()):
        items = []
        for f in sorted(session.glob("*.jpg")):
            r = model.predict(str(f), verbose=False)[0]
            items.append((f.stem, lut[r.semantic_mask.data.cpu().numpy().astype(int)]))
        out = Path(a.out) / session.name
        write_cvat(out, items)
        shutil.make_archive(str(out), "zip", out)
        print(f"{session.name}: {len(items)} pre-labels. These are guesses until you correct them.")


def build(a):
    out, counts, pixels = Path(a.out), {}, np.zeros(len(NAMES), np.int64)
    sessions = [d for d in sorted(Path(a.labels).iterdir()) if d.is_dir()]
    unknown = (set(a.val) | set(a.test)) - {d.name for d in sessions}
    if unknown:
        sys.exit(f"no such session: {sorted(unknown)}")
    if set(a.val) & set(a.test):
        sys.exit("a session cannot be in both val and test")
    for d in sessions:
        split = "val" if d.name in a.val else "test" if d.name in a.test else "train"
        for stem, ids in read_cvat(d):
            image = Path(a.images) / d.name / f"{stem}.jpg"
            if not image.exists():
                sys.exit(f"no image for label {d.name}/{stem}")
            for kind in ("images", "masks"):
                (out / kind / split).mkdir(parents=True, exist_ok=True)
            shutil.copy(image, out / "images" / split / image.name)
            cv2.imwrite(str(out / "masks" / split / f"{stem}.png"), ids)
            counts[split] = counts.get(split, 0) + 1
            pixels += np.bincount(ids.ravel(), minlength=len(NAMES))
    for need in ("train", "val"):
        if not counts.get(need):
            sys.exit(f"the {need} split is empty: record more sessions")
    (out / "robot12.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        **({"test": "images/test"} if counts.get("test") else {}),
        "masks_dir": "masks", "names": dict(enumerate(NAMES))}, sort_keys=False))
    print(counts, {n: f"{100 * c / pixels.sum():.1f}%" for n, c in zip(NAMES, pixels)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("prelabel")
    q.add_argument("--images", required=True)
    q.add_argument("--out", default="data/cvat")
    q.add_argument("--model", default="yolo26x-sem-ade20k.pt")
    q = s.add_parser("build")
    q.add_argument("--images", required=True)
    q.add_argument("--labels", required=True)
    q.add_argument("--out", default="data/robot12")
    q.add_argument("--val", nargs="+", required=True)
    q.add_argument("--test", nargs="*", default=[])
    a = p.parse_args()
    {"prelabel": prelabel, "build": build}[a.cmd](a)
