"""Convert GOOSE / GOOSE-Ex 2D folders into the 12-class layout. Reads class IDs from the dataset's CSV.

python scripts/convert_goose.py --root data/gooseEx_2d_train --csv PATH/goose_label_mapping.csv --out data/goose12
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from taxonomy import GOOSE, GOOSE_IGNORE, IGNORE, NAMES, OBSTACLE, lookup  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("--root", required=True)
a.add_argument("--csv", required=True)
a.add_argument("--out", default="data/goose12")
a = a.parse_args()

rows = list(csv.DictReader(open(a.csv, newline="")))
name_col = next((c for c in rows[0] if "name" in c.lower()), None)
id_col = next((c for c in rows[0] if c.lower() in ("label_key", "label_id", "id", "key", "label")), None)
if not name_col or not id_col:
    sys.exit(f"cannot tell the name and ID columns apart: {list(rows[0])}")
table, lut, defaulted = lookup(GOOSE, GOOSE_IGNORE), np.full(256, IGNORE, np.uint8), []
for r in rows:
    name = r[name_col].strip().lower().replace(" ", "_")
    if name not in table:
        defaulted.append(name)
    lut[int(r[id_col])] = table.get(name, OBSTACLE)
print("treated as obstacle, please check:", ", ".join(defaulted) or "none")
missing = set(table) - {r[name_col].strip().lower().replace(" ", "_") for r in rows}
if missing:
    print("WARNING, expected but not in the CSV:", sorted(missing))

root, done, skipped = Path(a.root), 0, 0
for split in ("train", "val"):
    for label in sorted(root.glob(f"**/labels/{split}/**/*_labelids.png")):
        stem = label.name[: -len("_labelids.png")]
        folder = Path(str(label.parent).replace("/labels/", "/images/"))
        images = [p for p in folder.glob(stem + "*") if p.suffix.lower() in (".png", ".jpg") and "nir" not in p.stem]
        mask = cv2.imread(str(label), cv2.IMREAD_UNCHANGED)
        if len(images) != 1 or mask is None or mask.ndim != 2:
            skipped += 1
            continue
        for kind in ("images", "masks"):
            (Path(a.out) / kind / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(a.out) / "masks" / split / f"{stem}.png"), lut[mask.astype(np.uint8)])
        link = Path(a.out) / "images" / split / (stem + images[0].suffix)
        if not link.exists():
            link.symlink_to(images[0].resolve())
        done += 1
print(f"converted {done}, skipped {skipped}")
if not done:
    sys.exit("nothing converted: check the folder layout")
Path(a.out, "goose12.yaml").write_text(yaml.safe_dump({
    "path": str(Path(a.out).resolve()), "train": "images/train", "val": "images/val", "masks_dir": "masks",
    "names": dict(enumerate(NAMES))}, sort_keys=False))
