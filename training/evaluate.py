"""Per-class IoU, precision and recall, plus the worst images.

python training/evaluate.py --model models/x.onnx --images DIR --masks DIR [--lut-yaml data/legged12_ade.yaml]
`--model` is an exported model (.onnx or .engine with its .json), so this measures what the robot runs.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taxonomy import NAMES  # noqa: E402
from legged_perception.core.inference import SegModel  # noqa: E402
from legged_perception.core.terrain import colorize  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--images", required=True)
p.add_argument("--masks", required=True)
p.add_argument("--lut-yaml", help="dataset YAML with label_mapping, for raw ADE20K masks")
p.add_argument("--out", default="docs/results/eval")
p.add_argument("--worst", type=int, default=20)
a = p.parse_args()

lut = np.arange(256, dtype=np.uint8)
if a.lut_yaml:
    lut[:] = 255
    for k, v in yaml.safe_load(Path(a.lut_yaml).read_text())["label_mapping"].items():
        lut[int(k)] = 255 if v == "ignore_label" else v
model, n = SegModel(a.model), len(NAMES)
total, scores = np.zeros((n, n), np.int64), []
files = [f for f in sorted(Path(a.images).rglob("*")) if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
for f in files:
    truth = cv2.imread(str(Path(a.masks) / f.relative_to(a.images).with_suffix(".png")), cv2.IMREAD_UNCHANGED)
    image = cv2.imread(str(f))
    if truth is None or image is None:
        continue
    truth = lut[truth]
    pred = cv2.resize(model(image[..., ::-1]), truth.shape[::-1], interpolation=cv2.INTER_NEAREST)
    ok = truth != 255
    m = np.bincount(truth[ok].astype(int) * n + pred[ok], minlength=n * n).reshape(n, n)
    total += m
    scores.append((np.trace(m) / max(m.sum(), 1), f, pred))
if not scores:
    sys.exit("no image and mask pairs found")

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
tp, rows = np.diag(total).astype(float), ["| Class | IoU | Precision | Recall | Share of pixels |", "|---|---|---|---|---|"]
truth_n, pred_n, ious = total.sum(1), total.sum(0), []
for i, name in enumerate(NAMES):
    if truth_n[i] == 0:
        rows.append(f"| {name} | not in this test set | - | - | 0% |")
        continue
    iou = tp[i] / (truth_n[i] + pred_n[i] - tp[i])
    ious.append(iou)
    prec = f"{tp[i] / pred_n[i]:.3f}" if pred_n[i] else "never predicted"
    rows.append(f"| {name} | {iou:.3f} | {prec} | {tp[i] / truth_n[i]:.3f} | {100 * truth_n[i] / total.sum():.1f}% |")
rows += ["", f"Mean IoU over {len(ious)} classes present: {np.mean(ious):.3f}. Images: {len(scores)}.",
         f"Pixel accuracy: {tp.sum() / total.sum():.3f}. Model: {a.model}"]
(out / "metrics.md").write_text("\n".join(rows) + "\n")
np.savetxt(out / "confusion.csv", total, fmt="%d", delimiter=",", header=",".join(NAMES))
for rank, (acc, f, pred) in enumerate(sorted(scores, key=lambda s: s[0])[: a.worst]):
    image = cv2.imread(str(f))
    cv2.imwrite(str(out / f"worst_{rank:02d}_{acc:.2f}.jpg"),
                np.hstack([image, cv2.addWeighted(image, 0.5, colorize(pred)[..., ::-1], 0.5, 0)]))
print("\n".join(rows))
