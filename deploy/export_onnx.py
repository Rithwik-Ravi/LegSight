"""Export weights to ONNX plus the .json file the robot needs. Runs on the PC, so the Jetson needs no PyTorch.

Baseline without training:  python deploy/export_onnx.py --weights yolo26n-sem-ade20k.pt --out models/baseline_ade.onnx
Your trained model:         python deploy/export_onnx.py --weights runs/legged12/weights/best.pt --out models/legged12.onnx
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from taxonomy import NAMES, ade_lut  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--out", required=True)
p.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], help="height width")
a = p.parse_args()
model = YOLO(a.weights)
names = [model.names[i] for i in range(len(model.names))]
if names == NAMES:
    lut = None
elif len(names) == 150:
    lut = ade_lut(model.names)
else:
    sys.exit("these weights have neither our 12 classes nor ADE20K's 150")
made = model.export(format="onnx", imgsz=a.imgsz)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
shutil.move(made, a.out)
Path(a.out).with_suffix(".json").write_text(json.dumps({"imgsz": a.imgsz, "names": names, "lut": lut}))
print("wrote", a.out)
