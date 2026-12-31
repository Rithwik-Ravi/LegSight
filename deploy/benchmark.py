"""Speed of a model, and optionally its agreement with a reference model.

python deploy/benchmark.py --model models/legged12.engine --reference models/legged12.onnx --images DIR
Run it twice: alone, and with SLAM, mapping and the gait stack running. Only the second result matters.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws/src/legged_perception"))
from legged_perception.core.inference import SegModel  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--reference")
p.add_argument("--images", help="folder of real images; needed for the agreement check")
p.add_argument("--runs", type=int, default=300)
p.add_argument("--rate", type=float, default=12.0, help="Hz, like on the robot; 0 = as fast as possible")
a = p.parse_args()
files = [f for f in sorted(Path(a.images).rglob("*")) if f.suffix.lower() in (".jpg", ".png")][:50] if a.images else []
images = [cv2.imread(str(f))[..., ::-1] for f in files] or [np.random.default_rng(0).integers(0, 255, (480, 848, 3), np.uint8)]
m, times = SegModel(a.model), []
for i in range(a.runs):
    t = time.perf_counter()
    m(images[i % len(images)])
    times.append((time.perf_counter() - t) * 1e3)
    if a.rate:
        time.sleep(max(0, 1 / a.rate - times[-1] / 1e3))
print(f"ms per image with pre/post-processing: mean {np.mean(times):.1f}, p95 {np.percentile(times, 95):.1f}, p99 {np.percentile(times, 99):.1f}")
if a.reference:
    if not files:
        sys.exit("--reference needs --images")
    r = SegModel(a.reference)
    agree = [float((m(i) == r(i)).mean()) for i in images]
    print(f"agreement over {len(images)} images: mean {np.mean(agree):.4f}, worst {min(agree):.4f} (target 0.99)")
    sys.exit(np.mean(agree) < 0.99)
