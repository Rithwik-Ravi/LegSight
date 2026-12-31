"""Pull training images out of ROS 2 bags. Drops near-duplicates but keeps blurry frames on purpose.

python training/extract_frames.py --bags recordings/* --out data/robot_raw       (needs a sourced ROS 2)
Every bag is one session. Sessions, not frames, are later split into train, val and test.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

p = argparse.ArgumentParser()
p.add_argument("--bags", nargs="+", required=True)
p.add_argument("--out", default="data/robot_raw")
p.add_argument("--topic", default="/camera/camera/color/image_raw")
p.add_argument("--min-gap", type=float, default=0.5, help="seconds between kept frames")
p.add_argument("--min-change", type=float, default=6.0, help="mean grey-level change needed, 0-255")
a = p.parse_args()
for bag in map(Path, a.bags):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=""), rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[a.topic]))
    out, last, last_t, kept, seen = Path(a.out) / bag.name, None, -1e9, 0, 0
    out.mkdir(parents=True, exist_ok=True)
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, Image)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        seen += 1
        if t - last_t < a.min_gap:
            continue
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        img = img[..., ::-1] if msg.encoding == "rgb8" else img
        small = cv2.resize(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA).astype(float)
        if last is not None and np.abs(small - last).mean() < a.min_change:
            continue
        cv2.imwrite(str(out / f"{bag.name}_{t:.3f}.jpg".replace(".", "_", 1)), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        last, last_t, kept = small, t, kept + 1
    print(f"{bag.name}: kept {kept} of {seen}")
