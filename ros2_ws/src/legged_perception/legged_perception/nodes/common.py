import sys

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from ..core.geometry import quat_to_matrix

LATEST = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
SENSOR = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
RELIABLE = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def depth_to_m(msg):
    if msg.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        return a.astype(np.float32) * 0.001
    if msg.encoding == "32FC1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
    raise ValueError(f"unsupported depth encoding {msg.encoding}")


def image_to_rgb(msg):
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported color encoding {msg.encoding}")
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
    a = a.reshape(msg.height, msg.width, 3)
    return a if msg.encoding == "rgb8" else a[..., ::-1]


def lookup(tf_buffer, target, source, stamp=None):
    """4x4 matrix that takes points from `source` to `target`. Raises TransformException."""
    t = tf_buffer.lookup_transform(target, source, Time() if stamp is None else Time.from_msg(stamp)).transform
    r, p = t.rotation, t.translation
    return quat_to_matrix(r.x, r.y, r.z, r.w, p.x, p.y, p.z)


def declare_dataclass(node, cls, skip=()):
    """Declare every field of a config dataclass as a ROS parameter and return the filled object."""
    values = {}
    for name, f in cls.__dataclass_fields__.items():
        if name not in skip:
            values[name] = f.type(node.declare_parameter(name, f.default).value) if isinstance(f.type, type) \
                else node.declare_parameter(name, f.default).value
    return cls(**values)


def spin(node_class):
    rclpy.init(args=sys.argv)
    node = None
    try:
        node = node_class()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
