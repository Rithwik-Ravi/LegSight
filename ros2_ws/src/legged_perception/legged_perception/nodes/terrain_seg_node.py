"""Runs the segmentation network on the newest color image at a fixed rate."""
from array import array

from rclpy.node import Node
from sensor_msgs.msg import Image

from ..core.inference import SegModel
from .common import LATEST, image_to_rgb, seconds, spin


class TerrainSegNode(Node):
    def __init__(self):
        super().__init__("terrain_seg")
        topic = self.declare_parameter("color_topic", "/camera/camera/color/image_raw").value
        rate = self.declare_parameter("seg_rate_hz", 12.0).value
        self.stale_s = self.declare_parameter("color_stale_s", 0.3).value
        path = self.declare_parameter("model_path", "").value
        self.model = SegModel(path)
        self.get_logger().info(f"loaded {path}, input {self.model.size}")
        self.msg = None
        self.pub = self.create_publisher(Image, "/perception/semantic_mask", LATEST)
        self.create_subscription(Image, topic, self.on_image, LATEST)
        self.create_timer(1.0 / rate, self.tick)

    def on_image(self, msg):
        self.msg = msg

    def tick(self):
        msg, self.msg = self.msg, None
        if msg is None:
            return
        if self.get_clock().now().nanoseconds * 1e-9 - seconds(msg.header.stamp) > self.stale_s:
            return
        mask = self.model(image_to_rgb(msg))
        out = Image()
        out.header = msg.header  # keep the capture time, so fusion uses the right robot pose
        out.height, out.width = mask.shape
        out.encoding, out.step = "mono8", out.width
        out.data = array("B", mask.tobytes())  # an array skips a slow per-byte check in Humble
        self.pub.publish(out)


def main():
    spin(TerrainSegNode)
