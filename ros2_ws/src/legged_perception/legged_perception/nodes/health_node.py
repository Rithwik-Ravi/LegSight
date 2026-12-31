"""Publishes rate and capture-to-output delay of every perception output on /diagnostics."""
from collections import deque

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from legged_perception_msgs.msg import ObstacleStop
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import Image

from .common import LATEST, RELIABLE, seconds, spin

# topic: (type, qos, lowest rate in Hz, highest p95 delay in ms)
CHECKS = {
    "/perception/obstacle_stop": (ObstacleStop, RELIABLE, 20.0, 60.0),
    "/perception/semantic_mask": (Image, LATEST, 8.0, 100.0),
    "/perception/terrain_occupancy": (OccupancyGrid, RELIABLE, 7.0, 120.0),
}


class HealthNode(Node):
    def __init__(self):
        super().__init__("perception_health")
        self.log = {}
        self.stop = None
        for topic, (kind, qos, _, _) in CHECKS.items():
            self.log[topic] = deque(maxlen=300)
            self.create_subscription(kind, topic, lambda m, t=topic: self.on_msg(t, m), qos)
        self.pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_msg(self, topic, msg):
        if topic.endswith("obstacle_stop"):
            self.stop = msg
        stamp, log = seconds(msg.header.stamp), self.log[topic]
        if topic.endswith("terrain_occupancy") and log and log[-1][2] == stamp:
            return  # republished without new input
        log.append((self.now(), (self.now() - stamp) * 1e3, stamp))

    def tick(self):
        out, now = DiagnosticArray(), self.now()
        out.header.stamp = self.get_clock().now().to_msg()
        for topic, (_, _, min_rate, max_ms) in CHECKS.items():
            recent = [d for t, d, _ in self.log[topic] if now - t < 5.0]
            rate, p95 = len(recent) / 5.0, float(np.percentile(recent, 95)) if recent else float("nan")
            s = DiagnosticStatus(name=topic, hardware_id="legged_perception")
            if not recent:
                s.level, s.message = DiagnosticStatus.ERROR, "no data"
            elif rate < min_rate or p95 > max_ms:
                s.level, s.message = DiagnosticStatus.WARN, "slower than target"
            else:
                s.level, s.message = DiagnosticStatus.OK, "ok"
            if topic.endswith("obstacle_stop") and recent and not self.stop.valid:
                s.level, s.message = DiagnosticStatus.ERROR, self.stop.reason
            s.values = [KeyValue(key="rate_hz", value=f"{rate:.1f}"), KeyValue(key="delay_p95_ms", value=f"{p95:.0f}")]
            out.status.append(s)
        self.pub.publish(out)


def main():
    spin(HealthNode)
