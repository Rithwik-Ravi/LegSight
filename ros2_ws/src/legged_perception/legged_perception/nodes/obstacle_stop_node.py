"""Depth-only stop signal. Needs no network, SLAM or map. Any problem results in stop = true."""
from dataclasses import replace

import numpy as np
from legged_perception_msgs.msg import ObstacleStop as StopMsg
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from ..core.geometry import GravityFilter, deproject, up_from_pitch
from ..core.obstacle_stop import ObstacleStop, StopConfig, StopResult
from .common import LATEST, RELIABLE, SENSOR, declare_dataclass, depth_to_m, lookup, seconds, spin


class ObstacleStopNode(Node):
    def __init__(self):
        super().__init__("obstacle_stop")
        self.cfg = declare_dataclass(self, StopConfig, skip=("camera_vfov_deg",))
        depth = self.declare_parameter("depth_topic", "/camera/camera/depth/image_rect_raw").value
        info = self.declare_parameter("depth_info_topic", "/camera/camera/depth/camera_info").value
        imu = self.declare_parameter("imu_topic", "/camera/camera/imu").value
        self.use_imu = self.declare_parameter("use_imu", True).value
        self.stale_s = self.declare_parameter("depth_stale_s", 0.15).value
        self.stride = self.declare_parameter("stride", 4).value

        self.info = self.stopper = self.depth_frame = self.imu_to_depth = None
        self.last_stamp = self.last_imu = None
        self.gravity = GravityFilter()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)

        self.pub = self.create_publisher(StopMsg, "/perception/obstacle_stop", RELIABLE)
        self.create_subscription(CameraInfo, info, self.on_info, LATEST)
        self.create_subscription(Image, depth, self.on_depth, LATEST)
        if self.use_imu:
            self.create_subscription(Imu, imu, self.on_imu, SENSOR)
        self.create_service(Trigger, "/perception/reset_stop_latch", self.on_reset)
        self.create_timer(0.05, self.watchdog)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_reset(self, _, response):
        if self.stopper:
            self.stopper.reset_latch()
        response.success = self.stopper is not None
        response.message = "latch cleared" if response.success else "no camera data yet"
        return response

    def on_info(self, msg):
        if self.info is not None and (msg.k == self.info.k).all() and msg.height == self.info.height:
            return
        self.info, self.depth_frame = msg, msg.header.frame_id
        vfov = 2 * np.degrees(np.arctan2(msg.height / 2, msg.k[4]))
        try:
            self.stopper = ObstacleStop(replace(self.cfg, camera_vfov_deg=float(vfov)))
        except ValueError as e:
            self.stopper = None
            self.get_logger().error(f"configuration is unsafe, holding stop: {e}")
            return
        self.get_logger().info(f"blind zone {self.stopper.blind_m:.2f} m from the camera, "
                               f"stop distance {self.stopper.stop_distance_m:.2f} m from the robot's front")

    def on_imu(self, msg):
        if self.imu_to_depth is None:
            if self.depth_frame is None:
                return
            try:
                self.imu_to_depth = lookup(self.tf, self.depth_frame, msg.header.frame_id)[:3, :3]
            except TransformException:
                return
        a, g = msg.linear_acceleration, msg.angular_velocity
        R = self.imu_to_depth
        self.gravity.update(seconds(msg.header.stamp), R @ [a.x, a.y, a.z], R @ [g.x, g.y, g.z])
        self.last_imu = self.now()

    def on_depth(self, msg):
        if self.stopper is None:
            return
        self.last_stamp = seconds(msg.header.stamp)
        if self.now() - self.last_stamp > self.stale_s:
            return self.publish(self.stopper.invalid("stale_depth"), msg.header.stamp)
        if self.use_imu:
            if self.last_imu is None or self.now() - self.last_imu > 0.3:
                return self.publish(self.stopper.invalid("no_imu"), msg.header.stamp)
            up = self.gravity.up
        else:
            up = up_from_pitch(self.cfg.camera_pitch_down_deg)
        try:
            k = self.info.k
            points, valid = deproject(depth_to_m(msg), k[0], k[4], k[2], k[5], self.stride,
                                      min_m=0.5 * self.cfg.camera_min_depth_m)
            result = self.stopper.update(points, valid, up)
        except Exception as e:  # a bad frame must lead to a stop, not to a dead node
            self.get_logger().error(f"depth frame failed: {e}", throttle_duration_sec=2.0)
            result = self.stopper.invalid("error")
        self.publish(result, msg.header.stamp)

    def watchdog(self):
        if self.stopper is None:
            reason = "no_camera" if self.info is None else "config"
        elif self.last_stamp is None or self.now() - self.last_stamp > self.stale_s:
            reason = "stale_depth"
            self.stopper.invalid(reason)
        else:
            return
        self.publish(StopResult(True, False, float("inf"), "invalid_" + reason), self.get_clock().now().to_msg())

    def publish(self, r, stamp):
        m = StopMsg()
        m.header.stamp = stamp
        m.header.frame_id = self.depth_frame or ""
        m.stop, m.valid, m.reason = bool(r.stop), bool(r.valid), r.reason
        m.nearest_distance = float(r.nearest_m)
        m.stop_distance = float(self.stopper.stop_distance_m) if self.stopper else float("nan")
        self.pub.publish(m)


def main():
    spin(ObstacleStopNode)
