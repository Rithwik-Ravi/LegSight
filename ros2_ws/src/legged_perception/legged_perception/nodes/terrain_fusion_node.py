"""Joins the class mask with depth into a robot-centred terrain grid. Needs odom from SLAM."""
from array import array
from collections import deque

import numpy as np
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from tf2_ros import Buffer, TransformException, TransformListener

from ..core.geometry import deproject, transform
from ..core.terrain import TerrainConfig, TerrainGrid, glass_contacts, lookup_labels, occupancy
from .common import LATEST, RELIABLE, declare_dataclass, depth_to_m, lookup, seconds, spin


class TerrainFusionNode(Node):
    def __init__(self):
        super().__init__("terrain_fusion")
        self.grid = TerrainGrid(declare_dataclass(self, TerrainConfig))
        p = self.declare_parameter
        self.world = p("odom_frame", "odom").value
        self.base = p("base_frame", "base_link").value
        self.camera_height = p("camera_height_m", 0.25).value
        self.min_depth = p("camera_min_depth_m", 0.28).value
        self.stride = p("stride", 4).value
        self.max_gap = p("max_mask_depth_gap_s", 0.05).value
        self.stale_s = p("color_stale_s", 0.3).value
        self.depth_stale_s = p("depth_stale_s", 0.15).value
        self.depths = deque(maxlen=20)
        self.masks = deque(maxlen=6)
        self.depth_info = self.color_info = None
        self.last_ok = None
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.pub_map = self.create_publisher(GridMap, "/perception/terrain_grid", RELIABLE)
        self.pub_occ = self.create_publisher(OccupancyGrid, "/perception/terrain_occupancy", RELIABLE)
        sub = self.create_subscription
        sub(Image, p("depth_topic", "/camera/camera/depth/image_rect_raw").value,
            lambda m: self.depths.append(m), LATEST)  # rclpy on Python 3.12 rejects a bare built-in method
        sub(CameraInfo, p("depth_info_topic", "/camera/camera/depth/camera_info").value,
            lambda m: setattr(self, "depth_info", m), LATEST)
        sub(CameraInfo, p("color_info_topic", "/camera/camera/color/camera_info").value,
            lambda m: setattr(self, "color_info", m), LATEST)
        sub(Image, "/perception/semantic_mask", lambda m: self.masks.append(m), LATEST)
        self.create_timer(0.1, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        problem = self.fuse()
        if problem:
            self.get_logger().warning(f"no terrain update: {problem}", throttle_duration_sec=2.0)
        now = self.now()
        if self.grid.origin is None:
            return
        layers = self.grid.result(now)
        if self.last_ok is None or now - self.last_ok > self.stale_s + 0.2:
            layers["state"] = np.zeros_like(layers["state"])  # stale input: everything becomes unknown
        self.publish(layers)

    def fuse(self):
        """Use the newest mask whose robot pose is already known. Returns None or a reason for doing nothing."""
        if self.depth_info is None or self.color_info is None or not self.depths:
            return "waiting for camera topics"
        now = self.now()
        if now - seconds(self.depths[-1].header.stamp) > self.depth_stale_s:
            return "depth is stale"
        problem = "no segmentation mask"
        # The pose often arrives a few ms after the image, so fall back to the mask before it.
        for mask in reversed(self.masks):
            t = seconds(mask.header.stamp)
            if now - t > self.stale_s:
                problem = "mask is stale"
                break
            problem = self.fuse_mask(mask, t)
            if problem is None:
                self.masks = deque((m for m in self.masks if seconds(m.header.stamp) > t), maxlen=6)
                return None
        return None if self.last_ok and now - self.last_ok < self.stale_s else problem

    def fuse_mask(self, mask, t_mask):
        depth = min(self.depths, key=lambda d: abs(seconds(d.header.stamp) - t_mask))
        if abs(seconds(depth.header.stamp) - t_mask) > self.max_gap:
            return "no depth image close to the mask in time"
        try:
            # Two poses: depth and color were captured at slightly different times while the body moved.
            T_wd = lookup(self.tf, self.world, depth.header.frame_id, depth.header.stamp)
            T_wc = lookup(self.tf, self.world, mask.header.frame_id, mask.header.stamp)
            T_wb = lookup(self.tf, self.world, self.base, depth.header.stamp)
        except TransformException as e:
            return f"TF: {e}"
        k = self.depth_info.k
        points, _ = deproject(depth_to_m(depth), k[0], k[4], k[2], k[5], self.stride, 0.5 * self.min_depth)
        world = transform(points, T_wd)
        ids = np.frombuffer(mask.data, np.uint8).reshape(mask.height, mask.step)[:, : mask.width]
        c = self.color_info
        sx, sy = mask.width / c.width, mask.height / c.height
        kc = (c.k[0] * sx, c.k[4] * sy, c.k[2] * sx, c.k[5] * sy)
        labels = lookup_labels(transform(points, np.linalg.inv(T_wc) @ T_wd), ids, *kc)
        ground = T_wd[2, 3] - self.camera_height
        self.grid.recenter(T_wb[0, 3], T_wb[1, 3])
        self.grid.update(world, labels, ground, seconds(depth.header.stamp),
                         glass_contacts(ids, *kc, T_wc, ground))
        self.last_ok = t_mask
        self.stamp = mask.header.stamp
        return None

    def publish(self, layers):
        g, n, res = self.grid, self.grid.n, self.grid.cfg.cell_m
        ox, oy = g.origin_m()
        stamp = getattr(self, "stamp", self.get_clock().now().to_msg())
        occ = OccupancyGrid()
        occ.header.stamp, occ.header.frame_id = stamp, self.world
        occ.info.resolution, occ.info.width, occ.info.height = float(res), n, n
        occ.info.origin.position.x, occ.info.origin.position.y = float(ox), float(oy)
        occ.info.origin.orientation.w = 1.0
        occ.data = array("b", occupancy(layers["state"]).tobytes())
        self.pub_occ.publish(occ)

        gm = GridMap()
        gm.header.stamp, gm.header.frame_id = stamp, self.world
        gm.info.resolution = float(res)
        gm.info.length_x = gm.info.length_y = float(n * res)
        gm.info.pose.position.x, gm.info.pose.position.y = float(ox + n * res / 2), float(oy + n * res / 2)
        gm.info.pose.orientation.w = 1.0
        for name in ("height", "step", "class_id", "state", "age"):
            gm.layers.append(name)
            a = Float32MultiArray()
            a.layout.dim = [MultiArrayDimension(label="column_index", size=n, stride=n * n),
                            MultiArrayDimension(label="row_index", size=n, stride=n)]
            # grid_map counts from the +x,+y corner and stores columns first.
            a.data = array("f", layers[name][::-1, ::-1].astype(np.float32).tobytes(order="F"))
            gm.data.append(a)
        gm.basic_layers = ["height"]
        self.pub_map.publish(gm)


def main():
    spin(TerrainFusionNode)
