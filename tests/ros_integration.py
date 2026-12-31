"""Runs the real nodes against a simulated camera. Needs a built, sourced workspace.

python tests/ros_integration.py [--model models/baseline_ade.onnx]
"""
import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from array import array
from pathlib import Path

import numpy as np
import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import TransformStamped
from grid_map_msgs.msg import GridMap
from legged_perception_msgs.msg import ObstacleStop
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa: E402
from legged_perception.core.geometry import GRAVITY, level_rotation  # noqa: E402
from legged_perception.core.terrain import colorize  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/baseline_ade.onnx")
a = p.parse_args()
HEIGHT, PITCH = 0.25, 20.0
cfg = {"/**": {"ros__parameters": dict(
    camera_height_m=HEIGHT, camera_pitch_down_deg=PITCH, camera_to_front_m=0.05, camera_min_depth_m=0.28,
    robot_width_m=0.35, robot_height_m=0.4, step_limit_m=0.04, drop_limit_m=0.04, max_speed_mps=0.7,
    latency_s=0.15, stride=2, use_imu=True, seg_rate_hz=8.0)}}


def quat(R):
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    return (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w


class FakeRobot:
    def __init__(self):
        self.node = n = rclpy.create_node("fake_robot")
        self.scene, self.on, self.imu_on, self.send_mask = {}, True, True, True
        self.got = {}
        c = "/camera/camera/"
        self.depth = n.create_publisher(Image, c + "depth/image_rect_raw", 5)
        self.dinfo = n.create_publisher(CameraInfo, c + "depth/camera_info", 5)
        self.color = n.create_publisher(Image, c + "color/image_raw", 5)
        self.cinfo = n.create_publisher(CameraInfo, c + "color/camera_info", 5)
        self.imu = n.create_publisher(Imu, c + "imu", 50)
        self.mask = n.create_publisher(Image, "/perception/semantic_mask", 5)
        self.tf, self.stf = TransformBroadcaster(n), StaticTransformBroadcaster(n)
        self.stf.sendTransform([self.t("depth_opt", f) for f in ("color_opt", "imu_opt")])
        for topic, kind in (("/perception/obstacle_stop", ObstacleStop), ("/perception/terrain_occupancy", OccupancyGrid),
                            ("/perception/terrain_grid", GridMap), ("/diagnostics", DiagnosticArray)):
            n.create_subscription(kind, topic, lambda m, k=topic: self.got.__setitem__(k, m), 5)
        self.reset = n.create_client(Trigger, "/perception/reset_stop_latch")
        n.create_timer(1 / 15, self.frame)
        n.create_timer(1 / 100, self.motion)

    def t(self, parent, child, R=np.eye(3), xyz=(0, 0, 0)):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = self.node.get_clock().now().to_msg(), parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = map(float, quat(R))
        return t

    def motion(self):
        up = sim.up_from_pitch(PITCH)
        self.tf.sendTransform([self.t("odom", "base_link", xyz=(0, 0, HEIGHT)),
                               self.t("base_link", "depth_opt", level_rotation(up))])
        if self.imu_on:
            m = Imu()
            m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), "imu_opt"
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, up * GRAVITY)
            self.imu.publish(m)

    def image(self, arr, enc, frame, stamp):
        m = Image()
        m.header.stamp, m.header.frame_id = stamp, frame
        m.height, m.width, m.encoding = arr.shape[0], arr.shape[1], enc
        m.step = arr.nbytes // arr.shape[0]
        m.data = array("B", arr.tobytes())
        return m

    def frame(self):
        if not self.on:
            return
        stamp = self.node.get_clock().now().to_msg()
        depth, cls, _ = sim.render(height=HEIGHT, pitch=PITCH, **self.scene)
        i = CameraInfo()
        i.header.stamp, i.height, i.width = stamp, sim.H, sim.W
        i.k = [sim.FX, 0.0, sim.CX, 0.0, sim.FY, sim.CY, 0.0, 0.0, 1.0]
        i.header.frame_id = "depth_opt"
        self.dinfo.publish(i)
        i.header.frame_id = "color_opt"
        self.cinfo.publish(i)
        self.depth.publish(self.image((depth * 1000).astype(np.uint16), "16UC1", "depth_opt", stamp))
        self.color.publish(self.image(colorize(cls), "rgb8", "color_opt", stamp))
        if self.send_mask:
            self.mask.publish(self.image(cls, "mono8", "color_opt", stamp))

    def run(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def cell(self, x, y):
        g = self.got["/perception/terrain_occupancy"]
        i = int((x - g.info.origin.position.x) / g.info.resolution)
        j = int((y - g.info.origin.position.y) / g.info.resolution)
        return g.data[j * g.info.width + i]

    def grid_map(self, layer, x, y):
        g = self.got["/perception/terrain_grid"]
        data, n = g.data[g.layers.index(layer)].data, g.data[0].layout.dim[0].size
        row = int((g.info.pose.position.x + g.info.length_x / 2 - x) / g.info.resolution)
        col = int((g.info.pose.position.y + g.info.length_y / 2 - y) / g.info.resolution)
        return data[col * n + row]


failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + name, detail, flush=True)


def launch(config, *extra):
    return subprocess.Popen(["ros2", "launch", "legged_perception", "perception.launch.py", f"config:={config}", *extra],
                            start_new_session=True, stdout=open("/tmp/launch.log", "a"), stderr=subprocess.STDOUT)


def stop_launch(proc):
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


rclpy.init()
r = FakeRobot()
config = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
yaml.safe_dump(cfg, config)
config.close()
STOP = "/perception/obstacle_stop"


def fusion():
    return subprocess.Popen(["ros2", "run", "legged_perception", "terrain_fusion", "--ros-args",
                             "--params-file", config.name], start_new_session=True)


procs = [launch(config.name),  # stop + health
         fusion()]
box = dict(boxes=[sim.box(0.6, 0.8, -0.1, 0.1, 0, 0.2)])
try:
    r.run(8)
    s = r.got.get(STOP)
    check("flat floor: free to walk", s and s.valid and not s.stop, s and s.reason)
    check("flat floor: grid cell free", r.cell(0.7, 0.0) == 0, r.cell(0.7, 0.0))
    check("behind the robot: unknown", r.cell(-0.7, 0.0) == -1)
    r.scene = box
    t0 = time.time()
    while not r.got[STOP].stop and time.time() - t0 < 3:
        rclpy.spin_once(r.node, timeout_sec=0.01)
    check("box appears: stop", r.got[STOP].reason == "obstacle", f"{1e3 * (time.time() - t0):.0f} ms, at {r.got[STOP].nearest_distance:.2f} m")
    r.run(1)
    check("box: grid cell blocked", r.cell(0.62, 0.0) == 100, r.cell(0.62, 0.0))
    check("box: grid_map layer agrees", r.grid_map("state", 0.62, 0.0) == 3 and r.grid_map("state", 0.62, 0.6) != 3)
    r.scene = {}
    r.run(2)
    check("box gone: released", not r.got[STOP].stop, r.got[STOP].reason)
    r.scene = dict(drop=(0.6, 0.3))
    r.run(1)
    check("drop-off: stop", r.got[STOP].stop, r.got[STOP].reason)
    r.scene = {}
    r.run(2)
    r.imu_on = False
    r.run(1)
    check("IMU lost: stop", r.got[STOP].stop and not r.got[STOP].valid, r.got[STOP].reason)
    r.imu_on = True
    r.run(2)
    r.on = False
    r.run(1.5)
    check("camera lost: stop", r.got[STOP].stop and not r.got[STOP].valid, r.got[STOP].reason)
    check("camera lost: grid all unknown", set(r.got["/perception/terrain_occupancy"].data) == {-1})
    r.on = True
    r.run(2)
    check("camera back: recovers", not r.got[STOP].stop, r.got[STOP].reason)
    # Kill mapping five times while it is busy: the camera stream to the stop node must survive.
    survived = 0
    for k in range(5):
        os.killpg(procs[1].pid, signal.SIGKILL)
        procs[1].wait()
        r.scene = box
        r.run(1.2)
        survived += r.got[STOP].reason == "obstacle"
        r.scene = {}
        procs[1] = fusion()
        r.run(2.5 + 0.017 * k)
    check("mapping killed 5 times: stop still works", survived == 5, f"{survived} of 5")
    stop_launch(procs[1])
    f = r.reset.call_async(Trigger.Request())
    r.run(1)
    check("latch reset service answers", f.done() and f.result().success)
    stop_launch(procs[0])

    r.send_mask, r.scene, r.got = False, {}, {}
    # On a PC the network runs on the CPU, so only the data flow is tested here, with a relaxed age limit.
    cfg["/**"]["ros__parameters"].update(color_stale_s=3.0, seg_rate_hz=2.0)
    Path(config.name).write_text(yaml.safe_dump(cfg))
    procs = [launch(config.name, f"model:={Path(a.model).resolve()}")]
    r.run(12)
    d = {s.name: {v.key: v.value for v in s.values} | {"msg": s.message} for s in r.got["/diagnostics"].status}
    for k, v in d.items():
        print("     ", k, v)
    check("full launch with real network: masks flow", float(d["/perception/semantic_mask"]["rate_hz"]) > 0.5)
    check("full launch with real network: grid flows", float(d["/perception/terrain_occupancy"]["rate_hz"]) > 0.5)
finally:
    for q in procs:
        if q.poll() is None:
            stop_launch(q)
print("all passed" if not failures else f"{failures} failed")
sys.exit(bool(failures))
