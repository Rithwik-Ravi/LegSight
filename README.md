<div align="center">

# 🦿 LegSight

**Eyes for walking robots.** Terrain recognition, a walkable map and obstacle stop for hexapods and quadrupeds,
on a Jetson Orin Nano with an Intel RealSense camera.

![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy_|_Humble-22314E?logo=ros)
![Jetson](https://img.shields.io/badge/Jetson-Orin_Nano-76B900?logo=nvidia)
![Model](https://img.shields.io/badge/model-YOLO26n--sem-0B7A75)
![License](https://img.shields.io/badge/license-AGPL--3.0-blue)
[![tests](https://github.com/Rithwik-Ravi/LegSight/actions/workflows/tests.yml/badge.svg)](https://github.com/Rithwik-Ravi/LegSight/actions/workflows/tests.yml)

<img src="docs/images/demo.gif" alt="Simulated robot stopping for a box, the edge of a drop and a person" width="900">

*Simulated scenes, processed by the same stop and mapping code that runs on the robot.*

[Try it in 1 minute](#try-it-in-1-minute) · [Install](#install-on-your-robot) · [Use the outputs](#use-the-outputs) · [Train](docs/TRAINING.md) · [Troubleshooting](#troubleshooting)

</div>

> [!WARNING]
> **Early release: tested in simulation, not yet on a real robot.** It is advisory software, not a certified safety system.
> Test on a stand first, and keep a physical power cut-off in your hand.

## What it does

- 🛑 **Stops for trouble.** Boxes, table legs, people, drop-offs and missing depth data all give a stop signal. This part uses no AI, and keeps working if the AI, SLAM or map crashes.
- 🗺️ **Maps where feet can go.** A 3 x 3 m map around the robot marks ground as walkable, careful, blocked or unknown.
- 🧠 **Understands terrain.** One small network recognises floor, grass, steps, water, people, animals, vehicles, plants, glass and obstacles. A ready-to-use model is included.
- 🪶 **Leaves room for the rest.** It uses one network, so SLAM, gait and planning can share the same Jetson.
- 🔧 **Fits your robot.** Each robot is one settings file, with no code changes.

## Try it in 1 minute

Any PC works. You need no robot, camera, ROS or GPU.

```bash
git clone https://github.com/Rithwik-Ravi/LegSight.git
cd LegSight
pip install -r requirements-demo.txt

python examples/demo.py your_photo.jpg   # colours your photo by terrain type -> demo_out.jpg
python examples/demo.py --sim            # makes the animation above -> demo_sim.gif
```

## Install on your robot

**You need:** a Jetson Orin Nano 8 GB, a RealSense D435i or D455, and ROS 2.

| JetPack | ROS 2 |
|---|---|
| 7.2 | Jazzy |
| 6.2 | Humble |

### 1. Install

```bash
git clone https://github.com/Rithwik-Ravi/LegSight.git
cd LegSight
scripts/check_jetson.sh     # shows your setup, changes nothing
./install.sh                # lists what it will install and asks first
```

<details>
<summary><b>RealSense camera</b> (if the driver is not installed yet)</summary>

Install [librealsense](https://github.com/realsenseai/librealsense) and [realsense-ros](https://github.com/realsenseai/realsense-ros).

- **JetPack 7.2:** build librealsense with `-DFORCE_RSUSB_BACKEND=ON`, or the camera's motion sensor will not work.
- **Using Isaac ROS:** use the exact versions on its [RealSense setup page](https://nvidia-isaac-ros.github.io/getting_started/sensors/realsense_setup.html).
- Plug the camera into a **USB 3** port with a USB 3 cable.
</details>

### 2. Measure your robot

Open [`hexapod.yaml`](ros2_ws/src/legged_perception/config/hexapod.yaml) or [`quadruped.yaml`](ros2_ws/src/legged_perception/config/quadruped.yaml)
and fill in every line marked `(measure)`. **The numbers there are examples.** Wrong values can make the robot miss obstacles.

| Setting | How to measure it, with the robot standing |
|---|---|
| `camera_height_m` | Floor to the middle of the lens |
| `camera_pitch_down_deg` | How far the camera tilts down from level |
| `camera_to_front_m` | How far the front legs reach past the lens |
| `robot_width_m` | Widest point, legs at full swing |
| `step_limit_m` | Tallest step it can climb |
| `max_speed_mps` | Fastest forward speed |

**Another robot?** Copy a file to `config/myrobot.yaml`, rebuild, and launch with `robot:=myrobot`.

### 3. Test the stop signal

Put the robot on a stand with its legs off the ground.

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp   # needed in every terminal, see Middleware below
source ros2_ws/install/setup.bash
ros2 launch legged_perception perception.launch.py robot:=hexapod camera:=true
```

In a second terminal, run the same `export` and `source` lines, then `ros2 topic echo /perception/obstacle_stop`.
Each of these must give `stop: true`:

- [ ] Stand in front of the robot
- [ ] Cover the lens
- [ ] Unplug the camera
- [ ] Hold the robot at the edge of a table

> [!IMPORTANT]
> **Middleware:** run *everything* on the robot with `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, including the camera, SLAM and gait.
> Add the `export` line to `~/.bashrc` so you cannot forget it. In our tests with ROS 2's default (Fast DDS), force-killing one busy
> node cut the camera off from the stop node in 6 of 21 tries. The robot is then told to stop, but may not recover.
> CycloneDDS: 0 of 24. It also needs larger network buffers for camera images, which `install.sh` sets.

### 4. Turn on terrain mapping

This needs `odom → base_link` from your SLAM and `base_link → camera_link` from your URDF.

```bash
ros2 launch legged_perception perception.launch.py robot:=hexapod model:=$PWD/models/baseline_ade.engine
```

Leave out `camera:=true` if your SLAM already starts the camera, because only one program can use it.
To see the map in RViz, add `/perception/terrain_occupancy`.

## Use the outputs

| Topic | Type | What you get |
|---|---|---|
| `/perception/obstacle_stop` | `legged_perception_msgs/ObstacleStop` | Stop or go, distance, reason |
| `/perception/terrain_occupancy` | `nav_msgs/OccupancyGrid` | 0 walkable, 40 careful, 100 blocked, -1 unknown. Works with Nav2 |
| `/perception/terrain_grid` | `grid_map_msgs/GridMap` | Height, step size, class, state and age of each 5 cm cell |
| `/perception/semantic_mask` | `sensor_msgs/Image` | Class ID of each pixel |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | Speed and delay of each output |

**In your gait code**, treat a missing message like a stop:

```python
import time

import rclpy
from legged_perception_msgs.msg import ObstacleStop
from rclpy.node import Node


class Gait(Node):
    def __init__(self):
        super().__init__("gait")
        self.last, self.stop = 0.0, True
        self.create_subscription(ObstacleStop, "/perception/obstacle_stop", self.on_stop, 1)
        self.create_timer(0.02, self.step)

    def on_stop(self, msg):
        self.last, self.stop = time.monotonic(), msg.stop

    def step(self):
        may_walk = not self.stop and time.monotonic() - self.last < 0.2
        # may_walk is False: hold position. True: take the next step.


rclpy.init()
rclpy.spin(Gait())
```

Put the same 0.2 s timeout on your leg microcontroller, in case the Jetson itself stops.

<details>
<summary><b>What each stop reason means</b></summary>

| Reason | Meaning |
|---|---|
| `clear` | Free to walk |
| `obstacle` | Something taller than `step_limit_m` is ahead |
| `dropoff` | The ground ahead is lower than `drop_limit_m` |
| `unseen` | The ground ahead cannot be confirmed: an edge, a black object or missing depth |
| `releasing` | The way just became clear, waiting for a few more frames |
| `blind_latch` | Something disappeared under the camera. Check, then run `ros2 service call /perception/reset_stop_latch std_srvs/srv/Trigger` |
| `invalid_...` | Sensor problem: no camera, old data, no motion sensor, too little depth, or an unsafe setting |
</details>

<details>
<summary><b>The 12 terrain classes</b></summary>

| ID | Class | Robot does |
|---|---|---|
| 0 | `background` | Ignores it (sky, ceiling) |
| 1 | `hard_ground` | Walks |
| 2 | `soft_ground` | Walks carefully |
| 3 | `step_stairs` | Walks carefully, if low enough |
| 4 | `vegetation` | Avoids |
| 5 | `water` | Avoids |
| 6 | `person` | Avoids |
| 7 | `animal` | Avoids |
| 8 | `vehicle` | Avoids |
| 9 | `glass_mirror` | Avoids |
| 10 | `obstacle` | Avoids (walls, furniture, everything else) |
| 11 | `floor_hazard` | Avoids (cables, clutter). **Works only after you train it** |
</details>

## How it works

```mermaid
flowchart LR
    cam[RealSense camera] -->|depth + motion| stop[obstacle_stop<br/>no AI]
    cam -->|color| seg[terrain_seg<br/>YOLO26n-sem]
    cam -->|depth| fuse[terrain_fusion]
    seg -->|class per pixel| fuse
    slam[Your SLAM] -->|robot position| fuse
    stop -->|stop / go| gait[Your gait controller]
    fuse -->|walkable map| nav[Your planner or Nav2]
```

A cell counts as walkable only if the network **and** the depth camera agree, for several frames in a row, and it connects
to the ground at the robot's feet. A blocked cell appears in a single frame.

## Make it better for your robot

The included model learned from photos taken at human eye height. Training it on your robot's own view should help more than
anything else. The [training guide](docs/TRAINING.md) covers recording, labelling, training in free Google Colab, and deployment.

## Test results

| Test | Result |
|---|---|
| Logic tests on simulated depth | 51 of 51 pass |
| Real ROS 2 nodes (Jazzy and Humble) with a simulated camera | 16 of 16 checks pass |
| Speed and memory on a Jetson | Not measured yet |
| Model accuracy on real robot footage | Not measured yet |

Have a robot? [Your measurements](CONTRIBUTING.md) would help a lot.

## Known limits

- **Glass doors:** the stop signal can miss them, because the depth camera sees through glass. The map marks glass only where the network sees it meet the floor.
- **Direction:** only the area in front is watched, not the sides, the back or right under the camera.
- **Low things:** the stop signal ignores anything lower than `step_limit_m`, including cables.
- **Stairs down:** always treated as a drop-off.
- **Robots without a motion sensor in the camera** (D435, D415): set `use_imu: false` and expect more false stops.

## Troubleshooting

| Problem | Fix |
|---|---|
| `invalid_no_camera` | Run `ros2 topic hz /camera/camera/depth/image_rect_raw`. If your topics have other names, change them in the settings file |
| Camera runs, but no images arrive | `cat /proc/sys/net/core/rmem_max` must show at least 16777216. If not: `sudo sysctl -w net.core.rmem_max=16777216` |
| Stuck on `invalid_stale_depth` after a node crashed | Use CycloneDDS in every terminal, then restart everything |
| `invalid_no_imu` | Check `ros2 topic hz /camera/camera/imu`. On JetPack 7.2, see the RealSense notes above |
| `invalid_config` | The camera cannot see the ground with these settings. Check height and tilt |
| Stops on an empty floor | Measure camera height and tilt again. Shiny or black floors can also cause it |
| `no terrain update: TF ...` | `odom → base_link` or `base_link → camera_link` is missing. Check with `ros2 run tf2_tools view_frames` |
| SLAM gets worse with this running | The camera's infrared dots disturb it. Use Isaac ROS `realsense_splitter`, and set `depth_topic` to the split depth |
| Jetson too slow or out of memory | Lower `seg_rate_hz`, turn off the desktop, and do not run a second AI model |
| `trtexec not found` | `sudo apt install libnvinfer-bin` |
| Engine fails after a JetPack update | Run `deploy/build_engine.sh` again |

## Project layout

```
examples/     demo that runs on any PC
ros2_ws/      ROS 2 packages: nodes, settings, launch file, messages
models/       ready-to-use model
training/     recording, labelling, training, scoring
deploy/       export and Jetson speed tools
tests/        logic tests and a simulated-camera ROS test
```

## Licence and credits

The code is [AGPL-3.0](LICENSE): if you distribute it, or offer it over a network, you must share your source code too.
The model builds on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and
[ADE20K](http://sceneparsing.csail.mit.edu/), whose images are for **non-commercial research and education**.
Optional outdoor training uses [GOOSE-Ex](https://goose-dataset.de/) (CC BY-SA 4.0).
To sell a product based on this, check these licences first.
