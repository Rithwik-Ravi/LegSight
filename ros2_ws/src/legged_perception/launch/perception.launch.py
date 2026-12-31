"""ros2 launch legged_perception perception.launch.py robot:=hexapod model:=/path/legged12.engine"""
import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)
    config = get("config") or str(Path(get_package_share_directory("legged_perception")) / "config" / f"{get('robot')}.yaml")
    if not Path(config).exists():
        raise RuntimeError(f"no config file {config}")
    values = yaml.safe_load(Path(config).read_text())["/**"]["ros__parameters"]

    def node(name, **extra):
        return Node(package="legged_perception", executable=name, name=name, output="screen",
                    respawn=True, respawn_delay=2.0, parameters=[config, extra] if extra else [config])

    # The stop node is its own process, so it survives a crash of any other node.
    actions = [node("obstacle_stop"), node("perception_health")]
    if os.environ.get("RMW_IMPLEMENTATION") != "rmw_cyclonedds_cpp":
        actions.append(LogInfo(msg="WARNING: RMW_IMPLEMENTATION is not rmw_cyclonedds_cpp. With the default, one crashed "
                                   "node can cut the camera off from all others. See 'Middleware' in README.md."))
    if get("model"):
        actions += [node("terrain_seg", model_path=get("model")), node("terrain_fusion")]
    if get("camera") == "true":
        imu = bool(values.get("use_imu", True))
        actions.append(Node(
            package="realsense2_camera", executable="realsense2_camera_node", namespace="camera", name="camera",
            output="screen", respawn=True, respawn_delay=2.0,
            parameters=[{"depth_module.depth_profile": "848x480x30", "rgb_camera.color_profile": "848x480x30",
                         "enable_infra1": False, "enable_infra2": False, "enable_gyro": imu, "enable_accel": imu,
                         "unite_imu_method": 2 if imu else 0, "align_depth.enable": False,
                         "pointcloud.enable": False}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="hexapod", description="hexapod or quadruped"),
        DeclareLaunchArgument("model", default_value="", description=".engine file; empty = obstacle stop only"),
        DeclareLaunchArgument("config", default_value="", description="use this file instead of the robot's"),
        DeclareLaunchArgument("camera", default_value="false",
                              description="true starts the RealSense driver; leave false if SLAM starts it"),
        OpaqueFunction(function=setup),
    ])
