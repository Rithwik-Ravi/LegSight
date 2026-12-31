#!/usr/bin/env bash
# Sets everything up on a Jetson that already has JetPack and ROS 2. Shows each system change before making it.
# Usage: ./install.sh        (add -y to skip the question)
set -eo pipefail
cd "$(dirname "$0")"
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -f /etc/nv_tegra_release ]] || die "this is not a Jetson. On a PC, try: python3 examples/demo.py --sim"
[[ -n ${ROS_DISTRO:-} ]] || for d in jazzy humble; do [[ -f /opt/ros/$d/setup.bash ]] && ROS_DISTRO=$d && break; done
[[ -f /opt/ros/${ROS_DISTRO:-none}/setup.bash ]] || die "ROS 2 not found. Install Jazzy (JetPack 7.2) or Humble (JetPack 6.2) first"

packages=(libnvinfer-bin python3-libnvinfer python3-opencv python3-numpy python3-yaml python3-pip python3-colcon-common-extensions
          "ros-$ROS_DISTRO-grid-map-msgs" "ros-$ROS_DISTRO-diagnostic-msgs" "ros-$ROS_DISTRO-tf2-ros" "ros-$ROS_DISTRO-rmw-cyclonedds-cpp")
say "ROS 2 $ROS_DISTRO found. This will run:"
echo "  sudo apt install ${packages[*]}"
echo "  pip3 install --user polygraphy"
echo "  allow 16 MB network buffers, in /etc/sysctl.d/60-legsight.conf (camera images need them)"
echo "It does not change JetPack, camera firmware or power settings."
if [[ ${1:-} != -y ]]; then read -rp "Continue? [y/N] " ok; [[ $ok == [yY] ]] || exit 0; fi

sudo apt-get update
sudo apt-get install -y "${packages[@]}"
flag=(); pip3 install --help | grep -q break-system-packages && flag=(--break-system-packages)
pip3 install --user "${flag[@]}" polygraphy
echo "net.core.rmem_max=16777216" | sudo tee /etc/sysctl.d/60-legsight.conf >/dev/null
sudo sysctl -q -p /etc/sysctl.d/60-legsight.conf

say "Building the TensorRT engine for this Jetson"
deploy/build_engine.sh models/baseline_ade.onnx
python3 deploy/benchmark.py --model models/baseline_ade.engine --runs 100

say "Building the ROS 2 workspace"
source "/opt/ros/$ROS_DISTRO/setup.bash"
(cd ros2_ws && colcon build --symlink-install)

ros2 pkg prefix realsense2_camera >/dev/null 2>&1 || say "NOTE: realsense2_camera is not installed. See 'RealSense camera' in README.md"
say "Done. Next: measure your robot (README, step 2), then run:"
echo "  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp    # in EVERY terminal, SLAM and camera included"
echo "  source $PWD/ros2_ws/install/setup.bash"
echo "  ros2 launch legged_perception perception.launch.py robot:=hexapod camera:=true"
