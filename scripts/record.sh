#!/usr/bin/env bash
# Record one session. Usage: scripts/record.sh hexapod_livingroom_evening   (Ctrl+C to stop)
set -euo pipefail
name="${1:?give the session a name: robot_place_light}"
mkdir -p recordings
c=/camera/camera
exec ros2 bag record -s mcap -o "recordings/$name" $c/color/image_raw $c/color/camera_info \
  $c/depth/image_rect_raw $c/depth/camera_info $c/imu /tf /tf_static \
  /perception/obstacle_stop /perception/semantic_mask /perception/terrain_occupancy
