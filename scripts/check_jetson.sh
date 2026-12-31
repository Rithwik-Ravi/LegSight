#!/usr/bin/env bash
# Read-only report of the Jetson and camera. Changes nothing.
echo "== System";  cat /etc/nv_tegra_release 2>/dev/null || echo "not a Jetson"; grep PRETTY /etc/os-release; uname -r
echo "== Memory and disk"; free -h; df -h / | tail -1
echo "== Power mode"; nvpmodel -q 2>/dev/null || sudo -n nvpmodel -q 2>/dev/null || echo "run: sudo nvpmodel -q"
echo "== ROS"; ls /opt/ros 2>/dev/null || echo "no ROS 2 in /opt/ros"
echo "== Middleware (want rmw_cyclonedds_cpp and at least 16777216)"; echo "${RMW_IMPLEMENTATION:-default}"; cat /proc/sys/net/core/rmem_max
echo "== trtexec"; ls /usr/src/tensorrt/bin/trtexec 2>/dev/null || echo "missing: sudo apt install libnvinfer-bin"
echo "== Python"; python3 -c "import tensorrt; print('tensorrt', tensorrt.__version__)" || true
python3 -c "import polygraphy; print('polygraphy', polygraphy.__version__)" || true
echo "== Camera (need: USB 3.x, and gyro/accel lines if it has an IMU)"
rs-enumerate-devices -s 2>/dev/null; rs-enumerate-devices 2>/dev/null | grep -Ei "usb type|firmware version|gyro|accel" | sort -u || echo "rs-enumerate-devices not installed"
