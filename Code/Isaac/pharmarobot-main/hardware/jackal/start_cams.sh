#!/usr/bin/env bash
set -euo pipefail

# Libertar as câmaras/porta se algo ficou aberto
pkill -f ximea_ros_cam_node || true
pkill xiCamTool || true
pkill xiSample || true
pkill -f web_video_server || true

# Ambiente ROS + catkin + XIMEA (não depende do .bashrc)
source /opt/ros/noetic/setup.bash
source /home/isr/catkin_ws/devel/setup.bash
export GENICAM_GENTL64_PATH=/opt/XIMEA/lib/

# Lança as 2 XIMEA + web_video_server (Ctrl+C para parar)
exec roslaunch ximea_ros_cam ximea_dual_web.launch
