#!/usr/bin/env bash
set -e
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

DEV=${1:-/dev/video14}
PORT=${2:-8082}
FPS=${3:-30}

roslaunch flir_boson_usb boson_web.launch dev:=$DEV port:=$PORT fps:=$FPS autoscale:=true clip_low:=2.0 clip_high:=98.0 colorize:=false
