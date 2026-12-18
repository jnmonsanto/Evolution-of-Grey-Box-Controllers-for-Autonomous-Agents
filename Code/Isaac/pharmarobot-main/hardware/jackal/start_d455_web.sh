#!/usr/bin/env bash
set -e

# Carregar ambiente ROS e o teu workspace
source /opt/ros/noetic/setup.bash
[ -f "$HOME/catkin_ws/devel/setup.bash" ] && source "$HOME/catkin_ws/devel/setup.bash"

# Permite passar SERIAL / PORTA / ADDRESS como argumentos (todos opcionais)
SERIAL="${1:-141322250533}"
PORT="${2:-8081}"
ADDRESS="${3:-0.0.0.0}"

# Lança tudo (câmara + web_video_server) num só comando
exec roslaunch my_bringup d455_web.launch serial_no:="$SERIAL" port:="$PORT" address:="$ADDRESS"
