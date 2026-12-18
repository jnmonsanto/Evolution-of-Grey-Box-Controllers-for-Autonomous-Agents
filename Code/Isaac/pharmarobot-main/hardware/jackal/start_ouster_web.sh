#!/bin/bash

# --- CONFIGURAÇÃO FIXA ---
# IP do Sensor (Lidar)
SENSOR_IP="169.254.19.201"

# IP do Teu PC (Cabo Ethernet - enp1s0)
UDP_DEST="169.254.179.150"

echo "----------------------------------------"
echo ">>> A iniciar Ouster Lidar..."
echo ">>> Sensor IP: $SENSOR_IP"
echo ">>> O meu IP:  $UDP_DEST"
echo "----------------------------------------"

# Tenta iniciar com sensor.launch (versão nova)
roslaunch ouster_ros sensor.launch sensor_hostname:=$SENSOR_IP udp_dest:=$UDP_DEST viz:=false
