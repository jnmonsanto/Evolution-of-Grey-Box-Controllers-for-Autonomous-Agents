# 🤖 PharmaRobot - Guia de Operação dos Sensores

**Âmbito.** Este guia descreve o equipamento do Jackal. A [configuração da dissertação](../../../../robot_control/drl_baseline/README.md) usa o TurtleBot 4, os encoders das rodas, a IMU e o LiDAR a 10 Hz em simulação.

## 📸 Configuração de Câmaras

### 1. Câmaras XIMEA
Para iniciar as câmaras XIMEA, executa:
1. `source /opt/ros/noetic/setup.bash`
2. `source ~/catkin_ws/devel/setup.bash`
3. `echo 0 | sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb` (Ajusta memória USB)
4. `~/start_cams.sh`

### 2. RealSense D455
Para a câmara de profundidade Intel RealSense:
1. `source /opt/ros/noetic/setup.bash`
2. `source ~/catkin_ws/devel/setup.bash`
3. `~/start_d455_web.sh`

### 3. FLIR Boson (Térmica USB)
1. Verificar dispositivo: `v4l2-ctl --list-devices` (Confirmar se está em `/dev/video0`).
2. Iniciar: `~/start_boson_web.sh`
   * *Nota: Se não iniciar, tenta especificar a porta:* `~/start_boson_web.sh /dev/video0 8082 30`

---

## 🛰️ Tutorial LiDAR Ouster

Para iniciar o sensor LiDAR para mapeamento (SLAM):

1. `source /opt/ros/noetic/setup.bash`
2. `source ~/catkin_ws/devel/setup.bash`
3. Correr o script com o IP do sensor:
   * Opção A: `~/start_ouster_web.sh 169.254.234.22`
   * Opção B: `~/start_ouster_web.sh 169.254.19.201`

## 🛠️ Notas de Instalação (Ubuntu 24.04)
* Certifica-te que os scripts `.sh` na tua Home têm permissões de execução: `chmod +x ~/*.sh`.
* O ambiente ROS Noetic deve estar corretamente instalado para os comandos `source` funcionarem.

## Current dissertation experiment

This directory documents its original platform or component. The current dissertation baseline uses the TurtleBot 4 hospital and has its own headless experiment setup. [Current experiment and verification](../../../../robot_control/drl_baseline/README.md)
