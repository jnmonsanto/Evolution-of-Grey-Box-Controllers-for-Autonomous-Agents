# TurtleBot 4 control and scene tools

## Which measurements to compare

For interactive checks inspect `/turtlebot4/scan`, transforms, timing and the simulated odometry topic. For [PPO](../drl_baseline/README.md), compare `guidance_xyyaw` with `pose` at the same action end. Check the differences in position and wrapped heading after applying the fixed frame alignment. Six physics ticks elapse between scans. The 10 Hz PhysX sweep and contact reports come directly from the simulator. Keep colour and depth acquisition separate from this baseline.

The mounted scan plane is about 21.4 cm above the floor. The headless `verify-meng --qualification direction` check instead holds the ray origin 0.35 m above the pedestrian path, changes heading and compares angular coverage. It cannot verify low obstacles at the sensor mount or the response of the interactive RTX scanner.

A raw beam length starts at the sensor. The 30 cm clearance rule uses the robot centre. A contact below the beam can occur even when the nearest return is farther away.

## Interactive checks and navigation guidance

The interactive ROS 2 graph publishes chassis motion on `/turtlebot4/odom`. The [new headless PPO procedure](../examples/ros_odom_1024/README.md) subscribes in a separate ROS domain and requests the scene’s State graph at each decision. The direct-pose replay remains separate. On hardware, use the Create 3 estimate from `/odom` after aligning the route to the odometry frame. Check drift separately. Use `--pose-source wheel-imu` only for a separate drift experiment. The main CLI also accepts `fused` as its alias and `wheel` for encoders alone. Match pose source and package when qualifying replay. ROS guidance needs its own matching receipt. A wheel–IMU or direct-pose receipt is incompatible.

[Train PPO for 1,024 actions and reload the checkpoint](../examples/ppo_1024/README.md#run-the-experiment) · [Check the simulator without learning](../examples/ppo_1024/README.md#simulator-checks)

Both workflows launch Isaac directly. Close the interactive scene first to free GPU memory.

These scripts target the simulated TurtleBot 4 Standard in the
[hospital scene](../../Isaac/pharmarobot-main/simulator/bringup/TurtleBot4/turtlebot4_hospital.usda).
The scene embeds the robot, camera and LiDAR profile. The shared hospital
environment is referenced separately.

## Run control and recording checks

Launch Isaac and open the scene using the [parent guide](../README.md#bring-up-the-simulator-and-controls). Wait for the scene to settle and enter Play. In a second terminal at the repository root, source ROS 2 Jazzy and use the same domain and
discovery settings in Isaac and each ROS terminal. Domain 47 and localhost
discovery are used for isolated simulation checks.

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=47 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
tools=Code/robot_control/turtlebot4

/usr/bin/python3 "$tools/control.py" inspect --wait 5
ros2 topic info /turtlebot4/cmd_vel --verbose
/usr/bin/python3 "$tools/control.py" move --linear 0.05 --duration 1
/usr/bin/python3 "$tools/control.py" move --angular 0.15 --duration 1
/usr/bin/python3 "$tools/control.py" move --angular -0.15 --duration 1
/usr/bin/python3 "$tools/control.py" stop --duration 1
ros2 topic echo /turtlebot4/odom --once
ros2 topic echo /turtlebot4/scan --once --field range_min
/usr/bin/python3 "$tools/record_sensors.py" --dry-run
```

- [`control.py`](control.py) discovers ROS endpoints with `inspect`. In a
  supervised Isaac session with the scene playing and a verified subscriber,
  use `move --linear 0.05 --duration 1` or `move --angular 0.15 --duration 1`
  for bounded pulses, and `stop --duration 1` to send zero velocity. The
  default topic is `/turtlebot4/cmd_vel` with type `geometry_msgs/msg/Twist`.
  The CLI attempts a final zero command. The drive graph has no simulator-side
  command-loss watchdog.
- [`record_sensors.py`](record_sensors.py) reads [`sensor_recording.yaml`](sensor_recording.yaml)
  and records simulation time, transforms, commands, odometry, LiDAR,
  RGB/depth and camera information. Run without `--dry-run` to start recording.
  Stop with Ctrl+C, then inspect the finalized bag with
  `ros2 bag info /path/to/run/rosbag`. The requested topics are a checklist
  for inspecting message counts and contents.
- [`prepare_ira_config.py`](prepare_ira_config.py) resolves the portable
  [Replicator Agent template](../../Isaac/pharmarobot-main/simulator/data_generation/config.yaml)
  to absolute scene and output paths. Pass a new output filename, for example
  `/usr/bin/python3 "$tools/prepare_ira_config.py" "$(mktemp -d)/turtlebot4.yaml"`,
  then load the generated YAML in Replicator Agent. The recorder and camera
  writer use separate output directories.

The [parent control guide](../README.md) covers Isaac startup and topic checks.
The [DRL baseline guide](../drl_baseline/README.md) covers the read-only ROS
probe and supervised scan/odometry timing check.

## Rebuild the robot or scene

| Script | Runtime and role |
| --- | --- |
| [`expand_description.py`](expand_description.py) | Python with `xacro`. Expands the vendored Standard and Create 3 descriptions into an Isaac-ready URDF. |
| [`import_model.py`](import_model.py) | Isaac Sim 6.0.1 Python launcher. Converts the expanded URDF to a USD model with velocity drives. Use a new output directory. |
| [`build_hospital.py`](build_hospital.py) | Isaac Sim 6.0.1 Python launcher. Builds a scene with the hospital reference and embeds the robot, sensors and ROS graphs. Pass a writable `--portable-root` and a fresh `--output` path. |

See [model provenance and regeneration](../../Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md)
for the full command sequence and source revisions.

## Validation status

Live checks observed both turn directions, forward motion and braking, as well
as RGB-D, LiDAR, simulator odometry, clock and odom-to-base TF. The original
20 Hz check predates the A1M8 adaptation. The RTX scene now specifies
10 Hz, 360 bins at 1° and 0.2–12 m. Repeatable stopping, a simulator-side watchdog,
sensor-frame TF and bag-content validation remain open.
See the validation record.

## Current dissertation experiment

These scripts support interactive control and sensor checks. The headless Meng experiment advances its own physics and reads the hospital crowd settings from the same YAML. [Current experiment and verification](../drl_baseline/README.md)

These script instructions cover interactive TurtleBot 4 operation. The headless PPO runner uses a separate PhysX LiDAR profile and crowd backend. See the [baseline protocol and verification](../drl_baseline/README.md).
