# TurtleBot 4 robot control

[Follow one decision through the code](drl_baseline/WALKTHROUGH.md) from the two policy inputs to the wheel speeds, reward calculation and PPO update. The worked example follows action 179 of the two matched GPU trials. For a fresh pair of trials on separate GPUs, use the [matched CUDA checks](examples/ros_odom_1024/README.md#matched-cuda-checks). The default trainer pairs each simulator with its own CUDA policy and rejects a CPU fallback.

## Choose the interface

- [Run PPO with ROS odometry](examples/ros_odom_1024/README.md) for 1,024 new actions, a separate checkpoint and both validation procedures. Fresh runs use Meng Eqs. 8 and 9 with the nearest eligible return per six beams, a signed turn threshold and [a six-term reward](drl_baseline/WALKTHROUGH.md#5-why-an-action-earned-its-reward) that limits positive heading by progress and scores pedestrian encounters. Each target gets 120 s. See the [network changes](drl_baseline/WALKTHROUGH.md#3-inside-the-network) before comparing with the published trials.
- [Replay the archived 21 December run](examples/thesis_4_4_4/README.md) checks the recorded training walks and both PPO updates, then validates the saved checkpoint on 25 legs with four recorded crowds.
- [1,024-action PPO example](examples/ppo_1024/README.md) trains, saves and reloads the adapted controller, then runs the reloaded policy on a separate route with 34 pedestrians.
- [Repeat training on saved paths](examples/ppo_1024/README.md#repeat-training-from-recorded-paths) starts PPO from the seed and checks every action and both updates against the new recording.
- [Simulator checks without learning](examples/ppo_1024/README.md#simulator-checks) exercise the hospital without updating the policy.
- [Interactive ROS 2](turtlebot4/README.md) exposes simulator odometry, transforms, LiDAR and RGB-D. Use it to inspect frames, timing and commands.
- [Headless Isaac Sim](drl_baseline/README.md) uses the simulated odometry topic for waypoint traversal with a 0.5 m lookahead. The planned LiDAR versus LiDAR plus RGB-D study holds guidance fixed. [Static route screening and pedestrian steering](drl_baseline/README.md#hospital-route-clearance-and-scripted-pedestrian-avoidance) cover the lower stair and a separate scripted validation option.
- Archived direct-pose scripted verification checks movement, sensing and exact replay on panel A. PPO verification uses native guidance to check both heads, the shared network and reload. The restored policy drove four linked rounds and 25 separate starts. The reader example tests one generated route. Keep pedestrian avoidance disabled for PPO and replay qualification.
- Earlier wheel–IMU stop diagnostics compare commands, estimated and true poses, and 10 Hz sweeps. For matched runs, use the same simulator start times, trajectories and checkpoint. Adaptive weighting applies only to optional fusion. Steering bounds are unchanged. Report clearance-only endings separately from physical contact.

## Navigation guidance

Meng PPO training and validation use `--pose-source ros-odom` by default. The subscriber reads `/turtlebot4/odom` from the simulated robot’s State graph. It aligns the reported position and heading to the route with the fixed scene transform. The policy receives a relative sub-goal up to 0.5 m along the route from the projection and an 80 × 80 grid of exactly five consecutive 10 Hz LiDAR scans from the first decision onward. Isaac’s true pose supplies rewards and evaluation independently. The simulated publisher derives its measurements from chassis motion. The experiment adds no drift.

The archived direct-pose replay and single-route example keep their direct-pose defaults. Use `--pose-source ground-truth` to reproduce that guidance in the main CLI. Wheel and wheel–IMU guidance are separate experiments. Match the guidance source, package and environment across training, scripted qualification and validation.

[Code overview](../README.md) · [TurtleBot 4 DRL baseline](drl_baseline/README.md) · Current TODO

This directory contains the TurtleBot 4 Standard hospital bring-up and ROS tools.
The model and scene are authored for Isaac Sim 6.0.1 with ROS 2 Jazzy. The
Standard model is the simulation assumption until the physical variant is
confirmed. See [model provenance and regeneration](../Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md).

## Directory layout

| Path | Role |
| --- | --- |
| [`turtlebot4/`](turtlebot4/README.md) | Control, recording, configuration and scene-build script reference. |
| [Simulator checks](examples/ppo_1024/README.md#simulator-checks) | No learning or checkpoint. |
| [PPO example](examples/ppo_1024/README.md) | Two updates and a checkpoint round trip in Isaac Sim. |
| [`drl_baseline/`](drl_baseline/README.md) | Active TurtleBot 4 baseline plan and runbook. |
| [`jackal/`](jackal/README.md) | Preliminary Jackal ROS controls, recording, audits, repairs and configuration. |
| [`jackal/drl_baseline/`](jackal/drl_baseline/README.md) | Archived Jackal baseline package and detailed reproduction instructions. |

## Bring up the simulator and controls

### 1. Start Isaac Sim and load the hospital from terminal A

Use Isaac Sim 6.0.1 and ROS 2 Jazzy. The following paths are for the
dissertation workstation. Close any existing Isaac instance. The startup
script opens the canonical hospital USD and checks for its drive graph.

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=47
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export TB4_STAGE="$HOME/Dissertação/Code/Isaac/pharmarobot-main/simulator/bringup/TurtleBot4/turtlebot4_hospital.usda"

tb4_startup=$(mktemp /tmp/tb4-open-stage.XXXXXX.py)
cat > "$tb4_startup" <<'PY'
import asyncio
import os

import omni.kit.app
import omni.usd

async def open_hospital():
    app = omni.kit.app.get_app()
    while not app.is_app_ready():
        await app.next_update_async()

    path = os.environ["TB4_STAGE"]
    context = omni.usd.get_context()
    opened, detail = await context.open_stage_async(path)
    if not opened:
        print(f"TB4_STAGE_FAILED: {path}: {detail}", flush=True)
        return

    stage = context.get_stage()
    if not stage or not stage.GetPrimAtPath("/root/TurtleBot4_Drive").IsValid():
        print(f"TB4_STAGE_FAILED: drive graph missing in {path}", flush=True)
        return

    print(f"TB4_STAGE_OPENED: {stage.GetRootLayer().identifier}", flush=True)

asyncio.ensure_future(open_hospital())
PY

cd /opt/isaac-sim/6.0.1
test -r "$TB4_STAGE" &&
  ./isaac-sim.sh --/isaac/startup/create_new_stage=false --exec "$tb4_startup" \
    2>&1 | tee /tmp/tb4-isaac-stage.log
```

Wait for `TB4_STAGE_OPENED` in terminal A. A `TB4_STAGE_FAILED` line
reports a load or drive-graph error. The launch log is
`/tmp/tb4-isaac-stage.log`.

### 2. Press Play in Isaac Sim

Verify that `isaacsim.ros2.bridge` and `isaacsim.robot.wheeled_robots.nodes`
are enabled. Select **TurtleBot4Overview** if needed, press **Play**, and
wait for the timeline to advance. The [Replicator Agent workflow](#replicator-agent-and-ros-bag-recording)
uses a separate YAML setup for crowds and camera exports.

### 3. Verify the connection from terminal B

Use the same workstation and match terminal A's ROS settings.

```bash
cd "$HOME/Dissertação"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=47
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
control="$PWD/Code/robot_control/turtlebot4/control.py"

ros2 topic info /turtlebot4/cmd_vel --no-daemon --spin-time 5 --verbose
```

The 1 December run reported one `SUBSCRIPTION` on
`/turtlebot4/cmd_vel` from `_root_TurtleBot4_Drive_Twist`, with type
`geometry_msgs/msg/Twist` and reliable, volatile QoS. A publisher count
of zero is normal before sending commands. If the subscriber is missing,
check that Play is advancing and both terminals use the same ROS settings.

### 4. Check forward motion from terminal B

Keep the simulated robot visible and clear of obstacles. Run one pulse at
a time and let the scene settle between pulses. José reported visible
forward movement after repeating this command in the 1 December run.

```bash
/usr/bin/python3 "$control" move --linear 0.2 --duration 2
```

Speed is in m/s and duration is in wall-clock seconds. High frame time can
leave very little simulated time for a pulse. High frame time prevented
completion of the turn and settled-stop checks in this run.

When playback is responsive, use these commands for the remaining checks.
The script also attempts to publish zero velocity at the end of each pulse.
Pause Isaac if the robot continues moving after the explicit stop or ROS
stops responding. The drive graph has no command-loss watchdog.

```bash
/usr/bin/python3 "$control" stop --duration 2
timeout 10s ros2 topic echo /turtlebot4/odom nav_msgs/msg/Odometry --field twist.twist

/usr/bin/python3 "$control" move --angular 0.15 --duration 1
/usr/bin/python3 "$control" move --angular -0.15 --duration 1
```

### 5. Check live sensors if needed

```bash
ros2 topic list -t
ros2 topic echo /turtlebot4/scan --once --field range_min
ros2 topic echo /turtlebot4/rgb --once --field header
ros2 topic echo /turtlebot4/depth --once --field header
ros2 topic echo /turtlebot4/camera_info --once --field header
```

The odometry comes from simulator state. The pose TF connects
`turtlebot4_odom` to `turtlebot4_base_link`. For recording, follow the
[ROS bag workflow](#replicator-agent-and-ros-bag-recording).

### Local validation status

Earlier live Isaac checks verified forward motion, both turns, braking, RGB, depth,
LiDAR, odometry, odom-to-base TF and clock. The RTX profile now specifies
360 bins at 1° and 10 Hz in simulation time over 0.2–12 m. Allow the
hospital to warm up before commanding motion. Longer settling checks,
sensor-frame TF, capture validation and command-loss behavior remain open.
See the validation record.

## Verify the episode backend and run PPO

Run the [1,024-action PPO example](examples/ppo_1024/README.md) with Isaac Sim 6.0.1. That single-route example opens the scene directly. For Meng training and validation use the [headless State graph and subscriber](examples/ros_odom_1024/README.md). Use the [baseline guide](drl_baseline/README.md) for the observation format, full training protocol and separate scripted diagnostics.

## Replicator Agent and ROS bag recording

The portable [IRA template](../Isaac/pharmarobot-main/simulator/data_generation/config.yaml)
points to the TurtleBot 4 hospital scene and its optical camera. Generate the YAML
for this machine to resolve the scene and output paths.

```bash
run_dir=$(mktemp -d)
/usr/bin/python3 Code/robot_control/turtlebot4/prepare_ira_config.py "$run_dir/turtlebot4.yaml"
/usr/bin/python3 Code/robot_control/turtlebot4/record_sensors.py --dry-run
```

Load the generated YAML in Replicator Agent and use **Set Up Simulation**.
For recording, run the recorder again without `--dry-run` before starting
Play or generation. It writes a scene checksum and YAML snapshots beside the
bag. The recorder and IRA writer have independent output folders under
`test_output/turtlebot4/`. Stop the bag with Ctrl+C and use
`ros2 bag info /path/to/run/rosbag` to verify the recorded topics and counts.
Use ROS message timestamps for sensor-alignment checks.

The [script reference](turtlebot4/README.md) lists the control, recording, configuration and regeneration entry points. For historical reproduction, use the
[Jackal control archive](jackal/README.md) and the
Jackal operating guide.
