# Historical Jackal control and diagnostics

**Scope.** These historical Jackal commands use a separate controller and sensor setup. The [TurtleBot 4 PPO baseline](../drl_baseline/README.md) reads a 10 Hz horizontal PhysX sweep directly in Isaac Sim and follows waypoints using the simulated robot’s `/turtlebot4/odom` messages. Isaac supplies the independent scoring pose.

[Code overview](../../README.md) · [DRL baseline runbook](drl_baseline/README.md) · Jackal simulation operating guide

TurtleBot 4 integration is the current work. This guide describes how to reproduce
the preliminary Jackal work. Its topic names, wheel mappings, timing and safety
assumptions apply to the saved Jackal scene. Bring up and verify the TurtleBot 4
interfaces separately before adapting any of these tools.

## Python file guide

The dissertation-owned Jackal code is grouped by purpose in this archive. The imported PharmaRobot ROS packages
and launch files retain their package layout under [Isaac](../../Isaac/pharmarobot-main).

```text
robot_control/
├── README.md
├── drl_baseline/README.md
└── jackal/
    ├── ros_control/          # ROS 2 velocity CLI
    ├── recording/            # Sensor bag launcher
    ├── audit/                # Graph, physics, yaw and wheel diagnostics
    ├── isaac_repairs/        # Historical stage edits
    ├── scene_building/       # Offline USD authoring
    ├── drl_baseline/         # Synthetic PPO and supervised ROS episode
    ├── sensor_recording.yaml
    └── jackal_sensors.rviz
```

Commands using short paths such as `ros_control/control.py` assume the working
directory is `Code/robot_control/jackal`. The recorder finds the default
YAML relative to its own script. The YAML in turn resolves the IRA configuration
and output directory relative to the YAML location, so the recorder can also be
called from the repository root with its full repository-relative path.
Historical manifests and snapshots continue to describe their dated layouts.

The live command path is external ROS 2 `Twist` → Isaac bridge → Differential
Controller → articulation controllers. The baseline guide explains the extra
simulator-time observation and diagnostics workflows, including which terminal
runs each step and what to check in the resulting files.

### External ROS command-line tools

| File | Purpose and main sections | Effects and requirements |
| --- | --- | --- |
| [`ros_control/control.py`](ros_control/control.py) | Inspects ROS topics/subscribers or sends bounded forward/yaw `Twist` commands. `finite()` rejects non-finite CLI values; `arguments()` parses and bounds speeds/times; `publish_for()` repeats messages over a wall-time window; `main()` handles discovery, publishing and cleanup. | Run in a sourced ROS 2 terminal. `inspect` creates no publisher; `move` and `stop` publish to `/cmd_vel` by default. A final zero command is best effort, not a guaranteed stop. Exit codes are 0 for completion, 2 for unavailable subscriber/context, and 130 for an operational Ctrl+C. |
| [`recording/record_sensors.py`](recording/record_sensors.py) | `main()` reads recorder/IRA YAML, validates the scene and absolute topic requests, creates a unique UTC run directory, copies configurations, writes a scene-checksummed manifest and replaces the process with `ros2 bag record --use-sim-time`. | Requires PyYAML; real recording also needs the ROS CLI. `--dry-run` validates and prints without creating outputs. It neither launches Isaac nor moves the robot. Stop with Ctrl+C; it has no automatic duration limit. Requested topics and a `starting` manifest do not establish delivery, finalization or IRA image/bag alignment. |

### Read-only Isaac Script Editor diagnostics

These require Isaac's Python environment and the open hospital/Jackal stage.
The diagnostic scripts read the scene without commanding movement. The yaw trace writes JSONL for offline analysis.

| File | What it checks | When to use and limits |
| --- | --- | --- |
| [`audit/audit_physics.py`](audit/audit_physics.py) | Walks active/inactive robot prims, reports rigid-body/collision schemas and resolves each revolute joint endpoint to its nearest rigid-body ancestor. | Use to inspect authored topology, especially two endpoints resolving to one body. Does not establish runtime physics validity. |
| [`audit/diagnose_motion.py`](audit/diagnose_motion.py) | Prints the ROS-to-differential-controller command path, front joint-name mapping and wheel velocity inputs, then root schemas and authored joint/drive settings. | Run during a separately issued movement command. Reports missing graph attributes individually. Authored drive targets are distinct from measured runtime wheel speeds. |
| [`audit/check_runtime_articulation.py`](audit/check_runtime_articulation.py) | Tries PhysX/Newton tensor views, reports articulation/link/DOF metadata and runtime poses/velocities, then prints separate USD translations. | Enforces Play. Backend/API support varies; earlier probes failed to expose runtime state. USD fallback output is not runtime verification. |
| [`audit/trace_yaw.py`](audit/trace_yaw.py) | Samples the graph, PhysX DOF state and chassis yaw into JSONL. | Load in Isaac, call `start()` in Play and keep the task alive through the episode. Missing runtime fields remain null. |
| [`audit/compare_rear_wheels.py`](audit/compare_rear_wheels.py) | Compares all four wheel drives and contacts, including a stationary load/geometry mode. | Load in Isaac. `prepare_contacts()` edits the session layer. Capture reads runtime state and writes three diagnostic files. |
| [`audit/compare_yaw.py`](audit/compare_yaw.py) | Compares captured Isaac yaw and wheel speeds with ROS bag odometry. | Run offline in the sourced Jazzy environment with a trace and finalized bag. |

For the runtime [yaw trace](audit/trace_yaw.py) and [offline ROS comparison](audit/compare_yaw.py), follow the [bag and trace workflow](drl_baseline/README.md#record-and-compare-the-yaw-diagnostic). Start the trace in Isaac and run the comparator in the system ROS 2 environment.

### Historical Isaac repair and diagnostic scripts

The corrected saved Jackal scene already contains the accepted repairs. These scripts
record the investigation; they are not a startup sequence. Stop playback before
deliberate edits. None calls a USD save, but current-edit-target changes can be
persisted by a later save. Session-layer edits can also leave partial changes
after an exception; there is no automatic rollback.

| File | What it does | Scope and historical status |
| --- | --- | --- |
| [`jackal/isaac_repairs/connect_tick.py`](isaac_repairs/connect_tick.py) | Connects playback ticks to an unconnected ROS Twist subscriber execution input; otherwise prints existing connections. | Changes the current edit target. Requests a stopped scene but does not enforce it. The accepted scene already has this wiring; existing sources are not validated. |
| [`jackal/isaac_repairs/enable_front_wheels.py`](isaac_repairs/enable_front_wheels.py) | Activates the right-front joint group, checks both front revolute joints and fills the front-name array inputs. | Enforces Stop; changes the current edit target. An earlier partial repair: the malformed array output required the subsequent explicit-name bypass. |
| [`jackal/isaac_repairs/repair_wheel_physics.py`](isaac_repairs/repair_wheel_physics.py) | Attempts independent wheel bodies with reset transform stacks while retaining the old root chassis body, then adds rear-controller routing. | Enforces Stop; session layer only. **Unsuccessful historical attempt:** the chassis moved while wheel visuals stayed behind. Its old root-body assumption conflicts with the corrected `base_link` structure. Do not apply it to the current scene. |
| [`jackal/isaac_repairs/check_wheel_contacts.py`](isaac_repairs/check_wheel_contacts.py) | Temporarily disables robot self-collision and computes world-space separation between the two authored anchors of each wheel joint. | Enforces Stop; session-layer mutation, despite the diagnostic name. Ground/environment collisions are retained. Does not measure actual runtime contacts or contact forces. |
| [`jackal/isaac_repairs/set_explicit_wheel_names.py`](isaac_repairs/set_explicit_wheel_names.py) | Disconnects incoming front/rear joint-name sources and supplies explicit left/right names, printing readback. | Enforces Stop; session layer only. The successful mapping fix was subsequently saved into the corrected scene. It does not create missing controllers or repair velocity routing. |

### Offline scene authoring history

[`jackal/scene_building/build_control_scene.py`](scene_building/build_control_scene.py) is a one-shot USD
authoring utility requiring `pxr` and execution from the repository root. It
copies the source into an anonymous layer, moves chassis geometry/body ownership
to `base_link`, enables four wheel bodies/joints, wires the command graph and rear
controller, checks wheel poses/anchors, and exports `jackal_ControlTest.usd`.
It refuses an existing target and leaves the source file unchanged.

This historical builder predates the final explicit front-name bypass and later
sensor configuration; it does not reproduce the complete current scene. Do not
run it with Python `-O`: assertions include required copy/export operations as
well as checks. Static checks do not replace live physics testing. For routine
operation, use the corrected scene and the maintained operating guide above.

## Installed setup

- Host: Pop!_OS 24.04; system Python 3.12; ROS 2 Jazzy.
- Isaac Sim: `/opt/isaac-sim/6.0.1`.
- Project: `$HOME/Dissertação/Code/robot_control/jackal`.
- Robot prim: `/root/hospital/jackal`.
- Graph: `/root/hospital/jackal/Graphs/differential_controller`.
- Wheel radius: approximately 0.098 m; wheel distance: approximately 0.3775 m.

## Scene files and configuration

These files are in the [Jackal hospital bringup directory](../../Isaac/pharmarobot-main/simulator/bringup/Jackal/Jackal+Default_Hospital):

| File | Purpose |
| --- | --- |
| `jackal_DefauftHO.usd` | Corrected scene used by Set Up Simulation. |
| `jackal_ControlTest.usd` | Separate corrected scene used for the successful movement test. |
| `jackal_DefauftHO.before-control-20261007-220834.usd` | Backup of the original scene before replacement. |

The corrected test scene replaced `jackal_DefauftHO.usd` after forward movement
was confirmed. Byte equality was verified at replacement time. The backup keeps
the original physics setup available for comparison or rollback.

[`config_jackal.yaml`](../../Isaac/pharmarobot-main/simulator/data_generation/config_jackal.yaml) already points
to `jackal_DefauftHO.usd`, so no YAML change was needed. Set Up Simulation now
loads the corrected scene at the existing path. The YAML handles scene loading,
people and image generation; robot motion is configured in the USD ActionGraph.
File > Open loads a USD directly and does not use the YAML.

## Scene fixes that enabled control

### 1. Execute the ROS 2 velocity subscriber

Initially, sensor topics appeared but `/cmd_vel` had no subscriber. The
`ros2_subscribe_twist.inputs:execIn` input had no incoming execution connection.
Connecting `OnPlaybackTick.outputs:tick` to that input activated the subscriber.
The corrected scene includes that connection.

Isaac and the external terminal use ROS domain 0. In the graph's `ros2_context`
node, set Domain Id to 0 and uncheck Use Domain ID Env Var to use that explicit
value. If the checkbox is enabled, the launch environment can override the value.

### 2. Rebuild the rigid-body and joint structure

The original Jackal had a rigid-body component on the robot container. Its
chassis and wheel links lacked separate rigid bodies. Consequently, both wheel
joint endpoints resolved to `/root/hospital/jackal`. Isaac reported a joint
connecting a body to itself and an unsupported closed articulation. Some wheel
joint groups were also inactive.

The working scene uses this structure:

```text
/root/hospital/jackal                 articulation root; no rigid-body component
  base_link                          chassis rigid body
    mesh_4                           additional chassis geometry
    Montagem_Estrutura_Husky_3030     additional frame geometry
  front_left_wheel_link              wheel rigid body
  front_right_wheel_link             wheel rigid body
  rear_left_wheel_link               wheel rigid body
  rear_right_wheel_link              wheel rigid body
```

All four wheel revolute joints are active. Each connects `base_link` to its
respective wheel body. The additional chassis/frame geometry was copied under
`base_link`, and the old copies were made inactive. This makes those parts follow
the chassis rather than remain attached to the non-rigid container.

Wheel world poses and joint anchor alignment were checked statically. Wheel
bodies use the normal transform hierarchy, without the temporary reset-transform
approach used in the unsuccessful session repair. Robot self-collision is disabled
in the corrected scene; environment and ground collision remain enabled.

The earlier nested-body session repair was unsuccessful: the chassis moved while
wheel visuals remained behind. It is not part of the working setup.

### 3. Drive both axles with explicit joint names

ROS commands reached the Differential Controller and produced approximately
`[0.5102, 0.5102]` rad/s for a 0.05 m/s forward command. However, the front
ConstructArray node produced `["", "front_right_wheel_joint_01"]`: its left-wheel
name was empty. This invalid mapping prevented the expected movement.

The corrected scene bypasses that array connection and explicitly supplies:

| Controller | Joint names, in left/right order |
| --- | --- |
| `ArticulationController` | `front_left_wheel_joint_01`, `front_right_wheel_joint_01` |
| `RearArticulationController` | `rear_left_wheel_joint_01`, `rear_right_wheel_joint_01` |

Both controllers receive playback ticks and the Differential Controller's
velocity output. Forward movement worked after the explicit names were applied,
and these names were saved into the corrected test scene before promotion.

## Reproduce Jackal startup and control

Launch Isaac from a ROS-configured terminal:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0
/opt/isaac-sim/6.0.1/isaac-sim.sh
```

Enable `isaacsim.ros2.bridge` under Window > Extensions if necessary. Use the
Replicator Agent config and Set Up Simulation, then press Play. Alternatively,
open the corrected USD directly with File > Open and press Play.

In another terminal at the repository root, configure ROS for that session:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0
cd Code/robot_control/jackal
```

Send a short forward command:

```bash
/usr/bin/python3 ros_control/control.py move --linear 0.05 --duration 2
```

Stop explicitly when needed:

```bash
/usr/bin/python3 ros_control/control.py stop
```

The controller repeats commands at roughly 20 Hz and waits for a compatible
subscriber before publishing. Normal completion sends zero velocity for 0.5
seconds. Duration is wall-clock time. Keep Isaac playing during stop delivery.

ROS setup must be sourced again in each new terminal. Inspection is optional:

```bash
/usr/bin/python3 ros_control/control.py inspect
ros2 topic info /cmd_vel --verbose
```

A working connection shows a `geometry_msgs/msg/Twist` subscriber on `/cmd_vel`.
Publisher count 0 after inspect is expected because inspect does not publish
movement commands. Sensor topics observed during testing included `/rgb`,
`/depth`, `/camera_info`, `/laser_scan` and `/point_cloud`.

## Troubleshooting scripts

Python snippets that import `omni` must run in Isaac's Script Editor, not Bash
or the external system-Python controller.

In the Jackal archive, `audit/` contains diagnostic tools. The rear-wheel audit's preparation
step enables contact reports in the session layer. The scripts in [isaac_repairs/](isaac_repairs/) and [scene_building/](scene_building/) record earlier modifications for historical reproduction:

- `jackal/isaac_repairs/connect_tick.py`: temporary subscriber execution connection.
- `jackal/isaac_repairs/enable_front_wheels.py`: initial partial joint activation.
- `jackal/isaac_repairs/repair_wheel_physics.py`: unsuccessful nested-body repair; do not use on the working scene.
- `jackal/isaac_repairs/set_explicit_wheel_names.py`: temporary joint-name correction now saved in the scene.
- `audit/diagnose_motion.py`, `audit/audit_physics.py`: graph and USD physics diagnostics.
- `jackal/isaac_repairs/check_wheel_contacts.py`: self-collision and anchor-alignment test.
- `audit/check_runtime_articulation.py`: runtime inspection attempt; neither backend was accessible in the tested session, so it did not validate runtime joint membership.

If `/cmd_vel` is missing, check Play state, bridge initialization, subscriber
execution, domain and DDS/RMW configuration. If commands arrive but motion fails,
check controller joint names and physics warnings. A subscriber alone does not
prove physical movement. A USD drive's authored `targetVelocity` remaining zero
also does not prove that runtime controller commands are absent.

## Validation and remaining limits

- ROS imports, command-line validation and normal zero-command cleanup were checked.
- Subscriber discovery and delivery through the Differential Controller were observed live.
- Forward motion was confirmed by the user in the corrected test scene.
- The corrected scene was verified against its source at the time of promotion. Later saves changed its contents. See the saved-state record in the simulation guide.
- Turning accuracy, long-run stability and autonomous control are not yet validated.
- Remote LiDAR asset references could not be resolved by the offline USD validator; live sensor accuracy was not assessed.

There is no simulator-side command watchdog. Abrupt process loss or ROS shutdown
may prevent a stop command from arriving. Add a simulation-side command timeout
before unattended autonomous operation.

## Python environment

Use `/usr/bin/python3` after sourcing ROS. No Isaac SDK imports are required in
`ros_control/control.py`. An optional virtual environment can retain access to system ROS:

```bash
/usr/bin/python3 -m venv --system-site-packages .venv
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
```

The [baseline runbook](drl_baseline/README.md) documents the separate PPO environment and live ROS observation probes.

## Multi-sensor recording (19 October 2026)

`jackal_SensorTest.usd` was promoted byte-for-byte to the main
`jackal_DefauftHO.usd`; the pre-promotion main scene and IRA YAML are backed up
with `before-sensors-20261019T143850Z` in their respective directories.
Hashes/provenance: `Memory/artifacts/sensors-2026-10-19/SCENE_PROMOTION.json`
(repository-relative). User reports motion and dynamic odometry working in the
test scene; reloading through IRA after promotion still needs a smoke test.

The archived IRA `config_jackal.yaml` now writes RGB, camera parameters and both radial and
image-plane depth for its existing right camera. `pointcloud` remains false:
that camera annotator is not the RTX LiDAR. IRA's camera writer does not export
ROS odometry or LiDAR. Capture these with the companion recorder. Start this terminal at the repository root:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0
cd Code/robot_control/jackal
/usr/bin/python3 recording/record_sensors.py
```

Start the recorder before running the IRA configuration (Set Up Simulation,
then the usual generation/run controls). It waits for `/clock` before storing
simulation-time messages. It does not launch IRA itself. Stop the recorder
with Ctrl+C after the simulation run; it does not automatically stop after
the YAML's 300 seconds. Each launch creates a unique directory under ignored
`test_output/sensor_bags/` with configuration snapshots, a scene hash manifest
and `rosbag/`. The manifest records requested topics, not completed delivery.

`sensor_recording.yaml` lists camera, LiDAR scan/cloud, odometry, TF, clock and
commands; optional `/imu` and `/joint_states` are recorded if publishers appear.
IMU has not been configured/verified. Add any newly configured topic to this
companion YAML. Inspect the recorder terminal for successful subscriptions.
After Ctrl+C, use `ros2 bag info /absolute/path/to/run/rosbag` and check counts
for every intended stream. Missing publishers are not fabricated measurements.
Bag timestamps do not guarantee exact cross-sensor sample alignment or alignment
to separately numbered IRA images; use the ROS camera messages for initial
multimodal timestamp association. Ground-truth odometry is not localization.

`recording/record_sensors.py --dry-run` validates paths/config and prints the command
without recording. System Python needs PyYAML and the ROS Jazzy environment.
No automatic movement is performed. Existing test_output data is preserved;
bags and generated images are excluded from Git. Before relying on a run across
machines, archive it externally with hashes and retrieval instructions.

[Isaac Sim 6.0.1 ROS 2 integration](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/ros2_tutorials/tutorial_ros2_putting_it_all_together.html)

## Current dissertation experiment

This directory documents its original platform or component. The current dissertation baseline uses the TurtleBot 4 hospital and has its own headless experiment setup. [Current experiment and verification](../drl_baseline/README.md)
