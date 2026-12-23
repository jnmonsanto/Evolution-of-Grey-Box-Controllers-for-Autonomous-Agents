# Train and validate PPO with /turtlebot4/odom

This is the procedure for [§4.6.4 of the 23 December thesis](../../../Thesis.pdf#page=74). Run [setup](#prepare-the-ros-environment) followed by [the measurement commands](#repeat-and-inspect) for a fresh 1,024-action training run and both validation procedures. The [archived replay](../thesis_4_4_4/README.md) supplies routes and pedestrian paths. The current procedure trains its own policy from seed 10 and reloads that policy for validation. The [single-route example](../ppo_1024/README.md) generates a separate case.

## What changes during one decision

1. [IsaacEpisode](../../drl_baseline/isaac_episode.py) opens a temporary scene layer. It keeps the existing [TurtleBot4 State graph](../../turtlebot4/build_hospital.py) and disables the interactive drive, camera and laser graphs. Physics runs at 60 Hz. The controller commands the wheel joints directly. PhysX supplies the LiDAR sweep.
2. At the end of reset and after every six physics ticks, [RosOdometry](../../drl_baseline/ros_odometry.py) evaluates that graph on demand. Isaac computes motion from the simulated base and publishes a real ROS 2 `nav_msgs/msg/Odometry` message on `/turtlebot4/odom`. This also runs the scene’s clock and transform publishers. Use a separate ROS domain. No artificial noise, drift, encoder integration or IMU fusion is added.
3. The subscriber checks `turtlebot4_odom` → `turtlebot4_base_link`, the publisher count and the simulation timestamp. The graph and message must agree with the requested physics tick to within 1 ns. Older messages are discarded. A missing current sample, invalid frame, future message, competing publisher or clock error stops the procedure. Discovery can repeat publication at the first instant with physics paused. A linked target change can reuse the same instant.
4. Odometry is relative to the authored start of the chassis. The subscriber rotates the measured displacement by the original yaw and adds the original translation to express it in the route frame. This transform is read once before motion. Neither an episode teleport nor a new target refits it to the live chassis pose.
5. [RouteProgress](../../drl_baseline/route_progress.py) projects the reported position onto the route and selects a point up to 0.5 m farther along it. The measured heading rotates the displacement into forward and left coordinates. The policy sees those coordinates divided by 5 and clipped, plus the 80 × 80 LiDAR history. It receives no world coordinates or raw ROS messages.
6. A second projection follows Isaac’s true chassis position **only for scoring**. It supplies the heading reward’s reference point. True target distance, PhysX clearance and contact, the commanded turn and the deadline retain the original reward and ending rules. The evaluator measures path length and final distance from the true poses. See the [walkthrough](../../drl_baseline/WALKTHROUGH.md) for the network, PPO updates and Meng’s equations.

The topic and the scoring pose both originate in Isaac’s chassis motion. This tests the robot interface and its timing. It cannot establish physical odometry accuracy or robustness to drift.

## Prepare the ROS environment

Run the [shared setup](../../../README.md#shared-setup) in a clean Bash shell at the repository root. Keep the same shell and use the Jazzy libraries bundled with Isaac Sim 6.0.1. Avoid mixing a second ROS installation into this process. Choose an unused domain on this host. The example uses 71.

```bash
rosroot="$(dirname "$isaac_python")/exts/isaacsim.ros2.core/jazzy"
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=71 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_LOG_DIR="$work/roslogs"
export LD_LIBRARY_PATH="$rosroot/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PYTHONPATH:$rosroot/rclpy"
runner="$PWD/Code/robot_control/examples/ros_odom_1024"
"$isaac_python" -m drl_baseline.train verify --test-room --pose-source ros-odom \
  --gpu 0 --portable-root "$work/room-ros"
"$isaac_python" -m drl_baseline.train verify-meng --pose-source ros-odom \
  --gpu 0 --portable-root "$work/hospital-ros"
```

These two checks exercise physics without learning. The same ROS setup applies to the [full training and validation commands](../../drl_baseline/README.md#full-meng-based-hospital-run). The full study has its own manifests, qualification requirements and budget.

## Run three fresh processes

Each output directory must be new. Use only a trusted local training directory for checkpoint loading. The default here is `ros-odom`. The control below selects `ground-truth` explicitly. Run one procedure at a time on the same GPU.

```bash
run_condition() {
  local name="$1" source="$2"
  "$isaac_python" "$runner/run.py" train --pose-source "$source" --output "$work/$name"
  for mode in linked independent; do
    "$isaac_python" "$runner/run.py" "$mode" --pose-source "$source" \
      --training "$work/$name" --output "$work/$name-$mode"
  done
  "$isaac_python" "$runner/compare.py" "$work/$name" \
    --linked "$work/$name-linked" --independent "$work/$name-independent" \
    --output "$work/$name-comparison.json"
}
run_condition ros ros-odom
# Optional same-machine comparison, with a second fresh policy.
run_condition direct ground-truth
```

[run.py](run.py) verifies the archived input hashes, USD dependency lock, hospital configuration, 34 pedestrians and validation panel A. It reuses the original Gym environment, schedule and update callback. CPU PPO starts at seed 10 with two 512-action rollouts. The two validation processes load the new checkpoint, check the source and fingerprints, then execute deterministic actions. They never update the network. The reserved test set is outside this procedure.

## Read the evidence

- **Training.** The first three starts use the archived robot routes and pedestrian schedules. PPO draws every action. A longer episode uses seeded online path renewal after the recorded prefix. Any additional episode uses the usual seeded sampler with held-out endpoints excluded. See `extensions` in `summary.json`. Count a final partial episode separately. Compare the same episode and local action index, since a different ending shifts all subsequent resets.
- **Updates.** `config.json` holds the effective settings. `updates.json` records losses, update digests and changed encoder and output parameters. The overall count in `summary.json` compares every final trainable scalar directly with its initial value. The runner checks all named parameters, 80 Adam steps and 16 deterministic command pairs after reload. ZIP metadata can vary. Compare policy fingerprints separately.
- **Validation.** `rounds.json` retains attempted and unattempted targets, distances, contact bodies and trace digests. Linked validation has four rounds of 25 scheduled targets. A failure ends a round. Independent validation restarts on each leg with the first crowd and the original start-clearance rule. Keep the procedures separate. A contact can coincide with a clearance breach. Count that ending once under contact.
- **Trace.** Each `trace.jsonl` reset or target event precedes the next decision. A step row pairs the executed command with the resulting pose, sub-goal, reward terms and flags. `truth` is Isaac x, y, z, yaw. `guidance` is x, y, yaw in the route frame. ROS rows include the raw planar pose, tick, timestamp, sample count and separate reward target. The compressed training journal also records each walker’s six positions per step.
- **Offline comparison.** [compare.py](compare.py) reads saved files using Python and NumPy. It reconstructs the guidance and scoring projections, checks sample timing, goal encoding, progress, reward totals, endings and common pedestrian geometry, then reports each validation leg beside the archived totals. It counts bitwise matches separately from the 1 nm walker tolerance. It cannot reconstruct the raw heading beams from a scalar reward. This diagnostic never issues a formal replay receipt.

Use a fresh output filename for a second offline comparison. A file without its final summary is incomplete. Keep failed runs separate. Never replace the original checkpoint, tables or replay inputs with these outputs.

Run `"$isaac_python" "$runner/test_compare.py"` without Isaac to exercise the offline reader on small fixtures. The tests include a truncated trace, a stale timestamp, a scoring target accidentally taken from guidance and a contact that also trips the clearance threshold. The [subscriber tests](../../drl_baseline/tests/test_ros_odometry.py) run with the main software suite.

## Reading the comparison

The JSON keys `thesis` and `initial_matches_thesis` in [compare.py](compare.py) refer to the **archived 21 December direct-pose reference**. They retain their original names for compatibility. Read `linked.fresh` and `independent.fresh` for the newly collected results. Check that the top-level `pose_source` is `ros-odom` before comparing them with the current report.

## Current server measurements

The reference run used Isaac Sim 6.0.1, the bundled ROS 2 Jazzy bridge, one RTX 5090, CPU PPO and seed 10. Training used the three supplied routes, 34 walkers and all 133 continuation paths. No extra path or reset was needed. All 1,027 training samples and 3,180 validation samples matched the requested physics tick to the nearest nanosecond. Horizontal position matched the chassis in the route frame. The largest absolute yaw difference was approximately 0.00000515 rad.

| Procedure | Actions | What happened |
|---|---:|---|
| Training | 1,024 | Clearance after 216, deadline after another 600, 208 actions of an unfinished episode. Two updates changed 607,281 of 609,516 values overall. |
| Linked validation | 433 | Four attempts ended at the clearance limit before the first arrival. 96 scheduled targets were unattempted. |
| Separate starts | 2,718 | All 25 attempts ended on clearance. Leg 5 stopped after 16.0 s at 0.292 m without contact. |

There were no validation arrivals, contacts or timeouts. The linked rounds lasted 219, 73, 94 and 47 actions. The first separate start reproduced those first 219 actions. Keep the two totals separate. In [Table 4.8](../../../Thesis.pdf#page=73), a script chose the commands for 509 actions and reached two targets. Those arrivals belong to the simulator checks. This short PPO run checks implementation and repeatability. Formal evaluation requires the complete study protocol.

### Repeat and inspect

The commands below run the same three stages as [run.py](run.py) with extra measurements. Use a fresh output directory for each run. You can go directly here after setup.

| Thesis item | Output to inspect |
| --- | --- |
| [§4.3](../../../Thesis.pdf#page=63) | In the three original traces, count the reset and step records. Compare each ROS timestamp to the requested tick at 60 Hz and compare route-frame guidance with chassis pose. The 1,027 training, 437 linked and 2,743 separate-start records give 4,207 samples. Exclude the repeat. |
| [Figure 4.7](../../../Thesis.pdf#page=74) | Training `trace.jsonl` for distance, reward and episode resets |
| [Table 4.9](../../../Thesis.pdf#page=75) | `groups-512.json` and `groups-1024.json` for the individual updates. Compare final and initial values separately for the overall count. |
| [Table 4.10 and Figure 4.8](../../../Thesis.pdf#page=76) | Each validation directory’s `rounds.json` for attempts, stop causes and durations |
| [Table 4.11 and Figure 4.9](../../../Thesis.pdf#page=77) | Independent validation traces for legs 1, 5, 20 and 21 |
| [Figure 4.10](../../../Thesis.pdf#page=78) | The independent run’s `leg5-*.npy` grids and corresponding clearance samples |

[measure.py](measure.py) adds two observations to the procedure without changing the model or the physics. It counts changed scalars by network component after each update and saves the leg 5 observation grids during independent validation. On the reference server, repeating all three processes reproduced the action journals, both updates, policy, optimiser, 29 validation outcomes and 87 validation checksums. The ZIP file contains other metadata that may differ. In the independent trace, count from the reset of leg 5. The grids at indices 0, 80 and 159 precede actions 1, 81 and 160. Clearance was 30.7 cm before action 160 and 29.2 cm after it. The terminal scan did not produce another command. The measurements on another processor can differ even with the same seed. Check the initial parameter fingerprint before comparing trajectories. The exact offline checks also use floating-point route projections. Run them on the collecting system if a different CPU reports a last-digit mismatch.

After the ROS setup above, run these commands on one available GPU. Each invocation starts a fresh process. For the fifth separate start, grid zero is the reset. The last grid is the terminal measurement. The penultimate grid led to the last action.

```bash
"$isaac_python" "$runner/measure.py" train --output "$work/repeat"
for mode in linked independent; do
  "$isaac_python" "$runner/measure.py" "$mode" --training "$work/repeat" \
    --output "$work/repeat-$mode"
done
"$isaac_python" "$runner/compare.py" "$work/repeat" \
  --linked "$work/repeat-linked" --independent "$work/repeat-independent" \
  --output "$work/repeat-comparison.json"
```

### Diagnose an interface change separately

[paired_replay.py](paired_replay.py) isolates two questions using the archived direct-pose reference. These controls are independent of the ROS training results above. Use the same ROS setup, computer and assets as the original data. The commands mode requires the original training trajectories to reproduce exactly, so the first difference can stop it on other machines.

```bash
for mode in commands linked independent; do
  "$isaac_python" "$runner/paired_replay.py" "$mode" --output "$work/control-$mode"
done
```

- **Commands** holds every recorded wheel request fixed and does no learning. It checks all poses, rewards, endings and walker positions. It recomputes the original goal on the very same scan, then checks the observation hash. A tiny heading difference can rotate the goal coordinates even when both projections select the same waypoint. The packet probe compares sign-aligned quaternions and separates decoder arithmetic from the choice of orientation source.
- **Linked and independent** read the immutable archived checkpoint, verify its fingerprint, then use the ROS observations for deterministic inference. This isolates guidance at inference. The new training run allows both the learned parameters and later observations to change. These controls never issue a replay receipt.
