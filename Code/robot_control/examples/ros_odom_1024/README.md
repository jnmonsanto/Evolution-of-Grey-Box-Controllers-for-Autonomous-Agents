# Train and validate PPO with /turtlebot4/odom

New fits use [MirroredYawPolicy](../../drl_baseline/policy.py) with the goal in metres. Half the difference of the original and mirrored yaw predictions sets the mean before sampling. The forward mean and critic value use the original view. The recorded examples predate this change. Preserve the full checkpoint and source version when comparing models.

Fresh training, checkpoint verification and inference use CUDA on the physical card selected with `--gpu N`. The process checks the UUID and the placement of all parameters. Use distinct cards, ROS domains and output directories for concurrent trials. Repeating a seed on GPU can yield different policies. Keep every result and check the recorded device and parameter digests.

**Training version.** Fresh runs collect five sweeps during the 30 settling ticks. The actor and critic receive five consecutive scans from the first action onward. The paired historical replay retains its original single scan at reset. Fresh runs use [Meng Eqs. 8 and 9 with the nearest eligible return per six beams](../../drl_baseline/WALKTHROUGH.md#5-why-an-action-earned-its-reward), penalise only commanded yaw above +0.5 rad/s and charge −20 once for a collision. [The adapted score](../../drl_baseline/navigation_reward.py) limits positive heading by measured progress, scales positive goal and heading credit during unresolved pedestrian conflicts, penalises increased risk and rewards completed avoidance. The [reported trials](#current-server-measurements) used the same grouping with a symmetric yaw threshold. They charged −20 for physical contact. Use the [25 December release](https://github.com/jnmonsanto/Evolution-of-Grey-Box-Controllers-for-Autonomous-Agents/tree/52295e20ceceaa4f05082d8922d7704837d9b1cd/Code) for the original procedure. The [new network](../../drl_baseline/WALKTHROUGH.md#3-inside-the-network) adds mobile dropout and connects CBAM directly to FC256. Each target has a 120 s deadline. A new policy can finish episodes sooner and exhaust the eight fixed starts. The [paired replay](paired_replay.py) retains the archived direct-pose heading, turning and contact calculations.

For the procedure in [§4.6.4](../../../Thesis.pdf#page=74), complete [setup](#prepare-the-ros-environment) and follow [Repeat and inspect](#repeat-and-inspect). The two trials use the same fixed schedule and seed 10. Each trains its own policy and reloads that policy for validation. The [archived replay](../thesis_4_4_4/README.md) supplies the validation panel and reference inputs. The [single-route example](../ppo_1024/README.md) generates a separate case. To reproduce the earlier CPU procedure, omit `--fixed-schedule` and add `--device cpu` to each training and validation invocation.

## Matched CUDA checks

For a matched pair, use two shells with different available physical cards, ROS domains and fresh work directories. Run the shared setup in each shell. Choose the GPU before the ROS checks, then use the same card throughout each trial. The [schedule](schedule.json.gz) supplies only robot starts, routes, pedestrian states, paths and seeds. Each policy samples its own actions. Exhaustion stops the matched trial. The [measurement commands](#repeat-and-inspect) enable this mode with `--fixed-schedule` during training.

Use the CUDA device recorded in each summary, the action and walker journals, the update digests and the per-attempt records to check repeatability. A matching count of changes alone cannot establish equal weights. The full trainer samples new routes online.

## What changes during one decision

1. [IsaacEpisode](../../drl_baseline/isaac_episode.py) opens a temporary scene layer. It keeps the existing [TurtleBot4 State graph](../../turtlebot4/build_hospital.py) and disables the interactive drive, camera and laser graphs. Physics runs at 60 Hz. The controller commands the wheel joints directly. PhysX supplies the LiDAR sweep.
2. At the end of reset and after every six physics ticks, [RosOdometry](../../drl_baseline/ros_odometry.py) evaluates that graph on demand. Isaac computes motion from the simulated base and publishes a real ROS 2 `nav_msgs/msg/Odometry` message on `/turtlebot4/odom`. This also runs the scene’s clock and transform publishers. Use a separate ROS domain. No artificial noise, drift, encoder integration or IMU fusion is added.
3. The subscriber checks `turtlebot4_odom` → `turtlebot4_base_link`, the publisher count and the simulation timestamp. The graph and message must agree with the requested physics tick to within 1 ns. Older messages are discarded. A missing current sample, invalid frame, future message, competing publisher or clock error stops the procedure. Discovery can repeat publication at the first instant with physics paused. A linked target change can reuse the same instant.
4. Odometry is relative to the authored start of the chassis. The subscriber rotates the measured displacement by the original yaw and adds the original translation to express it in the route frame. This transform is read once before motion. Neither an episode teleport nor a new target refits it to the live chassis pose.
5. [RouteProgress](../../drl_baseline/route_progress.py) projects the reported position onto the route and selects a point up to 0.5 m farther along it. The measured heading rotates the displacement into forward and left coordinates. The observation stores those coordinates divided by 5 m and clipped to [−1, 1], plus the 80 × 80 LiDAR history. Fresh models restore metres inside the goal branch. Checkpoints without the `goal_units` setting retain the earlier normalised input. The policy receives no world coordinates or raw ROS messages.
6. A second projection follows Isaac’s true chassis position **only for scoring**. It supplies the raw heading reference. The positive heading limit also uses progress towards the fixed pre-action guidance point. Simulator pedestrian state supplies the conflict and avoidance terms. True distance, PhysX clearance, contact, commanded turn and the per-target deadline determine the other terms and endings. The evaluator measures path length and final distance from the true poses. See the [walkthrough](../../drl_baseline/WALKTHROUGH.md) for the network, PPO updates and Meng’s equations.

The topic and the scoring pose both originate in Isaac’s chassis motion. This tests the robot interface and its timing. It cannot establish physical odometry accuracy or robustness to drift.

## Prepare the ROS environment

Run the [shared setup](../../../README.md#shared-setup) in a clean Bash shell at the repository root. Keep the same shell and use the Jazzy libraries bundled with Isaac Sim 6.0.1. Avoid mixing a second ROS installation into this process. Choose an available GPU and an unused domain on this host. Change `gpu=0` in the second shell, for example to `gpu=1`.

```bash
rosroot="$(dirname "$isaac_python")/exts/isaacsim.ros2.core/jazzy"
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
gpu=0
export ROS_DOMAIN_ID=$((71 + gpu)) ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_LOG_DIR="$work/roslogs"
export LD_LIBRARY_PATH="$rosroot/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PYTHONPATH:$rosroot/rclpy"
runner="$PWD/Code/robot_control/examples/ros_odom_1024"
"$isaac_python" -m drl_baseline.train verify --test-room --pose-source ros-odom \
  --gpu "$gpu" --portable-root "$work/room-ros"
"$isaac_python" -m drl_baseline.train verify-meng --pose-source ros-odom \
  --gpu "$gpu" --portable-root "$work/hospital-ros"
```

These two checks exercise physics without learning. The same ROS setup applies to the [full training and validation commands](../../drl_baseline/README.md#full-meng-based-hospital-run). The full study has its own manifests, qualification requirements and budget.

## Run three fresh processes

This optional comparison uses the original short input sequence with online extensions. For the reported pair, go directly to [Repeat and inspect](#repeat-and-inspect). Each output directory must be new. Use only a trusted local training directory for checkpoint loading. The default here is `ros-odom`. The control below selects `ground-truth` explicitly. Run one procedure at a time on the same GPU.

```bash
run_condition() {
  local name="$1" source="$2"
  "$isaac_python" "$runner/run.py" train --gpu "$gpu" --pose-source "$source" --output "$work/$name"
  for mode in linked independent; do
    "$isaac_python" "$runner/run.py" "$mode" --gpu "$gpu" --pose-source "$source" \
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

[run.py](run.py) verifies the archived input hashes, USD dependency lock, hospital configuration, 34 pedestrians and validation panel A. It extends the archived walking paths to cover a 3,000 s round and saves `validation.json.gz` in the training directory. Both validation procedures reload the same file and check its digest. With `--fixed-schedule`, the eight available training starts keep their original walker paths and append seeded continuations for the longer deadline. More than eight starts still stops the fixed comparison. The global 1,024-action cap can cut a trial short before its first timeout. PPO starts at seed 10 with two 512-action rollouts. The two validation processes load the new checkpoint, check the source and fingerprints, then execute deterministic actions. They never update the network. The reserved test set is outside this procedure.

## Read the evidence

- **Training.** In the matched trials, the fixed schedule supplies all eight starts. In the optional comparison above, the first three starts use the archived robot routes and pedestrian schedules. PPO draws every action. A longer episode uses seeded online path renewal after the recorded prefix. Any additional episode uses the usual seeded sampler with held-out endpoints excluded. See `extensions` in `summary.json`. Count a final partial episode separately. Compare the same episode and local action index, since a different ending shifts all subsequent resets.
- **Updates.** `config.json` holds the effective settings. `updates.json` records losses, update digests and changed encoder and output parameters. The overall count in `summary.json` compares every final trainable scalar directly with its initial value. Fresh fits use a constant learning rate of 0.0003 and `target_kl=0.05`. The runner checks all named parameters, the actual Adam step count (up to 80) and 16 deterministic command pairs after reload. ZIP metadata can vary. Compare policy fingerprints separately.
- **Validation.** `rounds.json` retains attempted and unattempted targets, distances, contact bodies and trace digests. Linked validation has four rounds of 25 scheduled targets. A failure ends a round. Independent validation restarts on each leg with the first crowd and the original start-clearance rule. Keep the procedures separate. A contact can coincide with a clearance breach. Count that ending once under contact.
- **Trace.** Each `trace.jsonl` reset or target event precedes the next decision. A step row pairs the executed command with the resulting pose, sub-goal, reward terms and flags. Fresh traces include `reward_decision` for checking the six paid terms. Older traces keep their original four terms. `truth` is Isaac x, y, z, yaw. `guidance` is x, y, yaw in the route frame. ROS rows include the raw planar pose, tick, timestamp, sample count and separate reward target. The compressed training journal also records each walker’s six positions per step.
- **Offline comparison.** [compare.py](compare.py) reads saved files using Python and NumPy. It reconstructs the guidance and scoring projections, checks sample timing, goal encoding, progress, reward totals, endings and common pedestrian geometry, then reports each validation leg beside the archived totals. It counts bitwise matches separately from the 1 nm walker tolerance. It cannot reconstruct the raw heading beams from a scalar reward. This diagnostic never issues a formal replay receipt.

Use a fresh output filename for a second offline comparison. A file without its final summary is incomplete. Keep failed runs separate. Never replace the original checkpoint, tables or replay inputs with these outputs.

Run `"$isaac_python" "$runner/test_compare.py"` without Isaac to exercise the offline reader on small fixtures. The tests include a truncated trace, a stale timestamp, a scoring target accidentally taken from guidance and a contact that also trips the clearance threshold. The [subscriber tests](../../drl_baseline/tests/test_ros_odometry.py) run with the main software suite.

## Reading the comparison

The JSON keys `thesis` and `initial_matches_thesis` in [compare.py](compare.py) refer to the **archived 21 December direct-pose reference**. They retain their original names for compatibility. Read `linked.fresh` and `independent.fresh` for the newly collected results. Check that the top-level `pose_source` is `ros-odom` before comparing them with the current report.

## Current server measurements

Two 1,024-action trials ran in parallel on separate GPUs with Isaac Sim 6.0.1, the bundled ROS 2 Jazzy bridge and CUDA PPO. Each used seed 10, eight episode starts, 34 pedestrians, 272 initial paths and 86 continuations. All 5,269 odometry samples per trial matched the requested physics tick to the nearest nanosecond. Horizontal position matched the chassis in the route frame. The largest absolute yaw difference was approximately 8.27 × 10⁻⁶ rad.

| Procedure | Actions per trial | Outcome per trial |
|---|---:|---|
| Training | 1,024 | Seven episodes ended on clearance. Episode 8 was unfinished after 61 actions. Two updates changed 607,123 of 609,516 parameters overall. |
| Linked validation | 822 | The four rounds stopped on clearance after 240, 443, 94 and 45 actions. No target was reached and 96 were unattempted. |
| Separate starts | 3,386 | Two arrivals, 22 clearance stops, one contact and no timeouts. The robot reached targets 2 and 3 and touched the stairs on leg 6. |

The first separate start repeated the 240 actions of linked round 1. Keep the two totals separate. In [Table 4.8](../../../Thesis.pdf#page=73), a script chose the commands for 509 actions and reached two targets. Those arrivals belong to the simulator checks. The short PPO trials check implementation and repeatability. Formal evaluation requires the complete study protocol.

### Repeat and inspect

The commands below run the same three stages as [run.py](run.py) with extra measurements. Use a fresh output directory for each run. You can go directly here after setup.

| Thesis item | Output to inspect |
| --- | --- |
| [§4.3](../../../Thesis.pdf#page=63) | In the three original traces, count the reset and step records. Compare each ROS timestamp to the requested tick at 60 Hz and compare route-frame guidance with chassis pose. The 1,032 training, 826 linked and 3,411 separate-start records give 5,269 samples per trial. |
| [Figure 4.7](../../../Thesis.pdf#page=74) | Training `trace.jsonl` for distance, reward and episode resets |
| [Table 4.9](../../../Thesis.pdf#page=75) | `groups-512.json` and `groups-1024.json` for the individual updates. Compare final and initial values separately for the overall count. |
| [Table 4.10 and Figure 4.8](../../../Thesis.pdf#page=76) | Each validation directory’s `rounds.json` for attempts, stop causes and durations |
| [Table 4.11 and Figure 4.9](../../../Thesis.pdf#page=77) | Independent validation traces for legs 1, 2, 5 and 6 |
| [Figure 4.10](../../../Thesis.pdf#page=78) | The independent run’s `leg5-*.npy` grids and corresponding clearance samples |

[measure.py](measure.py) adds two observations to the procedure without changing the model or the physics. It counts changed scalars by network component after each update and saves the leg 5 observation grids during independent validation. Both trials matched on all 1,024 actions, both update checksums, 29 validation outcomes and 87 paired validation checksums. The policy and optimiser files inside the two checkpoints differed at the byte level. In the independent trace, count from the reset of leg 5. The grids at indices 0, 117 and 233 precede actions 1, 118 and 234. Clearance was 38.0 cm before action 234 and 25.1 cm after it. The terminal scan did not produce another command. The measurements on another processor can differ even with the same seed. Check the initial parameter fingerprint before comparing trajectories. The exact offline checks also use floating-point route projections. Run them on the collecting system if a different CPU reports a last-digit mismatch.

After ROS setup, run the following block once in each shell for the matched pair, or once in one shell for a single trial. Each invocation starts a fresh process. For the fifth separate start, grid zero is the reset. The last grid is the terminal measurement. The penultimate grid led to the last action.

```bash
"$isaac_python" "$runner/measure.py" train --fixed-schedule --gpu "$gpu" --output "$work/repeat"
for mode in linked independent; do
  "$isaac_python" "$runner/measure.py" "$mode" --gpu "$gpu" --training "$work/repeat" \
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
