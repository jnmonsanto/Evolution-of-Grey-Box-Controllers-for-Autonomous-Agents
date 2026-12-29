# TurtleBot 4 DRL baseline

[Train and validate with /turtlebot4/odom](../examples/ros_odom_1024/README.md) · [Check the original thesis replay](../examples/thesis_4_4_4/README.md)

[Train PPO for 1,024 actions and reload the checkpoint](../examples/ppo_1024/README.md#run-the-experiment) · [Check the simulator without learning](../examples/ppo_1024/README.md#simulator-checks)

[Read the implementation step by step](WALKTHROUGH.md) alongside Meng §§3–4. In the thesis, [§4.5](../../Thesis.pdf#page=65) explains the features and [§4.6](../../Thesis.pdf#page=67) specifies the experiment. The walkthrough explains the two LiDAR branches, the goal coordinates, one recorded reward and how PPO updates its parameters.

After [setup](../examples/ppo_1024/README.md#set-up), `run.py` updates PPO after each of two 512-action rollouts within one training run. The `verify` and `verify-meng` commands only exercise the simulator. The [full protocol](#full-meng-based-hospital-run) has a separate training budget and evaluation inputs.

For populated hospital training, [TrainingPaths](training_paths.py) writes one compressed JSON line per episode in `training-paths.jsonl.gz`. Each includes the robot start and route, initial pedestrian state, speeds, all continuations and actions through the final partial episode. Each action stores the six arrays of pedestrian foot positions in metres as Base64 little-endian float64 (`xyz_f64le`, shape 6 × pedestrians × 3), plus a checksum, policy observation digest, command, chassis pose, reward and ending flags. The completion index `training-paths.json` records timing, pedestrian order, seed, pose source, counts and file hash. Keep both files with the checkpoint and journals. An interrupted recording without the index cannot be used for retraining.

[Repeat the short training example](../examples/ppo_1024/README.md#repeat-training-from-recorded-paths) to check a fresh policy against a recording. Live replay requires exact agreement. The offline walker returns recorded coordinates and allows 1 nm of rounding error when independently integrating the paths. The journal does not contain every physics state or the PPO rollout buffer. The formal training and scoring requirements still apply.

For the [archived 21 December replay](../examples/thesis_4_4_4/README.md), use `replay.py train` for both updates on the recorded training paths. Use `linked` and `independent` for the published checkpoint and validation panel. The diagnostic runner compares four linked rounds and 25 separate starts with the recorded outcomes and traces. Keep the formal evaluation gates in place for the full study.

## Reading a run

Use the [episode backend](isaac_episode.py) to distinguish the policy observation from the episode ending. Each action holds forward speed in 0–0.5 m/s and yaw rate in ±2 rad/s for six 60 Hz ticks. The policy sees a ranked 80 × 80 grid of five consecutive 10 Hz scans in the 0.20–12 m range and a relative sub-goal. It receives no privileged pose. The [raster](observations.py) covers a 10 m square with 12.5 cm cells. Store points in each scan’s robot frame without compensating earlier scans for later motion. Ignore points outside the grid. A newer return replaces an older one in the same cell. At reset the robot stays stopped and the crowd stays still. After clearing the history, the sensor takes five real sweeps on settling ticks 6, 12, 18, 24 and 30. The episode clock starts at the last sweep. The first decision and every subsequent one use ranks 0.2, 0.4, 0.6, 0.8 and 1.0 for the trailing 0.4 s. A missing, repeated or stale timestamp stops the run before the policy can act. Empty cells can include obscured objects.

At training time SB3 retains the original Gaussian samples for PPO and clips each component to [−1, 1] for execution. For clipped components `a, b`, forward speed is `0.25 × (1 + a)` m/s and yaw rate is `2 × b` rad/s. A zero first component requests 0.25 m/s. Deterministic validation uses the clipped means. Each decision ends with a fresh scan.

For fresh training and evaluation, [Meng Eq. 4](https://doi.org/10.1007/s44443-025-00357-z) penalises only commands above **+0.5 rad/s**. A +1 rad/s left turn costs 0.10 and a −1 rad/s right turn costs zero. [The December thesis](../../Thesis.pdf#page=68) documents the earlier symmetric cost. See the [worked example](WALKTHROUGH.md#5-why-an-action-earned-its-reward) before comparing rewards.

The following fields come from the episode information. Training and evaluation journals retain different subsets. Capture per-step distances and contact bodies separately if needed.

| Record | Interpretation |
|---|---|
| `guidance_xyyaw`, `pose` | Compare horizontal position and wrapped heading separately. In wheel–IMU mode, `fusion` reports the last tick, so a per-tick displacement audit requires the instrumented replay. |
| `ros_odom`, `reward_sub_goal` | In ROS mode, compare the raw topic sample, absolute physics tick and stamp with the route-frame guidance. The scoring target follows a separate true-pose projection. |
| `clearance_m` | Minimum horizontal distance from the robot centre to a raw hit, before the observation’s near-range filter. A hit at or inside 0.30 m ends the attempt. |
| `collision`, `contact`, `contact_body` | `collision` combines the clearance rule and physical contact. An external point with absolute vertical normal component below 0.65 counts as a side contact except for the verified floor support described below. Both flags can be set on one step. Count that ending once as contact. A collision with no contact is a clearance-only ending. A confirmed contact or a hit within 0.30 m incurs a single −20 obstacle term. |
| `reward_decision` | Compare distance gains, raw heading, visible pedestrians, projected conflicts and credited encounters with the six paid terms. `progress_scale` records the fraction of positive goal and capped heading retained by the graded rule. The actor never receives these diagnostics. |
| `is_success`, `timeout` | Arrival requires a true final-target distance strictly below 0.30 m and no collision. At exactly 0.30 m, continue unless a collision or the deadline ends the attempt. |

For the optional wheel–IMU experiment, read the stop records alongside the turn and braking tests. Rapid changes in sampled commands can cause the filter to overestimate travel during braking. The test that raised the minimum wheel weight to 5% during selected braking intervals reduced median sampled position RMSE from 2.89 to 1.93 cm on 24 matched cases. It left every terminal category unchanged. The optional wheel–IMU filter uses the continuous residual weight below. Neither the braking override, the turn cap, the yaw ramp nor the passive lower sweep runs in the baseline.

## Hospital route clearance and scripted pedestrian avoidance

The [floor support check](floor_contacts.py) addresses lateral normals generated when crossing flat floor seams. At startup it checks the composed geometry of four static hospital meshes independently (Floor6, Floor7, Floor15 and Floor23). The raised DoorFloor17 threshold stays subject to the normal collision rule. Only a horizontal triangle mesh with upward faces qualifies for the exception. The actor and collider must both match the same verified mesh. The point must lie within 10 mm of the floor height and within 10 mm of a mesh edge in plan view. Ordinarily only shared triangle edges can qualify and the outermost 20 mm are protected. A perimeter join qualifies only if the underlying static collision plane is horizontal, enabled and no more than 1 mm below the floor (with 1 µm of numerical tolerance). Other points in that contact report still count. If the geometry cannot be verified, the original side-contact rule applies.

Filtering support removes false contact endings and their associated costs. It leaves the scene, simulator response and LiDAR clearance threshold intact. The [archived example](../examples/thesis_4_4_4/archived_episode.py) keeps its original contact handling. Requalify new training and evaluation inputs against the current package. [Regression tests](tests/test_floor_contacts.py) cover boundaries, mixed reports, pedestrian priority and the independent distance rule.

[Route screening](route_clearance.py) checks complete segments against static PhysX geometry, including the low stair. The 32 cm horizontal envelope and 1.5–44.5 cm height band are simulation choices. Overlapping boxes cover a disc along each segment. For a blocked section, the planner tries smooth offsets, preserves the endpoints and checks the revised route again. The sampler retries if no compliant path is found. The robot and the moving crowd do not count as map obstacles. The original 0.30 m clearance and contact rules stay active.

Screen both training routes and frozen tours. Rebuild or explicitly derive a new manifest for a blocked path. The evaluator refuses blocked frozen paths. It never silently edits a target. See the reproduction guide for the screened 0.5 m validation manifest and results.

For an independent scripted comparison, add `--pose-source wheel-imu --avoid-pedestrians` to `evaluate-sequential --meng` with a validation manifest and no checkpoint. The [controller](avoidance.py) fits moving arcs to measured 10 Hz LiDAR returns, estimates motion in the odometry frame, predicts conflicts and chooses a turn, continued travel or a wait. It assumes the simulator’s 25 cm pedestrian radius. The script sees the measured scan, estimated pose and relative sub-goal. It cannot access pedestrian state or command a lateral translation. Its summaries are labelled `scripted-avoidance` and cannot be submitted for replay qualification.

The target 2 study added a precaution for approaching lateral crossings. A slower 0.1 m/s command is considered when a 0.4 m/s approach could leave little room for a sudden turn. The tracker accepts a new interval velocity immediately if it differs by over 0.45 m/s from the old estimate. Otherwise it keeps the smoothed update. These are simulator choices. Use the fresh crowd checks for reproduction.

Leave the flag off for ordinary scripted qualification. Learned PPO actions, rewards and observations remain unchanged. The two policy inputs are still the five-scan raster and relative sub-goal. Training and final evaluation reject the steering flag. Use the same screened routes when comparing outcomes.

## Following waypoints with ROS 2 odometry

Meng PPO training and validation use `--pose-source ros-odom` by default. The subscriber reads `/turtlebot4/odom` from the simulated robot’s State graph. It aligns the reported position and heading to the route with the fixed scene transform. The policy receives a relative sub-goal up to 0.5 m along the route from the projection and an 80 × 80 grid of exactly five consecutive 10 Hz LiDAR scans from the first decision onward. Isaac’s true pose supplies rewards and evaluation independently. The simulated publisher derives its measurements from chassis motion. The experiment adds no drift.

The archived replay and single-route example keep their direct-pose defaults. Use `--pose-source ground-truth` to reproduce that guidance in the main CLI. Wheel and wheel–IMU guidance are separate experiments. Match the guidance source, package and environment across training, scripted qualification and validation.

[The subscriber](ros_odometry.py) checks the frame pair, simulation timestamp and publisher count. Keep the ROS domain isolated. Use the [bundled Jazzy setup](../examples/ros_odom_1024/README.md#prepare-the-ros-environment) before `train --meng`, `evaluate --meng` or `evaluate-sequential --meng`. The latter selects the same source with and without a checkpoint. To test ROS in the standalone `verify` and `verify-meng` checks, pass `--pose-source ros-odom` explicitly. The static fixture, standalone checks and scene preparation retain their original direct default.

## Optional wheel–IMU experiment

Select `--pose-source wheel-imu` to activate this [episode backend](isaac_episode.py) option. The [filter](fused_odometry.py) predicts forward speed from the previous estimate and the IMU. It then uses measured wheel speed to correct the prediction. The encoder weight falls smoothly from 80% to a floor of 0.5% as the readings diverge. At a disagreement of 0.025 m/s the weight is 40.25%. This limits errors when spinning wheels overstate travel during sudden accelerations. It subtracts the component of the scene’s 9.81 m/s² upward specific force along the IMU’s forward axis. The prediction for each turn combines the planar IMU rate (99%) with differential wheel travel (1%).

**Stationary startup.** After settling, the first reset holds the drive stopped with the crowd frozen for 600 intervals. Timing, wheel movement and rotation checks reject invalid windows. A separate noise stream models the measurements used for mean bias removal. Placement and settling repeat before episode time starts. Missing IMU ticks stop the episode.

**Heading correction.** Project the forward axis of the IMU onto the horizontal plane. Use wrapped changes in that heading rather than the body Z component of a turn on a tilted chassis. Isaac 6.0.1 orientation is delayed by one tick, so advance both endpoints with their rate samples. Correct residual heading drift towards the IMU attitude change since settling with a two-second time constant. The same IMU supplies the predictor and correction. The latter uses a separate simulated 0.5° standard deviation measurement error. These are engineering assumptions. Physical transfer depends on the quality and availability of relative orientation estimates on the real base.

The 60 Hz estimator runs six times per 10 Hz LiDAR scan. Each step reports the last tick’s wheel travel, encoder weight, fused travel, turn, heading correction, gyro rate, compensated acceleration and bias estimate in `info["fusion"]`. The cumulative `imu_ticks` counts all intervals since reset.

For Meng routes, [route progress](route_progress.py) uses the [protocol’s](evaluation_manifest.py) **0.5 m** lookahead along the polyline, capped at the final goal. The projection search window remains 2 m. The estimate persists across target changes. Neither target arrival nor a turn reanchors the estimate. Meng Eq. 2 excludes the boundary for arrival (distance < 0.30 m). Eq. 3 includes it for collision (clearance ≤ 0.30 m). Use `ros-odom` for the planned RGB-D and GP comparisons.

Run `verify --test-room` with a fresh portable root for each mode. Direct guidance reports `fusion: null`, identical forward distances and no filter turn probes. Add `--pose-source wheel-imu` to check six IMU ticks per action and the two 0.4 s turns (error below 0.01 rad). Use this explicit option with `--avoid-pedestrians`, which requires estimated odometry.

## Choosing a pose source

Use `--pose-source wheel-imu` only for a separate drift experiment. The main CLI also accepts `fused` as its alias and `wheel` for encoders alone. Match pose source and package when qualifying replay. ROS guidance needs its own matching receipt. A wheel–IMU or direct-pose receipt is incompatible.

Use the same pose source for both replay processes and checkpoint evaluation. Check the compatibility record before using a receipt. The [§4.6.4 procedure](../examples/ros_odom_1024/README.md) uses ROS in both training and validation. The archived 21 December package uses direct guidance.

With ROS 2 running, use `python3 -m drl_baseline.probe_ros --odom /turtlebot4/odom --odom-frame turtlebot4_odom --base-frame turtlebot4_base_link --goal-odom 2 1` from Code/robot_control. Substitute the actual topic and frame IDs on hardware. The example uses a target at (2 m, 1 m) in the odometry frame. It prints the latest normalized relative goal and never publishes motion. The existing Isaac ROS odometry topic comes from simulator state. The physical Create 3 fuses multiple sensors. Only the optional simulator filter uses wheel encoders and IMU, with provisional weights.

## Current observation and planned RGB-D experiment

The adapted Meng PPO policy for TurtleBot 4 has exactly two inputs. PhysX ray casts from the simulated sensor mount supply five consecutive scans at 10 Hz for an 80 × 80 LiDAR raster. The simulator supplies wheel commands through the articulation API. The policy has no access to the absolute pose, raw odometry, RGB or depth stream.

The [observation](odometry.py) expresses the sub-goal in the chassis frame, divides each coordinate by 5 m and clips to [−1, 1]. New [Meng policies](policy.py) multiply the pair by five just before the first goal layer. A target 0.4 m ahead and 0.3 m left is stored as `[0.08, 0.06]` and enters the layer as `[0.40, 0.30]` in metres. The existing per-axis limit of ±5 m still applies. The 0.5 m lookahead is measured along the path and does not limit the robot's distance from it.

The [training recipe](ppo_config.py) saves `goal_units="metres"` in `policy_kwargs.features_extractor_kwargs` in the effective configuration and SB3 checkpoint. Loading a checkpoint without that key retains the original normalised goal branch. Preserve this configuration with the weights. The tensors alone do not identify the input units. Both action standard deviations start at 1 in normalised units and remain trainable.

Fresh hospital fits use [MirroredYawPolicy](policy.py). One shared actor processes the observed scene and a left–right reflection of the LiDAR grid and goal. PPO takes half the difference between the two raw yaw means before sampling. The original observation supplies the forward mean and critic value. This [local adaptation](WALKTHROUGH.md#3-inside-the-network) leaves the reward and action limits unchanged. Check `policy_class` alongside the input units. Restore the complete ZIP with the matching package available. Earlier models retain their original actors.

Evaluate the LiDAR-only reference with its relative sub-goal first. Before evolving trees, add RGB-D in a separate PPO experiment on matched routes with the same sub-goal calculation and reward. Test whether RGB-D improves detection and navigation around small obstacles, glass and reflections identified in the Meng review. Improvement remains a hypothesis. Retain the original LiDAR features and relative sub-goal for the primary PPO versus GP comparison.

## 3 December 2026 — Audit follow-through

See the hardening completion record for 47 passing non-training tests at that revision. See the 18 December repeatability checks for the 78 tests, five simulator checks and panel A receipt.

[Robot control](../README.md) · Experiment plan · Current TODO

This is the active runbook for the TurtleBot 4 deep reinforcement learning baseline. The Isaac-linked episode backend and PPO runner share the same observation, action and reward contract. The ROS scripts check the interactive scene separately. The [historical runbook](../jackal/drl_baseline/README.md) covers the earlier synthetic 2-D PPO test.

## Legacy static fixture verification and smoke

Run from the repository root. The verification command needs Isaac Sim 6.0.1 and its Python runtime. For training, make the packages in [requirements.txt](requirements.txt) available to that same interpreter. Use separate writable portable roots for each process. The tested dependency setup is below the commands.

```bash
export PYTHONPATH="$PWD/Code/robot_control${PYTHONPATH:+:$PYTHONPATH}"
run_dir=$(mktemp -d)
isaac_python=/opt/isaac-sim/6.0.1/python.sh

"$isaac_python" -m drl_baseline.train verify --test-room \
  --portable-root "$run_dir/kit-contact"
"$isaac_python" -m drl_baseline.train verify \
  --portable-root "$run_dir/kit-hospital"
"$isaac_python" -m drl_baseline.train train \
  --steps 16 --rollout 16 --batch-size 8 --seed 4 \
  --portable-root "$run_dir/kit-training" --output "$run_dir/ppo-smoke"
```

To recreate the smoke-test Python setup on this Isaac installation, use the
bundled PyTorch and install the remaining packages into a separate directory:

```bash
torch_bundle=/opt/isaac-sim/6.0.1/extsDeprecated/omni.isaac.ml_archive/pip_prebundle
deps=$(mktemp -d)
"$isaac_python" -m pip install --target "$deps" --no-deps \
  stable-baselines3==2.9.2 gymnasium==1.2.3 cloudpickle pandas \
  farama-notifications python-dateutil six PyYAML
export PYTHONPATH="$PWD/Code/robot_control:$deps:$torch_bundle${PYTHONPATH:+:$PYTHONPATH}"
"$isaac_python" -c 'import gymnasium, stable_baselines3, torch; print(torch.__version__)'
```

Use an Isaac-compatible environment if your installation stores PyTorch
elsewhere. The displayed `train` command runs a separately authorized
legacy static smoke with CUDA. By default, `--gpu N` selects both Isaac and
`cuda:N` for policy updates, reload and inference. Do not mask the GPU list.
The runtime compares the CUDA UUID to the physical index and checks every
policy parameter. A mismatch or a fallback to CPU stops the job. To inspect
an older CPU run, request `--device cpu` explicitly. Simulator checks with
scripted commands never start an optimiser. Run independent seeds in separate
processes on different cards with distinct ROS domains and portable roots.
One process trains one policy. For the populated hospital use the [short example](../examples/ppo_1024/README.md).

The room fixture uses the same TurtleBot and a floor and wall for physical contact checks. The hospital check uses the saved scene and fails if its environment collision geometry cannot resolve. Static fixture training reruns its hospital check before collecting a rollout. Run populated verification separately before using the Meng training mode. The integration run saves a checkpoint, reloads it and executes a fresh Isaac step. The short rollout measures integration only. A longer run needs a reviewed scenario set and evaluation protocol.

### Episode and LiDAR contract

- The static fixture resets to the authored TurtleBot pose and a seeded goal offset. The Meng mode uses a seeded NavMesh start and a sequence of local path sub-goals. Both restore wheel state and settle for 30 physics ticks.
- Each action holds a bounded velocity target for six 60 Hz physics ticks. The robot arrives when the distance to the final target is below 0.30 m. Side contact or clearance at or below 0.30 m takes precedence. Clearance uses the nearest non-robot PhysX return in the latest sweep, retained between scans, including hits inside the profile's minimum range. The Meng deadline terminates the task and records `timeout=true`. The legacy static fixture still truncates at its step budget. Ending applies zero wheel targets.
- Both fixtures use a full 360° sweep from the authored mount at 10 Hz, with 360 rays at 1° and bounds of 0.2–12 m. This models the A1M8’s rated maximum. Each action ends with a new scan after six physics ticks at 60 Hz. Check sustained timing and coverage on hardware. PhysX samples collision geometry instantaneously and omits RTX material effects and spinning-scan distortion.
- The raw heading score uses [Meng Eqs. 8 and 9](WALKTHROUGH.md#5-why-an-action-earned-its-reward). Group the latest sweep into slots 1–6, 7–12 and so on, preserving missing slots. Keep the nearest eligible return in each group. Eligible returns lie within ±90° and strictly between 0 and 5 m from the base centre. With any retained return, test 60 fixed headings from −90° through +87° in 3° steps. With no retained return, use the clipped sub-goal bearing directly. Each candidate must be at least 0.2 rad from every retained bearing, in either direction. A candidate exactly at the boundary qualifies. This affects scoring only.
- Fixture training retains the older compact encoder for checkpoint compatibility. The Meng mode selects the parallel encoder and PPO heads documented below.

### Run the whole software suite

After [shared setup](../../README.md#shared-setup), run these checks from the repository root. They use the configured Python packages without starting the simulator. The last check reads the saved RTX attributes directly. It is a standalone test function outside the unittest classes.

```bash
tests=Code/robot_control/drl_baseline/tests
"$isaac_python" -m unittest discover -s "$tests" -v
"$isaac_python" Code/robot_control/examples/ros_odom_1024/test_compare.py -v
PYTHONPATH="$tests:$PYTHONPATH" "$isaac_python" -c 'from test_isaac_episode import test_authored_rtx_scan_rates; test_authored_rtx_scan_rates()'
```

[The numerical examples](tests/test_thesis_contract.py) check the partial raster, projection, wheel commands, contact filter, reward thresholds and independent scalar references for the current and archived heading calculations with the same six-beam grouping. Use [the ROS measurement guide](../examples/ros_odom_1024/README.md#repeat-and-inspect) for Tables 4.9–4.11. The [direct-pose reader](../examples/thesis_4_4_4/README.md) checks the archived tables. Those checks answer different questions from running the scene in Isaac.

### Run the LiDAR, clearance and heading regressions

From the repository root, use a Python interpreter with NumPy installed.
These unit tests use simulated raycast responses and require no Isaac Sim
process, ROS session or GPU.

```bash
PYTHONPATH="$PWD/Code/robot_control" python3 -m unittest discover \
  -s Code/robot_control/drl_baseline/tests -p test_isaac_episode.py -v
```

For current measurements, see [§4.6.3, simulator checks](../../Thesis.pdf#page=71) and [§4.6.4, PPO with ROS guidance](../examples/ros_odom_1024/README.md#current-server-measurements). The 18 December verification record covers sensor geometry, terminal conditions and paired validation on panel A. The 18 December direct-pose run checked two PPO updates and final reload with a different guidance source. Formal comparisons require a compatible receipt for the exact validation condition. The experiment plan distinguishes these checks from the full training budget.

## Meng reproduction experiment setup

The populated LiDAR baseline uses the TurtleBot 4 hospital and reads the count,
seed, spawn area and wander area from the [Replicator Agent YAML](../../Isaac/pharmarobot-main/simulator/data_generation/config.yaml).
In headless fixed-step mode the 34 pedestrians are kinematic capsules following
the hospital NavMesh at seeded speeds of 0.65–1.25 m/s. This models moving LiDAR
obstacles with physical collision shapes. Animated IRA characters and PEDSIM
social forces require separate qualification. The headless run has no camera
writer. See [Meng et al., §§3–4, Figures 2 and 6, and Tables 1 and 5](https://link.springer.com/article/10.1007/s44443-025-00357-z).

| Component | Configured reproduction |
|---|---|
| Crowd | 34 moving obstacles in `Walkable`. Reset initial positions and destinations from an independent crowd RNG. |
| Independent training seeds | `10`, `3407`, `1337`, `2023`, one fresh policy per seed. |
| Episodes | Seeded 3–12 m NavMesh routes with PhysX-clear endpoints and monotonic progress with a 0.5 m lookahead, clamped to the final target. Use a strict arrival radius of 0.30 m at the final target only. Exclude pairs when both corresponding endpoints are strictly less than 0.5 m apart in either direction. |
| Action and ending | 0–0.5 m/s, yaw ±2 rad/s, 0.1 simulated seconds per action. Allow 1,200 actions (120 s) per target. Collision takes priority over arrival and arrival over timeout. Terminate on goal, collision or deadline. On a deadline, apply the −20 goal component, record `timeout=true` and suppress SB3 time-limit bootstrapping. Meng leaves the exact cadence and limit unspecified. |
| LiDAR | Keep Meng’s ranked 80×80 raster and half-second window. Five scans at 10 Hz span 0.4 s. This matches the frame count in Meng Table 6. The paper does not specify the rate for that condition. The full-circle A1M8 model replaces the initial forward-facing Hokuyo approximation. |
| Network | Conv32→Conv64→EMA→4×4 pooling gives 1,024 features. Conv32→two residual MBConv blocks→one CBAM→flatten→FC256 gives 256. Goal FC64→FC64 gives 64. Project all 1,344 to 256 shared features, then use an actor hidden width of 256 and critic hidden width of 128. Use SB3 Gaussian PPO and recorded local choices for pooling and stride. Use GroupNorm inside EMA and 10% dropout in each mobile residual, with one mask per block reused through collection and optimisation. Inference disables masks. |
| PPO and rewards | Use the [six terms of `meng-progress-clearance-v2`](WALKTHROUGH.md#5-why-an-action-earned-its-reward) for populated hospital runs. Use 512,000 actions per seed, rollout 512, batch 128, up to ten epochs, discount 0.99, entropy 0, value coefficient 0.5, GAE λ = 0.95 and clipping 0.2. Local adaptations include a constant learning rate of 0.0003 from the first update and [KL stopping](WALKTHROUGH.md#6-what-ppo-learns-and-what-gets-saved) with `target_kl=0.05`. |
| Evaluation | Use four rounds of 25 ordered targets and pair each round across policies. Two [scripted ROS runs](../../Thesis.pdf#page=73) on panel A each reached two targets in 509 actions. In each PPO trial the four linked rounds took 822 actions and reached no target. From 25 separate starts, the reloaded policy reached targets 2 and 3. |

Run populated verification before training. From the repository root, use the [ROS environment](../examples/ros_odom_1024/README.md#prepare-the-ros-environment) and a fresh Kit directory.

```bash
export PYTHONPATH="$PWD/Code/robot_control${PYTHONPATH:+:$PYTHONPATH}"
isaac_python=${ISAAC_PYTHON:-/opt/isaac-sim/6.0.1/python.sh}
"$isaac_python" -m drl_baseline.train verify-meng --pose-source ros-odom \
  --gpu 0 --portable-root "$(mktemp -d)"
```

Check that `reset_scan_times_s` reports `[-0.4, -0.3, -0.2, -0.1, 0.0]` and `history_scans` reports `5`. The verifier also checks the crowd count, pedestrian returns, repeated resets, route changes and the held-out route count. The short verification
contains no training. The `verify` and `audit` modes retain the earlier fixture
and direct-goal scenarios for integration diagnostics.

## Full Meng-based hospital run

The first planned training condition is the hospital populated from the
[Replicator Agent YAML](../../Isaac/pharmarobot-main/simulator/data_generation/config.yaml).
The [reader example](../examples/ppo_1024/README.md) uses the same policy with a smaller training budget. The formal command requires two distinct held-out route sets, complete pedestrian paths and verified scene assets.

### 1. Set up a fresh run and verify Isaac

```bash
cd "$(git rev-parse --show-toplevel)"
set -o pipefail
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
isaac_python=${ISAAC_PYTHON:-/opt/isaac-sim/6.0.1/python.sh}
torch_bundle="$(dirname "$isaac_python")/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"
runs_root="$PWD/training-runs"
mkdir -p "$runs_root"
run_dir=$(mktemp -d "$runs_root/meng-ppo-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Run directory: %s\n' "$run_dir"
"$isaac_python" -m pip install --target "$run_dir/deps" --no-deps \
  -r Code/robot_control/examples/ppo_1024/requirements.txt
export PYTHONPATH="$PWD/Code/robot_control:$run_dir/deps:$torch_bundle"
git rev-parse HEAD > "$run_dir/git-revision.txt"
git status --porcelain=v1 --untracked-files=all > "$run_dir/git-status.txt"
cp Code/robot_control/drl_baseline/hospital_scenarios.json "$run_dir/scenarios.json"
nvidia-smi
"$isaac_python" -m drl_baseline.train verify \
  --portable-root "$run_dir/kit-verify" 2>&1 | tee "$run_dir/verify.log"
```

### 2. Check the populated hospital

The preceding command checks the static hospital. Prepare the [ROS environment](../examples/ros_odom_1024/README.md#prepare-the-ros-environment) with `work="$run_dir"` in this shell. Now check the moving pedestrians, scan returns, repeatable reset and diagnostic routes. This only tests the simulator. The formal tour needs the separate checks in step 3.

```bash
"$isaac_python" -m drl_baseline.train verify-meng --pose-source ros-odom --gpu 0 --portable-root "$run_dir/kit-populated"
```

The following optional `audit` command uses the older direct-goal controller and `hospital_scenarios.json`. Its result cannot qualify a frozen sequential tour.

```bash
"$isaac_python" -m drl_baseline.train audit \
  --scenarios "$run_dir/scenarios.json" --seed 4 --portable-root "$run_dir/kit-audit" --output "$run_dir/audit" \
  2>&1 | tee "$run_dir/audit.log"
cat "$run_dir/audit/summary.json"
```

### 3. Freeze and verify a sequential tour

Use the [simulator checks](../examples/ppo_1024/README.md#simulator-checks) first. For formal experiments, generate the asset checksums with `pin-assets`, create separate validation and test tours with `freeze-tour` and freeze walking paths with `drl_baseline.qualify_geometry freeze-walks`. Use `--exclude-tour` to keep endpoint pairs separate. Run `evaluate-sequential` twice in separate processes and compare them with `qualify-replay`.

The current protocol allows 120 s per target. For a new run on the original validation geometry, use `drl_baseline.qualify_geometry extend-validation` with the [archived panel](../examples/thesis_4_4_4/data/A.json.gz). For an existing 60 s formal test split, use `extend-test`. Both commands take the same arguments as `freeze-walks`. They append walking paths without driving the robot. Save to a new file, then qualify the new validation manifest with fresh replay runs.

The versioned JSON manifest fixes the target order, route polylines, robot
pose and four crowd starts. Formal compressed manifests also contain
3,000 s of exact future paths per round. The asset lock verifies USD
dependency bytes and the manifest separately checks the crowd YAML. Both
formal endpoint splits exclude corresponding training starts and goals.

At the start of each round, the robot collects five scans during the 30 static-crowd settling ticks. A manifest that specifies a single reset scan is incompatible with this protocol. Success advances at the actual robot pose with the same crowd,
clock and LiDAR history. Collision, clearance or timeout ends that round.
Only an explicit `InfrastructureFault` permits up to two retries of the same round. The live backend currently propagates ordinary errors and stops. The retry path is tested with a simulated fault. A completed run
reports coverage over 100 scheduled targets, failures over attempted
targets and arithmetic means of time, planar distance and speed over
successful segments. Contact and clearance are independent flags.

Report contact, clearance-only stops and timeouts as distinct endings. A contact can also set the clearance flag. For the planned four-seed comparison, aggregate the per-policy results using the mean and sample standard deviation. Give the number of policies with successful legs contributing to travel metrics. Simulated segment duration does not measure inference latency.

### 4. Train and evaluate

The populated training and validation commands now default to `--pose-source ros-odom`. Keep that source for both scripted replay processes and checkpoint evaluation. The formal training CLI requires a clean Git revision. For formal scoring, record the evaluator revision and verify the receipt against that exact package. The formal Meng command requires 512,000 actions per seed. The 51,200-action periodic saves occur during rollout collection, before the corresponding update. Use the final post-update model and its training record for formal evaluation. A short demonstration checkpoint cannot be used for formal inference. Keep its sample route separate from the held-out comparison. See [training](train.py) and [checkpoint verification](provenance.py).

The CLI records effective production parameters and requires a linked
checkpoint record at formal inference. Existing v1 receipts are preserved
as engineering evidence. Same-hospital tours must match an excluded training
geometry; test access needs `--final-test`. Use `aggregate-seeds` to combine
four policy summaries. The historical panel A receipt applies to the package that produced it. Source comments change the package hashes too. Obtain a fresh pair of matching scripted runs for each changed package and condition.

Before formal use, compare the training and evaluation pose sources, the recorded architecture, GAE λ, clip range and snapshot schedule with Fig. 4.3, Table 4.5 and the [training protocol](WALKTHROUGH.md#6-what-ppo-learns-and-what-gets-saved). Also compare the action journal with the row count and SHA-256 stored in `checkpoint-record.json`. The current verifier checks the recorded action metadata without reopening that file. A compatible replay receipt checks the evaluator against the scripted runs. It does not establish that the policy trained with the same guidance.
