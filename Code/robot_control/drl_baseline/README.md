# TurtleBot 4 DRL baseline

[Train PPO for 1,024 actions and reload the checkpoint](../examples/ppo_1024/README.md#run-the-experiment) · [Check the simulator without learning](../examples/ppo_1024/README.md#simulator-checks)

After [setup](../examples/ppo_1024/README.md#set-up), `run.py` updates PPO after each of two 512-action rollouts within one training run. The `verify` and `verify-meng` commands only exercise the simulator. The [full protocol](#full-meng-based-hospital-run) has a separate training budget and evaluation inputs.

For populated hospital training, [TrainingPaths](training_paths.py) writes one compressed JSON line per episode in `training-paths.jsonl.gz`. Each includes the robot start and route, initial pedestrian state, speeds, all continuations and actions through the final partial episode. Each action stores the six arrays of pedestrian foot positions in metres as Base64 little-endian float64 (`xyz_f64le`, shape 6 × pedestrians × 3), plus a checksum, policy observation digest, command, chassis pose, reward and ending flags. The completion index `training-paths.json` records timing, pedestrian order, seed, pose source, counts and file hash. Keep both files with the checkpoint and journals. An interrupted recording without the index cannot be used for retraining.

[Repeat the short training example](../examples/ppo_1024/README.md#repeat-training-from-recorded-paths) to check a fresh policy against a recording. Live replay requires exact agreement. The offline walker returns recorded coordinates and allows 1 nm of rounding error when independently integrating the paths. The journal does not contain every physics state or the PPO rollout buffer. The formal training and scoring requirements still apply.

For the [§4.6.4 replay](../examples/thesis_4_4_4/README.md), use `replay.py train` for both updates on the recorded training paths. Use `linked` and `independent` for the published checkpoint and validation panel. The diagnostic runner compares four linked rounds and 25 separate starts with the recorded outcomes and traces. Keep the formal evaluation gates in place for the full study.

## Reading a run

Use the [episode backend](isaac_episode.py) to distinguish the policy observation from the episode ending. Each action holds forward speed in 0–0.5 m/s and yaw rate in ±2 rad/s for six 60 Hz ticks. The policy sees a ranked 80 × 80 grid of up to five 10 Hz scans in the 0.20–12 m range and a relative sub-goal. It receives no privileged pose. The [raster](observations.py) covers a 10 m square with 12.5 cm cells. Store points in each scan’s robot frame without compensating earlier scans for later motion. Ignore points outside the grid. A newer return replaces an older one in the same cell. The first reset scan has rank 1.0. With two scans their ranks are 0.8 and 1.0. Five scans span 0.4 s and use ranks from 0.2 to 1.0 within the 0.5 s window. Empty cells can include obscured objects.

At training time SB3 retains the original Gaussian samples for PPO and clips each component to [−1, 1] for execution. For clipped components `a, b`, forward speed is `0.25 × (1 + a)` m/s and yaw rate is `2 × b` rad/s. A zero first component requests 0.25 m/s. Deterministic validation uses the clipped means. Each decision ends with a fresh scan.

The following fields come from the episode information. Training and evaluation journals retain different subsets. Capture per-step distances and contact bodies separately if needed.

| Record | Interpretation |
|---|---|
| `guidance_xyyaw`, `pose` | Compare horizontal position and wrapped heading separately. In wheel–IMU mode, `fusion` reports the last tick, so a per-tick displacement audit requires the instrumented replay. |
| `clearance_m` | Minimum horizontal distance from the robot centre to a raw hit, before the observation’s near-range filter. A hit at or inside 0.30 m ends the attempt. |
| `collision`, `contact`, `contact_body` | `collision` combines the clearance rule and physical contact. The contact filter accepts impacts with absolute vertical normal component below 0.65. Both flags can be set on one step. Count that ending once as contact. A collision with no contact is a clearance-only ending. Both use the −20 obstacle component. |
| `is_success`, `timeout` | Report arrival and deadline separately. A linked round can leave later targets unattempted. |

For the optional wheel–IMU experiment, read the stop records alongside the turn and braking tests. Rapid changes in sampled commands can cause the filter to overestimate travel during braking. The test that raised the minimum wheel weight to 5% during selected braking intervals reduced median sampled position RMSE from 2.89 to 1.93 cm on 24 matched cases. It left every terminal category unchanged. The optional wheel–IMU filter uses the continuous residual weight below. Neither the braking override, the turn cap, the yaw ramp nor the passive lower sweep runs in the baseline.

## Hospital route clearance and scripted pedestrian avoidance

[Route screening](route_clearance.py) checks complete segments against static PhysX geometry, including the low stair. The 32 cm horizontal envelope and 1.5–44.5 cm height band are simulation choices. Overlapping boxes cover a disc along each segment. For a blocked section, the planner tries smooth offsets, preserves the endpoints and checks the revised route again. The sampler retries if no compliant path is found. The robot and the moving crowd do not count as map obstacles. The original 0.30 m clearance and contact rules stay active.

Screen both training routes and frozen tours. Rebuild or explicitly derive a new manifest for a blocked path. The evaluator refuses blocked frozen paths. It never silently edits a target. See the reproduction guide for the screened 0.5 m validation manifest and results.

For an independent scripted comparison, add `--pose-source wheel-imu --avoid-pedestrians` to `evaluate-sequential --meng` with a validation manifest and no checkpoint. The [controller](avoidance.py) fits moving arcs to measured 10 Hz LiDAR returns, estimates motion in the odometry frame, predicts conflicts and chooses a turn, continued travel or a wait. It assumes the simulator’s 25 cm pedestrian radius. The script sees the measured scan, estimated pose and relative sub-goal. It cannot access pedestrian state or command a lateral translation. Its summaries are labelled `scripted-avoidance` and cannot be submitted for replay qualification.

The target 2 study added a precaution for approaching lateral crossings. A slower 0.1 m/s command is considered when a 0.4 m/s approach could leave little room for a sudden turn. The tracker accepts a new interval velocity immediately if it differs by over 0.45 m/s from the old estimate. Otherwise it keeps the smoothed update. These are simulator choices. Use the fresh crowd checks for reproduction.

Leave the flag off for ordinary scripted qualification. Learned PPO actions, rewards and observations remain unchanged. The two policy inputs are still the five-scan raster and relative sub-goal. Training and final evaluation reject the steering flag. Use the same screened routes when comparing outcomes.

## Following waypoints with native simulated odometry

Native simulated odometry (`--pose-source ground-truth`, the default) reads chassis position and heading directly from Isaac. Waypoints share the simulator frame. The policy sees only the relative sub-goal up to 0.5 m ahead and the 80 × 80 grid of up to five 10 Hz LiDAR scans. The interactive ROS 2 graph publishes chassis motion on `/turtlebot4/odom`. Headless PPO does not subscribe. On hardware, use the Create 3 estimate from `/odom` after aligning the route to the odometry frame. Check drift separately.

## Optional wheel–IMU experiment

Select `--pose-source wheel-imu` to activate this [episode backend](isaac_episode.py) option. The [filter](fused_odometry.py) predicts forward speed from the previous estimate and the IMU. It then uses measured wheel speed to correct the prediction. The encoder weight falls smoothly from 80% to a floor of 0.5% as the readings diverge. At a disagreement of 0.025 m/s the weight is 40.25%. This limits errors when spinning wheels overstate travel during sudden accelerations. It subtracts the component of the scene’s 9.81 m/s² upward specific force along the IMU’s forward axis. The prediction for each turn combines the planar IMU rate (99%) with differential wheel travel (1%).

**Stationary startup.** After settling, the first reset holds the drive stopped with the crowd frozen for 600 intervals. Timing, wheel movement and rotation checks reject invalid windows. A separate noise stream models the measurements used for mean bias removal. Placement and settling repeat before episode time starts. Missing IMU ticks stop the episode.

**Heading correction.** Project the forward axis of the IMU onto the horizontal plane. Use wrapped changes in that heading rather than the body Z component of a turn on a tilted chassis. Isaac 6.0.1 orientation is delayed by one tick, so advance both endpoints with their rate samples. Correct residual heading drift towards the IMU attitude change since settling with a two-second time constant. The same IMU supplies the predictor and correction. The latter uses a separate simulated 0.5° standard deviation measurement error. These are engineering assumptions. Physical transfer depends on the quality and availability of relative orientation estimates on the real base.

The 60 Hz estimator runs six times per 10 Hz LiDAR scan. Each step reports the last tick’s wheel travel, encoder weight, fused travel, turn, heading correction, gyro rate, compensated acceleration and bias estimate in `info["fusion"]`. The cumulative `imu_ticks` counts all intervals since reset.

For Meng routes, [route progress](route_progress.py) uses the [protocol’s](evaluation_manifest.py) **0.5 m** lookahead along the polyline, capped at the final goal. The projection search window remains 2 m. The estimate persists across target changes. Neither target arrival nor a turn reanchors the estimate. The 0.30 m clearance threshold and true final-goal tolerance are unchanged. Use native guidance for the planned RGB-D and GP comparisons.

Run `verify --test-room` with a fresh portable root for each mode. Native guidance reports `fusion: null`, identical forward distances and no filter turn probes. Add `--pose-source wheel-imu` to check six IMU ticks per action and the two 0.4 s turns (error below 0.01 rad). Use this explicit option with `--avoid-pedestrians`, which requires estimated odometry.

## Choosing a pose source

Use `--pose-source wheel-imu` only for a separate drift experiment. The main CLI also accepts `fused` as its alias and `wheel` for encoders alone. Match pose source and package when qualifying replay. Never reuse a wheel–IMU receipt for native guidance.

Use the same pose source for both replay processes and checkpoint evaluation. Check the compatibility record before using a receipt. The thesis’s 1,024-action checkpoint uses native guidance. The earlier drift graphs describe the optional wheel–IMU experiment.

With ROS 2 running, use `python3 -m drl_baseline.probe_ros --odom /turtlebot4/odom --odom-frame turtlebot4_odom --base-frame turtlebot4_base_link --goal-odom 2 1` from Code/robot_control. Substitute the actual topic and frame IDs on hardware. The example uses a target at (2 m, 1 m) in the odometry frame. It prints the latest normalized relative goal and never publishes motion. The existing Isaac ROS odometry topic comes from simulator state. The physical Create 3 fuses multiple sensors. Only the optional simulator filter uses wheel encoders and IMU, with provisional weights.

## Current observation and planned RGB-D experiment

The adapted Meng PPO policy for TurtleBot 4 has exactly two inputs. PhysX ray casts from the simulated sensor mount supply up to five distinct scans over 0.5 s for an 80 × 80 LiDAR raster. The baseline derives the target from the simulated chassis pose. It divides each coordinate by 5 m and clips it to [−1, 1]. The network receives neither absolute pose nor a direct odometry, RGB or depth stream. Interactive ROS 2 topics are separate.

Evaluate the LiDAR-only reference with its relative sub-goal first. Before evolving trees, add RGB-D in a separate PPO experiment on matched routes with the same sub-goal calculation and reward. Test whether RGB-D improves detection and navigation around small obstacles, glass and reflections identified in the Meng review. Improvement remains a hypothesis. Retain the original LiDAR features and relative sub-goal for the primary PPO versus GP comparison.

## 3 December 2026 — Audit follow-through

See the hardening completion record for 47 passing non-training tests at that revision. See the current repeatability checks for the 78 tests, five simulator checks and panel A receipt.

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
legacy static smoke on CPU. For the populated hospital use the [short example](../examples/ppo_1024/README.md).

The room fixture uses the same TurtleBot and a floor and wall for physical contact checks. The hospital check uses the saved scene and fails if its environment collision geometry cannot resolve. Static fixture training reruns its hospital check before collecting a rollout. Run populated verification separately before using the Meng training mode. The integration run saves a checkpoint, reloads it and executes a fresh Isaac step. The short rollout measures integration only. A longer run needs a reviewed scenario set and evaluation protocol.

### Episode and LiDAR contract

- The static fixture resets to the authored TurtleBot pose and a seeded goal offset. The Meng mode uses a seeded NavMesh start and a sequence of local path sub-goals. Both restore wheel state and settle for 30 physics ticks.
- Each action holds a bounded velocity target for six 60 Hz physics ticks. Goal, side contact, or clearance at or below 0.3 m terminate an episode. Clearance uses the nearest non-robot PhysX return in the latest sweep, retained between scans, including hits inside the profile's minimum range. The Meng deadline terminates the task and records `timeout=true`. The legacy static fixture still truncates at its step budget. Ending applies zero wheel targets.
- Both fixtures use a full 360° sweep from the authored mount at 10 Hz, with 360 rays at 1° and bounds of 0.2–12 m. This models the A1M8’s rated maximum. Each action ends with a new scan after six physics ticks at 60 Hz. Check sustained timing and coverage on hardware. PhysX samples collision geometry instantaneously and omits RTX material effects and spinning-scan distortion.
- Heading reward uses the latest scan and the paper's deterministic 60-heading grid. Following Meng's prose, it selects the nearest eligible return in each group of six original beams. Missing returns preserve their beam indices, and a final partial group is included. Eligibility uses valid LiDAR returns within 5 m in the forward half-plane.
- Fixture training retains the older compact encoder for checkpoint compatibility. The Meng mode selects the parallel encoder and PPO heads documented below.

### Run the LiDAR, clearance and heading regressions

From the repository root, use a Python interpreter with NumPy installed.
These unit tests use simulated raycast responses and require no Isaac Sim
process, ROS session or GPU.

```bash
PYTHONPATH="$PWD/Code/robot_control" python3 -m unittest discover \
  -s Code/robot_control/drl_baseline/tests -p test_isaac_episode.py -v
```

The current verification record covers sensor geometry, terminal conditions and paired validation on panel A. The 1,024-action run checks two PPO updates and final reload. Formal comparisons require a compatible receipt for the exact validation condition. The experiment plan distinguishes these checks from the full training budget.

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
| Episodes | Seeded 3–12 m NavMesh routes with PhysX-clear endpoints and monotonic progress with a 0.5 m lookahead, clamped to the final target. The 0.3 m tolerance applies to the final target. Exclude formal endpoint pairs within 0.5 m in either direction. |
| Action and ending | 0–0.5 m/s, yaw ±2 rad/s, 0.1 simulated seconds per action. Allow 600 actions per target. Collision takes priority over arrival and arrival over timeout. Terminate on goal, collision or deadline. On a deadline, apply the −20 goal component, record `timeout=true` and suppress SB3 time-limit bootstrapping. Meng leaves the exact cadence and limit unspecified. |
| LiDAR | Keep Meng’s ranked 80×80 raster and half-second window. Five scans at 10 Hz span 0.4 s. This matches the frame count in Meng Table 6. The paper does not specify the rate for that condition. The full-circle A1M8 model replaces the initial forward-facing Hokuyo approximation. |
| Network | Conv32→Conv64→EMA→4×4 pooling gives 1,024 features. Conv32→two residual MBConv blocks→one CBAM→4×4 pooling→FC256 gives 256. Goal FC64→FC64 gives 64. Project all 1,344 to 256 shared features, then use an actor hidden width of 256 and critic hidden width of 128. Use SB3 Gaussian PPO and recorded local choices for pooling and stride. GroupNorm and a deterministic feature path keep rollout and optimization likelihoods consistent at fixed weights. |
| PPO and rewards | Preserve the four reward terms. Use Table 1's 512,000 steps per seed, rollout 512, batch 128, ten epochs, discount 0.99, entropy 0, value coefficient 0.5 and LR 0.001. Use GAE λ = 0.95 and clipping 0.2. Use 0.0003 beginning with the PPO update at 256,000 actions. The milestone is an Isaac choice. |
| Evaluation | Use four rounds of 25 ordered targets and pair each round across policies. Panel A has two matching scripted server runs. The legacy independent-route runner remains a diagnostic. |

Run populated verification before training. From the repository root, using
the prepared Isaac Python environment and a fresh Kit directory:

```bash
export PYTHONPATH="$PWD/Code/robot_control${PYTHONPATH:+:$PYTHONPATH}"
isaac_python=${ISAAC_PYTHON:-/opt/isaac-sim/6.0.1/python.sh}
"$isaac_python" -m drl_baseline.train verify-meng \
  --gpu 0 --portable-root "$(mktemp -d)"
```

This checks moving crowd count, valid pedestrian scan returns, repeated reset,
seeded route changes and the held-out route count. The short verification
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

### 2. Audit the scenarios

Continue after the verifier prints a successful reset, forward motion, full
scan history and both ending checks. Check the manifest's routes in Isaac with
the direct-goal controller before spending the full training budget.

```bash
"$isaac_python" -m drl_baseline.train audit \
  --scenarios "$run_dir/scenarios.json" --seed 4 --portable-root "$run_dir/kit-audit" --output "$run_dir/audit" \
  2>&1 | tee "$run_dir/audit.log"
cat "$run_dir/audit/summary.json"
```

### 3. Freeze and verify a sequential tour

Use the [simulator checks](../examples/ppo_1024/README.md#simulator-checks) first. For formal experiments, generate the asset checksums with `pin-assets`, create separate validation and test tours with `freeze-tour` and freeze walking paths with `drl_baseline.qualify_geometry freeze-walks`. Use `--exclude-tour` to keep endpoint pairs separate. Run `evaluate-sequential` twice in separate processes and compare them with `qualify-replay`.

The versioned JSON manifest fixes the target order, route polylines, robot
pose and four crowd starts. Formal compressed manifests also contain
1,500 s of exact future paths per round. The asset lock verifies USD
dependency bytes and the manifest separately checks the crowd YAML. Both
formal endpoint splits exclude corresponding training starts and goals.

One round reset applies 30 static-crowd settling ticks and initializes scan
history. Success advances at the actual robot pose with the same crowd,
clock and LiDAR history. Collision, clearance or timeout ends that round.
The journal records invalidated attempts before replay. A completed run
reports coverage over 100 scheduled targets, failures over attempted
targets and arithmetic means of time, planar distance and speed over
successful segments. Contact and clearance are independent flags.

Report contact, clearance-only stops and timeouts as distinct endings. A contact can also set the clearance flag. For the planned four-seed comparison, aggregate the per-policy results using the mean and sample standard deviation. Give the number of policies with successful legs contributing to travel metrics. Simulated segment duration does not measure inference latency.

### 4. Train and evaluate

Start from a clean Git revision for formal scoring. The formal Meng command requires 512,000 actions per seed. The 51,200-action periodic saves occur during rollout collection, before the corresponding update. Use the final post-update model and its training record for formal evaluation. A short demonstration checkpoint cannot be used for formal inference. Keep its sample route separate from the held-out comparison. See [training](train.py) and [checkpoint verification](provenance.py).

The CLI records effective production parameters and requires a linked
checkpoint record at formal inference. Existing v1 receipts are preserved
as engineering evidence. Same-hospital tours must match an excluded training
geometry; test access needs `--final-test`. Use `aggregate-seeds` to combine
four policy summaries. Panel A has a matching scripted receipt. Verify compatibility again for every changed condition.
