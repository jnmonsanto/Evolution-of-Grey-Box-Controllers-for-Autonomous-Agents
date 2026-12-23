# Historical Jackal DRL baseline runbook

**Scope.** These historical Jackal commands use a separate controller and sensor setup. The [TurtleBot 4 PPO baseline](../../drl_baseline/README.md) reads a 10 Hz horizontal PhysX sweep directly in Isaac Sim and follows waypoints using the simulated robot’s `/turtlebot4/odom` messages. Isaac supplies the independent scoring pose.

[Code overview](../../../README.md) · [Jackal control guide](../README.md) · Code status and run evidence

This is the preliminary Isaac/Jackal adaptation of [Meng et al. (2025)](https://doi.org/10.1007/s44443-025-00357-z).
The synthetic PPO run verified training and checkpoint reload. A supervised
Isaac episode exercised ROS timing and bounded motion. The loaded turns
produced weak chassis yaw, around 0.1° per pulse. The four-wheel audit
observed both wheel collider types contacting the floor. Using the cylinder-only
test copy improved rear-right tracking, while stationary solver variations left
roughly 90% of floor impulse on the front-left/rear-right diagonal. These are
historical measurements. Isaac PPO training and controlled loaded-turn follow-up
ended with the platform transition. TurtleBot 4 integration is tracked in the
experiment plan.

## Tools and prerequisites

The executable package and requirements live in
this directory.
Keep the package together so its relative imports work. Start shell examples
from the repository root unless a step explicitly continues in a previously
configured terminal. Use Bash for the pipelines and shell snippets.

| File | Role and runtime |
| --- | --- |
| [`observations.py`](observations.py) | Shared scan raster and goal encoding. Used by the smoke environment and ROS probe. |
| [`policy.py`](policy.py) | PyTorch CNN and attention feature extractor for SB3. |
| [`smoke_env.py`](smoke_env.py) | Seeded Gymnasium test world for PPO plumbing. |
| [`train.py`](train.py) | Synthetic PPO entry point. Run as a module with NumPy, PyTorch and Stable-Baselines3 installed. |
| [`probe_ros.py`](probe_ros.py) | Read-only scan/odometry inspection. Uses Jazzy system Python and NumPy. |
| [`supervised_episode.py`](supervised_episode.py) | Jazzy CLI for stationary collection or bounded motion, timed against the Isaac clock. |
| [`requirements.txt`](requirements.txt) | Dependencies for the separate synthetic PPO environment. |

Live workflows were developed with Isaac Sim 6.0.1 and ROS 2 Jazzy. Use the same
ROS domain in Isaac and each ROS terminal. Load the corrected hospital Jackal
scene and confirm the bridge and topics using the [control guide](../README.md).
Keep the synthetic PPO environment separate from system ROS Python.

## Run the PPO smoke job

From the repository root with a Python environment containing CPU or GPU PyTorch and the other dependencies:

```bash
python3 -m venv /tmp/dissertation-jackal-ppo
source /tmp/dissertation-jackal-ppo/bin/activate
python -m pip install -r Code/robot_control/jackal/drl_baseline/requirements.txt
cd Code/robot_control/jackal
python -m drl_baseline.train --steps 64 --rollout 64 --batch-size 32 --epochs 1 \
    --seed 0 --output "$(mktemp -d /tmp/meng-smoke.XXXXXX)/run"
```

Use a new output directory for each run. The script saves the policy ZIP, episode monitor CSV and run settings. PPO rounds the requested number of steps up to a full rollout. For an episode CSV with completed episodes on a typical run, use the default 512 steps. This deterministic-seed test world is a square room with a static circular obstacle and ideal planar rays. Use it to verify training plumbing, not to evaluate hospital navigation performance.

## Inspect Isaac's observation streams

With the existing Isaac scene playing, use a separate terminal with system Python and ROS 2 Jazzy sourced. See the operating guide.

```bash
source /opt/ros/jazzy/setup.bash
cd Code/robot_control/jackal
/usr/bin/python3 -m drl_baseline.probe_ros --seconds 10
```

The probe subscribes to `/laser_scan` and `/odom`. It prints frame labels, scan interval, history coverage and the latest scan's nearest odometry timestamp difference. It computes an example raster in the scan coordinates. A short history or a scan/odometry skew needs investigation before use as a training input. The probe publishes no motion commands. For policy input, independently verify the scan-to-base extrinsics and odometry timestamps.

## Implemented choices and remaining fidelity work

| Component | First implementation |
| --- | --- |
| LiDAR | At most ten scans within 0.5 s. Project finite valid returns to a single 80×80 grid with 0.125 m cells, age ranks in (0, 1], newest hit wins. Missing history starts empty. Grid scale and overwrite rule are adaptation choices. Points stay in their respective scan-time base frames. |
| Goal and actions | One robot-relative waypoint, scaled by 5 m and clipped. Normalized continuous actions map to [0, 0.5] m/s and [-2, 2] rad/s. Synthetic pose supports waypoint conversion. |
| Encoder | 32/64-channel CNN, a compact mobile inverted residual block and CBAM/EMA, then a pooled embedding concatenated with the goal. Layer sizes, strides, pooling and SB3 policy/value heads are local choices. |
| Rewards and endings | Use the published progress scale, clearance and turning penalties, and goal/collision thresholds as starting points. The smoke environment uses nearest ray distance as its collision proxy, a 200-step limit and omits adaptive heading reward. |
| PPO | Defaults use Table 1's batch 128, rollout 512, ten epochs, gamma 0.99, learning rate 0.001, entropy coefficient 0 and value coefficient 0.5. The paper prose gives batch 512. Other PPO settings use SB3 defaults. |

A learned Isaac policy would require a reproducible scenario/reset interface, simulator-time action stepping, synchronized observations, contact and episode reporting, and a simulator-side command timeout. These are acceptance conditions for the TurtleBot 4 work. The probe and synthetic backend publish no Jackal motion commands.

## First supervised Isaac episode

1. Use the existing hospital Jackal scene with Replicator export off. Stop and restart the simulation to return to the intended initial pose. Check the pose visually, let the chassis settle in Play, and confirm there is clear space around the robot. This is a manual reset. Launch a fresh script process after each reset.
2. Keep Isaac visible and stop any other velocity-command scripts or teleoperation. Use a separate terminal on the same ROS domain. From the repository root:

   ```bash
   source /opt/ros/jazzy/setup.bash
   cd Code/robot_control/jackal
   /usr/bin/python3 -m drl_baseline.supervised_episode --move | tee /tmp/meng-episode.json
   ```

   Omit `--move` for a stationary collection using the same time windows. With motion enabled, the script sends one second forward at 0.10 m/s and one second each turning left and right at 0.30 rad/s, with zero-command settling windows. Phase durations use Isaac /clock. By default, a one-second wall-clock gap in clock, scan or odometry advancement aborts the episode. A separate 15-second wall deadline bounds each phase. The abort attempts a zero command. The report includes elapsed simulation time, elapsed wall time, and completion for every started phase. If movement is unexpected, press Ctrl+C and stop or pause Isaac if needed. The final zero command is best effort and depends on delivery to a running simulator.

3. Check `timing_pass`, `faults` and the per-phase reports. Every unique scan should have an odometry sample within the provisional 25 ms tolerance, and both streams should produce multiple unique timestamps in each phase. Compare forward displacement, left/right yaw changes, and final velocity to what you saw in Isaac. The timing verdict does not judge motion or validate scan geometry. For geometry, compare a known obstacle's direction and distance in the scan with the Jackal pose and sensor mount in Isaac. Repeat from the same starting pose to check reset repeatability.

The script uses header timestamps, with nearest-neighbor matching across phase boundaries, and aborts if timestamps reverse, stop advancing, frame labels differ or velocity endpoint discovery changes. Exit 0 means timing passed, 1 means coverage or skew failed, 2 means a preflight/runtime fault, and 130 means Ctrl+C. With Bash, use `set -o pipefail` before the command if you want the pipeline to return the script's exit code.

## Record and compare the yaw diagnostic

Use the same host and ROS domain for Isaac, the recorder and the episode. Start from a manual reset in Play, with Replicator export off and clear space for the Jackal. Stop other velocity-command publishers.

1. In a terminal at the repository root, start a fresh ROS bag with wall-clock reception timestamps.

   ```bash
   source /opt/ros/jazzy/setup.bash
   run_dir=$(mktemp -d /tmp/meng-yaw-bag.XXXXXX)
   ros2 bag record --node-name rosbag2_recorder -o "$run_dir/rosbag" \
     --topics /clock /cmd_vel /odom /laser_scan
   ```

2. With Isaac playing, run this in its Script Editor. Substitute the absolute path to your repository. Wait for **Yaw trace physics backend: physx** and **Yaw trace active**, then copy the new trace path.

   ```python
   from pathlib import Path
   import runpy
   from tempfile import mkdtemp

   repo = Path("/absolute/path/to/Dissertação")
   trace = runpy.run_path(str(repo / "Code/robot_control/jackal/audit/trace_yaw.py"))
   trace_path = Path(mkdtemp(prefix="meng-yaw-trace-", dir="/tmp")) / "trace.jsonl"
   yaw_trace_task = trace["start"](str(trace_path), wall_seconds=120)
   ```

3. Immediately run the [supervised episode](#first-supervised-isaac-episode) in the second terminal. Keep Isaac in Play until it exits. Finalize the bag with Ctrl+C in the recorder terminal. Once Isaac prints **Yaw trace saved**, run the following in that same terminal.

   ```bash
   ros2 bag info "$run_dir/rosbag"
   read -r -p 'Paste the Isaac trace path: ' trace_path
   set -o pipefail
   /usr/bin/python3 Code/robot_control/jackal/audit/compare_yaw.py "$trace_path" "$run_dir/rosbag" \
     | tee "$run_dir/yaw-comparison.json"
   ```

Check that all four bag topics have messages and that both episode turn phases completed. Compare wheel targets and measured speeds by joint name. The analyzer reports yaw deltas in PhysX and ROS odometry and their wall-time endpoint skew. If both physics backends fail, graph capture can still run, and measured wheel speed and chassis yaw appear as null. The 15 November comparison showed that ROS commands reached both axles and PhysX agreed with ROS odometry on weak chassis yaw. The rear-right wheel had the largest tracking discrepancy.

## Compare the rear wheel drives and contacts

Use the local hospital scene with Replicator export off. Click Stop and stop other velocity publishers. In Isaac's Script Editor, replace the example checkout path and run:

```python
import runpy
from pathlib import Path

repo = Path("/absolute/path/to/Dissertação")
diagnostic = runpy.run_path(str(repo / "Code/robot_control/jackal/audit/compare_rear_wheels.py"))
diagnostic["prepare_contacts"]()
```

This enables PhysX reports for all four wheel bodies in the current session layer, which is discarded when the scene is reopened. Press Play, let the robot settle on the floor, and run this second block in the same Script Editor:

```python
from tempfile import mkdtemp

wheel_run_dir = mkdtemp(prefix="meng-four-wheel-floor-", dir="/tmp")
wheel_task = diagnostic["start"](wheel_run_dir, wall_seconds=120)
```

Wait for **Wheel contact ready** for all four wheels and **Four-wheel diagnostic active**, then run the [supervised episode](#first-supervised-isaac-episode) from a ROS terminal. If either side reports unavailable, send the error before running motion. After the episode exits, pause Isaac or let the capture expire. Once **Four-wheel diagnostic saved** appears, inspect these files in the printed directory:

- `wheel-setup.json` records joint endpoints, axes in each local body frame, angular drive settings, and collision shapes and materials.
- `wheel-samples.jsonl` records graph targets, PhysX DOF targets and velocities in rad/s, and per-wheel contact point counts, summed normal impulses and counterpart actor paths where available. Floor-only counts and impulse sums use the known hospital ground actor. PhysX contact events identify each wheel collider that reported floor contact between samples.
- `wheel-summary.json` reports medians from the latter half of each commanded turn direction. Use one left/right episode per capture. A null value indicates an unavailable reading. An empty reported collider list means no matching shape event was captured. Read errors are listed separately. Contacts may be against any object, and a zero sample alone cannot establish lack of ground contact.

The capture reads runtime state. Only the preparation step authors contact settings in the session layer. The supervised episode publishes the bounded movement pulses.

### Measure cylinder heights and loading at rest

Use the same floor scene and `prepare_contacts()` step above. For comparison
with the cylinder-only turn run, keep the four visual-mesh collision overrides
active on the disposable copy. After Play and settling, leave velocity
publishers stopped and run this in the same Script Editor:

```python
from tempfile import mkdtemp

rest_run_dir = mkdtemp(prefix="meng-four-wheel-rest-", dir="/tmp")
rest_task = diagnostic["start_rest"](rest_run_dir, wall_seconds=8)
```

Leave Isaac playing until **Four-wheel diagnostic saved**. No ROS command is
needed. The same three files record the selected cylinder paths, per-sample
height and contact data, and an eight-wall-second stationary summary. Heights
use live PhysX link poses and USD cylinder geometry. The summary records
world Z, vertical extent, offsets above the lowest wheel and a floor gap when
the level floor plane can be resolved in USD. Load shares compare reported
floor-normal impulses within the same stationary samples. Review
`stationary_samples`, `paired_loaded_samples` and `read_errors` before using
the medians. A missing floor datum leaves absolute floor gaps null. No usable
positive four-wheel impulse total leaves load shares null.

The stationary capture includes the runtime mass and local center of mass of
each articulation link, the combined world center of mass, and the measured
world floor-contact centroid of each wheel. The floor impulse center weights
each measured point by its normal impulse. The horizontal difference from
the center of mass is computed per sample before summarizing. This compares
the resultant location, while the four individual load shares describe how
the contact solver distributed the load.

## Current dissertation experiment

This directory documents its original platform or component. The current dissertation baseline uses the TurtleBot 4 hospital and has its own headless experiment setup. [Current experiment and verification](../../drl_baseline/README.md)
