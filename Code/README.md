# Hospital navigation with TurtleBot 4

[Interim thesis · 25 December 2026 · 84 pages](Thesis.pdf)

The study asks how far an evolved tree can explain a robot’s choice of motion when some of its inputs come from a neural network. Section 4.6.4 (printed pp. 56–60, PDF pp. 74–78) reports the short PPO experiment. Section 5.2 describes the planned comparison with genetic programming.

[Follow one decision through the code](robot_control/drl_baseline/WALKTHROUGH.md) to see how scans and a waypoint become a wheel command, a reward and a PPO update.

**Training version.** The 25 December trials and fresh runs both use the nearest eligible return per six beams and the fixed heading grid. The thesis reports symmetric turning costs and a −20 obstacle penalty on physical contact. Fresh runs use [a signed turn cost, progress-limited heading and explicit pedestrian conflict and avoidance terms](robot_control/drl_baseline/WALKTHROUGH.md#5-why-an-action-earned-its-reward). Arrival requires less than 0.30 m. Fresh runs also use a 120 s target limit, mobile dropout and the [direct CBAM projection](robot_control/drl_baseline/WALKTHROUGH.md#3-inside-the-network). To reproduce the earlier procedure, use the [25 December code](https://github.com/jnmonsanto/Evolution-of-Grey-Box-Controllers-for-Autonomous-Agents/tree/52295e20ceceaa4f05082d8922d7704837d9b1cd/Code) with its matching runtime and assets.

For the procedure in [§4.6.4](Thesis.pdf#page=74), follow [ROS odometry training and validation](robot_control/examples/ros_odom_1024/README.md). The robot uses `/turtlebot4/odom` to follow waypoints and form the relative sub-goal. Isaac supplies the true pose for rewards and evaluation.

## Choose a workflow

| Goal | Command after [shared setup](#shared-setup) | What happens |
| --- | --- | --- |
| [Run the ROS procedure](#run-the-ros-experiment) | `measure.py` and `compare.py` | Train with ROS 2 odometry, reload the policy and check four linked rounds and 25 separate starts |
| [Replay the archived direct-pose run](#replay-the-archived-direct-pose-run) | `records.py` or `replay.py` | Inspect the 21 December tables or repeat that checkpoint’s validation |
| [Train PPO for 1,024 actions](#train-ppo-for-1024-actions) | `run.py` | Two PPO updates, checkpoint save and reload, then one validation route with 34 moving pedestrians |
| [Check the simulator without learning](#simulator-checks-without-learning) | `verify` or `verify-meng` | Inspect the scene, sensors and episode endings without updating weights or saving a policy |

To [repeat a new training run](robot_control/examples/ppo_1024/README.md#repeat-training-from-recorded-paths), keep its output and pass `--replay-training` with that directory to a second run. PPO learns again using the saved robot routes and pedestrian paths. Keep each checkpoint with its own pose source, action journal and validation records.

## Shared setup

Start in Bash at the repository root (the directory containing `Code/`). From inside `Code/`, run `cd "$(git rev-parse --show-toplevel)"` first. Use Linux with a supported NVIDIA GPU, Isaac Sim 6.0.1 and access to the [hospital assets](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md). Complete [Isaac setup](robot_control/examples/ppo_1024/README.md#set-up) and set `ISAAC_PYTHON` to your installation’s `python.sh` if needed. The archived replay, single-route example and basic simulator checks work without ROS 2. For §4.6.4, continue with [ROS setup](robot_control/examples/ros_odom_1024/README.md#prepare-the-ros-environment) after the block below.

```bash
set -eo pipefail
example="$PWD/Code/robot_control/examples/ppo_1024"
isaac_python="${ISAAC_PYTHON:-/opt/isaac-sim/6.0.1/python.sh}"
bundle="$(dirname "$isaac_python")/extsDeprecated/omni.isaac.ml_archive/pip_prebundle"
mkdir -p training-runs
work=$(mktemp -d "$PWD/training-runs/ppo-example-XXXXXX")
"$isaac_python" -m pip install --no-deps --target "$work/deps" -r "$example/requirements.txt"
export PYTHONPATH="$PWD/Code/robot_control:$work/deps:$bundle"
"$isaac_python" -c 'import numpy, torch, gymnasium, yaml, stable_baselines3; print(torch.__version__, stable_baselines3.__version__)'
echo "$work"
```

Keep this shell open and choose a workflow below. GPU 0 runs the simulator and fresh PPO training by default. Change `--gpu 0` to select another physical card. Keep GPU indices visible in PCI order. Use separate processes, output directories and ROS domains for concurrent runs. The archived replay retains its original device. Repeat setup for a fresh output directory on subsequent runs.

## Run the ROS experiment

Complete [ROS setup](robot_control/examples/ros_odom_1024/README.md#prepare-the-ros-environment), then use the [measurement commands](robot_control/examples/ros_odom_1024/README.md#repeat-and-inspect). The two reported trials ran in parallel on separate GPUs. Each trained a fresh policy with seed 10 using the same fixed routes and pedestrian paths. Each validation process loads the resulting checkpoint. The supplied direct-pose checkpoint belongs to a separate experiment.

| Reported measurement | Result per trial | PDF |
| --- | --- | --- |
| Training | 1,024 actions, two updates, 607,123 of 609,516 parameters changed overall | [Figure 4.7](Thesis.pdf#page=74) and [Table 4.9](Thesis.pdf#page=75) |
| Linked validation | Four rounds, 822 actions, 96 targets left unattempted | [Table 4.10 and Figure 4.8](Thesis.pdf#page=76) |
| Separate starts | 25 attempts, 3,386 actions. Leg 5 stopped after 23.4 s at 25.1 cm clearance. | [Table 4.11 and Figure 4.9](Thesis.pdf#page=77) · [Figure 4.10](Thesis.pdf#page=78) |

All four linked rounds stopped before the first target. From separate starts the robot reached targets 2 and 3, stopped on clearance 22 times and touched the stairs on leg 6. The first 240 actions occur in both procedures, so report the totals separately. The trials check training, repeatability and reloading. The full performance study remains open.

## Replay the archived direct-pose run

The [replay package](robot_control/examples/thesis_4_4_4/README.md) contains the 1,024-action checkpoint, three training routes and full pedestrian walks, plus all 25 validation legs and four walking schedules. Run `python3 Code/robot_control/examples/thesis_4_4_4/records.py` from the repository root to verify the archived 21 December Tables 4.9–4.11 offline. After shared setup, run each command in its own process. Only the first command learns. The other two load the supplied checkpoint independently.

```bash
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
"$isaac_python" "$replay/replay.py" train --output "$work/recorded-fit"
"$isaac_python" "$replay/replay.py" linked --output "$work/linked"
"$isaac_python" "$replay/replay.py" independent --output "$work/independent"
```

Exact replay prints `MATCH`. The following results concern only the direct-pose archive. A [workstation replay](robot_control/examples/thesis_4_4_4/README.md#3-validate-the-saved-checkpoint-without-learning) changed two separate-start outcomes. Keep each machine’s results separate. The training command compares both PPO updates, saved model state and 16 predictions. The four linked rounds stopped before target 1 after 694 actions in total. The 25 separate starts took 2,586 actions, with 24 clearance stops and one side table contact on leg 5. No attempt reached its target. These measurements cover a short implementation check. To train on newly generated inputs, use the example below.

## Train PPO for 1,024 actions

Run this block for **learning**. This single-route example uses the original direct chassis reading by default. Leave the pose flag unset or pass `--pose-source ground-truth`. The launcher generates the routes and crowd, then trains the adapted Meng policy on the selected GPU with seed 10. PPO updates the shared encoder, actor and critic after each 512-action rollout.

```bash
"$isaac_python" "$example/run.py" --gpu 0 --output "$work/run" 2>&1 | tee "$work/isaac.log"
cat "$work/run/summary.json"
python3 "$example/check_run.py" "$work/run"
```

The launcher saves `turtlebot4_ppo.zip`, reloads it and compares 16 deterministic predictions. The reloaded policy then drives a separate route with 34 moving pedestrians without scripted steering. These validation actions are additional to the 1,024 training actions.

Look for `PPO_EXAMPLE_COMPLETE` and `Verified ground-truth`. The offline check verifies the checkpoint checksum, both recorded updates and the guidance against the chassis pose at every validation step. Under `$work/run`, inspect `updates.json` for weight changes, `summary.json` for reload and route outcomes, and `validation.jsonl` for individual actions. [Read the results](robot_control/examples/ppo_1024/README.md#read-the-results) before interpreting a completed run as navigation success.

## Simulator checks without learning

These optional commands exercise the test room and hospital independently using direct pose. For [the ROS checks](robot_control/examples/ros_odom_1024/README.md#prepare-the-ros-environment), load Jazzy and explicitly pass `--pose-source ros-odom` to both probes. Despite the module name `drl_baseline.train`, neither command starts PPO or writes a checkpoint.

```bash
"$isaac_python" -m drl_baseline.train verify --test-room --gpu 0 --portable-root "$work/room"
"$isaac_python" -m drl_baseline.train verify-meng --gpu 0 --portable-root "$work/hospital"
```

See [additional route, direction, contact and timeout checks](robot_control/examples/ppo_1024/README.md#simulator-checks) or the [full training protocol](robot_control/drl_baseline/README.md#full-meng-based-hospital-run).

## Other workflows

| Goal | Start here |
| --- | --- |
| Inspect the robot, scene and external Isaac dependencies | [TurtleBot 4 assets](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) |
| Drive the robot or record data over ROS 2 | [Robot control](robot_control/README.md) and [TurtleBot 4 tools](robot_control/turtlebot4/README.md) |
| Understand the encoder, actor, critic and formal evaluation | [Meng baseline](robot_control/drl_baseline/README.md) |

## What the policy sees

Meng PPO training and validation use `--pose-source ros-odom` by default. The subscriber reads `/turtlebot4/odom` from the simulated robot’s State graph. It aligns the reported position and heading to the route with the fixed scene transform. The policy receives a relative sub-goal up to 0.5 m along the route from the projection and an 80 × 80 grid of exactly five consecutive 10 Hz LiDAR scans from the first decision onward. Isaac’s true pose supplies rewards and evaluation independently. The simulated publisher derives its measurements from chassis motion. The experiment adds no drift.

The archived direct-pose replay and single-route example keep their direct-pose defaults. Use `--pose-source ground-truth` to reproduce that guidance in the main CLI. Wheel and wheel–IMU guidance are separate experiments. Match the guidance source, package and environment across training, scripted qualification and validation.

In a single-route direct-pose workstation run, all 16 predictions matched after reload. The example stopped at 0.297 m clearance after 428 validation actions without contact or arrival. Guidance matched the chassis pose at every step. This is one generated case. The thesis uses ROS guidance and runs the two validation procedures in separate processes. The [baseline guide](robot_control/drl_baseline/README.md#reading-a-run) explains how to count stops and which checkpoints qualify for formal scoring.

## Earlier platforms and sources

The [PharmaRobot tree](Isaac/pharmarobot-main/README.md) includes the original simulator resources, ROS packages and TurtleBot 3 examples. The [Jackal controls](robot_control/jackal/README.md) and [earlier learning harness](robot_control/jackal/drl_baseline/README.md) are separate from the current baseline. Retain the component licenses and attribution.
