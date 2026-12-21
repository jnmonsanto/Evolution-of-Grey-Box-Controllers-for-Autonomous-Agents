# Evolution of Grey-Box Controllers for Autonomous Agents

José Nuno Monsanto · Mestrado em Engenharia Informática · Universidade de Coimbra

How far can we explain a robot’s motion by tracing which features an evolved tree tested, which branches it followed and why it chose one command over another? This repository provides the hospital simulation, controllers and tests for studying that question. The current TurtleBot 4 baseline adapts Meng’s PPO architecture. It combines up to five 10 Hz LiDAR scans in an 80 × 80 grid. Native simulated odometry supplies the position and heading for a 0.5 m lookahead. The policy sees only the grid and the robot-relative sub-goal. The planned study will add RGB-D and compare the learned controller with evolved trees that reuse the perception network.

[Read the interim thesis (PDF, 86 pages)](Thesis.pdf) · 21 December 2026

Section 4.6.3 covers scripted simulator checks. Section 4.6.4 reports the [recorded 1,024-action PPO experiment](Code/robot_control/examples/thesis_4_4_4/README.md), including repeated training and validation after reload. Section 4.6.5 compares two obstacles below the scan plane. This review draft precedes full training. Section 5.2 describes how the planned study will examine the rules behind individual choices and compare navigation performance on matched routes.

## Choose a workflow

| Goal | Command after [shared setup](#shared-setup) | What happens |
| --- | --- | --- |
| [Reproduce thesis §4.6.4](#reproduce-thesis-464) | `records.py` or `replay.py` | Check the tables, repeat both training updates or validate the saved checkpoint |
| [Train PPO for 1,024 actions](#train-ppo-for-1024-actions) | `run.py` | Two PPO updates, checkpoint save and reload, then one validation route with 34 moving pedestrians |
| [Check the simulator without learning](#simulator-checks-without-learning) | `verify` or `verify-meng` | Inspect the scene, sensors and episode endings without updating weights or saving a policy |

## Clone the repository

Clone the repository into a directory named `Dissertação` if you want to use the example paths in the guides. Run commands from the repository root unless a guide specifies a different directory.

```bash
git clone https://github.com/jnmonsanto/Evolution-of-Grey-Box-Controllers-for-Autonomous-Agents.git "$HOME/Dissertação"
cd "$HOME/Dissertação"
```

## Shared setup

Start in Bash at the repository root (the directory containing `Code/`). From inside `Code/`, run `cd "$(git rev-parse --show-toplevel)"` first. Use Linux with a supported NVIDIA GPU, Isaac Sim 6.0.1 and access to the [hospital assets](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md). Complete [Isaac setup](Code/robot_control/examples/ppo_1024/README.md#set-up) and set `ISAAC_PYTHON` to your installation’s `python.sh` if needed. The repository includes the checkpoint for §4.6.4. All three workflows run without ROS 2.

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

Keep this shell open and choose a workflow below. GPU 0 runs the simulator. Change `--gpu 0` if needed. Repeat setup for a fresh output directory on subsequent runs.

## Reproduce thesis §4.6.4

The [replay package](Code/robot_control/examples/thesis_4_4_4/README.md) contains the 1,024-action checkpoint, three training routes and full pedestrian walks, plus all 25 validation legs and four walking schedules. Run `python3 Code/robot_control/examples/thesis_4_4_4/records.py` from the repository root to verify Tables 4.9–4.11 offline. After shared setup, run each command in its own process. Only the first command learns. The other two load the supplied checkpoint independently.

```bash
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
"$isaac_python" "$replay/replay.py" train --output "$work/recorded-fit"
"$isaac_python" "$replay/replay.py" linked --output "$work/linked"
"$isaac_python" "$replay/replay.py" independent --output "$work/independent"
```

Look for `MATCH`. The training command compares both PPO updates, saved model state and 16 predictions. The four linked rounds stopped before target 1 after 694 actions in total. The 25 separate starts took 2,586 actions, with 24 clearance stops and one side table contact on leg 5. No attempt reached its target. These measurements cover a short implementation check. To train on newly generated inputs, use the example below.

## Train PPO for 1,024 actions

Run this block for **learning**. The baseline uses native simulator odometry by default. Leave the pose flag unset or pass `--pose-source ground-truth`. The launcher generates the routes and crowd, then trains the adapted Meng policy on the CPU with seed 10. PPO updates the shared encoder, actor and critic after each 512-action rollout.

```bash
"$isaac_python" "$example/run.py" --gpu 0 --output "$work/run" 2>&1 | tee "$work/isaac.log"
cat "$work/run/summary.json"
python3 "$example/check_run.py" "$work/run"
```

The launcher saves `turtlebot4_ppo.zip`, reloads it and compares 16 deterministic predictions. The reloaded policy then drives a separate route with 34 moving pedestrians without scripted steering. These validation actions are additional to the 1,024 training actions.

Look for `PPO_EXAMPLE_COMPLETE` and `Verified ground-truth`. The offline check verifies the checkpoint checksum, both recorded updates and the guidance against the chassis pose at every validation step. Under `$work/run`, inspect `updates.json` for weight changes, `summary.json` for reload and route outcomes, and `validation.jsonl` for individual actions. [Read the results](Code/robot_control/examples/ppo_1024/README.md#read-the-results) before interpreting a completed run as navigation success.

## Simulator checks without learning

These optional commands exercise the test room and hospital independently. Despite the module name `drl_baseline.train`, neither command starts PPO or writes a checkpoint.

```bash
"$isaac_python" -m drl_baseline.train verify --test-room --gpu 0 --portable-root "$work/room"
"$isaac_python" -m drl_baseline.train verify-meng --gpu 0 --portable-root "$work/hospital"
```

See [additional route, direction, contact and timeout checks](Code/robot_control/examples/ppo_1024/README.md#simulator-checks) or the [full training protocol](Code/robot_control/drl_baseline/README.md#full-meng-based-hospital-run).

## Further reading

| Task | Start here |
| --- | --- |
| Review the project structure | [Code index](Code/README.md) |
| Open the hospital scene in Isaac Sim 6.0.1 | [TurtleBot 4 model, sources and dependencies](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) |
| Check ROS 2 topics and controls | [Interactive setup](Code/robot_control/turtlebot4/README.md) |
| Inspect observations, PPO and checkpoint handling | [Baseline guide](Code/robot_control/drl_baseline/README.md) |
| Explore the imported simulator and earlier Jackal work | [PharmaRobot](Code/Isaac/pharmarobot-main/README.md) |

## Optional unit tests

After shared setup, run the unit tests from the root in the same shell.

```bash
"$isaac_python" -m unittest discover -s Code/robot_control/drl_baseline/tests
```

## Scope and attribution

On a GeForce RTX 4060 Ti with native simulated odometry, both updates changed the encoder, actor and critic. All 16 deterministic predictions matched after reload. The policy drove 428 validation actions with 34 moving pedestrians. It stopped at 0.297 m clearance without physical contact or arrival. The trace matched the chassis position and heading on all 428 steps. Other routes, hardware and crowd paths can give different outcomes.

The example generates one case. The thesis reports a different checkpoint on four linked rounds and 25 separate starts with recorded pedestrian paths. Keep those results separate. For the optional wheel–IMU experiment use a fresh output directory and pass `--pose-source wheel-imu` to both scripts. Isaac Sim and external NVIDIA assets are separate dependencies.

The imported PharmaRobot tree includes ROS, Nav2 and simulator resources. Retain the component licenses and attribution distributed with those sources. The [robot model guide](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md#model-provenance) identifies the TurtleBot 4 and Create 3 sources and describes the conversion.
