# Evolution of Grey-Box Controllers for Autonomous Agents

José Nuno Monsanto · Mestrado em Engenharia Informática · Universidade de Coimbra

This repository contains the simulation scenes, robot controllers and tests for a study of grey-box navigation. The current TurtleBot 4 baseline adapts Meng’s PPO architecture. It combines five 10 Hz LiDAR scans in an 80 × 80 grid and uses wheel encoders and an IMU to express the next sub-goal in the robot frame. The planned study will add RGB-D and compare the learned controller with evolved trees that reuse the perception network.

## Choose a workflow

| Goal | Command after [shared setup](#shared-setup) | What happens |
| --- | --- | --- |
| [Train PPO for 1,024 actions](#train-ppo-for-1024-actions) | `run.py` | Two PPO updates, checkpoint save and reload, then one validation route with 34 moving pedestrians |
| [Check the simulator without learning](#simulator-checks-without-learning) | `verify` or `verify-meng` | Inspect the scene, sensors and episode endings without updating weights or saving a policy |

## Clone the repository

Clone the repository into a directory named `Dissertação` if you want to use the example paths in the guides. Run commands from the repository root unless a guide specifies a different directory.

```bash
git clone https://github.com/jnmonsanto/Evolution-of-Grey-Box-Controllers-for-Autonomous-Agents.git "$HOME/Dissertação"
cd "$HOME/Dissertação"
```

## Shared setup

Start in Bash at the repository root (the directory containing `Code/`). From inside `Code/`, run `cd "$(git rev-parse --show-toplevel)"` first. Use Linux with a supported NVIDIA GPU, Isaac Sim 6.0.1 and access to the [hospital assets](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md). Complete [Isaac setup](Code/robot_control/examples/ppo_1024/README.md#set-up) and set `ISAAC_PYTHON` to your installation’s `python.sh` if needed. Neither workflow requires ROS 2 or a previous checkpoint.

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

Keep this shell open and choose either workflow below. GPU 0 runs the simulator. Change `--gpu 0` if needed. Repeat setup for a fresh output directory on subsequent runs.

## Train PPO for 1,024 actions

Run this block for **learning**. The launcher generates the routes and crowd, then trains the adapted Meng policy on the CPU with seed 10. PPO updates the shared encoder, actor and critic after each 512-action rollout.

```bash
"$isaac_python" "$example/run.py" --gpu 0 --output "$work/run" 2>&1 | tee "$work/isaac.log"
cat "$work/run/summary.json"
```

The launcher saves `turtlebot4_ppo.zip`, reloads it and compares 16 deterministic predictions. The reloaded policy then drives a separate route with 34 moving pedestrians without scripted steering. These validation actions are additional to the 1,024 training actions.

Look for `PPO_EXAMPLE_COMPLETE`. Under `$work/run`, inspect `updates.json` for weight changes, `summary.json` for reload and route outcomes, and `validation.jsonl` for individual actions. [Read the results](Code/robot_control/examples/ppo_1024/README.md#read-the-results) before interpreting a completed run as navigation success.

## Simulator checks without learning

These optional commands exercise the test room and hospital independently. Despite the module name `drl_baseline.train`, neither command starts PPO or writes a checkpoint.

```bash
"$isaac_python" -m drl_baseline.train verify --test-room --gpu 0 --portable-root "$work/room"
"$isaac_python" -m drl_baseline.train verify-meng --gpu 0 --portable-root "$work/hospital"
```

See [additional route, contact and timeout checks](Code/robot_control/examples/ppo_1024/README.md#simulator-checks) or the [full training protocol](Code/robot_control/drl_baseline/README.md#full-meng-based-hospital-run).

## Further reading

| Task | Start here |
| --- | --- |
| Review the project structure | [Code index](Code/README.md) |
| Open the hospital scene in Isaac Sim 6.0.1 | [TurtleBot 4 model, sources and dependencies](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) |
| Check ROS 2 topics and controls | [Interactive setup](Code/robot_control/turtlebot4/README.md) |
| Inspect observations, PPO and checkpoint handling | [Baseline guide](Code/robot_control/drl_baseline/README.md) |
| Explore the imported simulator and earlier Jackal work | [PharmaRobot](Code/Isaac/pharmarobot-main/README.md) |

## Optional unit tests

With the [baseline dependencies](Code/robot_control/drl_baseline/README.md) installed in your Python environment, run the unit tests from the root.

```bash
PYTHONPATH="$PWD/Code/robot_control" python3 -m unittest discover -s Code/robot_control/drl_baseline/tests
```

## Scope and attribution

In the sample run, both updates changed the network and all 16 predictions matched after reload. The robot stopped at the clearance threshold after 68 validation actions without contact or arrival. A successful reload alone says little about navigation performance.

The example reproduces the training procedure on a sample route. Exact replay of the dissertation trials would also need their original inputs and checkpoint. Isaac Sim and external NVIDIA assets are separate dependencies.

The imported PharmaRobot tree includes ROS, Nav2 and simulator resources. Retain the component licenses and attribution distributed with those sources. The [robot model guide](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md#model-provenance) identifies the TurtleBot 4 and Create 3 sources and describes the conversion.
