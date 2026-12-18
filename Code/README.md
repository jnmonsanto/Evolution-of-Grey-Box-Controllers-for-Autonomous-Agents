# Hospital navigation with TurtleBot 4

## Choose a workflow

| Goal | Command after [shared setup](#shared-setup) | What happens |
| --- | --- | --- |
| [Train PPO for 1,024 actions](#train-ppo-for-1024-actions) | `run.py` | Two PPO updates, checkpoint save and reload, then one validation route with 34 moving pedestrians |
| [Check the simulator without learning](#simulator-checks-without-learning) | `verify` or `verify-meng` | Inspect the scene, sensors and episode endings without updating weights or saving a policy |

## Shared setup

Start in Bash at the repository root (the directory containing `Code/`). From inside `Code/`, run `cd "$(git rev-parse --show-toplevel)"` first. Use Linux with a supported NVIDIA GPU, Isaac Sim 6.0.1 and access to the [hospital assets](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md). Complete [Isaac setup](robot_control/examples/ppo_1024/README.md#set-up) and set `ISAAC_PYTHON` to your installation’s `python.sh` if needed. Neither workflow requires ROS 2 or a previous checkpoint.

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

Look for `PPO_EXAMPLE_COMPLETE`. Under `$work/run`, inspect `updates.json` for weight changes, `summary.json` for reload and route outcomes, and `validation.jsonl` for individual actions. [Read the results](robot_control/examples/ppo_1024/README.md#read-the-results) before interpreting a completed run as navigation success.

## Simulator checks without learning

These optional commands exercise the test room and hospital independently. Despite the module name `drl_baseline.train`, neither command starts PPO or writes a checkpoint.

```bash
"$isaac_python" -m drl_baseline.train verify --test-room --gpu 0 --portable-root "$work/room"
"$isaac_python" -m drl_baseline.train verify-meng --gpu 0 --portable-root "$work/hospital"
```

See [additional route, contact and timeout checks](robot_control/examples/ppo_1024/README.md#simulator-checks) or the [full training protocol](robot_control/drl_baseline/README.md#full-meng-based-hospital-run).

## Other workflows

| Goal | Start here |
| --- | --- |
| Inspect the robot, scene and external Isaac dependencies | [TurtleBot 4 assets](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) |
| Drive the robot or record data over ROS 2 | [Robot control](robot_control/README.md) and [TurtleBot 4 tools](robot_control/turtlebot4/README.md) |
| Understand the encoder, actor, critic and formal evaluation | [Meng baseline](robot_control/drl_baseline/README.md) |

## What the policy sees

Wheel encoders and the simulated IMU estimate motion along the route. The next sub-goal is up to 0.5 m ahead. The controller receives that relative target and an 80 × 80 grid built from up to five 10 Hz LiDAR scans. Simulator ground truth supplies rewards and evaluation measurements. RGB-D is reserved for a later experiment.

## Earlier platforms and sources

The [PharmaRobot tree](Isaac/pharmarobot-main/README.md) includes the original simulator resources, ROS packages and TurtleBot 3 examples. The [Jackal controls](robot_control/jackal/README.md) and [earlier learning harness](robot_control/jackal/drl_baseline/README.md) are separate from the current baseline. Retain the component licenses and attribution.
