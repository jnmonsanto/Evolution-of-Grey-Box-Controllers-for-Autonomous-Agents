# Evolution of Grey-Box Controllers for Autonomous Agents

José Nuno Monsanto · Mestrado em Engenharia Informática · Universidade de Coimbra

This repository contains the simulation scenes, robot controllers and tests for a study of grey-box navigation. The current TurtleBot 4 baseline adapts Meng’s PPO architecture. It combines five 10 Hz LiDAR scans in an 80 × 80 grid and uses wheel encoders and an IMU to express the next sub-goal in the robot frame. The planned study will add RGB-D and compare the learned controller with evolved trees that reuse the perception network.

## Run the short experiment

[Train PPO for 1,024 actions and validate the saved policy](Code/robot_control/examples/ppo_1024/README.md). The example creates the training routes and a separate evaluation case, checks changes in both policy heads, saves the checkpoint and verifies 16 predictions after reload. The reloaded policy drives one route with 34 moving pedestrians. The example uses Isaac Sim 6.0.1 and runs without a previous checkpoint or recorded experiment files.

## Getting started

Clone the repository into a directory named `Dissertação` if you want to use the example paths in the guides. Run commands from the repository root unless a guide specifies a different directory.

```bash
git clone https://github.com/jnmonsanto/Evolution-of-Grey-Box-Controllers-for-Autonomous-Agents.git "$HOME/Dissertação"
cd "$HOME/Dissertação"
```

| Task | Start here |
| --- | --- |
| Review the project structure | [Code index](Code/README.md) |
| Open the hospital scene in Isaac Sim 6.0.1 | [TurtleBot 4 model, sources and dependencies](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) |
| Check ROS 2 topics and controls | [Interactive setup](Code/robot_control/turtlebot4/README.md) |
| Check sensors and timing without training | [Simulator checks](Code/robot_control/examples/ppo_1024/README.md#simulator-checks) |
| Inspect observations, PPO and checkpoint handling | [Baseline guide](Code/robot_control/drl_baseline/README.md) |
| Explore the imported simulator and earlier Jackal work | [PharmaRobot](Code/Isaac/pharmarobot-main/README.md) |

With the [baseline dependencies](Code/robot_control/drl_baseline/README.md) installed in your Python environment, run the unit tests from the root.

```bash
PYTHONPATH="$PWD/Code/robot_control" python3 -m unittest discover -s Code/robot_control/drl_baseline/tests
```

## Scope and attribution

The short PPO run checked weight updates, saving, reloading and inference. It reached no validation targets. Scripted checks exercise the simulator and sensors separately.

The example reproduces the training procedure on a sample route. Exact replay of the dissertation trials would also need their original inputs and checkpoint. Isaac Sim and external NVIDIA assets are separate dependencies.

The imported PharmaRobot tree includes ROS, Nav2 and simulator resources. Retain the component licenses and attribution distributed with those sources. The [robot model guide](Code/Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md#model-provenance) identifies the TurtleBot 4 and Create 3 sources and describes the conversion.
