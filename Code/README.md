# Hospital navigation with TurtleBot 4

[Run the 1,024-action PPO example](robot_control/examples/ppo_1024/README.md) to train the adapted Meng policy, reload the saved checkpoint and test it on a separate route with 34 moving pedestrians. The example uses the hospital scene and robot model in this tree. It creates all run inputs from seeds and writes its results to a new directory.

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Check sensors and timing without learning | [Headless simulator checks](robot_control/examples/ppo_1024/README.md#simulator-checks) |
| Inspect the robot, scene and external Isaac dependencies | [TurtleBot 4 assets](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) |
| Drive the robot or record data over ROS 2 | [Robot control](robot_control/README.md) and [TurtleBot 4 tools](robot_control/turtlebot4/README.md) |
| Understand the encoder, actor, critic and formal evaluation | [Meng baseline](robot_control/drl_baseline/README.md) |

## What the policy sees

Wheel encoders and the simulated IMU estimate motion along the route. The next sub-goal is up to 0.5 m ahead. The controller receives that relative target and an 80 × 80 grid built from up to five 10 Hz LiDAR scans. Simulator ground truth supplies rewards and evaluation measurements. RGB-D is reserved for a later experiment.

## Earlier platforms and sources

The [PharmaRobot tree](Isaac/pharmarobot-main/README.md) includes the original simulator resources, ROS packages and TurtleBot 3 examples. The [Jackal controls](robot_control/jackal/README.md) and [earlier learning harness](robot_control/jackal/drl_baseline/README.md) are separate from the current baseline. Retain the component licenses and attribution.
