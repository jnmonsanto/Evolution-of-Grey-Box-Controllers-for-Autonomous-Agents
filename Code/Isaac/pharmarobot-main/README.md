# PharmaRobot Project

Use the [TurtleBot 4 hospital scene](simulator/robots/TurtleBot4/README.md) for the navigation study. The headless loop screens the swept footprint along planned routes, then uses a 10 Hz horizontal PhysX scan while driving. The scale example illustrates why a low collision shape can still touch the bumper. The ROS 2 point-cloud converters, Nav2 demonstrations and Jackal hardware scripts are separate tools.

## Dissertation use · 18 December 2026

The [Standard hospital scene](simulator/robots/TurtleBot4/README.md) supports interactive ROS 2 and the [direct Isaac baseline](../../robot_control/drl_baseline/README.md). The baseline creates its IMU at runtime and combines its readings with wheel encoder motion. The scene’s ROS odometry reports simulator state. Keep generated views under test_output local. The inherited PharmaRobot components below have separate histories.

[Train PPO for 1,024 actions and reload the checkpoint](../../robot_control/examples/ppo_1024/README.md#run-the-experiment) · [Check the simulator without learning](../../robot_control/examples/ppo_1024/README.md#simulator-checks)

Both workflows launch Isaac directly. Close the interactive scene first to free GPU memory.

The dissertation uses the shared Default Hospital environment from this imported tree. The active [TurtleBot 4 scene and model guide](simulator/robots/TurtleBot4/README.md) covers the embedded robot and LiDAR profile. For control, training and the archived Jackal work, see the [dissertation code index](../../README.md).

```
pharmarobot/
├── .gitignore
├── README.md
├── assets/             <-- Global meshes/media for documentation
├── recordings/         <-- Launch files for recordings 
├── bringup/            <-- Platform-agnostic launch logic
├── description/        <-- Base URDFs & platform-specific macros
│   ├── common/         <-- Shared sensors (LiDAR, Cameras)
│   ├── platform_a/     <-- URDF for MedRobots custom base  
│   └── platform_b/     <-- URDF Jackal 
├── hardware/           <-- Platform-specific drivers/interfaces
│   ├── medrobots_base/ <-- PLC & Motor controllers  
│   └── jackal/         <-- Standard diff-drive plugins 
├── mapping/            <-- SLAM Toolbox/Cartographer configs
├── nav2/               <-- Nav2 param files & behavior trees
├── perception/         <-- AI models & semantic segmentation pipelines 
├── simulator/          <-- Gazebo/Ignition worlds
│   ├── gazebo/         <-- Gazebo-specific worlds (.sdf) and plugins 
│   └── isaac/          <-- Isaac Sim assets (.usd), ActionGraphs, and Python scripts
└── msgs/               <-- Custom msg, srv, action interfaces
```

## Current dissertation experiment

This directory documents its original platform or component. The current dissertation baseline uses the TurtleBot 4 hospital and has its own headless experiment setup. [Current experiment and verification](../../robot_control/drl_baseline/README.md)
