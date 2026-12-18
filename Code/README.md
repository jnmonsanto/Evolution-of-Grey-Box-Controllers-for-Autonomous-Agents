# Dissertation simulation and control

## Current navigation baseline · 18 December 2026

Use the [TurtleBot 4 scene](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) with the [interactive tools](robot_control/turtlebot4/README.md) for ROS 2 checks. For scripted checks and PPO use the [direct Isaac backend](robot_control/drl_baseline/README.md). It combines wheel rotation and inertial measurements to traverse waypoints and compute a relative sub-goal up to 0.5 m along the route. PPO receives that target and temporal LiDAR. The planned addition of paired RGB-D keeps this guidance fixed.

The server checks cover the sensors, deadline and repeatability of a screened tour. The 1,024-action PPO check covers learning and checkpoint reload. The short policy reached no validation targets. See the stop analysis and fresh-route measurements before interpreting a collision count.

For the reference run keep the adaptive wheel correction, ±2 rad/s yaw bound, 10 Hz scanner and up to five scans per grid. Steering limits, an extra braking correction and lower scan planes were diagnostic tests. The Jackal directories document a separate platform.

## 3 December 2026 — Audit follow-through

The local baseline now checks checkpoint provenance and whole-round v3 replay receipts.

**TurtleBot 4** is the active platform for the dissertation's navigation experiments. The [TurtleBot 4 model and hospital scene](Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) are used by the interactive ROS tools and the fixed-step Isaac training backend. Current evidence includes live sensor and motion checks plus a 16-step PPO integration run. The TODO records current progress and the experiment plan defines the research sequence.

## Active development

| Guide | What it covers |
| --- | --- |
| [Robot control README](robot_control/README.md) | Entry point for the control scripts, simulator and ROS 2 setup and recording. |
| [TurtleBot 4 scripts](robot_control/turtlebot4/README.md) | Control commands, recording, Replicator Agent configuration and scene regeneration. |
| [TurtleBot 4 DRL baseline](robot_control/drl_baseline/README.md) | Isaac backend verification, PPO smoke checks, the [full Meng PPO tutorial](robot_control/drl_baseline/README.md#full-meng-based-hospital-run), the LiDAR profile and progression from Meng to sensor comparisons. |

## Historical sources and evidence

- [Jackal control archive](robot_control/jackal/README.md) contains the setup, controls, recording, and diagnostic instructions for the preliminary Jackal work.
- [Jackal DRL archive](robot_control/jackal/drl_baseline/README.md) covers the earlier synthetic PPO harness and supervised ROS experiments. Its executable package lives beside that README.
- [Inherited PharmaRobot project](Isaac/pharmarobot-main/) retains the original simulator assets, ROS packages, launch layouts, and TurtleBot 3 examples. The inherited examples are separate from the TurtleBot 4 effort.
- Code status records provenance, historical results, and verification limits.

Synchronize source, configuration, and required assets with the dissertation repository. Simulator installations and machine-specific prerequisites belong in setup records. Keep generated images, ROS bags, environments, and checkpoints in separate storage with retrieval information for results cited in the dissertation.

## Current dissertation experiment

The populated headless experiment uses the current TurtleBot 4 hospital and YAML-configured PhysX pedestrians. See the baseline setup and verification commands below. [Current experiment and verification](robot_control/drl_baseline/README.md)

Screened panel A reproduced the same 509 actions in two independent simulator processes. The short PPO verification used the same package and a separate launcher. The experiment plan explains how the implementation and full-budget protocol follow Meng.
