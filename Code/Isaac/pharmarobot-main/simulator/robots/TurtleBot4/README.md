# TurtleBot 4 Standard hospital scene

[Train PPO for 1,024 actions and reload the checkpoint](../../../../../robot_control/examples/ppo_1024/README.md#run-the-experiment) · [Check the simulator without learning](../../../../../robot_control/examples/ppo_1024/README.md#simulator-checks)

## Interpreting a sensor check

The interactive RTX profile and the headless PhysX sweep share a full circle of 360 bins at 10 Hz. The latter samples the active collision shapes from the authored mount 4 cm behind the robot centre. The clearance test measures horizontal distance from the centre. Check both the contact body and the scan before diagnosing a missed object.

In the hospital scale replay, the scan plane at about 21.4 cm intersected the upright above the 11 cm platform. Increasing ray density left the platform below the beams. The lower diagnostic sweep was passive. Keep the authored mount and record changes to collision geometry or the asset lock before comparing runs.

## What the baseline adds at runtime

[IsaacEpisode](../../../../../robot_control/drl_baseline/isaac_episode.py) reads `/turtlebot4/odom` for waypoint guidance and the relative sub-goal during Meng training and validation. Headless PPO activates the same State graph as the interactive scene, aligns its initial frame with the route and checks the timestamp after every six physics ticks. Wheel commands go directly to the joints. Isaac’s reference pose is used for scoring. See [training and validation](../../../../../robot_control/examples/ros_odom_1024/README.md). Only the optional `--pose-source wheel-imu` experiment combines wheel angles with GuidanceIMU on the USD session layer. Inherited links and fixed joints remain in the model as authored. No floor tracker runs in the baseline. The forward RGB-D camera is separate. Interactive odometry reports simulator state. See the [baseline checks](../../../../../robot_control/drl_baseline/README.md).

The Standard robot source and converted model live here. Open the
[standalone hospital scene](../../bringup/TurtleBot4/turtlebot4_hospital.usda)
in Isaac Sim 6.0.1. The scene embeds the robot and sensor profile. Its only external scene reference is the shared Default Hospital environment. The bringup directory contains only the scene. Load the TurtleBot 4
[IRA configuration](../../data_generation/config.yaml) to generate crowds and camera exports. See the [control and recording guide](../../../../../robot_control/turtlebot4/README.md) for generation and bag commands.

## Model provenance

- [TurtleBot 4 description, Jazzy](https://github.com/turtlebot/turtlebot4/tree/7fd29fb420e906f3aca4a904adb54b69b11c7c00/turtlebot4_description) supplies the Standard shell, sensor mounts, and visual meshes. The vendored description and meshes retain their upstream Apache 2.0 license.
- [iRobot Create 3 description, Jazzy](https://github.com/iRobotEducation/create3_sim/tree/6c305843afcfe094bf8eb2a0c6997f531e526b9d/irobot_create_common/irobot_create_description) supplies geometry, joints, and mass/inertia information. The vendored description and meshes retain their upstream BSD license.
- The scene uses an Isaac perspective camera at the OAK-D RGB optical mount and the [NVIDIA rotary 2D RTX asset](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Sensors/NVIDIA/Example_Rotary_2D.usda) at the RPLiDAR mount. For regeneration, the builder reads the RTX asset and embeds the configured 10 Hz, 360-bin, 0.2–12 m profile in the scene. This models the A1M8’s rated maximum and aligns one sweep with six physics steps. The simulated camera and LiDAR settings are approximations and need calibration before sensor-fidelity claims.
- The generated model uses the PhysX variant and relative payloads. Keep the entire model directory together. The Standard variant is the current simulation assumption pending identification of the available physical robot.

## Regenerate

From the repository root, use a Python environment with `xacro` for expansion and the Isaac 6.0.1 Python launcher for import and scene authoring. Name the expanded file `dissertation-tb4.urdf` so Isaac uses the same asset-directory name. Use fresh temporary output paths for conversion and review the resulting files before replacing the saved model.

```bash
sim_dir=Code/Isaac/pharmarobot-main/simulator
tools=Code/robot_control/turtlebot4
work_dir=$(mktemp -d)
python3 "$tools/expand_description.py" "$sim_dir/robots/TurtleBot4/source" "$work_dir/dissertation-tb4.urdf"
/opt/isaac-sim/6.0.1/python.sh "$tools/import_model.py" \
  "$work_dir/dissertation-tb4.urdf" "$work_dir/model" --portable-root "$work_dir/kit"
```

The script removes Gazebo plugins and expands package mesh paths for the Isaac importer. The importer uses a floating base with velocity drives on the left and right wheel joints. It aligns the visible Create 3 bumper with its forward collider. After installing the reviewed model into the `robots/TurtleBot4/model/` directory, author a scene beside the existing hospital scene under a fresh name.

```bash
source /opt/ros/jazzy/setup.bash
/opt/isaac-sim/6.0.1/python.sh "$tools/build_hospital.py" \
  --portable-root "$work_dir/kit" \
  --output "$sim_dir/bringup/TurtleBot4/turtlebot4_hospital_rebuild.usda"
```

[Robot control and recording instructions](../../../../../robot_control/README.md) · [Isaac episode and PPO runbook](../../../../../robot_control/drl_baseline/README.md)

## Current dissertation experiment

This directory documents its original platform or component. The current dissertation baseline uses the TurtleBot 4 hospital and has its own headless experiment setup. [Current experiment and verification](../../../../../robot_control/drl_baseline/README.md)
