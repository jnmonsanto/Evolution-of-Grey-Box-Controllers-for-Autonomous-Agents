# How a LiDAR scan becomes a TurtleBot 4 command

Read [Chapter 4, pp. 47–53](../../Thesis.pdf#page=65) alongside [Meng et al. (2025), §§3–4](https://doi.org/10.1007/s44443-025-00357-z). The paper supplies the network design and reward terms. The thesis specifies how the TurtleBot 4 uses them in Isaac Sim. The [run guide](README.md) contains the launch instructions.

The [ROS procedure](../examples/ros_odom_1024/README.md) follows the current method. Numbers identified with the 21 December PDF belong to its own checkpoint. For a first reading, follow [one action](isaac_episode.py) from `IsaacEpisode.step` to its return statement. Then read [the policy](policy.py) to see where the two numbers passed to that function came from. Read [the trainer](train.py) last to see how thousands of individual decisions become learning updates.

## 1. Before the first command

[train.main](train.py) selects the experiment and starts Isaac. [IsaacEpisode](isaac_episode.py) creates a temporary layer over the hospital scene. It disables the interactive drive, camera and laser graphs. During PPO training and validation the runner sends commands straight to the wheel joints and queries PhysX for distances. The archived direct-pose experiment also disables the State graph. [The ROS procedure](../examples/ros_odom_1024/README.md) keeps that graph and runs it once per decision, including the settled reset.

Follow [RosOdometry.read](ros_odometry.py) from a physics tick to the policy. At 60 Hz, tick 32 means 0.533333333 s since the simulation clock started. It can coexist with an episode time of zero because the simulator has already settled the chassis. Tick 38 is the first action end. The subscriber waits for the corresponding `/turtlebot4/odom` message and rejects a conflicting clock or frame. Waiting never steps the world. The same tick can serve the end of one leg and the start of the next. A missing measurement stops the run.

[HospitalNavigation.robot_route](hospital_navigation.py) asks the navigation mesh for a connected route. Both the original and the screened route must measure 3–12 m. Training draws new routes online. A held-out leg excludes a training pair if **both** endpoints are less than 0.5 m from their counterparts, in either direction. A common corridor is allowed. [Route screening](route_clearance.py) covers the path with pairs of boxes spanning a 32 cm radius and heights of 1.5–44.5 cm. The sampler can move interior points and check again. A blocked frozen tour is rejected unchanged. The robot can still steer outside that screened area.

[The pedestrian model](hospital_navigation.py) reads positions as points on the walking surface. PhysX needs the centres of 1.7 m capsules, so it adds 0.85 m vertically. Each of the 34 walkers follows its own path at 0.65–1.25 m/s. When a walker reaches a corner halfway through a tick, it uses the remaining distance on the next segment. These bodies do not react to the robot. Meng used social forces in PEDSIM and a TurtleBot 2 in Gazebo (§4.1).

At reset, the simulator places the robot facing the first route segment, resets the wheel state, and advances 30 ticks with the crowd still. It clears the episode clock and old readings, then takes a single scan at time zero.

## 2. What the actor and critic receive

| Dictionary key | Values for one decision | How to read them |
|---|---|---|
| `lidar` | `float32[1, 80, 80]` | One channel. Rows increase towards the left, columns towards the front. Each cell covers 12.5 cm per side. Zero means no retained return in that cell. |
| `goal` | `float32[2]` | Forward and left displacement in the chassis frame, each divided by 5 m and clipped to [−1, 1]. |

**LiDAR history.** [The sweep](isaac_episode.py) casts 360 horizontal rays at one-degree intervals, starting from the authored sensor mount 4 cm behind the centre. The nearest non-robot shape wins each ray. [Projection](observations.py) applies mount translation and rotation before rasterisation. Only returns in the instrument range of 0.2–12 m and inside the 10 m square enter the grid. A valid measurement can still fall outside the square.

Meng §3.1.2 uses ten scans in half a second. Our [simulated profile](meng_lidar.py) takes five at 10 Hz. At time 0.4 s the five scans at 0, 0.1, 0.2, 0.3 and 0.4 s have ranks 0.2, 0.4, 0.6, 0.8 and 1. At time 0.5 s the reset scan drops out. A new hit replaces an older rank in the same cell. Past scans keep their own robot axes, so a change can reflect robot motion, obstacle motion or both. The input cannot identify which pedestrian produced a return.

**Route guidance.** [RouteProgress.update](route_progress.py) projects the position reported on `/turtlebot4/odom`, transformed into the route frame, onto the next 2 m of route, starting at the previous projection. It chooses the nearest point in that interval and cannot move backwards. The sub-goal is 0.5 m **along the path from the projection**, capped at the destination. A robot that strays from the path may be much farther than 0.5 m from its sub-goal. [goal_input](odometry.py) converts that point to the network coordinates.

For example, consider a route going 0.4 m east and then north. At its start the sub-goal lies 0.4 m east and 0.1 m north. A robot facing north receives `[0.02, -0.08]`. The negative second number means the waypoint is to its right. [The numerical tests](tests/test_thesis_contract.py) work through this example and the grid boundaries.

The [scene graph](../turtlebot4/build_hospital.py) reports motion relative to the authored chassis origin. In the hospital the origin is approximately (0.597, −0.259) m with zero yaw. An initial reported (3.548, 0.563) m therefore maps to (4.145, 0.304) m on the route. Resetting the robot does not change this transform. Use the topic pose for both projection and rotation into the robot frame. A separate path projection from the true chassis position supplies the scoring target for the heading reward. The actor has no world pose, route, crowd list, camera image or contact flag in its input. [Wheel integration](odometry.py) and [wheel–IMU fusion](fused_odometry.py) support separate drift experiments. True chassis position still determines arrival and progress in those experiments.

## 3. Inside the network

Use `MengFigure2Features` in [policy.py](policy.py). The similarly named `MengFeatures` belongs to the legacy static fixture. The dimensions below omit the batch axis. See [thesis Fig. 4.3](../../Thesis.pdf#page=66) and Meng Figs. 2–4.

| Path | Operation | Output |
|---|---|---|
| Spatial | Two stride-2 convolutions produce 64 maps of 20 × 20. Efficient multi-scale attention (EMA) combines row, column and local information in eight groups. Average-pool each map to 4 × 4. | 1,024 |
| Mobile | A stride-4 convolution produces 32 maps of 20 × 20. Two residual mobile inverted bottlenecks expand, filter each channel and project back. CBAM weights channels and then locations. Pool to 4 × 4 and project the 512 values. | 256 |
| Sub-goal | Two fully connected layers encode the two coordinates. | 64 |
| Shared | Concatenate in **goal, spatial, mobile** order. Project 1,344 inputs through a rectified linear layer. | 256 |
| Actor | A hidden layer of width 256 feeds two Gaussian means. Two learned log standard deviations are shared across observations. | Two Gaussian means and shared log deviations |
| Critic | A hidden layer of width 128 feeds a single value prediction. | Estimated discounted return |

The prose in Meng §3.2 describes the convolutions before the mobile blocks. Fig. 2 draws separate paths from the raster. The implementation follows that drawing and the parallel paths in thesis Figs. 3.1 and 4.3. The pooling sizes, strides and normalisation are implementation choices. Meng Fig. 3(a) shows dropout. This version omits it and uses GroupNorm in the mobile blocks. At unchanged weights, PPO should assign the same likelihood to a stored action during collection and optimisation, even when its neighbours in the minibatch change. [The likelihood test](tests/test_meng_ppo.py) permutes a batch to check that property. [The checkpoint check](../examples/thesis_4_4_4/heads.py) separately traces gradients from each head through both LiDAR paths, the goal embedding and fusion.

## 4. From a sample to a wheel command

During training Stable-Baselines3 (SB3) retains the original Gaussian sample for its probability calculation. It clips each component to [−1, 1] before calling the environment. During deterministic validation it clips the means. For the two executed components `a` and `b`, the simulator requests

```text
v = 0.25 × (1 + a)                 metres per second
ω = 2 × b                          radians per second
left wheel  = (v − ω × 0.233/2) / 0.03575
right wheel = (v + ω × 0.233/2) / 0.03575
```

The wheel outputs are radians per second. Positive yaw turns left. A straight stop requires `[-1, 0]`. The command `[0, 0]` moves forward at 0.25 m/s. A velocity target need not equal actual motion over the next 0.1 s.

[IsaacEpisode.step](isaac_episode.py) stages pedestrian positions, advances physics, and advances a wheel estimator only in the optional drift modes. ROS guidance samples the native publisher once after the sixth tick. Six ticks at 60 Hz give one decision interval. A side contact can occur on any tick. The next sweep samples clearance at the end of the interval. The returned observation, pose, reward and flags all describe what happened after executing that command.

## 5. Why an action earned its reward

[reward_outcome and heading_reward](isaac_episode.py) implement the four terms in Meng Eqs. 2–10. [Thesis §4.6.1](../../Thesis.pdf#page=68) specifies the operational choices. The heading search affects the reward only. It never replaces a sampled steering command.

| Term | Calculation after the command |
|---|---|
| Goal | 3.2 times the decrease in straight-line distance to the **final target** in metres. Replace this term with +20 on arrival or −20 on timeout. |
| Obstacle | −20 on a side contact or a raw hit within 0.30 m of the chassis centre. Otherwise subtract 0.2 per metre of shortfall below 1.2 m. Include hits below the LiDAR minimum range in this check. |
| Rotation | Subtract 0.2 per rad/s of commanded yaw magnitude above 0.5 rad/s. The cap of 0.5 cannot bind within the permitted ±2 rad/s. |
| Heading | Add `0.6 × (π/6 − absolute deviation)` for the closest feasible heading relative to the limited **sub-goal** bearing. Use the new pose, projection and sweep. |

The clearance distance is measured from the centre to a hit, without subtracting the footprint radius. A physical side impact requires a robot contact whose normal has an absolute vertical component below 0.65. This filters out floor support. An object entirely below the scan plane can produce no LiDAR return, as discussed in [§4.6.3](../../Thesis.pdf#page=71). Physical contact can still end a leg.

**Reading the paper's ambiguities.** The printed condition in Eq. 4 uses a signed yaw rate while the expression uses its magnitude. The thesis applies the threshold in both directions. The text on p. 5 describes the nearest point per six beams, while Algorithm 1 refers to every sixth point. We retain the nearest eligible point in each group of six original slots. A missing beam leaves a hole. Eligible base-frame points lie in the forward half-plane at distance strictly below 5 m.

The paper also mentions random sampling on p. 6. The implementation takes the explicit grid from Eq. 8 and applies Eqs. 6 and 9. Limit the bearing to ±90°, then, if obstacles remain, examine −90°, −87°, …, +87°. A candidate must be at least 0.2 rad from **every** retained direction in absolute angle. The code keeps the first computed minimum for equal deviations. With no eligible obstacle the deviation is zero. With no feasible candidate the chosen angle is +90°, following the initial value in Algorithm 1.

**Endings.** Collision wins over arrival within 0.30 m, which wins over the 600-action deadline. On collision the progress term remains active. All four terms contribute even on the last action. The three outcomes are terminal for this task. The static fixture treats its shorter time limit as truncation instead.

### A real row from the training journal

In the [ROS procedure](../examples/ros_odom_1024/README.md), select the `step` with `action == 216` from the training `trace.jsonl`. On the reference server this ended episode 1. The clipped command was approximately `[-0.139640, 0.307085]`, requesting 0.2151 m/s and +0.6142 rad/s. The robot moved away from its final target. Clearance fell to 0.2898 m without physical contact. The four terms below are rounded separately.

```text
progress     −0.046929
obstacle    −20.000000
rotation     −0.022834
heading      +0.282743
total       −19.787020
```

The obstacle term alone is −20. The positive heading term explains why the total is less negative. This row's sub-goal belongs to the state after the command. To explain the input that produced the command, start with the preceding observation, or the reset observation for action one. The journal stores observation hashes. A hash can verify an input but cannot reconstruct its pixels.

## 6. What PPO learns and what gets saved

[train.train](train.py) connects Gymnasium to SB3. [ppo_config.py](ppo_config.py) records the effective settings. For [§4.6.4](../../Thesis.pdf#page=74), [run.fit](../examples/ros_odom_1024/run.py) uses the environment and callback from [experiment.py](../examples/ppo_1024/experiment.py). [measure.py](../examples/ros_odom_1024/measure.py) counts changed values after each update and captures the leg 5 grids. The single-route example has its own launcher and validation route. In SB3 2.9.2, follow `OnPolicyAlgorithm.collect_rollouts`, `RolloutBuffer.compute_returns_and_advantage` and `PPO.train` in the installed library.

1. Collect 512 actions across as many episodes as necessary. A terminal step cuts off future value estimates. An unfinished episode can span a rollout boundary.
2. Use discount 0.99 and generalised advantage estimation with λ = 0.95. The advantage compares the return estimate with the critic's prediction.
3. Shuffle into four minibatches of 128 and repeat for ten epochs. Meng Table 1 specifies 128 while the prose says 512. The project uses the table. SB3 normalises advantages and clips the probability ratio in the surrogate objective at 1 ± 0.2. This clipping is separate from bounding the velocities.
4. Adam updates both heads and the shared features using the policy loss and 0.5 times the value loss. Entropy weight is zero. Forty optimiser steps make one rollout update. Two short-run updates give 80 steps.
5. The planned 512,000 actions give 1,000 updates per seed. The update at action 256,000 is the first at 0.0003. The earlier ones use 0.001. Meng Fig. 7 compares the rates without specifying this switch point. Both example updates use 0.001.

The 51,200-action periodic save runs during collection, before optimisation. The final save follows the last update. For a new populated run, [TrainingPaths](training_paths.py) also records reset state, routes, pedestrian path renewals and six foot-position arrays per action. [repeat_fit.py](../examples/thesis_4_4_4/repeat_fit.py) restores the routes and walks while PPO chooses its own commands. Replaying a checkpoint for inference does not repeat the learning process.

## 7. What constitutes a comparison

[The manifest](evaluation_manifest.py) fixes the robot start, 25 legs and four crowd schedules. [Geometry qualification](qualify_geometry.py) budgets 25 × 60 = 1,500 s of walking per round. [Asset checks](usd_assets.py) cover referenced USD dependencies. [Provenance](provenance.py) links a final checkpoint to training records. Receipts compare the bytes of the Python modules recorded by [source_state](provenance.py). Even a comment in one of those modules changes its hash. Markdown edits alone do not change these hashes. Check the Git revision and working tree separately.

[Sequential evaluation](sequential.py) keeps the actual pose, clock, crowd and scan history across a successful switch. It restarts the leg timer, route projection and distance reference. One failure stops that round. If leg 2 fails after one arrival, 23 targets remain unattempted. The [report](reporting.py) uses 100 scheduled slots for coverage, attempts for failure rates and successful segments for travel metrics. Across seeds, each policy contributes one estimate. A policy without arrivals contributes no travel time.

The scripted follower in §4.6.3 ignores the raster when steering. It tests geometry and timing before learning. [Optional avoidance](avoidance.py) predicts movements from measured arcs for a separate experiment. Neither controller assists PPO. [The ROS procedure](../examples/ros_odom_1024/README.md) uses the validation panel only. Read its linked and separate-start results independently. They share the first encounter.

## Further checks

- [Qualification probes](qualification.py) isolate pedestrian visibility, forced contact, route traversal and deadline behaviour. A single reachable route cannot establish a success rate.
- [ROS training and comparison](../examples/ros_odom_1024/README.md) explains the subscriber, fixed transform, two projections and independent trace checks. [Separation tests](tests/test_ros_odometry.py) deliberately disagree with the simulator pose and check which quantities change.
- [ROS timing probe](probe_ros.py) and [supervised episode](supervised_episode.py) inspect the interactive scene built by [build_hospital.py](../turtlebot4/build_hospital.py). The probe reports occupancy in the laser frame. The headless policy projects into the chassis frame.
- [Tests](tests/) cover the contracts above with synthetic data, real SB3 operations and saved scene attributes. A live Isaac run is still needed to check the resolved hospital.
- The paired RGB-D study and the evolved tree comparison remain future experiments. The 256 shared features are one candidate interface. The eventual tree inputs and treatment of encoder weights remain open.
