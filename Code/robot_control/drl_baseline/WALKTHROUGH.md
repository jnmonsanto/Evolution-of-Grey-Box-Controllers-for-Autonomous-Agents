# How a LiDAR scan becomes a TurtleBot 4 command

Read [Chapter 4, pp. 47–53](../../Thesis.pdf#page=65) alongside [Meng et al. (2025), §§3–4](https://doi.org/10.1007/s44443-025-00357-z). The paper supplies the network design and reward terms. The thesis specifies how the TurtleBot 4 uses them in Isaac Sim. The [run guide](README.md) contains the launch instructions.

The [ROS procedure](../examples/ros_odom_1024/README.md) follows the current method. Numbers identified with the 21 December PDF belong to its own checkpoint. For a first reading, follow [one action](isaac_episode.py) from `IsaacEpisode.step` to its return statement. Then read [the policy](policy.py) to see where the two numbers passed to that function came from. Read [the trainer](train.py) last to see how thousands of individual decisions become learning updates.

## 1. Before the first command

[train.main](train.py) selects the experiment and starts Isaac. [IsaacEpisode](isaac_episode.py) creates a temporary layer over the hospital scene. It disables the interactive drive, camera and laser graphs. During PPO training and validation the runner sends commands straight to the wheel joints and queries PhysX for distances. The archived direct-pose experiment also disables the State graph. [The ROS procedure](../examples/ros_odom_1024/README.md) keeps that graph and runs it once per decision, including the settled reset.

Follow [RosOdometry.read](ros_odometry.py) from a physics tick to the policy. At 60 Hz, tick 32 means 0.533333333 s since the simulation clock started. It can coexist with an episode time of zero because the simulator has already settled the chassis. Tick 38 is the first action end. The subscriber waits for the corresponding `/turtlebot4/odom` message and rejects a conflicting clock or frame. Waiting never steps the world. The same tick can serve the end of one leg and the start of the next. A missing measurement stops the run.

[HospitalNavigation.robot_route](hospital_navigation.py) asks the navigation mesh for a connected route. Both the original and the screened route must measure 3–12 m. Training draws new routes online. A held-out leg excludes a training pair if **both** endpoints are less than 0.5 m from their counterparts, in either direction. A common corridor is allowed. [Route screening](route_clearance.py) covers the path with pairs of boxes spanning a 32 cm radius and heights of 1.5–44.5 cm. The sampler can move interior points and check again. A blocked frozen tour is rejected unchanged. The robot can still steer outside that screened area.

[The pedestrian model](hospital_navigation.py) reads positions as points on the walking surface. PhysX needs the centres of 1.7 m capsules, so it adds 0.85 m vertically. Each of the 34 walkers follows its own path at 0.65–1.25 m/s. When a walker reaches a corner halfway through a tick, it uses the remaining distance on the next segment. These bodies do not react to the robot. Meng used social forces in PEDSIM and a TurtleBot 2 in Gazebo (§4.1).

At reset, the simulator places the robot facing the first route segment, resets the wheel state, and advances 30 ticks with the crowd still. It clears old readings before settling and takes a fresh sweep after ticks 6, 12, 18, 24 and 30. The last sweep marks episode time zero. These 30 physics ticks consume no actions or target time.

## 2. What the actor and critic receive

| Dictionary key | Values for one decision | How to read them |
|---|---|---|
| `lidar` | `float32[1, 80, 80]` | One channel. Rows increase towards the left, columns towards the front. Each cell covers 12.5 cm per side. Zero means no retained return in that cell. |
| `goal` | `float32[2]` | Forward and left displacement in the chassis frame, each divided by 5 m and clipped to [−1, 1]. |

**LiDAR history.** [The sweep](isaac_episode.py) casts 360 horizontal rays at one-degree intervals, starting from the authored sensor mount 4 cm behind the centre. The nearest non-robot shape wins each ray. [Projection](observations.py) applies mount translation and rotation before rasterisation. Only returns in the instrument range of 0.2–12 m and inside the 10 m square enter the grid. A valid measurement can still fall outside the square.

Meng §3.1.2 uses ten scans in half a second. Our [simulated profile](meng_lidar.py) takes five at 10 Hz. The first decision uses scans at −0.4, −0.3, −0.2, −0.1 and 0 s, ranked 0.2, 0.4, 0.6, 0.8 and 1. After each action a new sweep replaces the oldest. At 0.1 s the window runs from −0.3 to 0.1 s. The [observation check](isaac_episode.py) requires all five consecutive timestamps before each decision. During settling, a stationary scene can place all five returns in the same cell. A new hit replaces an older rank in the same cell. Past scans keep their own robot axes, so a change can reflect robot motion, obstacle motion or both. The input cannot identify which pedestrian produced a return.

**Route guidance.** [RouteProgress.update](route_progress.py) projects the position reported on `/turtlebot4/odom`, transformed into the route frame, onto the next 2 m of route, starting at the previous projection. It chooses the nearest point in that interval and cannot move backwards. The sub-goal is 0.5 m **along the path from the projection**, capped at the destination. A robot that strays from the path may be much farther than 0.5 m from its sub-goal. [goal_input](odometry.py) converts that point to the stored observation coordinates.

For example, consider a route going 0.4 m east and then north. At its start the sub-goal lies 0.4 m east and 0.1 m north. For a robot facing north, the stored observation is `[0.02, -0.08]`. The current encoder restores `[0.10, -0.40]` in metres before the goal layer. The negative second number means the waypoint is to its right. The [observation tests](tests/test_thesis_contract.py) and [goal layer tests](tests/test_meng_ppo.py) cover both representations.

The [scene graph](../turtlebot4/build_hospital.py) reports motion relative to the authored chassis origin. In the hospital the origin is approximately (0.597, −0.259) m with zero yaw. An initial reported (3.548, 0.563) m therefore maps to (4.145, 0.304) m on the route. Resetting the robot does not change this transform. Use the topic pose for both projection and rotation into the robot frame. A separate path projection from the true chassis position supplies the scoring target for the heading reward. The actor has no world pose, route, crowd list, camera image or contact flag in its input. [Wheel integration](odometry.py) and [wheel–IMU fusion](fused_odometry.py) support separate drift experiments. True chassis position still determines arrival and progress in those experiments.

## 3. Inside the network

Use `MengFigure2Features` in [policy.py](policy.py) with [the active PPO settings](ppo_config.py). The similarly named `MengFeatures` belongs to the legacy static fixture. The dimensions below omit the batch axis. See [thesis Fig. 4.3](../../Thesis.pdf#page=66) and Meng Figs. 2–4.

| Path | Operation | Output |
|---|---|---|
| Spatial | Two stride-2 convolutions produce 64 maps of 20 × 20. Efficient multi-scale attention (EMA) combines row, column and local information in eight groups. Average-pool each map to 4 × 4. | 1,024 |
| Mobile | A stride-4 convolution produces 32 maps of 20 × 20. Two residual mobile blocks expand, filter each channel, project back and apply dropout before addition. CBAM weights channels and then locations. Flatten 32 × 20 × 20 directly into FC256. | 256 |
| Sub-goal | Restore the clipped displacement in metres for new models. Two fully connected layers encode the two coordinates. | 64 |
| Shared | Concatenate in **goal, spatial, mobile** order. Project 1,344 inputs through a rectified linear layer. | 256 |
| Actor | A hidden layer of width 256 feeds a forward and a yaw output for each view. The policy combines the two yaw outputs before sampling. | Two Gaussian means and shared log deviations |
| Critic | A hidden layer of width 128 feeds a single value prediction. | Estimated discounted return |

Meng §3.2 describes the convolutions before the mobile blocks. Fig. 2 draws parallel paths from the raster. Fresh runs follow the diagram, including the direct CBAM-to-FC connection. This makes the current policy larger than the one in [thesis Fig. 4.3](../../Thesis.pdf#page=66). The mobile projection alone has 12,800 × 256 weights. The full policy has 3,754,924 trainable parameters. The 32-channel mobile input projection, number of blocks, strides, activation functions, grouping and pooled dimensions remain local choices.

Fig. 4 shows GroupNorm inside EMA. Fig. 3(a) shows dropout after each mobile projection and before the residual sum. The paper gives no dropout rate or mask schedule. We use 10% dropout and draw independent masks for the two blocks once per rollout. Reuse them across all 512 decisions and up to ten epochs so identical weights give a stored action the same likelihood before the first update, even after minibatch shuffling. A new rollout draws new masks. Inference uses the full network. [Tests](tests/test_meng_ppo.py) exercise likelihoods, gradients, SB3 training and reload.

**Mirrored yaw.** New hospital training uses [MirroredYawPolicy](policy.py), a local adaptation of the actor. For each observation, reflect the entire temporal raster by reversing its rows, which encode the lateral coordinate. Negate the left component of the goal and preserve forward displacement. Both views use the same encoder, actor and rollout masks. The critic uses only the original view.

If the actor gives raw means `(v, w)` on the original input and `(v_m, w_m)` on its reflection, PPO uses `(v, (w − w_m)/2)` for the Gaussian mean. The two views form one batch and the model samples one action per real observation. Collection, likelihood evaluation and deterministic prediction share this calculation. A mirrored scene therefore has opposite mean yaw. The two target sides of a single asymmetric scene need not produce opposite turns. A perfectly symmetric scene with a centred goal gives zero mean yaw, even if an obstacle ahead requires a choice of side.

Older checkpoints, including those with metre inputs, retain their own policy class. The tensor shapes alone cannot identify mirrored yaw.

The archived policy has 609,516 parameters. Its saved configuration omits the dropout argument. That selects the original mobile GroupNorm layers and extra pooling for [historical replay](../examples/thesis_4_4_4/README.md).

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

For populated hospital runs, [the base calculation](isaac_episode.py) follows Meng Eqs. 2–6, 8 and 9. [NavigationReward](navigation_reward.py) adapts those four components and adds two pedestrian terms. The six terms below sum to the reward in `meng-progress-clearance-v2`. [Thesis §4.6.1](../../Thesis.pdf#page=68) describes the earlier published trials. The heading search affects scoring only. It never replaces a sampled command.

| Term | Calculation after the command |
|---|---|
| Goal | 3.2 times the decrease in straight-line distance to the **final target** in metres. Replace this term with +20 on arrival or −20 on timeout. |
| Obstacle | Use distance d to the closest raw hit, including hits below the LiDAR minimum range. Apply −20 once for confirmed contact or d ≤ 0.30 m. Otherwise apply −0.2 × (1.20 − d) for 0.30 < d < 1.20 m and zero otherwise. |
| Rotation | For commanded yaw ω > +0.5 rad/s, subtract 0.2 × (abs(ω) − 0.5), capped at 0.5. Otherwise the term is zero. At +2 rad/s it is −0.30 and at −2 rad/s it is zero. |
| Heading | Add `0.6 × (π/6 − absolute deviation)` for the closest feasible heading relative to the limited **sub-goal** bearing. Use the new pose, projection and sweep for the raw value, then apply the progress limit below. |
| Conflict | Subtract 3.2 times the largest extra predicted clearance shortfall compared with holding still. |
| Avoidance | Add +1 per eligible pedestrian cleared while advancing or +0.5 for a safe yield or detour. |

**Progress.** On an ordinary action let G be the decrease in true distance to the destination and S the decrease in true distance to the pre-action guidance point. Hold that point fixed while the robot moves. Pay the smaller of the raw heading score and `3.2 × max(0, min(G, S))`. This preserves negative heading. If G = 0.030 m and S = 0.020 m, goal progress pays 0.096 and heading can add at most 0.064. Standing still earns neither positive term. Moving away from the destination costs progress. Moving away only from the sub-goal removes the positive heading bonus.

**Pedestrian conflict.** Start from the people visible in the latest pre-action sweep. At 60 Hz over two seconds, compare the commanded arc, stationary yielding and continuation of the last measured robot XY velocity (zero at reset). Extrapolate walking velocity from the last physics tick, using the current path tangent and speed at reset. For each person subtract the capsule radius at scan height from the centre-to-centre distance. Shortfall is the positive part of 0.30 m minus the smallest predicted gap. If the command increases shortfall over yielding by more than 10⁻¹⁰ m, use the largest increase for the conflict cost and remove positive goal and heading payments. Simply getting closer in a safe pass incurs no conflict cost.

**Partial progress during a conflict.** Apply the following rule only to a person for whom both continuing the previous velocity and executing the command predict a gap of at most 0.30 m. Let B be the larger predicted minimum gap from holding still or continuing, and C the predicted minimum gap from the command. If B is at least 0.30 m or C ≤ B, the multiplier is zero. Otherwise use `(C − B) / (0.30 − B)`, capped at one. Use the smallest multiplier across qualifying visible people, or one when none qualify. Multiply only positive goal and already capped heading terms. Negative terms, the conflict cost, the completed avoidance payment and terminal scores are unchanged.

For example, holding predicts 0.10 m, continued motion 0.20 m and the command 0.23 m. The command recovers 0.03 m of the 0.10 m shortfall. The robot retains 30% of each positive progress term. This gives credit for improvement while a predicted risk remains. An actual clearance breach still ends the attempt. The journal stores the multiplier as `reward_decision.progress_scale`, set to one on terminal actions. The earlier conflict veto still removes both positive terms whenever the command increases shortfall over holding.

**Completed avoidance.** When continued motion predicts a gap ≤0.30 m, track the encounter through occlusion. Require an actual gap below 1.20 m and then five consecutive decisions above 1.20 m. Pay +1 if destination distance falls and route progress increases by more than 1 mm each over the encounter. Otherwise pay +0.5. Pay each person once per target. A gap ≤0.30 m disqualifies that person. Creating a breach that both alternatives avoided disqualifies that encounter and simultaneous ones. Worsening another conflict on the payment step cancels credit. These calculations use current simulator state and encounter history. The policy still sees only the five-sweep raster and relative sub-goal.

**Contact.** Measure range from the robot centre without subtracting its footprint radius. A side contact can occur below the scan plane, as in the [recorded stair impact](../../Thesis.pdf#page=77). A 0.389 m return alone would cost about 0.162. A confirmed impact costs 20 even at that range. The [floor check](floor_contacts.py) filters verified support on four flat meshes while retaining the raised doorway. [Tests](tests/test_navigation_reward.py) cover scoring and ending precedence.

**Heading selection.** [Meng et al.](https://doi.org/10.1007/s44443-025-00357-z) give conflicting instructions on pp. 5–6. We follow the nearest-return rule in the page 5 prose. Algorithm 1 instead lists every sixth point. The search uses the fixed grid in Eq. 8 despite the mention of random sampling on page 6. The authors’ actual training code has not been verified.

1. Clip the sub-goal bearing to ±90° (Eq. 6). Group the original slots of the latest sweep as 1–6, 7–12 and so on. Missing returns keep their slots. Eligible returns have base-frame distances strictly between 0 and 5 m and bearings within ±90°, including both boundaries. Choose the closest eligible return per group, including a partial final group. Skip empty groups. For equal distances take the earlier slot.
2. With no retained obstacle, use the clipped bearing directly. Otherwise evaluate Eq. 8 on the same 60 headings every time. For integer i from 0 to 59, use (i − 30) × π/60. This gives −90°, −87°, …, 0°, …, +87°. The search consumes no random numbers.
3. Apply Eq. 9 to each retained obstacle. A candidate qualifies only if **every absolute angular difference is ≥ 0.2 rad** (about 11.46°). Both bearings lie within ±90°, so no wrapping is needed. A return at +80° rules out nearby candidates on both sides but leaves straight ahead available. Algorithm 1’s signed inequality would discard straight ahead.
4. Choose the feasible grid angle closest to the clipped sub-goal. The last equal minimum wins. If none qualifies, keep the initial +90°. This is a reference angle for the reward. The robot still executes the policy command.

In the [synthetic corridor test](tests/test_isaac_episode.py), the robot is centred between walls 2 m apart with a sub-goal 0.5 m straight ahead. The 27 retained returns leave a feasible interval of about −0.64° to +5.74°. Both 0° and +3° qualify. The search chooses 0° and produces a raw score of +0.314 before the progress limit. Each of the six possible beam offsets gives the same score.

With the walls 1.8 m apart and the same grouping, Eq. 9 leaves only −0.65° to −0.37°. No grid angle fits, so the reward uses +90° and scores −0.628 even though the path ahead is physically clear. These are single-scan scores. The test runs no policy.

The [archived replay](../examples/thesis_4_4_4/archived_episode.py) uses the same six-beam rule and Eqs. 8 and 9. It preserves the original grid arithmetic and chooses the first equally close heading.

**Endings.** Collision takes priority, followed by arrival and then the 1,200-action deadline (120 simulated seconds per target). At exactly 0.30 m from the destination, the robot still earns progress on an ordinary step and receives −20 for the goal term at the deadline. Arrival requires a smaller distance (Meng Eq. 2). A raw obstacle hit at exactly 0.30 m still counts as a collision (Eq. 3). On collision the progress term remains active. On the terminal step keep the raw heading and original turning term. Apply the collision cost once and set conflict and avoidance to zero for all endings. The three outcomes are terminal for this task. The static fixture treats its shorter time limit as truncation instead.

### A real row from the training journal

This historical example retains the four terms recorded under the earlier procedure. Use `reward_decision` in new training traces to inspect the progress limit and pedestrian terms.

In both [matched CUDA trials](../examples/ros_odom_1024/README.md#repeat-and-inspect), the `step` with `action == 179` in the training `trace.jsonl` ended episode 1. The clipped command was approximately `[0.626781, -0.957269]`, requesting 0.4067 m/s and -1.9145 rad/s. The robot moved away from its final target. Clearance fell to 0.2841 m without physical contact. The four terms below are rounded separately.

```text
progress     −0.029306
obstacle    −20.000000
rotation     −0.282907
heading      −1.570796
total       −21.883009
```

These recorded values use the symmetric turn cost and the nearest eligible return per group of six. Changing only the turn cost to Eq. 4 would give zero rotation cost and a total of −21.600102. The journal lacks the original scan slots needed to check the heading term under the current tie rule. The current total requires a fresh run. A fresh policy can take different actions after its first update. This row's sub-goal belongs to the state after the command. To explain the input that produced the command, start with the preceding observation, or the reset observation for action one. The journal stores observation hashes. A hash can verify an input but cannot reconstruct its pixels.

## 6. What PPO learns and what gets saved

[train.train](train.py) connects Gymnasium to SB3. [ppo_config.py](ppo_config.py) records the effective settings. For [§4.6.4](../../Thesis.pdf#page=74), [run.fit](../examples/ros_odom_1024/run.py) uses the environment and callback from [experiment.py](../examples/ppo_1024/experiment.py). [measure.py](../examples/ros_odom_1024/measure.py) counts changed values after each update and captures the leg 5 grids. The single-route example has its own launcher and validation route. In SB3 2.9.2, follow `OnPolicyAlgorithm.collect_rollouts`, `RolloutBuffer.compute_returns_and_advantage` and `PPO.train` in the installed library.

1. Collect 512 actions across as many episodes as necessary. A terminal step cuts off future value estimates. An unfinished episode can span a rollout boundary.
2. Use discount 0.99 and generalised advantage estimation with λ = 0.95. The advantage compares the return estimate with the critic's prediction.
3. Shuffle into four minibatches of 128 and repeat for up to ten epochs. Meng Table 1 specifies 128 while the prose says 512. The project uses the table. SB3 normalises advantages and clips the probability ratio in the surrogate objective at 1 ± 0.2. This clipping is separate from bounding the velocities.
4. Adam updates both heads and the shared features using the policy loss and 0.5 times the value loss. Entropy weight is zero. Each rollout update allows up to 40 optimiser steps. With `target_kl=0.05`, SB3 checks the approximate Kullback–Leibler divergence from the rollout policy before each minibatch step. If it exceeds 0.075, SB3 skips that step and ends the update. Collection continues with the next rollout.
5. The planned 512,000 actions give 1,000 updates per seed. New populated hospital runs use 0.0003 throughout, including both updates of the short examples. The saved schedule retains the 256,000-action boundary for compatibility, with 0.0003 on both sides. The constant rate and KL stopping are local adaptations. The archived 21 December replay uses its recorded 0.001 rate and no KL stopping.

The 51,200-action periodic save runs during collection, before optimisation. The final save follows the last update. For a new populated run, [TrainingPaths](training_paths.py) also records reset state, routes, pedestrian path renewals and six foot-position arrays per action. [repeat_fit.py](../examples/thesis_4_4_4/repeat_fit.py) restores the routes and walks while PPO chooses its own commands. Replaying a checkpoint for inference does not repeat the learning process.

## 7. What constitutes a comparison

[The manifest](evaluation_manifest.py) fixes the robot start, 25 legs and four crowd schedules. [Geometry qualification](qualify_geometry.py) budgets 25 × 120 = 3,000 s of walking per round. To extend an older panel, retain the original starts, routes and walking paths, append seeded paths and save a new manifest with its own digest. The ordinary evaluator rejects the original 60 s manifest. [Asset checks](usd_assets.py) cover referenced USD dependencies. [Provenance](provenance.py) links a final checkpoint to training records. Receipts compare the bytes of the Python modules recorded by [source_state](provenance.py). Even a comment in one of those modules changes its hash. Markdown edits alone do not change these hashes. Check the Git revision and working tree separately.

[Sequential evaluation](sequential.py) keeps the actual pose, clock, crowd and scan history across a successful switch. It restarts the leg timer, route projection and distance reference. One failure stops that round. If leg 2 fails after one arrival, 23 targets remain unattempted. The [report](reporting.py) uses 100 scheduled slots for coverage, attempts for failure rates and successful segments for travel metrics. Across seeds, each policy contributes one estimate. A policy without arrivals contributes no travel time.

The scripted follower in §4.6.3 ignores the raster when steering. It tests geometry and timing before learning. [Optional avoidance](avoidance.py) predicts movements from measured arcs for a separate experiment. Neither controller assists PPO. [The ROS procedure](../examples/ros_odom_1024/README.md) uses the validation panel only. Read its linked and separate-start results independently. They share the first encounter.

## Further checks

- [Qualification probes](qualification.py) isolate pedestrian visibility, forced contact, route traversal and deadline behaviour. A single reachable route cannot establish a success rate.
- [ROS training and comparison](../examples/ros_odom_1024/README.md) explains the subscriber, fixed transform, two projections and independent trace checks. [Separation tests](tests/test_ros_odometry.py) deliberately disagree with the simulator pose and check which quantities change.
- [ROS timing probe](probe_ros.py) and [supervised episode](supervised_episode.py) inspect the interactive scene built by [build_hospital.py](../turtlebot4/build_hospital.py). The probe reports occupancy in the laser frame. The headless policy projects into the chassis frame.
- [Tests](tests/) cover the contracts above with synthetic data, real SB3 operations and saved scene attributes. A live Isaac run is still needed to check the resolved hospital.
- The paired RGB-D study and the evolved tree comparison remain future experiments. The 256 shared features are one candidate interface. The eventual tree inputs and treatment of encoder weights remain open.
