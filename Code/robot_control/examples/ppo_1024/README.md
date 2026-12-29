# Train and reload a TurtleBot 4 policy in 1,024 actions

Fresh hospital runs use the [adapted navigation reward](../../drl_baseline/WALKTHROUGH.md#5-why-an-action-earned-its-reward). This procedure uses direct chassis guidance by default. Use [the ROS training and validation procedure](../ros_odom_1024/README.md) for the current method. Its checkpoint and results are separate.

[Shared setup](#set-up) → [Train PPO and validate the checkpoint](#run-the-experiment) · [Optional simulator checks without learning](#simulator-checks)

This example runs two PPO updates in the Isaac Sim hospital, saves the policy, reloads it and lets the reloaded policy drive one held-out route with 34 moving pedestrians. It generates its routes and crowd locally. You can start from a clean clone without a checkpoint, route manifest, separate launcher or ROS 2 session.

For [thesis §4.6.4](../../../Thesis.pdf#page=74), use the [ROS procedure](../ros_odom_1024/README.md#repeat-and-inspect). The [archived checkpoint](../thesis_4_4_4/README.md) uses direct guidance. This example generates a fresh single-route case.

## Set up

Use a Linux machine with a supported NVIDIA GPU and driver, [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html), its bundled PyTorch and access to the [external hospital assets](../../../Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md). Complete Isaac's initial setup before running headlessly. Allow time for asset downloads, shader compilation and navigation mesh generation on first launch.

From the repository root in Bash, set `ISAAC_PYTHON` to the installation's `python.sh` if yours is elsewhere. These commands install the [extra packages](requirements.txt) in a fresh directory, leaving the simulator installation unchanged.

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

## Run the experiment

For training, run `run.py` directly after setup. It calls `model.learn` in [experiment.py](experiment.py) for two 512-action rollouts. Validation starts after reload and uses a separate action count. Use the same shell. Select an available GPU with `--gpu N`. Isaac and PPO use the same physical GPU. The trainer checks the actual parameters before learning and after reload. Only use `--device cpu` for explicitly reproducing older CPU runs. The output directory must be new.

```bash
"$isaac_python" "$example/run.py" --gpu 0 --output "$work/run" 2>&1 | tee "$work/isaac.log"
cat "$work/run/summary.json"
python3 "$example/check_run.py" "$work/run"
```

[The launcher](run.py) opens Isaac headlessly. [The experiment](experiment.py) uses the [hospital backend](../../drl_baseline/isaac_episode.py), [Meng feature extractor](../../drl_baseline/policy.py) and [PPO settings](../../drl_baseline/ppo_config.py). The seed is 10, with two rollouts of 512 actions, minibatches of 128, up to ten epochs per rollout, a constant learning rate of 0.0003 and `target_kl=0.05`. The [reward and PPO walkthrough](../../drl_baseline/WALKTHROUGH.md#5-why-an-action-earned-its-reward) explains how predicted clearance affects progress credit and when PPO can end an update early. The actor and critic use hidden layers of 256 and 128 units respectively.

Fresh fits restore the clipped relative sub-goal in metres at the first goal layer. The observation in the journal stays normalised. The saved `goal_units` setting preserves that distinction on reload. Earlier checkpoints without the setting use the stored coordinates directly.

Fresh fits use [mirrored yaw](../../drl_baseline/WALKTHROUGH.md#3-inside-the-network) during collection, optimisation and prediction. Both views share the network. The original view supplies forward speed and the critic value. The checkpoint stores the policy class, so retain the ZIP and the matching source package.

Native simulated odometry (`--pose-source ground-truth`, the default) reads chassis position and heading directly from Isaac. Waypoints share the simulator frame. The policy sees only the relative sub-goal up to 0.5 m along the route from the robot’s projection and the 80 × 80 grid of exactly five consecutive 10 Hz LiDAR scans from the first decision onward. Each target has a 1,200-action deadline (120 simulated seconds). Training stops at 1,024 total actions even inside an episode. Fresh runs use the [current network with dropout](../../drl_baseline/WALKTHROUGH.md#3-inside-the-network). The thesis used native guidance in the 1,024-action check. To run the optional wheel–IMU experiment, append `--pose-source wheel-imu` to both the launch and check commands. Use a fresh directory. Check `pose_source` in `summary.json`. For the baseline it should read `ground-truth`. The thesis used a separate diagnostic launcher and evaluated the checkpoint in four linked rounds and 25 separate starts. This example tests a single generated case.

The simulator samples 25 evaluation routes with seed 64117. Training excludes their endpoint pairs in both directions. The first route is the example validation case, with pedestrian seed 88201. After training, the example compares the saved and reloaded policy tensors and 16 deterministic action predictions. Only the reloaded policy selects validation actions. No scripted steering or pedestrian avoidance intervenes.

## Repeat training from recorded paths

Keep the first run directory. With the same dependencies, scene, seed, pose source and hardware, start a fresh Isaac process and train a second policy.

```bash
"$isaac_python" "$example/run.py" --gpu 0 --output "$work/repeat" --replay-training "$work/run" 2>&1 | tee "$work/repeat.log"
python3 "$example/check_run.py" "$work/repeat"
"$isaac_python" -m drl_baseline.training_paths "$work/repeat"
```

Look for `TRAINING_REPLAY_MATCH` and a successful completion. The second run restores the robot route, pedestrian starts, speeds, active paths and continuations for each episode. PPO starts from the seed and chooses every command again. Training stops on a difference in the reset observation, actions, pedestrian coordinates, poses, observations, rewards, episode endings or either update. The separate sample validation route is generated for each run. Its result can vary. The check compares learned parameters and training metrics. Save times can change checkpoint ZIP checksums.

For offline inspection, the last command verifies the stored 60 Hz coordinates and checks the walking geometry without opening Isaac. In Python, iterate over `episodes(folder)` and then `walk_episode(row)` from [training_paths.py](../../drl_baseline/training_paths.py) to read the initial positions and every subsequent frame. The final episode may end at the action budget.

## Read the results

Look for `PPO_EXAMPLE_COMPLETE` and `summary.json`. The [offline check](check_run.py) reads the recorded settings, parameter changes, reload count, checkpoint checksum and validation trace. In native mode it compares every guidance triple with the chassis position and heading. It uses standard Python without loading the model or starting Isaac. A completed check requires changes in the encoder and both output heads after each update, identical reloaded predictions, observed pedestrian motion and a terminal validation outcome. A navigation failure can still demonstrate a successful checkpoint round trip.

| File under the run directory | What to inspect |
| --- | --- |
| `config.json`, `training-routes.json`, `episodes.monitor.csv` | Effective settings, sampled routes and seeds, and returns for finished training episodes |
| `training-paths.json`, `training-paths.jsonl.gz` | Timing, pedestrian order, checksum, complete paths, actual 60 Hz pedestrian coordinates and 10 Hz action checks |
| `updates.json` | Changed parameter counts, parameter hashes and PPO metrics at actions 512 and 1,024 |
| `turtlebot4_ppo.zip` | The checkpoint generated by this run |
| `sample.json` | Held-out polyline, pedestrian starts and seeds |
| `validation.jsonl` | Predicted actions, reward, guidance and chassis poses, clearance and contact per action |
| `summary.json` | Pose source, checkpoint SHA-256, prediction count, pedestrian movement and route outcome |

`success` means the goal was reached. For `collision`, inspect `contact` to distinguish a physical hit from a clearance stop. `timeout` marks the deadline. The sample reproduces the short training procedure with a fresh validation case. Navigation mesh generation, hardware and crowd paths can affect trajectories. It does not reconstruct the original trials or produce a formal evaluation checkpoint.

### Example outcome with native simulated odometry

On a GeForce RTX 4060 Ti with native simulated odometry, both updates changed the encoder, actor and critic. All 16 deterministic predictions matched after reload. The policy drove 428 validation actions with 34 moving pedestrians. It stopped at 0.297 m clearance without physical contact or arrival. The trace matched the chassis position and heading on all 428 steps. Other routes, hardware and crowd paths can give different outcomes.

## Simulator checks

The `verify` and `verify-meng` subcommands do not change weights or produce a checkpoint. To check the environment separately, use the setup above and run these commands without starting PPO.

```bash
"$isaac_python" -m drl_baseline.train verify --test-room --gpu 0 --portable-root "$work/room"
"$isaac_python" -m drl_baseline.train verify-meng --gpu 0 --portable-root "$work/hospital"
for probe in routes direction contact timeout; do
  "$isaac_python" -m drl_baseline.train verify-meng --gpu 0 --qualification "$probe" --portable-root "$work/$probe"
done
```

These check the room, hospital reset, route traversal, angular coverage from a fixed point, pedestrian contact and the deadline. The direction probe casts rays 0.35 m above the pedestrian path. Ordinary PPO scans come from the mounted sensor. For formal evaluation see the [baseline protocol](../../drl_baseline/README.md#full-meng-based-hospital-run).
