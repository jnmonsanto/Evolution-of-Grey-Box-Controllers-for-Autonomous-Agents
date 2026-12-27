# Replay the archived 21 December direct-pose experiment

This procedure uses direct chassis guidance by default. Use [the ROS training and validation procedure](../ros_odom_1024/README.md) for the current method. Its checkpoint and results are separate.

The [21 December report](https://github.com/jnmonsanto/Evolution-of-Grey-Box-Controllers-for-Autonomous-Agents/blob/ca7c05736280fbb51642f37c5e73eccbb1e7aebf/Thesis.pdf) describes this experiment on printed pp. 56–60. All table and figure numbers below refer to that edition. For [current §4.6.4](../../../Thesis.pdf#page=74), use the ROS procedure above. The directory retains its original name so existing commands continue to work.

The [data](data) directory contains the seed-10 training routes, pedestrian trajectories, checkpoint and validation records for the adapted Meng baseline. You can reconstruct the figures offline, train from the same initialisation, or drive the saved policy. The [separate worked example](../ppo_1024/README.md) generates a new case.

The [archived episode](archived_episode.py) keeps the original heading tie rule, symmetric turning penalty and −20 contact cost for these replay commands and the paired odometry control. Both versions select the nearest eligible return per six beams. Fresh training uses [the adapted navigation reward](../../drl_baseline/WALKTHROUGH.md#5-why-an-action-earned-its-reward) with signed turning, progress-limited heading, conflict and avoidance terms. The archive retains its original four terms. Keep each experiment with its original reward definition.

## 1. Check the measurements offline

Run from the repository root with Python 3.11 or later. No simulator or model deserialisation is needed. Each command that saves files requires a new output directory.

```bash
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
mkdir -p training-runs
results=$(mktemp -d "$PWD/training-runs/thesis-XXXXXX")
python3 "$replay/records.py" --output "$results/series"
python3 "$replay/figures.py" --output "$results/figures"
```

[records.py](records.py) checks [SHA256SUMS](SHA256SUMS), the training journal and pedestrian coordinates, recomputes Tables 4.9–4.11 and exports the target distances, reward sums and validation times. [figures.py](figures.py) also needs pdfLaTeX with TikZ, standalone and Helvetica support. Its four PDFs and TeX sources show distance and reward (4.8), attempt durations (4.9), planned and driven paths (4.10), and the LiDAR inputs and clearance on leg 5 (4.11).

## 2. Repeat training from the recorded paths

Follow [shared setup](../../../README.md#shared-setup) in the same shell for Isaac Sim 6.0.1, the hospital assets, pinned Python packages, `isaac_python` and `work`. Select a free NVIDIA GPU. PPO runs on the CPU. Only load trusted checkpoints. The commands verify the file inventory before loading the model.

```bash
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
gpu=0
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$isaac_python" "$replay/replay.py" train --gpu "$gpu" --output "$work/recorded-fit"
```

This command **learns from scratch**. The actor samples its own actions using seed 10. The simulator restores the three recorded routes and 102 initial pedestrian paths plus 133 continuations. [TrainingPaths](../../drl_baseline/training_paths.py) checks each command, pose, observation checksum, reward, episode ending and all 208,896 pedestrian positions across 6,144 physics ticks. The recording supplies no steering commands to the policy.

[repeat_fit.py](repeat_fit.py) checks the training configuration and compares the two sets of updated weights and optimisation metrics at actions 512 and 1,024. It saves and reloads a new checkpoint, compares the policy, optimiser and PyTorch variable files with the reference, and checks 16 predictions. Look for `MATCH train`. The outer ZIP includes variable metadata. Its checksum can differ even when the learned state matches.

The first two training episodes ended at the clearance limit after 216 actions and at the 600-action deadline. The third episode had taken 208 actions when the budget ended. After two updates, 607,578 of the 609,516 values differed from their initial values. The recorded experiment used CPU PPO with Stable-Baselines3 2.9.2, PyTorch 2.11.0+cu128, NumPy 2.3.1 and Gymnasium 1.2.3. Exact equality was verified on the same system. A second machine loaded the checkpoint and passed the actor and critic checks, but the same seed did not regenerate identical initial weights there. Check the `initial_hash_reproduced` field in the output of `heads.py`. Differences in numerical libraries, simulator assets or hardware can cause divergence. Inspect the first reported difference.

## 3. Validate the saved checkpoint without learning

These commands are independent of step 2. After shared setup, run each in a fresh process. They use the supplied checkpoint with SHA-256 `71bab472e31d8d279985321f5af2499d90624e5169c932190934b0b2a022b87e`.

```bash
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
gpu=0
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$isaac_python" "$replay/heads.py" > "$work/heads.json"
"$isaac_python" "$replay/replay.py" linked --gpu "$gpu" --output "$work/linked"
"$isaac_python" "$replay/replay.py" independent --gpu "$gpu" --output "$work/independent"
```

[heads.py](heads.py) verifies the restored tensors, Adam step counts, actor and critic, and gradients through both branches on 16 observations. [replay.py](replay.py) checks scene dependencies, routes and the reloaded commands. The actor chooses both velocities deterministically. Native simulated odometry supplies a relative sub-goal up to 0.5 m along the route from the robot’s projection. The historical replay starts with one LiDAR sweep at reset and reaches five after four actions. Fresh training fills the 80 × 80 grid with five consecutive 10 Hz sweeps before the first decision.

The following measurements belong to the original server.

| Procedure | Attempts | Arrivals | Clearance stops | Contacts | Timeouts | Actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linked rounds | 4 | 0 | 4 | 0 | 0 | 694 |
| Separate starts | 25 | 0 | 24 | 1 | 0 | 2,586 |

* **Linked rounds.** The 25 legs form a continuous tour with four recorded crowds (88201, 88203, 88205 and 88207). Each round stopped before target 1 after 216, 216, 220 or 42 actions. That leaves 96 scheduled targets unattempted.
* **Separate starts.** Each leg starts with the first crowd. At seven starts the crowd advanced on its recorded paths at 60 Hz until there was 1 m of separation. Leg 5 ended in side table contact after 17.0 s. The last scan measured 59.2 cm. Leg 1 repeats the first linked encounter, so keep the two procedures separate.

Look for `MATCH` and an empty `differences` list in each `comparison.json`. Check each attempt and all three [trace hashes](../../drl_baseline/sequential.py). The episode code uses `collision` for both a clearance breach and contact. These short trials do not measure a fully trained policy. No reserved test is run.

**Replaying on another machine.** A second system passed the asset checks and the 16 prediction checks but failed exact replay. The linked rounds still took 694 actions in total, with different counts in two rounds. The separate starts took 2,862 actions. Leg 3 timed out at 600 actions and leg 5 stopped on measured clearance after 168 actions. There were 24 clearance stops, no contacts and no arrivals. Keep the original table with its original system. Preserve the new comparison files even when the process exits with an error. For a strict comparison, run the two commands separately so a failure in one does not prevent the other from running.

## Files

* [Training index](data/training-paths.json) and [compressed journal](data/training-paths.jsonl.gz) store starting states, speeds, active paths, renewals, action checks and six little-endian float64 XYZ arrays per action. [Routes](data/training-routes.jsonl), [commands and rewards](data/training-actions.jsonl) and [XY series](data/training-xy.json) support offline inspection.
* [PPO settings](data/effective-config.json), [updates](data/updates.json), [weights](data/weights.json), [observations](data/inputs.npz) and [checkpoint](data/turtlebot4_ppo.zip) support the learning and reload checks.
* [Validation panel](data/A.json.gz) supplies the frozen routes and four walking schedules. [Asset hashes](data/assets.json) cover scene dependencies. Obtain [external robot assets](../../../Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) through Isaac.
* [Attempt records](data/validation.json) contain measurements and hashes. [Behaviour records](data/behaviour.json) include world XY tracks from reset, commands and clearance for the four illustrated legs. Each leg 5 image is an 80 × 80 integer array after the indicated action. Divide by five to recover the input intensity. Forward is right and positive lateral displacement is up. The time series is in metres at 10 Hz.
