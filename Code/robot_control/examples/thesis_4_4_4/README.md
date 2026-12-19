# Reproduce the short PPO run in §4.4.4

Use the saved policy to repeat the navigation trials. To check the published numbers and figures, you can work entirely offline. To train a fresh policy on generated inputs instead, follow the [1,024-action example](../ppo_1024/README.md).

## 1. Check the records without Isaac Sim

From the repository root, use Python 3.11 or later. Each command that writes results needs a new output directory.

```bash
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
mkdir -p training-runs
results=$(mktemp -d "$PWD/training-runs/thesis-XXXXXX")
python3 "$replay/records.py" --output "$results/series"
```

[records.py](records.py) verifies the [SHA-256 inventory](SHA256SUMS), sums the per-tensor counts for Table 4.9 and counts attempts, arrivals, clearance stops, contacts, timeouts and actions for Table 4.10. It exports the 1,024 post-action distances in Figure 4.7 and the 29 durations in Figure 4.8 as CSV. Each distance uses the robot position and the final target of the current episode. Episodes contain 216, 600 and 208 actions. Updates fall at 512 and 1,024.

To rebuild the figures as vector PDFs, install pdfLaTeX with TikZ, standalone and Helvetica support. This command also writes the CSVs and TeX sources.

```bash
python3 "$replay/figures.py" --output "$results/figures"
```

## 2. Open the checkpoint and replay the recorded trials

Follow [shared setup](../../../README.md#shared-setup) in the same shell for Isaac Sim 6.0.1, the hospital assets, pinned Python packages, `isaac_python` and `work`. Start in the repository root. PPO uses CPU inference. The simulator requires an NVIDIA GPU. Set `gpu` to an available device. Only load a checkpoint from a trusted source. The programs verify the original ZIP before Stable-Baselines3 deserializes it.

```bash
set -eo pipefail
replay="$PWD/Code/robot_control/examples/thesis_4_4_4"
gpu=0
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$isaac_python" "$replay/heads.py" > "$work/heads.json"
"$isaac_python" "$replay/replay.py" linked --gpu "$gpu" --output "$work/linked"
"$isaac_python" "$replay/replay.py" independent --gpu "$gpu" --output "$work/independent"
```

[heads.py](heads.py) verifies the restored tensors, Adam step counts, actor and critic, and gradients through both branches on 16 saved observations. It reports whether the seed regenerates the original initial weights on this machine. Each [replay](replay.py) opens a fresh simulator, verifies the hospital asset hashes, checks route clearance and reloads the same checkpoint. The actor chooses both velocities deterministically. There is no learning or scripted steering. The actor receives the relative sub-goal with 0.5 m lookahead and an 80 × 80 grid of up to five 10 Hz LiDAR scans. Guidance uses native simulated odometry.

| Procedure | Attempts | Arrivals | Clearance stops | Contacts | Timeouts | Actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linked rounds | 4 | 0 | 4 | 0 | 0 | 586 |
| Separate starts | 25 | 0 | 23 | 0 | 2 | 3,396 |

* **Linked rounds.** The 25 legs form a continuous tour. The four recorded crowds use seeds 88201, 88203, 88205 and 88207. Each round ended before target 1 after 186, 180, 178 or 42 actions. That leaves 96 scheduled targets unattempted.
* **Separate starts.** Each leg starts with the first crowd. If the nearest pedestrian is within 1 m, advance that crowd along its recorded paths at 60 Hz until there is space. Seven starts require an offset. Only legs 3 and 5 reach the 600-action deadline. Leg 1 repeats the first linked encounter, so keep the two procedures separate.

Look for `MATCH` and an empty `differences` list in each `comparison.json`. The comparison checks each attempt, including the offset, outcome, duration and the three [trace hashes](../../drl_baseline/sequential.py). The episode code uses `collision` for a clearance breach even when `contact` is false. A matching total alone is insufficient. A mismatch produces a nonzero exit. Check the first differing attempt and the Isaac, asset, driver and CPU numerical environment before interpreting a difference.

## What the repository preserves

| Files under [data](data) | Origin and use |
| --- | --- |
| [turtlebot4_ppo.zip](data/turtlebot4_ppo.zip) | Original seed-10 Stable-Baselines3 2.9.2 checkpoint after two updates. SHA-256 `60739e9271277356e16214679257d8c06cb11a9a523af0b9a8f271a06ee352e4`. |
| [A.json.gz](data/A.json.gz) | Original validation panel. Decompress with gzip to read the robot start, all 25 routes, four initial states for 34 people, speeds, active paths, waypoints and all continuation paths. The replay reads it directly. |
| [assets.json](data/assets.json) | Checksums for the scene dependencies. Obtain the [external assets](../../../Isaac/pharmarobot-main/simulator/robots/TurtleBot4/README.md) through Isaac. |
| [validation.json](data/validation.json) | Original round and leg results reduced to the measured fields and hashes used by the comparison. |
| [training-routes.jsonl](data/training-routes.jsonl), [training-xy.json](data/training-xy.json) | Three original training routes and seeds, and the episode index and chassis coordinates after each action. |
| [effective-config.json](data/effective-config.json), [updates.json](data/updates.json), [weights.json](data/weights.json), [inputs.npz](data/inputs.npz) | PPO settings, per-update and overall tensor changes, reference predictions and the 16 observation pairs used for reload checks. |

The full walking paths were frozen for **validation**. During **training**, the simulator sampled walks online and retained their seeds. A new navigation mesh can change those paths even with the same seeds. Use the saved measurements to reconstruct the training figures and tables and the supplied checkpoint to replay validation. The short experiment checks implementation and reload. It does not measure a fully trained policy or use the reserved final test.
