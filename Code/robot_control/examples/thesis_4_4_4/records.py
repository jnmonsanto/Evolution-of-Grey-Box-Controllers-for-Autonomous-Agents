"""Recompute the three tables and export the underlying figure series without Isaac."""
import argparse
import base64
import gzip
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CHECKPOINT = "71bab472e31d8d279985321f5af2499d90624e5169c932190934b0b2a022b87e"


def check(ok, message):
    if not ok:
        raise ValueError(message)


# Check the complete data inventory before using any recorded value. An additional unlisted file is
# a different input set.
def verify():
    hashes = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        path = HERE / name
        check(path.parent == DATA and path.is_file(), f"Missing input: {name}")
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        check(hashes[path.name] == digest, f"Checksum mismatch: {name}")
    check(hashes.get("turtlebot4_ppo.zip") == CHECKPOINT, "Wrong checkpoint")
    check(set(hashes) == {p.name for p in DATA.iterdir() if p.is_file()}, "Unlisted file in data/")


def read(name):
    return json.loads((DATA / name).read_text())


def routes():
    return [json.loads(line) for line in (DATA / "training-routes.jsonl").read_text().splitlines()]


def table9():
    updates = read("updates.json")
    weights = read("weights.json")
    check(weights["checkpoint"] == CHECKPOINT and weights["optimizer_steps"] == [80], "Wrong run")
    check([u["step"] for u in updates] == [512, 1024], "Wrong updates")
    check(updates[0]["before"] == weights["before"] and updates[0]["after"] == updates[1]["before"]
          and updates[1]["after"] == weights["after"], "Broken weight history")
    # Table 4.9 partitions parameters by their PyTorch names. The overall column compares final and
    # initial states directly, so a scalar changed twice counts once.
    groups = {"Convolutions and EMA": ("convolution", "ema"), "Mobile and CBAM": ("mobile", "cbam"),
              "Sub-goal and fusion": ("fusion", "goal"), "Actor": ("policy_net", "action_net", "log_std"),
              "Critic": ("value_net",)}
    print("Table 4.9     Update 1   Update 2   Overall   Trainable")
    totals = [0] * 4
    for name, keys in groups.items():
        rows = [[v for k, v in u["tensors"].items() if any(key in k for key in keys)]
                for u in [*updates, weights]]
        values = [sum(t["changed"] for t in group) for group in rows]
        values.append(sum(t["elements"] for t in rows[-1]))
        totals = [a + b for a, b in zip(totals, values)]
        print(name, *values)
    check(totals == [607048, 607439, 607578, 609516], "Parameter totals differ")
    print("Total", *totals)
    for u in updates:
        metrics = u["metrics"]
        print(f"Step {u['step']}  value loss {metrics['train/value_loss']:.2f}"
              f"  approximate KL {metrics['train/approx_kl']:.4f}")


# Report the two procedures separately. Give contact priority when both flags were raised during the
# same attempt.
def table10(mode, rows):
    counts = [len(rows), sum(t["outcome"] == "success" for t in rows),
              sum(t["clearance_breach"] and not t["contact"] for t in rows),
              sum(t["contact"] for t in rows), sum(t["outcome"] == "timeout" for t in rows),
              sum(t["actions"] for t in rows)]
    print(mode, *counts)
    return counts


def training_steps():
    index = read("training-paths.json")
    check(index["sha256"] == hashlib.sha256((DATA / "training-paths.jsonl.gz").read_bytes()).hexdigest(),
          "Training index")
    check((index["seed"], index["physics_hz"], index["ticks_per_action"], index["pose_source"]) ==
          (10, 60, 6, "ground-truth"), "Timing or guidance")
    rows = [json.loads(line) for line in (DATA / "training-actions.jsonl").read_text().splitlines()]
    pos = renewals = 0
    with gzip.open(DATA / "training-paths.jsonl.gz", "rt") as stream:
        # Join the compressed episode record to the route journal in lockstep. Each action must also
        # agree with the flat command log.
        for i, (line, route) in enumerate(zip(stream, routes(), strict=True), 1):
            episode = json.loads(line)
            check(episode["episode"] == i and all(episode[k] == route[k] for k in
                  ("route", "route_seed", "crowd_seed")), "Training route")
            check(len(episode["crowd"]["paths"]) == 34, "Training crowd")
            renewals += sum(map(len, episode["continuations"]))
            for j, step in enumerate(episode["steps"], 1):
                row = rows[pos]
                # Six physics ticks × 34 walkers × three coordinates × eight bytes per double.
                raw = base64.b64decode(step["xyz_f64le"], validate=True)
                check(len(raw) == 6*34*3*8 and hashlib.sha256(raw).hexdigest() == step["crowd"],
                      f"Pedestrians at action {pos+1}")
                check((row["episode"], row["action_index"]) == (i, j) and
                      all(row[k] == step[k] for k in ("pose", "command", "reward")) and
                      row["guidance_xyyaw"] == [row["pose"][k] for k in (0, 1, 3)], "Action log")
                pos += 1
    check(pos == len(rows) == index["actions"] == 1024 and index["episodes"] == 3 and
          renewals == index["continuations"] == 133, "Training totals")
    check([i for i, row in enumerate(rows, 1) if row["collision"]] == [216] and
          [i for i, row in enumerate(rows, 1) if row["timeout"]] == [816] and
          not any(r["success"] or r["contact"] for r in rows), "Episode outcomes")
    print("Training:", pos, "actions,", pos*6*34, "pedestrian positions,", renewals, "continuations")
    return rows


def report(output):
    verify()
    table9()
    results = read("validation.json")
    print("Table 4.10   Attempts   Arrivals   Clearance stops   Contacts   Timeouts   Actions")
    for mode, expected in [("linked", [4, 0, 4, 0, 0, 694]), ("independent", [25, 0, 24, 1, 0, 2586])]:
        group = results[mode]
        check(table10(mode, group) == expected, mode)
        check(all(abs(t["actions"] / 10 - t["time_s"]) < 1e-6 for t in group), "Timing")
    check([r["actions"] for r in results["linked"]] == [216, 216, 220, 42], "Linked durations")
    check([r["leg"] for r in results["independent"] if r["outcome"] == "timeout"] == [], "Timeouts")
    check([r["leg"] for r in results["independent"] if r["contact"]] == [5], "Contact")
    # Leg one is deliberately the same encounter in both procedures. The three matching hashes
    # explain why it cannot be counted twice as independent evidence.
    check(all(results["linked"][0][k] == results["independent"][0][k]
              for k in ("trace_sha256", "observation_sha256", "crowd_sha256")), "First encounter")
    example = read("behaviour.json")
    print("Table 4.11   Leg   Time   Travel   Initial distance   Final distance   Last clearance (cm)")
    for leg, series in example.items():
        trial = results["independent"][int(leg)-1]
        xy = series["xy"]
        check(len(xy) == trial["actions"]+1 and len(series["commands"]) == trial["actions"],
              "Trajectory length")
        check(math.isclose(sum(math.dist(a, b) for a, b in zip(xy, xy[1:])), trial["path_length_m"])
              and math.isclose(math.dist(xy[-1], series["goal"]), trial["final_goal_distance_m"])
              and series["clearance"][-1] == trial["last_clearance_m"], "Trial measurements")
        print(leg, f"{trial['time_s']:.1f}", *(f"{trial[k]:.2f}" for k in
              ("path_length_m", "start_distance_m", "final_goal_distance_m")),
              f"{100 * trial['last_clearance_m']:.1f}")
    training = routes()
    actions = training_steps()
    samples = [[r["episode"], *r["pose"][:2]] for r in actions]
    check(samples == read("training-xy.json"), "Training coordinates")
    check([e for e, x, y in samples] == [1]*216 + [2]*600 + [3]*208, "Episode boundaries")
    if output:
        output.mkdir(parents=True)
        with (output / "figure-4-8.csv").open("x") as f:
            writer = csv.writer(f)
            writer.writerow(["action", "episode", "distance_m", "episode_reward_sum"])
            reward_sum = 0.0
            for index, (episode, x, y) in enumerate(samples, 1):
                goal = training[episode-1]["route"][-1][:2]
                row = actions[index-1]
                # Restart cumulative reward on an episode boundary, even when the PPO rollout
                # continues.
                if row["action_index"] == 1:
                    reward_sum = 0.0
                reward_sum += row["reward"]
                writer.writerow([index, episode, math.dist([x, y], goal), reward_sum])
        with (output / "figure-4-9.csv").open("x") as f:
            writer = csv.writer(f)
            writer.writerow(["mode", "round_or_leg", "time_s", "clearance_breach", "contact", "outcome"])
            for mode, group in results.items():
                for r in group:
                    writer.writerow([mode, r.get("leg", r["round"]), r["time_s"],
                                     r["clearance_breach"], r["contact"], r["outcome"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for both figure CSVs")
    report(parser.parse_args().output)
