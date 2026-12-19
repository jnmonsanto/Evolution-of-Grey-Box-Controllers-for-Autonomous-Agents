"""Recompute the two tables and export the underlying figure series without Isaac."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CHECKPOINT = "60739e9271277356e16214679257d8c06cb11a9a523af0b9a8f271a06ee352e4"


def check(ok, message):
    if not ok:
        raise ValueError(message)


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
    check(totals == [606520, 607285, 607328, 609516], "Parameter totals differ")
    print("Total", *totals)
    for u in updates:
        metrics = u["metrics"]
        print(f"Step {u['step']}  value loss {metrics['train/value_loss']:.2f}"
              f"  approximate KL {metrics['train/approx_kl']:.4f}")


def table10(mode, rows):
    counts = [len(rows), sum(t["outcome"] == "success" for t in rows),
              sum(t["clearance_breach"] and not t["contact"] for t in rows),
              sum(t["contact"] for t in rows), sum(t["outcome"] == "timeout" for t in rows),
              sum(t["actions"] for t in rows)]
    print(mode, *counts)
    return counts


def report(output):
    verify()
    table9()
    results = read("validation.json")
    print("Table 4.10   Attempts   Arrivals   Clearance stops   Contacts   Timeouts   Actions")
    for mode, expected in [("linked", [4, 0, 4, 0, 0, 586]), ("independent", [25, 0, 23, 0, 2, 3396])]:
        group = results[mode]
        check(table10(mode, group) == expected, mode)
        check(all(abs(t["actions"] / 10 - t["time_s"]) < 1e-6 for t in group), "Timing")
    check([r["actions"] for r in results["linked"]] == [186, 180, 178, 42], "Linked durations")
    check([r["leg"] for r in results["independent"] if r["outcome"] == "timeout"] == [3, 5], "Timeouts")
    training = routes()
    samples = read("training-xy.json")
    check([e for e, x, y in samples] == [1]*216 + [2]*600 + [3]*208, "Episode boundaries")
    if output:
        output.mkdir(parents=True)
        with (output / "figure-4-7.csv").open("x") as f:
            writer = csv.writer(f)
            writer.writerow(["action", "episode", "distance_m"])
            for index, (episode, x, y) in enumerate(samples, 1):
                goal = training[episode-1]["route"][-1][:2]
                writer.writerow([index, episode, math.dist([x, y], goal)])
        with (output / "figure-4-8.csv").open("x") as f:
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
