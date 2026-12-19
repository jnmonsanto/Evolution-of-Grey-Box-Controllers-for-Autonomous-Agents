"""Check the self-contained PPO example's saved evidence without Isaac or PyTorch."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder, pose_source):
    def read(name):
        return json.loads((folder / name).read_text())

    report = read("summary.json")
    require(report.get("pose_source") == pose_source, f"Expected {pose_source} guidance")
    require(report["formal"] is False and report["seed"] == 10 and report["actions"] == 1024,
            "Expected the seed-10 example with 1,024 training actions")
    config = read("config.json")
    require((config["algorithm"], config["n_steps"], config["batch_size"], config["n_epochs"])
            == ("PPO", 512, 128, 10), "Unexpected PPO settings")
    updates = read("updates.json")
    require(report["updates"] == 2 and [u["actions"] for u in updates] == [512, 1024],
            "Incomplete PPO updates")
    for update in updates:
        require(all(update["changed_parameters"][k] > 0
                    for k in ("features_extractor", "action_net", "value_net")),
                f"Missing parameter change at action {update['actions']}")
    digest = hashlib.sha256((folder / "turtlebot4_ppo.zip").read_bytes()).hexdigest()
    require(digest == report["checkpoint_sha256"], "Checkpoint checksum mismatch")
    require(report["identical_predictions"] == 16, "Reload check incomplete")

    case = read("sample.json")
    result = report["validation"]
    require((case["route_set_seed"], case["route_index"], case["crowd_seed"]) == (64117, 0, 88201),
            "Unexpected route or crowd seed")
    require(result["pedestrians"] == len(case["starts"]) == 34
            and 0 < result["pedestrians_displaced"] <= 34, "Missing pedestrian motion")
    rows = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines()]
    require(1 <= len(rows) == result["actions"] <= 600, "Invalid validation length")
    goal = case["route"][-1][:2]
    for step, row in enumerate(rows, 1):
        x, y, _, yaw = row["pose"]
        require(row["step"] == step and all(math.isfinite(v) for v in row["pose"] + row["guidance"]),
                f"Invalid pose or step at {step}")
        if pose_source == "ground-truth":
            require(row["guidance"] == [x, y, yaw], f"Guidance differs from chassis at {step}")
        require(len(row["action"]) == 2 and all(-1 <= v <= 1 for v in row["action"]),
                f"Invalid command at {step}")
        clearance = row["clearance_m"]
        require(math.isfinite(clearance) and clearance >= 0, f"Invalid clearance at {step}")
        outcome = None
        if row["contact"] or clearance <= 0.30:
            outcome = "collision"
        elif math.dist((x, y), goal) <= 0.30:
            outcome = "success"
        elif step == 600:
            outcome = "timeout"
        require(bool(outcome) == (step == len(rows)), f"Unexpected terminal state at {step}")
    require((outcome, row["contact"], clearance) ==
            (result["outcome"], result["contact"], result["clearance_m"]),
            "Validation summary and last action disagree")
    return f"Verified {pose_source}, two PPO updates, checkpoint and {len(rows)} validation actions."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pose-source", choices=("ground-truth", "wheel-imu"), default="ground-truth")
    args = parser.parse_args()
    try:
        print(verify(args.folder, args.pose_source))
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        parser.error(str(error))
