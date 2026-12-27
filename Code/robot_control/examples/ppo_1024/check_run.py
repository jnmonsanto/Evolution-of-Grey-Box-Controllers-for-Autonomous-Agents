"""Check the self-contained PPO example's saved evidence without Isaac or PyTorch."""
import argparse
import gzip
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

    # This offline check reads only files written by the example. It does not import Isaac or
    # execute the policy.
    report = read("summary.json")
    require(report.get("pose_source") == pose_source, f"Expected {pose_source} guidance")
    require(report["formal"] is False and report["seed"] == 10 and report["actions"] == 1024,
            "Expected the seed-10 example with 1,024 training actions")
    config = read("config.json")
    require((config["algorithm"], config["n_steps"], config["batch_size"], config["n_epochs"])
            == ("PPO", 512, 128, 10), "Unexpected PPO settings")
    # The archived example used 600 actions and did not store the deadline.
    current = "features_extractor_kwargs" in config["policy_kwargs"]
    deadline = report.get("target_deadline_actions", 600)
    require(deadline == (1200 if current else 600), "Unexpected target deadline")
    updates = read("updates.json")
    require(report["updates"] == 2 and [u["actions"] for u in updates] == [512, 1024],
            "Incomplete PPO updates")
    # Verify that both output layers and the shared representation changed during each optimiser
    # phase.
    for update in updates:
        require(all(update["changed_parameters"][k] > 0
                    for k in ("features_extractor", "action_net", "value_net")),
                f"Missing parameter change at action {update['actions']}")
    digest = hashlib.sha256((folder / "turtlebot4_ppo.zip").read_bytes()).hexdigest()
    require(digest == report["checkpoint_sha256"], "Checkpoint checksum mismatch")
    require(report["identical_predictions"] == 16, "Reload check incomplete")

    # Older, already published examples predate training path capture.
    if "training_paths_sha256" in report or (folder / "training-paths.json").exists():
        paths = read("training-paths.json")
        data = folder / "training-paths.jsonl.gz"
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        require(paths["sha256"] == digest == report["training_paths_sha256"], "Path checksum mismatch")
        require(paths["schema"] == "drl_baseline.training_paths/2" and paths["seed"] == report["seed"]
                and paths["pose_source"] == pose_source and len(paths["pedestrians"]) == 34,
                "Unexpected training path settings")
        with gzip.open(data, "rt") as f:
            episodes = [json.loads(line) for line in f]
        routes = read("training-routes.json")
        require(len(routes) == len(episodes) == paths["episodes"], "Training route count")
        # Check episode order as well as coordinates. Matching totals alone cannot detect swapped
        # routes.
        for i, (row, route) in enumerate(zip(episodes, routes), 1):
            require(row["episode"] == i and all(row[k] == route[k] for k in ("route", "route_seed", "crowd_seed"))
                    and len(row["crowd"]["paths"]) == len(row["continuations"]) == 34, "Training route mismatch")
        require(sum(len(x["steps"]) for x in episodes) == paths["actions"] == 1024, "Training steps")
    case = read("sample.json")
    result = report["validation"]
    require((case["route_set_seed"], case["route_index"], case["crowd_seed"]) == (64117, 0, 88201),
            "Unexpected route or crowd seed")
    require(result["pedestrians"] == len(case["starts"]) == 34
            and 0 < result["pedestrians_displaced"] <= 34, "Missing pedestrian motion")
    rows = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines()]
    require(1 <= len(rows) == result["actions"] <= deadline, "Invalid validation length")
    # Recompute the terminal classification from the saved poses and measurements using the same
    # precedence as the environment.
    goal = case["route"][-1][:2]
    for step, row in enumerate(rows, 1):
        x, y, _, yaw = row["pose"]
        require(row["step"] == step and all(math.isfinite(v) for v in row["pose"] + row["guidance"]),
                f"Invalid pose or step at {step}")
        # Compare x, y and yaw only. Pose includes z at index two, whereas the guidance vector omits
        # height.
        if pose_source == "ground-truth":
            require(row["guidance"] == [x, y, yaw], f"Guidance differs from chassis at {step}")
        require(len(row["action"]) == 2 and all(-1 <= v <= 1 for v in row["action"]),
                f"Invalid command at {step}")
        clearance = row["clearance_m"]
        require(math.isfinite(clearance) and clearance >= 0, f"Invalid clearance at {step}")
        outcome = None
        if row["contact"] or clearance <= 0.30:
            outcome = "collision"
        elif math.dist((x, y), goal) < 0.30:
            outcome = "success"
        elif step == deadline:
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
