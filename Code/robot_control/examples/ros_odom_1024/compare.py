"""Recompute the bounded diagnostic from trusted local files without starting Isaac.

This reader checks the actual sample and action streams. Only the archived
experiment has reference outputs. Fresh policies may reach different endings.
"""
import argparse
import base64
import json
import math
import re
from pathlib import Path
import sys

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLES / "thesis_4_4_4"), str(EXAMPLES.parent)]
from records import DATA, check, read, verify
from drl_baseline.evaluation_manifest import TARGET_DEADLINE_ACTIONS, file_sha256, load, load_archived_panel
from drl_baseline.navigation_reward import REWARD_VERSION
from drl_baseline.ppo_config import short_run_config
from drl_baseline.odometry import goal_input
from drl_baseline.ros_odometry import route_pose
from drl_baseline.route_progress import RouteProgress
from drl_baseline.training_paths import check_walks, episodes, read_index


def get(folder, name):
    return json.loads((folder / name).read_text())


def outcome(row):
    """Count a contact once, even when the last scan also breaches clearance."""
    if row["contact"]:
        return "contact"
    if row.get("clearance_breach", row.get("collision")):
        return "clearance"
    if row.get("success") or row.get("outcome") == "success":
        return "arrival"
    if row.get("timeout") or row.get("outcome") == "timeout":
        return "timeout"
    return "partial"


def audit_trace(folder, summary, routes):
    """Rebuild both projections, the policy input and truth-based outcome for every step."""
    via_ros = summary["pose_source"] == "ros-odom"
    deadline = summary.get("target_deadline_actions", 600)  # Original traces predate this field.
    count = starts = samples = tick = 0
    worst_stamp_ns = 0
    max_xy = max_yaw = 0.
    segments, endings = [], []
    for line in (folder / "trace.jsonl").read_text().splitlines():
        r = json.loads(line)
        kind = r["kind"]
        check(kind in ("reset", "target", "step"), "Unknown event")
        if kind != "step":
            check(len(segments) < len(routes), "Unexpected leg")
            route = routes[len(segments)]
            segments.append([])
            starts += kind == "reset"
            progress, scoring = RouteProgress(route), RouteProgress(route)
            check(r["destination"] == route[-1][:2], "Different destination")
            goal = r["destination"]
        else:
            count += 1
            segments[-1].append(r)
        check(count == r["action"] and r["destination"] == goal, "Trace action or destination")
        truth = np.asarray(r["truth"])[[0, 1, 3]]
        if via_ros:
            msg = r["ros"]
            # The absolute clock continues through 30 settling ticks. A target
            # switch within a round reuses the latest observation time.
            if tick:
                check(msg["tick"] - tick == {"reset": 30, "step": 6, "target": 0}[kind], "Tick gap")
            tick = msg["tick"]
            samples += kind != "target"
            error = abs(round(tick * 1e9 / 60) - msg["stamp_ns"])
            check(msg["sample"] == samples and error <= 1, "ROS sequence or timestamp")
            worst_stamp_ns = max(worst_stamp_ns, error)
            guidance = route_pose(summary["origin"], msg["local_xyyaw"])
        else:
            check("ros" not in r, "Unexpected ROS record")
            guidance = truth
        check(np.array_equal(guidance, r["guidance"]), "Wrong guidance")
        max_xy = max(max_xy, math.dist(guidance[:2], truth[:2]))
        max_yaw = max(max_yaw, abs(math.remainder(guidance[2] - truth[2], math.tau)))
        progress.update(guidance[:2])
        scoring.update(truth[:2])
        check(np.array_equal(progress.sub_goal, r["sub_goal"]), "Guidance projection")
        check(np.array_equal(scoring.sub_goal, r.get("reward_goal", r["sub_goal"])), "Scoring projection")
        check(np.array_equal(goal_input(guidance, progress.sub_goal), r["goal_input"]), "Policy goal")
        distance = math.dist(truth[:2], goal)
        if kind == "step":
            # Use the independent chassis distance to reconstruct progress and
            # terminal priority. The heading search itself requires the raw scan.
            hit = r["contact"] or r["clearance_m"] <= .3
            arrival = distance < .3 and not hit
            check(len(segments[-1]) <= deadline, "Target exceeded its deadline")
            timeout = len(segments[-1]) == deadline and not (arrival or hit)
            check((r["collision"], r["success"], r["timeout"]) == (hit, arrival, timeout), "Ending")
            value = 20 if arrival else -20 if timeout else 3.2 * (previous - distance)
            parts = r["components"]
            if "conflict" in parts or "avoidance" in parts or "reward_decision" in r:
                # The archived four-component traces have no forecast. For fresh
                # traces independently check its effect on the action's score.
                decision = r.get("reward_decision")
                check(isinstance(decision, dict) and "conflict" in parts and "avoidance" in parts,
                      "Missing conflict diagnostics")
                gain = previous - distance
                local = math.dist(old_xy, old_target) - math.dist(truth[:2], old_target)
                check(abs(gain - decision["gain"]) < 1e-12 and abs(local - decision["sub_gain"]) < 1e-12,
                      "Incorrect movement in reward")
                heading = decision["raw_heading"]
                scale = decision["progress_scale"] if summary.get("reward_version") == REWARD_VERSION else 1.
                check(0. <= scale <= 1. and (scale == 1. or (decision["prior"] and not (hit or arrival or timeout))),
                      "Invalid progress multiplier")
                cost = bonus = 0.
                if hit:
                    check(parts["obstacle"] == -20., "Missing contact or clearance penalty")
                elif not (arrival or timeout):
                    heading = min(heading, 3.2 * max(0., min(gain, local)))
                    cost = -3.2 * max(decision["worse"].values(), default=0.)
                    if cost < 0:
                        value, heading = min(value, 0.), min(heading, 0.)
                    else:
                        if value > 0:
                            value *= scale
                        if heading > 0:
                            heading *= scale
                        bonus = sum(decision["credit"].values())
                check(abs(parts["heading"] - heading) < 1e-12 and parts["conflict"] == cost
                      and parts["avoidance"] == bonus, "Adapted reward mismatch")
            # math.dist and fsum round differently from the NumPy norm and
            # sequential addition in the simulator. Allow only arithmetic roundoff.
            check(abs(previous - r["before_m"]) < 1e-12
                  and abs(r["components"]["goal"] - value) < 1e-12
                  and abs(math.fsum(r["components"].values()) - r["reward"]) < 1e-12,
                  f"Progress or reward at action {count}")
            if hit or arrival or timeout:
                endings.append(count)
        previous = distance
        old_xy, old_target = truth[:2], r["sub_goal"]
    check(count == summary["actions"] and starts == summary["starts"] and endings == summary["endings"],
          "Incomplete action trace")
    check(len(segments) == len(routes) and all(segments), "Missing segment")
    check(max_xy == summary["max_position_m"] and max_yaw == summary["max_yaw_rad"], "Pose error")
    if via_ros:
        check(samples == count + starts and msg == summary["last_message"], "Last ROS sample")
    return segments, dict(actions=count, starts=starts, ros_samples=samples, max_stamp_error_ns=worst_stamp_ns,
                          max_position_m=max_xy, max_yaw_rad=max_yaw)


def compare_training(folder):
    """Join route records and the plain trace, then compare shared walks episode by episode."""
    info = get(folder, "summary.json")
    index = read_index(folder)
    expected = dict(read("effective-config.json"), device=info.get("device", "cpu"))
    if "target_deadline_actions" in info:
        current = short_run_config(expected, expected["device"])
        if "reward_version" not in info:
            # The previous six-term traces used the original schedule without KL stopping.
            current.update(learning_rate=expected["learning_rate"], target_kl=expected["target_kl"])
        else:
            check(info["reward_version"] == REWARD_VERSION, "Unknown reward version")
        expected = current
        panel = load(folder / "validation.json.gz")
        check(info["target_deadline_actions"] == TARGET_DEADLINE_ACTIONS
              and panel["sha256"] == info["panel_sha256"], "Training panel or target deadline")
    check(info["mode"] == "train" and info["actions"] == index["actions"] == 1024
          and info["seed"] == index["seed"] == 10 and info["pose_source"] == index["pose_source"]
          and info["checkpoint"] == file_sha256(folder / "turtlebot4_ppo.zip")
          and re.fullmatch(r"cpu|cuda:[0-9]+", info.get("device", "cpu"))
          and get(folder, "config.json") == expected,
          "Training inputs")
    paths = list(episodes(folder))
    original = list(episodes(DATA))
    segments, stats = audit_trace(folder, info, [p["route"] for p in paths])
    walks = check_walks(folder)
    report = []
    for i, (path, rows) in enumerate(zip(paths, segments, strict=True)):
        for saved, row in zip(path["steps"], rows, strict=True):
            check(row["truth"] == saved["pose"] and row["command"] == saved["command"]
                  and row["reward"] == saved["reward"] and not saved["truncated"]
                  and saved["terminated"] == (outcome(row) != "partial"), "Training log differs")
        common = exact = 0
        worst = 0.
        if i < len(original):
            ref = original[i]
            check(all(ref[k] == path[k] for k in ("route", "route_seed", "crowd_seed", "crowd",
                                                  "robot_start")), "Different starting conditions")
            # Fast termination changes the next reset time. Pair by episode and
            # local decision index, never by global action after a different reset.
            for old, new in zip(ref["steps"], path["steps"]):
                # Count exact matches separately from the geometry check in
                # training_paths.walk_episode. A numerical match is not a replay.
                exact += old["crowd"] == new["crowd"]
                frames = [np.frombuffer(base64.b64decode(s["xyz_f64le"], validate=True), dtype="<f8")
                          for s in (old, new)]
                delta = float(np.max(np.abs(frames[0] - frames[1])))
                check(delta <= 1e-9, "Common pedestrian geometry differs")
                worst = max(worst, delta)
                common += 1
        report.append(dict(episode=i + 1, actions=len(rows), end=outcome(rows[-1]),
                           reward=sum(r["reward"] for r in rows), shared_walk_actions=common,
                           exact_walk_actions=exact, max_coordinate_difference_m=worst if common else None,
                           clearance_m=rows[-1]["clearance_m"]))
    updates = get(folder, "updates.json")
    check([u["actions"] for u in updates] == [512, 1024] and
          updates[-1]["parameters_sha256"] == info["final"], "Updates")
    return dict(**stats, walks=walks, episodes=report, shared_actions=sum(r["shared_walk_actions"] for r in report),
                initial_matches_thesis=info["initial"] == read("weights.json")["before"],
                parameters_changed=info["changed"], value_loss=[u["metrics"]["train/value_loss"] for u in updates],
                approx_kl=[u["metrics"]["train/approx_kl"] for u in updates])


def totals(rows):
    return dict(attempts=len(rows), actions=sum(r["actions"] for r in rows),
                **{key: sum(outcome(r) == key for r in rows)
                   for key in ("arrival", "clearance", "contact", "timeout")})


def compare_validation(folder, mode, fit):
    """Count only attempted legs. Preserve per-leg figures and the two different denominators."""
    info = get(folder, "summary.json")
    check(info["mode"] == mode and all(info[k] == fit[k] for k in
          ("checkpoint", "final", "pose_source", "seed")), "Validation model or source mismatch")
    rounds = get(folder, "rounds.json")
    check(all(info.get(k) == fit.get(k) for k in ("panel_sha256", "target_deadline_actions", "reward_version")),
          "Validation panel, target deadline or reward version differs from training")
    panel = load_archived_panel(DATA / "A.json.gz")
    routes = {t["index"]: t["route"] for t in panel["targets"]}
    attempted = [(r, t) for r in rounds for t in r["targets"] if t["status"] == "attempted"]
    check(len(rounds) == (4 if mode == "linked" else 25), "Wrong number of rounds")
    segments, stats = audit_trace(folder, info, [routes[t["target"]] for _, t in attempted])
    reference = read("validation.json")[mode]
    results = []
    for (r, t), rows in zip(attempted, segments, strict=True):
        last = rows[-1]
        check(t["actions"] == len(rows) and outcome(last) == outcome(t)
              and math.isclose(t["time_s"], len(rows) / 10)
              and math.isclose(t["final_goal_distance_m"], math.dist(last["truth"][:2], last["destination"]),
                               abs_tol=1e-10), "Attempt differs from trace")
        results.append(dict(round=r["round"], target=t["target"], actions=len(rows), end=outcome(t),
                            time_s=t["time_s"], travel_m=t["path_length_m"], contact_body=t["contact_body"],
                            start_m=rows[0]["before_m"], final_m=t["final_goal_distance_m"],
                            clearance_m=last["clearance_m"], offset_ticks=r.get("offset_ticks", 0)))
    if mode == "independent":
        check([(r["target"], r["offset_ticks"]) for r in results] ==
              [(r["target"], r["offset_ticks"]) for r in reference], "Independent start offsets")
    return dict(trace=stats, thesis=totals(reference), fresh=totals([t for _, t in attempted]), legs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("--linked", type=Path)
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New comparison JSON file")
    args = parser.parse_args()
    verify()
    info = get(args.training, "summary.json")
    report = dict(pose_source=info["pose_source"], training=compare_training(args.training))
    for mode in ("linked", "independent"):
        folder = getattr(args, mode)
        if folder:
            report[mode] = compare_validation(folder, mode, info)
            print(mode, report[mode]["fresh"])
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
