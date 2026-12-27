"""Four-round, 25-target sequential evaluation state machine.

The backend must provide ``start_round(robot_start, crowd_state,
continuation_seed, route)``, ``set_target(route)``, ``step(action)`` and
``crowd_state()``; ``IsaacEpisode`` implements them. The policy maps an observation to an action.
Nothing here depends on Isaac, so the rules are unit-tested with a fake backend.
"""

import hashlib
import math
import os
import traceback
import uuid

import numpy as np

from .evaluation_manifest import PROTOCOL

OUTCOMES = ("success", "collision", "timeout")
MAX_REPLAYS = 2


# Only this explicit fault classification permits another attempt. The caller must distinguish a
# simulator failure from poor steering or a programming error.
class InfrastructureFault(RuntimeError):
    """The simulator or harness failed; the round is invalid, not a policy failure."""


class EvaluationAborted(RuntimeError):
    """A round stayed invalid after the allowed replays; no summary is valid."""


def classify(info):
    """One exclusive primary outcome per attempted target."""
    if info["collision"]:
        return "collision"
    if info["is_success"]:
        return "success"
    if info["timeout"]:
        return "timeout"
    raise RuntimeError(f"Episode ended without a recognized outcome: {info}")


def _rounded(values):
    """Six-decimal float64 bytes; adding zero turns -0.0 into 0.0."""
    return (np.round(np.asarray(values, dtype=float), 6) + 0.0).tobytes()


def run_round(backend, policy, manifest, round_spec):
    # The archived reader has an explicit shorter per-target clock. Formal manifests
    # already passed the strict protocol check before a round begins.
    deadline = manifest.get("protocol", PROTOCOL)["target_deadline_actions"]
    tolerance = PROTOCOL["final_goal_tolerance_m"]
    targets = manifest["targets"]
    # Use three independent checksums. A stationary robot could otherwise hide a different scan or a
    # pedestrian walking elsewhere in the scene.
    trace, observations, crowd = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    samples = 0
    records = []

    def sample(observation):
        """Digest what the policy is given and where every pedestrian is at this decision."""
        nonlocal samples
        # Hash the exact stored grid. Round goal coordinates and the sampled crowd state to the same
        # precision as poses.
        observations.update(np.ascontiguousarray(observation["lidar"], dtype=np.float32).tobytes())
        observations.update(_rounded(observation["goal"]))
        crowd.update(_rounded(backend.crowd_state()))
        samples += 1

    # Older engineering fixtures use seed-only continuation; formal replay may supply exact paths.
    replay = {"continuations": round_spec["continuations"]} if "continuations" in round_spec else {}
    observation, info = backend.start_round(manifest["robot_start"], round_spec["crowd"],
                                            round_spec["crowd_continuation_seed"], targets[0]["route"], **replay)
    for index, target in enumerate(targets):
        # Arrival requires less than 30 cm to the target. Carry the actual pose into the
        # next projection.
        if index:
            observation, info = backend.set_target(target["route"])
        # Sample every leg start. At a switch the clock stays still but the goal changes.
        sample(observation)
        start_time = info["time_s"]
        previous = np.asarray(info["pose"], dtype=float)
        path_length = total_reward = 0.0
        # Contact and clearance can overlap. classify() counts the failure once.
        contact = clearance_breach = False
        reward_components = {}
        for step in range(1, deadline + 1):
            action = np.asarray(policy(observation), dtype=float)
            observation, reward, terminated, truncated, info = backend.step(action)
            sample(observation)
            pose = np.asarray(info["pose"], dtype=float)
            # Accumulate actual horizontal motion between decisions. Straight-line target progress
            # and travelled distance answer different questions.
            path_length += math.hypot(*(pose[:2] - previous[:2]))
            previous = pose
            total_reward += float(reward)
            for name, value in info.get("reward_components", {}).items():
                reward_components[name] = reward_components.get(name, 0.0) + float(value)
            contact |= bool(info["contact"])
            # Both distances are 0.30 m in this protocol. If either changes independently, the
            # reported clearance flag must track the collision threshold in reward_outcome().
            clearance_breach |= info["clearance_m"] <= tolerance
            # Trace the normalized command and the resulting x, y and yaw. Omit the height component
            # of the Isaac pose.
            trace.update(_rounded(np.concatenate((action, pose[[0, 1, 3]]))))
            # A task deadline ends the return. Accepting a wrapper time limit here would change the
            # PPO interpretation.
            if truncated:
                raise RuntimeError("Sequential targets must terminate, not truncate")
            if terminated:
                break
        else:
            raise RuntimeError(f"Target {target['index']} did not end within {deadline} actions")
        outcome = classify(info)
        trace.update(outcome.encode())
        segment_time = info["time_s"] - start_time
        records.append({
            "target": target["index"], "status": "attempted", "outcome": outcome,
            "actions": step, "time_s": segment_time, "path_length_m": path_length,
            "average_speed_m_s": path_length / segment_time if segment_time > 0 else None,
            "contact": contact, "clearance_breach": clearance_breach,
            "contact_body": info.get("contact_body"), "return": total_reward,
            "reward_components": reward_components,
            "final_goal_distance_m": float(np.linalg.norm(pose[:2] - np.asarray(target["goal"][:2]))),
        })
        if outcome != "success":
            break
    # Keep the unvisited suffix so an early collision cannot make the coverage denominator smaller.
    for target in targets[len(records):]:
        records.append({"target": target["index"], "status": "unattempted"})
    return {"round": round_spec["round"], "crowd_seed": round_spec["crowd_seed"], "status": "complete",
            "trace_sha256": trace.hexdigest(), "observation_sha256": observations.hexdigest(),
            "crowd_sha256": crowd.hexdigest(), "samples": samples, "targets": records}


def evaluate(backend, policy, manifest, *, max_replays=MAX_REPLAYS, on_round=None):
    """Run every round; replay infrastructure-invalidated rounds from the manifest."""
    rounds, invalidated = [], []
    for round_spec in manifest["rounds"]:
        # The original attempt plus at most two retries all start from the same frozen round state.
        for attempt in range(1, max_replays + 2):
            try:
                result = run_round(backend, policy, manifest, round_spec)
            except InfrastructureFault as error:
                failure = {"round": round_spec["round"], "attempt": attempt, "status": "invalidated",
                           "error": f"{type(error).__name__}: {error}",
                           "traceback": traceback.format_exc(limit=5)}
                invalidated.append(failure)
                if on_round is not None:
                    # Persist the invalidation before retrying so a later interruption leaves an
                    # audit trail.
                    on_round(failure)
                continue
            except Exception as error:
                # Programming, policy and configuration errors stop the run immediately.
                if on_round is not None:
                    on_round({"round": round_spec["round"], "attempt": attempt, "status": "error",
                              "error": f"{type(error).__name__}: {error}",
                              "traceback": traceback.format_exc(limit=5)})
                raise
            result["attempt"] = attempt
            rounds.append(result)
            if on_round is not None:
                on_round(result)
            break
        else:
            raise EvaluationAborted(f"Round {round_spec['round']} invalid after {max_replays} replays: "
                                    f"{invalidated[-1]['error']}")
    return rounds, invalidated


# A policy with no arrivals supplies no travel metric. Zero seconds would make failed policies
# appear fast.
def _mean(values):
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def summarize(rounds, invalidated=()):
    """Explicit denominators: coverage over scheduled targets, failures over attempts."""
    records = [record for result in rounds for record in result["targets"]]
    attempted = [r for r in records if r["status"] == "attempted"]
    successes = [r for r in attempted if r["outcome"] == "success"]
    counts = {outcome: sum(r["outcome"] == outcome for r in attempted) for outcome in OUTCOMES}
    failures = len(attempted) - len(successes)
    scheduled = len(records)
    return {
        "scheduled": scheduled,
        "attempted": len(attempted),
        "successful": len(successes),
        "failed": failures,
        "unattempted": scheduled - len(attempted),
        "outcomes": counts,
        "contact_flags": sum(r["contact"] for r in attempted),
        "clearance_flags": sum(r["clearance_breach"] for r in attempted),
        # Coverage uses every scheduled target. Failure probability here is conditional on having
        # attempted the target.
        "success_coverage": len(successes) / scheduled if scheduled else None,
        "failure_rate_over_attempted": failures / len(attempted) if attempted else None,
        "successful_segment_means": {
            "time_s": _mean([r["time_s"] for r in successes]),
            "path_length_m": _mean([r["path_length_m"] for r in successes]),
            "average_speed_m_s": _mean([r["average_speed_m_s"] for r in successes]),
        },
        "per_round_successes": [sum(r.get("outcome") == "success" for r in result["targets"]) for result in rounds],
        "invalidated_round_attempts": len(invalidated),
    }


def process_identity():
    return {"run_id": uuid.uuid4().hex, "pid": os.getpid()}


def route_follow_policy(observation):
    """No-learning scripted controller used only for replay qualification."""
    x, y = observation["goal"]
    heading = math.atan2(y, x)
    # Normalized 0.6 gives 0.4 m/s. The physics adapter doubles the second component, giving a turn
    # rate of twice the bearing up to ±2 rad/s.
    return [0.6 if abs(heading) < 0.3 else -1.0, float(np.clip(heading, -1, 1))]
