"""Frozen, hashed manifests for the four-round sequential Meng evaluation.

A manifest fixes the ordered targets and their NavMesh route coordinates, the
robot start, each round's exact crowd state and continuation seed, the
protocol constants and the scene/configuration identity. Its SHA-256 covers
every field except the hash itself, so changing ``purpose`` (for example,
relabelling a diagnostic manifest as formal) produces a different manifest.

Formal comparison additionally needs a replay receipt: two fresh-process
no-learning runs of the same manifest with identical per-round digests of the
robot trace, the policy observations and the sampled crowd state.
Everything here is plain Python so the gate can be tested without Isaac.
"""

import gzip
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "drl_baseline.meng_sequential_manifest/1"
RECEIPT_SCHEMA = "drl_baseline.meng_replay_receipt/3"
# trace: command and robot x, y, yaw per action plus each target outcome.
# observation: the LiDAR raster and goal vector given to the policy at every decision.
# crowd: every pedestrian's position and next-waypoint index at the same instants.
TRACE_SCOPE = "robot-command-pose-outcome+policy-observation+crowd-state-per-decision/2"
ROUND_DIGESTS = ("trace_sha256", "observation_sha256", "crowd_sha256")
COMPATIBILITY_POLICY = "package-module-bytes-selected-gpu-driver-and-runtime/2"
# Modules imported by a sequential evaluation; policy.py is unpickled with a checkpoint.
REQUIRED_MODULES = frozenset({
    "evaluation_manifest.py", "floor_contacts.py", "hospital_navigation.py", "isaac_episode.py", "meng_lidar.py",
    "observations.py", "odometry.py", "fused_odometry.py", "policy.py", "ppo_config.py", "provenance.py", "route_progress.py",
    "avoidance.py", "navigation_reward.py", "route_clearance.py", "sequential.py", "train.py", "usd_assets.py",
})
PURPOSES = ("diagnostic", "formal")
ROUNDS = 4
TARGETS_PER_ROUND = 25
LOOKAHEAD_M = 0.5

# Agreed Isaac operationalization of Meng §4.2.1 (decision log, 2 December 2026).
TARGET_DEADLINE_ACTIONS = 1200  # 120 simulated seconds per target at 10 Hz.
PROTOCOL = {
    "rounds": ROUNDS,
    "targets_per_round": TARGETS_PER_ROUND,
    "target_deadline_actions": TARGET_DEADLINE_ACTIONS,
    "action_period_s": 0.1,
    "final_goal_tolerance_m": 0.3,
    "lookahead_m": LOOKAHEAD_M,
    "after_success": "advance in place; keep robot, crowd, clock and LiDAR history; restart target timer",
    "after_policy_failure": "end round; remaining targets scheduled but unattempted",
    "infrastructure_fault": "invalidate round; replay the same round from this manifest",
    "round_start": "restore robot start and frozen crowd state; clear history; settle 30 physics ticks with a static crowd; scan at ticks 6, 12, 18, 24 and 30",
    "progress_potential": "distance to the current final target; re-initialized at each target switch",
}


# A perfect round could consume all 25 deadlines. Prepare 3,000 s of walking even if the scripted
# check only reaches the first few legs.
ROUND_BUDGET_S = int(TARGETS_PER_ROUND * PROTOCOL["target_deadline_actions"] * PROTOCOL["action_period_s"])


def inside_goal_radius(distance_m):
    """Meng Eq. 2 excludes the boundary. The clearance test in Eq. 3 includes it."""
    return distance_m < PROTOCOL["final_goal_tolerance_m"]


class ManifestError(ValueError):
    """The manifest is malformed, altered or incompatible."""


class FormalGateError(RuntimeError):
    """A formal comparison was requested without a qualified manifest and replay."""


def canonical(value):
    """Deterministic JSON text: sorted keys, no whitespace, exact float repr."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# A document cannot contain its own checksum in the bytes being hashed. The selected field is
# excluded only at the top level.
def digest(document, field="sha256"):
    return hashlib.sha256(canonical({k: v for k, v in document.items() if k != field}).encode()).hexdigest()


# Return a copy with a fresh checksum. Callers must still validate structure and protocol before
# using it.
def seal(document, field="sha256"):
    sealed = {k: v for k, v in document.items() if k != field}
    sealed[field] = digest(sealed, field)
    return sealed


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _point(value, name, size=3):
    if (not isinstance(value, list) or len(value) != size
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value)):
        raise ManifestError(f"{name} must be {size} finite numbers")


def _route(value, name):
    if not isinstance(value, list) or len(value) < 2:
        raise ManifestError(f"{name} needs at least two points")
    for index, point in enumerate(value):
        _point(point, f"{name}[{index}]")


def validate(manifest):
    """Only the current protocol can enter training, evaluation and receipt checks."""
    return _validate(manifest, PROTOCOL)


def _validate(manifest, protocol):
    round_seconds = int(TARGETS_PER_ROUND * protocol["target_deadline_actions"] * protocol["action_period_s"])
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ManifestError(f"Expected schema {SCHEMA}")
    for key in ("manifest_id", "purpose", "protocol", "environment", "generator",
                "robot_start", "targets", "rounds", "sha256"):
        if key not in manifest:
            raise ManifestError(f"Manifest lacks {key}")
    if manifest["purpose"] not in PURPOSES:
        raise ManifestError(f"purpose must be one of {PURPOSES}")
    # The coordinates alone do not define a trial. A new lookahead, timer or failure rule would
    # change what the same route measures.
    if manifest["protocol"] != protocol:
        raise ManifestError("Manifest protocol differs from this evaluator's protocol")
    try:
        expected_hash = digest(manifest)
    except (TypeError, ValueError) as error:
        raise ManifestError("Manifest contains noncanonical values") from error
    if manifest["sha256"] != expected_hash:
        raise ManifestError("Manifest hash mismatch: the file was altered after freezing")
    environment = manifest["environment"]
    if not isinstance(environment, dict) or type(environment.get("crowd_count")) is not int or environment["crowd_count"] < 0:
        raise ManifestError("Expected an environment with a nonnegative integer crowd count")
    for key in ("scene", "scene_sha256", "crowd_config", "crowd_config_sha256", "crowd_count"):
        if key not in environment:
            raise ManifestError(f"Manifest environment lacks {key}")
    start = manifest["robot_start"]
    if not isinstance(start, dict):
        raise ManifestError("robot_start must be an object")
    _point(start.get("position"), "robot_start.position")
    _point(start.get("orientation_wxyz"), "robot_start.orientation_wxyz", 4)
    if not math.isclose(math.hypot(*start["orientation_wxyz"]), 1.0, abs_tol=1e-6):
        raise ManifestError("Robot orientation must be a unit quaternion")
    targets = manifest["targets"]
    if not isinstance(targets, list) or len(targets) != TARGETS_PER_ROUND:
        raise ManifestError(f"Expected {TARGETS_PER_ROUND} ordered targets")
    # Check planar continuity against nominal targets. The robot start has a different z coordinate
    # because the chassis sits above the walking surface.
    previous = start["position"]
    for index, target in enumerate(targets, 1):
        if not isinstance(target, dict) or target.get("index") != index:
            raise ManifestError(f"Target {index} is out of order")
        _route(target.get("route"), f"targets[{index}].route")
        _point(target.get("goal"), f"targets[{index}].goal")
        if target["route"][-1] != target["goal"]:
            raise ManifestError(f"Target {index} route does not end at its goal")
        if math.dist(target["route"][0][:2], previous[:2]) > 1e-6:
            raise ManifestError(f"Target {index} route does not start at the previous target")
        previous = target["goal"]
    rounds = manifest["rounds"]
    if not isinstance(rounds, list) or len(rounds) != ROUNDS:
        raise ManifestError(f"Expected {ROUNDS} rounds")
    # Distinct seed labels are insufficient. Also check that a populated round really begins with a
    # different spatial arrangement.
    seeds, positions = set(), set()
    for index, round_spec in enumerate(rounds, 1):
        if not isinstance(round_spec, dict) or round_spec.get("round") != index:
            raise ManifestError(f"Round {index} is out of order")
        crowd = round_spec.get("crowd")
        if not isinstance(crowd, dict):
            raise ManifestError(f"Round {index} lacks its crowd state")
        count = environment["crowd_count"]
        if any(not isinstance(crowd.get(key), list) for key in ("positions", "speeds", "paths", "waypoints")):
            raise ManifestError("Crowd state fields must be arrays")
        if not (len(crowd.get("positions", ())) == len(crowd.get("speeds", ()))
                == len(crowd.get("paths", ())) == len(crowd.get("waypoints", ())) == count):
            raise ManifestError(f"Round {index} crowd state does not match crowd_count={count}")
        for position, speed, path, waypoint in zip(
            crowd["positions"], crowd["speeds"], crowd["paths"], crowd["waypoints"]
        ):
            _point(position, "pedestrian position")
            _point([speed], "pedestrian speed", 1)
            _route(path, "pedestrian path")
            if speed <= 0 or type(waypoint) is not int or not 1 <= waypoint < len(path):
                raise ManifestError("Invalid pedestrian speed or next waypoint")
        if "continuations" in round_spec:
            plans = round_spec["continuations"]
            if not isinstance(plans, list) or len(plans) != count:
                raise ManifestError("Each pedestrian requires a frozen continuation list")
            if round_spec.get("continuation_seconds") != round_seconds:
                raise ManifestError("Frozen continuations must declare the full round budget")
            for paths, position, speed, initial, waypoint in zip(
                plans, crowd["positions"], crowd["speeds"], crowd["paths"], crowd["waypoints"]
            ):
                if not isinstance(paths, list):
                    raise ManifestError("Pedestrian continuation must be an array of paths")
                # Budget distance from the stored cursor through each continuation. Ignore points
                # already passed, including index zero of each new path.
                remaining = speed * round_seconds
                cursor = position
                for path in [initial[waypoint - 1:], *paths]:
                    _route(path, "frozen pedestrian path")
                    for point in path[1:]:
                        remaining -= math.dist(cursor, point)
                        cursor = point
                if remaining > 1e-6:
                    raise ManifestError("Frozen pedestrian path distance does not cover the round budget")
        positions.add(canonical(crowd["positions"]))
        for key in ("crowd_seed", "crowd_continuation_seed"):
            if type(round_spec.get(key)) is not int or round_spec[key] < 0:
                raise ManifestError(f"Round {index} lacks integer {key}")
        seeds.add(round_spec["crowd_seed"])
    if len(seeds) != ROUNDS:
        raise ManifestError("The four rounds must use distinct crowd initializations")
    if environment["crowd_count"] and len(positions) != ROUNDS:
        raise ManifestError("Populated rounds must have distinct starting positions")
    return manifest


# Allow plain planning files and compressed walking schedules. The manifest digest is computed from
# decoded content in both cases.
def _read_manifest(path):
    try:
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"Cannot read manifest {path}: {error}") from error
    return manifest


def load(path):
    return validate(_read_manifest(path))


def load_test_for_extension(path):
    """Accept an old test tour only as input for generating a new, longer walking schedule."""
    historical = dict(
        PROTOCOL, target_deadline_actions=600,
        round_start="restore robot start and frozen crowd state; settle 30 physics ticks with a static crowd; clear history; one scan",
    )
    manifest = _validate(_read_manifest(path), historical)
    if (manifest.get("split") != "test" or manifest["purpose"] != "formal"
            or any("continuations" not in spec for spec in manifest["rounds"])):
        raise ManifestError("Expected a frozen 60 s formal test tour")
    return manifest


def load_archived_panel(path):
    """Only for the immutable 60 s reference or as input to extending its walking paths."""
    manifest = _read_manifest(path)
    expected = "bad6ae37f538e17c19dc100035e0c22ec93a3f05ef7874d94e6b801e9d92e703"
    if not isinstance(manifest, dict) or manifest.get("sha256") != expected or digest(manifest) != expected:
        raise ManifestError("Expected the original archived validation panel A")
    return manifest


def write(path, manifest):
    path = Path(path)
    if path.exists():
        raise ManifestError(f"Refusing to overwrite frozen manifest {path}")
    validate(manifest)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "xt", encoding="utf-8") as stream:
            if path.suffix == ".gz":
                stream.write(canonical(manifest))
            else:
                json.dump(manifest, stream, indent=1, sort_keys=True)
            stream.write("\n")
    except FileExistsError as error:
        raise ManifestError(f"Refusing to overwrite frozen manifest {path}") from error


# A density variant may change pedestrians. Reusing the robot geometry keeps the same ordered legs
# and training exclusions.
def tour_geometry_sha256(manifest):
    """Identity of the robot start and ordered target polylines, independent of the crowd."""
    geometry = {"robot_start": manifest["robot_start"], "targets": manifest["targets"]}
    return hashlib.sha256(canonical(geometry).encode()).hexdigest()


def held_out_pairs(manifest):
    """Endpoint pairs that training must not sample, in either direction."""
    return [(target["route"][0], target["goal"]) for target in manifest["targets"]]


def environment_mismatches(manifest, current):
    """Compare recorded environment identity with the current files."""
    recorded = manifest["environment"]
    return [key for key in ("scene_sha256", "crowd_config_sha256", "crowd_count", "asset_lock_sha256")
            if recorded.get(key) != current.get(key)]


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


# Reject unknown runtime or GPU identities before comparing receipts. Two missing identifiers are
# insufficient evidence of a match.
def _validate_compatibility(identity):
    """Require observed identifiers for every field used by the replay policy."""
    if not isinstance(identity, dict) or identity.get("policy") != COMPATIBILITY_POLICY:
        raise FormalGateError("Missing or unsupported evaluator compatibility identity")
    package = identity.get("package_sha256")
    runtime = identity.get("runtime")
    if (not isinstance(package, dict) or not REQUIRED_MODULES <= set(package)
            or not all(isinstance(name, str) and re.fullmatch(r"\w+\.py", name) for name in package)
            or not all(map(is_sha256, package.values()))):
        raise FormalGateError("Evaluator package hashes are incomplete")
    if not isinstance(runtime, dict) or set(runtime) != {"python", "isaac_sim", "numpy", "torch", "stable_baselines3", "gymnasium"}:
        raise FormalGateError("Evaluator runtime identifiers are incomplete")
    if not all(isinstance(value, str) and value and not value.startswith("unavailable")
               for value in [*runtime.values(), identity.get("gpu"), identity.get("driver"),
                             identity.get("device"), identity.get("platform")]):
        raise FormalGateError("Evaluator runtime or GPU identity is unavailable")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_targets(records, round_number):
    """Validate the attempted prefix and the exact unattempted suffix."""
    if not isinstance(records, list) or len(records) != TARGETS_PER_ROUND:
        raise FormalGateError(f"Round {round_number} needs all {TARGETS_PER_ROUND} target records")
    ended = False
    for target, row in enumerate(records, 1):
        where = f"Round {round_number}, target {target}"
        if not isinstance(row, dict) or type(row.get("target")) is not int or row["target"] != target:
            raise FormalGateError(f"{where} is missing or out of order")
        # After a failed leg, later slots must contain only their ID and unattempted status. No
        # synthetic failure times enter the statistics.
        if ended:
            if row != {"target": target, "status": "unattempted"}:
                raise FormalGateError(f"{where} must be unattempted after the first failure")
            continue
        outcome = row.get("outcome")
        if row.get("status") != "attempted" or outcome not in ("success", "collision", "timeout"):
            raise FormalGateError(f"{where} lacks a valid attempted outcome")
        actions = row.get("actions")
        if type(actions) is not int or not 1 <= actions <= PROTOCOL["target_deadline_actions"]:
            raise FormalGateError(f"{where} has an invalid action count")
        contact, clearance = row.get("contact"), row.get("clearance_breach")
        if type(contact) is not bool or type(clearance) is not bool or (
            (outcome == "collision") != (contact or clearance)
        ):
            raise FormalGateError(f"{where} has inconsistent contact or clearance flags")
        # A timeout must exhaust its entire budget even if other outcomes can stop early.
        if outcome == "timeout" and actions != PROTOCOL["target_deadline_actions"]:
            raise FormalGateError(f"{where} timed out before the deadline")
        measured_time = row.get("time_s")
        if not _number(measured_time) or not math.isclose(
            measured_time, actions * PROTOCOL["action_period_s"], abs_tol=1e-8
        ):
            raise FormalGateError(f"{where} has inconsistent simulated time")
        for field in ("path_length_m", "average_speed_m_s", "final_goal_distance_m", "return"):
            value = row.get(field)
            if not _number(value) or (field != "return" and value < 0):
                raise FormalGateError(f"{where} has an invalid {field}")
        if not math.isclose(row["average_speed_m_s"], row["path_length_m"] / measured_time, abs_tol=1e-8):
            raise FormalGateError(f"{where} has inconsistent average speed")
        if outcome == "success" and not inside_goal_radius(row["final_goal_distance_m"]):
            raise FormalGateError(f"{where} succeeded outside goal tolerance")
        rewards = row.get("reward_components")
        if not isinstance(rewards, dict) or not all(map(_number, rewards.values())):
            raise FormalGateError(f"{where} has invalid reward components")
        ended = outcome != "success"


# Validate each input independently before testing equality. Identical incomplete journals must
# never qualify a trial.
def _validate_replay_run(manifest, run):
    if not isinstance(run, dict) or run.get("manifest_sha256") != manifest["sha256"]:
        raise FormalGateError("Replay run is malformed or used a different manifest")
    try:
        canonical(run)
    except (TypeError, ValueError) as error:
        raise FormalGateError("Replay run is not finite canonical JSON") from error
    if run.get("invalidated_rounds") != []:
        raise FormalGateError("Replay run had invalidated rounds or lacks attempt history")
    if run.get("policy") != {"kind": "scripted"} or run.get("trace_scope") != TRACE_SCOPE:
        raise FormalGateError("Replay requires the current scripted controller and trace scope")
    _validate_compatibility(run.get("compatibility"))
    process = run.get("process")
    if not isinstance(process, dict) or not isinstance(process.get("run_id"), str) or not process["run_id"]:
        raise FormalGateError("Replay run has no process identity")
    environment = run.get("environment")
    if not isinstance(environment, dict) or environment_mismatches(manifest, environment):
        raise FormalGateError("Replay environment differs from the manifest")
    rounds = run.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != ROUNDS:
        raise FormalGateError("Replay must complete all four rounds")
    for number, (row, spec) in enumerate(zip(rounds, manifest["rounds"]), 1):
        if (not isinstance(row, dict) or type(row.get("round")) is not int or row["round"] != number
                or row.get("status") != "complete" or type(row.get("attempt")) is not int or row["attempt"] != 1
                or row.get("crowd_seed") != spec["crowd_seed"]
                or not all(is_sha256(row.get(name)) for name in ROUND_DIGESTS)):
            raise FormalGateError(f"Replay round {number} is malformed or out of order")
        _validate_targets(row.get("targets"), number)
        # One sample when each target starts and one after each action.
        attempted = [target for target in row["targets"] if target["status"] == "attempted"]
        if type(row.get("samples")) is not int or row["samples"] != len(attempted) + sum(
                target["actions"] for target in attempted):
            raise FormalGateError(f"Replay round {number} has an inconsistent sample count")


def replay_receipt(manifest, first, second):
    """Qualify two complete scripted runs whose robot, observation and crowd digests match."""
    validate(manifest)
    for name, run in (("First", first), ("Second", second)):
        try:
            _validate_replay_run(manifest, run)
        except FormalGateError as error:
            raise FormalGateError(f"{name} run: {error}") from error
    # Comparing a file with itself would pass every numerical check without exercising a fresh
    # process.
    if first["process"]["run_id"] == second["process"]["run_id"]:
        raise FormalGateError("Both summaries come from the same process run")
    if first["environment"] != second["environment"] or first["compatibility"] != second["compatibility"]:
        raise FormalGateError("Replay runs used different environment or evaluator identities")
    for a, b in zip(first["rounds"], second["rounds"]):
        # Match both summary values and the three trajectories. A changed input can leave all
        # terminal outcomes unchanged.
        different = [name for name in ROUND_DIGESTS if a[name] != b[name]]
        if different or a["targets"] != b["targets"]:
            raise FormalGateError(
                f"Replay round {a['round']}: {', '.join(different) or 'target records'} differ")
    return seal({
        "schema": RECEIPT_SCHEMA,
        "status": "qualified",
        "manifest_sha256": manifest["sha256"],
        "manifest_id": manifest["manifest_id"],
        "environment": first["environment"],
        "compatibility": first["compatibility"],
        "trace_scope": TRACE_SCOPE,
        "coverage": [{"round": row["round"], "actions": sum(t.get("actions", 0) for t in row["targets"]),
                      "attempted": sum(t["status"] == "attempted" for t in row["targets"]),
                      "samples": row["samples"]}
                     for row in first["rounds"]],
        "runs": [{"run_id": run["process"]["run_id"], "summary_sha256": digest(run),
                  "rounds": [{name: row[name] for name in ROUND_DIGESTS} for row in run["rounds"]]}
                 for run in (first, second)],
    })


def require_formal(manifest, receipt, current_environment, compatibility=None):
    """Fail closed for formal checkpoint evaluation on unqualified inputs."""
    validate(manifest)
    # Scoring needs the full paths, a qualified receipt and the same resolved assets. The diagnostic
    # runner can operate with fewer inputs.
    if manifest["purpose"] != "formal" or manifest.get("split") not in ("validation", "test"):
        raise FormalGateError("Formal evaluation requires a validation or test manifest")
    if any("continuations" not in round_spec for round_spec in manifest["rounds"]):
        raise FormalGateError("Formal evaluation requires full-round frozen pedestrian continuations")
    if not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA:
        raise FormalGateError("Formal evaluation requires a v3 replay receipt; requalify legacy receipts")
    try:
        intact = receipt.get("sha256") == digest(receipt)
    except (TypeError, ValueError):
        intact = False
    if not intact:
        raise FormalGateError("Replay receipt is malformed or altered")
    if receipt.get("status") != "qualified" or receipt.get("manifest_sha256") != manifest["sha256"]:
        raise FormalGateError("Replay receipt does not qualify this manifest")
    if (receipt.get("environment") != current_environment or current_environment.get("asset_coverage") != "complete"
            or environment_mismatches(manifest, current_environment)):
        raise FormalGateError("Current locked environment differs from the receipt or manifest")
    _validate_compatibility(compatibility)
    if receipt.get("trace_scope") != TRACE_SCOPE or receipt.get("compatibility") != compatibility:
        raise FormalGateError("Evaluator code, runtime or trace scope changed; requalification required")
    # The receipt certifies the observed prefix of each round. No checksum describes a target the
    # script never attempted.
    runs, coverage = receipt.get("runs"), receipt.get("coverage")
    if (not isinstance(runs, list) or len(runs) != 2 or any(
        not isinstance(run, dict) or not isinstance(run.get("run_id"), str) or not run["run_id"]
        or not is_sha256(run.get("summary_sha256")) or not isinstance(run.get("rounds"), list)
        or len(run["rounds"]) != ROUNDS or not all(
            isinstance(row, dict) and set(row) == set(ROUND_DIGESTS) and all(map(is_sha256, row.values()))
            for row in run["rounds"]) for run in runs
    ) or runs[0]["run_id"] == runs[1]["run_id"] or runs[0]["rounds"] != runs[1]["rounds"]):
        raise FormalGateError("Replay receipt has malformed or mismatched run identities")
    if not isinstance(coverage, list) or len(coverage) != ROUNDS or any(
        not isinstance(row, dict) or type(row.get("round")) is not int or row["round"] != number
        or type(row.get("attempted")) is not int or not 1 <= row["attempted"] <= TARGETS_PER_ROUND
        or type(row.get("actions")) is not int
        or not row["attempted"] <= row["actions"] <= row["attempted"] * PROTOCOL["target_deadline_actions"]
        or type(row.get("samples")) is not int or row["samples"] != row["attempted"] + row["actions"]
        for number, row in enumerate(coverage, 1)
    ):
        raise FormalGateError("Replay receipt is missing valid per-round coverage")
