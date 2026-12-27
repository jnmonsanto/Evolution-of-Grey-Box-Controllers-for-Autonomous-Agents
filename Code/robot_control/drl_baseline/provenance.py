"""Run provenance: source revision/dirty state, runtimes, GPUs and file hashes."""

import hashlib
import importlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parents[2]
CHECKPOINT_SCHEMA = "drl_baseline.meng_checkpoint/2"
HOLDOUT_RULE = "endpoint-pair-within-0.5m-either-direction/1"
# Files next to the checkpoint that the formal gate re-hashes before loading it.
LINKED_FILES = ("parameters.json", "effective-config.json", "provenance.json", "training-routes.jsonl")
TRAINING_INPUTS = ("scene", "crowd_config", "evaluation_manifest", "validation_manifest", "asset_lock")
SPLIT_INPUTS = {"test": "evaluation_manifest", "validation": "validation_manifest"}


# Keep descriptive probes available on hosts missing an optional tool. Formal checks below reject
# missing required evidence.
def _run(command, cwd=REPOSITORY):
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error}"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_state(repository=REPOSITORY):
    """Git revision plus every staged, unstaged and untracked path, and package hashes."""
    status = _run(["git", "status", "--porcelain=v1", "--untracked-files=all"], repository)
    changed = [line for line in status.splitlines() if line] if not status.startswith("unavailable") else None
    # Report repository state separately from package bytes. Moving a checkout leaves module hashes
    # intact, while even comment edits change them.
    code_changes = None if changed is None else [line for line in changed if "Code/" in line]
    return {
        "commit": _run(["git", "rev-parse", "HEAD"], repository).strip(),
        "dirty_paths": changed,
        "clean": changed == [],
        "code_dirty": None if code_changes is None else bool(code_changes),
        # Keyed by module file name so a receipt survives a different checkout location.
        "package_sha256": {path.name: file_sha256(path) for path in sorted(PACKAGE.glob("*.py"))},
    }


def isaac_version():
    for parent in Path(sys.executable).resolve().parents:
        version = parent / "VERSION"
        if version.is_file():
            return {"root": str(parent), "version": version.read_text().strip()}
    return None


# Record the libraries actually loaded by this interpreter. A requirements file describes intended
# versions only.
def runtime_versions():
    versions = {"python": sys.version.split()[0], "platform": platform.platform(), "isaac_sim": isaac_version()}
    for name in ("numpy", "torch", "stable_baselines3", "gymnasium"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception as error:  # Report a missing package rather than failing the run.
            versions[name] = f"unavailable: {type(error).__name__}"
    return versions


def gpus():
    output = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                   "--format=csv,noheader"])
    return output.strip().splitlines()


def collect(argv, parameters, files):
    """Return a provenance record. files maps a label to a path to hash."""
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "argv": list(argv),
        "parameters": parameters,
        "source": source_state(),
        "runtime": runtime_versions(),
        "gpus": gpus(),
        "files_sha256": {label: file_sha256(path) for label, path in files.items()},
    }


def evaluator_identity(gpu, device):
    """Separate strict replay inputs from descriptive source and host evidence."""
    from .evaluation_manifest import COMPATIBILITY_POLICY

    source = source_state()
    runtime = runtime_versions()
    isaac = runtime.pop("isaac_sim")
    platform_name = runtime.pop("platform")
    runtime["isaac_sim"] = isaac["version"] if isaac else None
    # GPU indices are local to the host. Compare the selected model and driver across processes and
    # retain the index as context.
    hardware = _run(["nvidia-smi", "-i", str(gpu), "--query-gpu=name,driver_version",
                     "--format=csv,noheader,nounits"]).strip().split(",")
    model, driver = (part.strip() for part in hardware) if len(hardware) == 2 else (None, None)
    return {
        "source": source,
        "isaac_installation": isaac,
        "gpu_index": gpu,
        "compatibility": {"policy": COMPATIBILITY_POLICY, "package_sha256": source["package_sha256"],
                          "runtime": runtime, "platform": platform_name, "gpu": model,
                          "driver": driver, "device": device},
    }


def write_run_parameters(output, parameters):
    """Write and return the effective parameters used by the production path."""
    (output / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
    return parameters


def audit_training_routes(path, held_out=None):
    """Count conflicts, independently checking the journal against supplied training splits."""
    from .hospital_navigation import endpoint_conflict

    episodes = conflicts = 0
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if (not isinstance(row, dict) or type(row.get("episode")) is not int or row["episode"] != number
                    or type(row.get("held_out_endpoint_conflict")) is not bool
                    or not isinstance(row.get("route"), list) or len(row["route"]) < 2):
                raise ValueError(f"training-routes.jsonl row {number} is malformed or out of order")
            conflict = row["held_out_endpoint_conflict"]
            # When sealing the run, re-evaluate both orientations from saved endpoints. Reading an
            # existing record also checks its ordered episode flags.
            if held_out is not None:
                computed = bool(endpoint_conflict(row["route"][0], row["route"][-1], held_out))
                if computed != conflict:
                    raise ValueError(f"training-routes.jsonl row {number} has an incorrect held-out flag")
                conflict = computed
            episodes += 1
            conflicts += conflict
    return {"episodes": episodes, "endpoint_conflicts": conflicts}


def training_block(environment, splits, journal, output, actions):
    """Describe the training condition, the excluded tours and the closed training journals.

    splits maps "test" and "validation" to (loaded manifest, manifest path). journal holds the
    trainer's own episode and action counts, which must agree with the files on disk.
    """
    from .evaluation_manifest import held_out_pairs, tour_geometry_sha256

    pairs = [pair for manifest, _ in splits.values() for pair in held_out_pairs(manifest)]
    # Compare independently reconstructed route counts with the trainer's counters before accepting
    # the split evidence.
    audit = audit_training_routes(output / "training-routes.jsonl", pairs)
    if audit != {"episodes": journal["episodes"], "endpoint_conflicts": 0}:
        raise RuntimeError(f"Training route journal is incomplete or sampled a held-out pair: {audit}")
    with (output / "training-actions.jsonl").open("rb") as stream:
        rows = sum(1 for _ in stream)
    if not rows == journal["actions"] == actions:
        raise RuntimeError(f"Training action journal has {rows} rows for {actions} learning actions")
    journals = {"training-actions.jsonl": {
        "sha256": file_sha256(output / "training-actions.jsonl"), "rows": rows}}
    from .training_paths import INDEX, JOURNAL, read_index
    # New populated runs also bind the compressed pedestrian journal and its completion index. Older
    # records can predate path capture.
    if (output / INDEX).exists():
        paths = read_index(output)
        if paths["episodes"] != audit["episodes"] or paths["actions"] != actions:
            raise RuntimeError("Training paths disagree with training journals")
        journals[JOURNAL] = {"sha256": paths["sha256"], "rows": paths["episodes"],
                             "index_sha256": file_sha256(output / INDEX)}
    return {
        "environment": {key: environment[key] for key in
                        ("scene_sha256", "crowd_config_sha256", "asset_lock_sha256", "crowd_count")},
        "splits": {name: {"manifest_sha256": manifest["sha256"], "file_sha256": file_sha256(path),
                          "geometry_sha256": tour_geometry_sha256(manifest)}
                   for name, (manifest, path) in splits.items()},
        "holdout": {"rule": HOLDOUT_RULE, **audit},
        "journals": journals,
    }


def record_checkpoint(output, model, checkpoint, training=None):
    """Publish training evidence only after the final checkpoint reload check passes."""
    from .evaluation_manifest import seal

    linked = LINKED_FILES if training is not None else LINKED_FILES[:3]
    evidence = seal({
        "schema": CHECKPOINT_SCHEMA,
        "checkpoint_sha256": file_sha256(checkpoint),
        "actions": model.num_timesteps,
        "seed": model.seed,
        "files_sha256": {name: file_sha256(output / name) for name in linked},
        # None for the static fixture, which has no held-out tours and cannot pass the formal gate.
        "training": training,
    })
    # Publish by rename so a reader cannot open a partially written final record.
    temporary = output / "checkpoint-record.tmp"
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    temporary.replace(output / "checkpoint-record.json")


def verify_checkpoint(checkpoint, seeds):
    """Check every link from the checkpoint bytes to its recorded Meng training run."""
    from .evaluation_manifest import REQUIRED_MODULES, TARGET_DEADLINE_ACTIONS, FormalGateError, digest, is_sha256
    from .ppo_config import MENG_POLICY_CLASS, MENG_PPO, StepLearningRate, meng_policy_kwargs

    folder = Path(checkpoint).parent

    def read(name):
        document = json.loads((folder / name).read_text())
        if not isinstance(document, dict):
            raise ValueError(f"{name} is not a JSON object")
        return document

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def integer(value):
        return type(value) is int

    try:
        # Start from the exact selected ZIP, then follow its evidence back to the training
        # configuration, run inputs and split audit.
        record = read("checkpoint-record.json")
        require(record.get("schema") == CHECKPOINT_SCHEMA,
                f"expected {CHECKPOINT_SCHEMA}; older records cannot enter formal evaluation")
        require(is_sha256(record.get("sha256")) and record["sha256"] == digest(record),
                "record digest mismatch")
        require(record.get("checkpoint_sha256") == file_sha256(checkpoint),
                "record does not match checkpoint bytes")
        files = record.get("files_sha256")
        require(isinstance(files, dict) and set(files) == set(LINKED_FILES),
                "linked training files are incomplete")
        for name in LINKED_FILES:
            require(is_sha256(files[name]) and files[name] == file_sha256(folder / name),
                    f"{name} changed after the checkpoint was recorded")
        parameters, config, provenance = (read(name) for name in LINKED_FILES[:3])

        # A checkpoint from the short demonstration can load correctly while still being ineligible
        # for formal scoring.
        actions, seed = MENG_PPO["total_timesteps"], record.get("seed")
        require(integer(seed) and seed in seeds, "seed is not one of the Meng seeds")
        require(integer(record.get("actions")) and record["actions"] == actions,
                "checkpoint is not the final full-budget policy")
        require(integer(config.get("seed")) and integer(parameters.get("seed"))
                and config["seed"] == parameters["seed"] == seed, "seed differs between training files")
        # This checks the shared recipe keys and learning-rate schedule. The recorded GAE,
        # clipping and periodic save interval are outside this comparison.
        require(parameters.get("meng") is True and parameters.get("steps") == actions
                and parameters.get("episode_max_steps") == TARGET_DEADLINE_ACTIONS
                and config.get("algorithm") == "PPO" and config.get("policy_class") == MENG_POLICY_CLASS
                and config.get("policy_kwargs") == meng_policy_kwargs()
                and all(config.get(key) == value for key, value in MENG_PPO.items() if key != "total_timesteps")
                and config.get("learning_rate") == StepLearningRate(actions).describe(),
                "checkpoint was not recorded with the full Meng recipe")
        require(provenance.get("parameters") == parameters, "provenance holds different parameters")

        source = provenance.get("source")
        require(isinstance(source, dict) and source.get("clean") is True and source.get("dirty_paths") == [],
                "training source was not a clean revision")
        require(isinstance(source.get("commit"), str) and re.fullmatch(r"[0-9a-f]{40}", source["commit"]),
                "training commit is not a full Git object id")
        # Require an identifiable training revision and package. Report later evaluator edits
        # independently through changed_modules().
        package = source.get("package_sha256")
        require(isinstance(package, dict) and REQUIRED_MODULES <= set(package)
                and all(map(is_sha256, package.values())), "training package hashes are incomplete")
        runtime = provenance.get("runtime")
        require(isinstance(runtime, dict) and isinstance(runtime.get("isaac_sim"), dict)
                and all(isinstance(value, str) and value and not value.startswith("unavailable") for value in (
                    runtime["isaac_sim"].get("version"),
                    *(runtime.get(key) for key in ("python", "platform", "numpy", "torch",
                                                   "stable_baselines3", "gymnasium")))),
                "training runtime identity is incomplete")
        inputs = provenance.get("files_sha256")
        require(isinstance(inputs, dict) and set(inputs) == set(TRAINING_INPUTS)
                and all(map(is_sha256, inputs.values())), "training input hashes are incomplete")

        training = record.get("training")
        require(isinstance(training, dict) and set(training) == {"environment", "splits", "holdout", "journals"},
                "record has no Meng training block")
        environment = training["environment"]
        require(isinstance(environment, dict)
                and environment.get("scene_sha256") == inputs["scene"] == parameters.get("scene_sha256")
                and environment.get("crowd_config_sha256") == inputs["crowd_config"]
                and is_sha256(environment.get("asset_lock_sha256"))
                and integer(environment.get("crowd_count")) and environment["crowd_count"] >= 0
                and environment["crowd_count"] == parameters.get("crowd_count"),
                "training environment disagrees with the recorded inputs")
        # Each split records three distinct identities. Raw file bytes cover storage, the manifest
        # covers the complete scenario, and geometry isolates the robot route for density variants.
        splits = training["splits"]
        require(isinstance(splits, dict) and set(splits) == set(SPLIT_INPUTS), "training splits are incomplete")
        for name, label in SPLIT_INPUTS.items():
            entry = splits[name]
            require(isinstance(entry, dict)
                    and set(entry) == {"manifest_sha256", "file_sha256", "geometry_sha256"}
                    and all(map(is_sha256, entry.values())) and entry["file_sha256"] == inputs[label],
                    f"training {name} split identity is invalid")
        require(splits["test"]["geometry_sha256"] != splits["validation"]["geometry_sha256"],
                "validation and test share one tour geometry")
        holdout = training["holdout"]
        require(isinstance(holdout, dict) and set(holdout) == {"rule", "episodes", "endpoint_conflicts"}
                and holdout["rule"] == HOLDOUT_RULE and integer(holdout["episodes"]) and holdout["episodes"] >= 1
                and integer(holdout["endpoint_conflicts"]) and holdout["endpoint_conflicts"] == 0,
                "held-out endpoint audit is missing or reports a conflict")
        require(audit_training_routes(folder / "training-routes.jsonl")
                == {"episodes": holdout["episodes"], "endpoint_conflicts": 0},
                "training route journal disagrees with the recorded audit")
        journal = training["journals"]
        from .training_paths import INDEX, JOURNAL, read_index
        required = {"training-actions.jsonl"}
        # Use the training package to decide whether an indexed walking journal is required, even if
        # the evaluator is newer.
        if "training_paths.py" in package or JOURNAL in journal:
            index = read_index(folder)
            require(index["actions"] == actions and index["seed"] == seed
                    and index["episodes"] == holdout["episodes"]
                    and journal.get(JOURNAL) == {"sha256": index["sha256"], "rows": index["episodes"],
                                                 "index_sha256": file_sha256(folder / INDEX)},
                    "training paths do not match the checkpoint")
            required.add(JOURNAL)
        # The action log was read when training_block ran. This later check only inspects the
        # stored count and digest format. It cannot detect a truncated copy of that log.
        require(isinstance(journal, dict) and set(journal) == required
                and isinstance(journal["training-actions.jsonl"], dict)
                and is_sha256(journal["training-actions.jsonl"].get("sha256"))
                and journal["training-actions.jsonl"].get("rows") == actions,
                "training action journal record is invalid")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise FormalGateError(f"Checkpoint provenance invalid: {error}") from error
    return record


def changed_modules(checkpoint, compatibility):
    """Package modules whose bytes differ between the training run and this evaluator."""
    trained = json.loads((Path(checkpoint).parent / "provenance.json").read_text())["source"]["package_sha256"]
    current = compatibility["package_sha256"]
    return sorted(name for name in set(trained) | set(current) if trained.get(name) != current.get(name))


def evaluation_scope(record, manifest, environment, changed=()):
    """Relate a formal evaluation tour to the tours this checkpoint's training excluded.

    changed lists modules edited since training. It is reported with every result and never
    blocks an evaluation, because later work may extend the package after the policies exist.
    """
    from .evaluation_manifest import FormalGateError, tour_geometry_sha256

    training = record["training"]
    trained, split = training["environment"], manifest.get("split")
    scope = {"split": split, "geometry_sha256": tour_geometry_sha256(manifest),
             "training_crowd_count": trained["crowd_count"],
             "evaluation_crowd_count": environment["crowd_count"],
             "modules_changed_since_training": list(changed)}
    # Different scene bytes alone cannot establish that the robot navigated an unseen layout.
    # Same-scene scoring must match the excluded geometry.
    if environment["scene_sha256"] != trained["scene_sha256"]:
        return {**scope, "relation": "different-scene",
                "claim": "No endpoint relation to training is claimed; layout novelty needs separate review."}
    if environment.get("asset_lock_sha256") != trained["asset_lock_sha256"]:
        raise FormalGateError("Same scene file with a different asset lock than training; requalify the splits")
    recorded = {name: entry["geometry_sha256"] for name, entry in training["splits"].items()}
    if recorded.get(split) != scope["geometry_sha256"]:
        other = next((name for name, value in recorded.items() if value == scope["geometry_sha256"]), None)
        raise FormalGateError(
            f"This tour is the training-time {other} geometry relabelled as {split}" if other else
            "This tour was not excluded during the checkpoint's training; "
            "copy a training-time split with --tour-template")
    # A copied tour can preserve all endpoints and waypoints while changing the crowd. Label that
    # case explicitly in the summary.
    exact = manifest["sha256"] == training["splits"][split]["manifest_sha256"]
    return {**scope, "relation": "training-time-split" if exact else "same-geometry-condition-variant",
            "claim": f"Start/goal pairs were excluded from training ({training['holdout']['rule']}); "
                     "corridors and the layout are shared."}
