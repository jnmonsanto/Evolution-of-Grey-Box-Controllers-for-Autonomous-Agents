"""No-learning, long-horizon crowd and physical route qualification probes."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def crowd_probe(backend, manifest, seconds):
    """Sample all crowd coordinates after every 60 physics ticks."""
    import numpy as np

    rounds = []
    for spec in manifest["rounds"]:
        pedestrians = backend.pedestrians
        backend.start_round(manifest["robot_start"], spec["crowd"],
                            spec["crowd_continuation_seed"], manifest["targets"][0]["route"],
                            spec.get("continuations"))
        pedestrians.start_route_capture()
        # Keep per-second snapshots and path identities for this long crowd probe. TrainingPaths
        # separately records every tick of an actual PPO run.
        states, paths = [], []
        for _ in range(seconds):
            for _ in range(60):
                pedestrians.step(1 / 60)
                backend.world.step(render=False)
            states.append(np.column_stack((pedestrians.positions, pedestrians.waypoints)).tolist())
            paths.append(hashlib.sha256(json.dumps(pedestrians.snapshot()["paths"]).encode()).hexdigest())
        rounds.append({"round": spec["round"], "samples": states, "route_hashes": paths,
                       "continuations": pedestrians.stop_route_capture()})
    return {"manifest_sha256": manifest["sha256"], "seconds": seconds, "rounds": rounds}


def extend_panel(backend, archived):
    """Keep the original tour starts and paths. Add only the missing walking distance."""
    from .evaluation_manifest import PROTOCOL, ROUND_BUDGET_S, seal, validate

    rounds = []
    for spec in archived["rounds"]:
        paths = backend.pedestrians.plan_continuations(
            spec["crowd"], spec["crowd_continuation_seed"], ROUND_BUDGET_S,
            prefix=spec["continuations"])
        rounds.append(dict(spec, continuations=paths, continuation_seconds=ROUND_BUDGET_S))
    return validate(seal(dict(archived, protocol=PROTOCOL, rounds=rounds,
                              manifest_id=archived["manifest_id"] + "-120s",
                              extended_from_sha256=archived["sha256"])))


def freeze_walks(backend, manifest, output):
    """Seal the authoritative tour with exact pedestrian continuations."""
    from .evaluation_manifest import PROTOCOL, seal, write

    # Budget for the latest possible arrival on every leg, independent of how far the controller got
    # in an earlier run.
    duration = PROTOCOL["targets_per_round"] * PROTOCOL["target_deadline_actions"] * PROTOCOL["action_period_s"]
    # Keep a link to the original starts. Adding exact walks creates a new scenario checksum.
    manifest["initial_state_manifest_sha256"] = manifest["sha256"]
    for spec in manifest["rounds"]:
        spec["continuations"] = backend.pedestrians.plan_continuations(
            spec["crowd"], spec["crowd_continuation_seed"], duration)
        spec["continuation_seconds"] = int(duration)
    write(output, seal(manifest))


def course_probe(backend, routes, repeats, conservative=False, witness_dir=None):
    """Run wider geometric alternatives and measure actual physical progress."""
    import numpy as np
    from omni.anim.navigation.core import NavAgentDesc

    from .sequential import route_follow_policy

    results = []
    # These numbered routes belong to the geometry diagnostic. They do not select a subset of a
    # formal policy score.
    cases = ((1, 0.54), (1, 0.66), (22, 0.54)) if conservative else ((1, 0.44), (22, 0.54))
    if witness_dir is not None:
        cases = [(int(path.stem.split("-")[-1]), None) for path in sorted(witness_dir.glob("witness-*.json"))]
        if not cases:
            raise ValueError("No frozen feasibility witnesses were found")
    for route_id, radius in cases:
        original = np.asarray(routes[route_id - 1])
        nav = backend.navigation
        if witness_dir is None:
            candidate = nav.path(original[0], original[-1], NavAgentDesc(
                radius=radius, height=nav.mesh.get_agent_min_height(), collision_gap=0.0))
        else:
            candidate = np.asarray(json.loads((witness_dir / f"witness-{route_id:02}.json").read_text()))
            # A saved detour is comparable only if its endpoints still represent the original
            # problem.
            if not np.allclose(candidate[[0, -1]], original[[0, -1]], atol=1e-4):
                raise ValueError(f"Witness {route_id} changed an audit endpoint")
        if candidate is None:
            results.append({"route": route_id, "status": "no NavMesh candidate"})
            continue
        # The diagnostic keeps the prior audit endpoints but may take a wider corridor.
        candidate[0], candidate[-1] = original[0], original[-1]
        for repeat in range(repeats):
            observation, info = backend.reset(route=candidate, crowd_seed=123456 + repeat)
            poses = [info["pose"].tolist()]
            minimum = float("inf")
            for _ in range(backend.max_steps):
                action = route_follow_policy(observation)
                if conservative:
                    # Deliberately slow and align more closely before moving across a corner.
                    heading = math.atan2(observation["goal"][1], observation["goal"][0])
                    action = [-0.04 if abs(heading) < 0.16 else -1.0, action[1]]
                observation, _, ended, truncated, info = backend.step(action)
                poses.append(info["pose"].tolist())
                minimum = min(minimum, info["clearance_m"])
                if ended or truncated:
                    break
            results.append({"route": route_id, "repeat": repeat, "radius_m": radius,
                            "success": info["is_success"], "contact": info["contact"],
                            "contact_body": info["contact_body"], "collision": info["collision"],
                            "timeout": info["timeout"], "time_s": info["time_s"],
                            "clearance_m": minimum, "path": candidate.tolist(), "poses": poses})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("crowd", "course", "freeze-walks", "extend-validation", "extend-test"))
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--crowd-config", required=True, type=Path)
    parser.add_argument("--asset-lock", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--portable-root", required=True, type=Path)
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--count", default=34, type=int)
    parser.add_argument("--conservative", action="store_true")
    parser.add_argument("--witness-dir", type=Path)
    parser.add_argument("--seconds", default=120, type=int)
    args = parser.parse_args()
    if args.output.exists() or args.seconds < 1:
        parser.error("Use a fresh output and a positive replay duration")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "MinimalRendering",
                         "disable_viewport_updates": True, "active_gpu": args.gpu,
                         "physics_gpu": args.gpu, "multi_gpu": False,
                         "extra_args": ["--portable-root", str(args.portable_root),
                                        "--enable", "isaacsim.core.api", "--enable", "isaacsim.core.prims",
                                        "--enable", "isaacsim.sensors.experimental.physics",
                                        "--enable", "omni.anim.navigation.core"]})
    backend = None
    status = 1
    try:
        from .evaluation_manifest import (TARGET_DEADLINE_ACTIONS, load, load_archived_panel,
                                          load_test_for_extension, write)
        from .isaac_episode import IsaacEpisode
        from .usd_assets import fingerprint

        # Resolve dependencies in Kit before accepting precomputed paths. An unchanged top-level USD
        # can refer to changed shapes.
        lock = fingerprint(args.scene)
        if lock != json.loads(args.asset_lock.read_text()):
            raise ValueError("Current USD dependencies differ from the asset lock")
        backend = IsaacEpisode(args.scene, max_steps=TARGET_DEADLINE_ACTIONS, crowd_config=args.crowd_config, crowd_count=args.count)
        if args.probe in ("crowd", "freeze-walks", "extend-validation", "extend-test"):
            extensions = {"extend-validation": load_archived_panel, "extend-test": load_test_for_extension}
            manifest = extensions.get(args.probe, load)(args.input)
            if manifest["environment"]["asset_lock_sha256"] != lock["sha256"]:
                raise ValueError("Tour and asset lock differ")
            if args.probe in extensions:
                write(args.output, extend_panel(backend, manifest))
                status = 0
                return
            if args.probe == "freeze-walks":
                freeze_walks(backend, manifest, args.output)
                status = 0
                return
            result = crowd_probe(backend, manifest, args.seconds)
        else:
            result = course_probe(backend, json.loads(args.input.read_text()), repeats=1,
                                  conservative=args.conservative, witness_dir=args.witness_dir)
        with args.output.open("x") as stream:
            json.dump(result, stream, allow_nan=False)
        status = 0
    finally:
        if backend is not None:
            backend.close()
        app.close(exit_code=status)


if __name__ == "__main__":
    main()
