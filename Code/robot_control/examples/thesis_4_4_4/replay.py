"""Replay the Section 4.6.4 checkpoint in one fresh Isaac process per procedure."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import traceback

from records import DATA, check, read, table10, verify


def independent(backend, policy, panel):
    """Restart each leg with the recorded first crowd and its original 60 Hz offset."""
    import numpy as np
    from drl_baseline.sequential import run_round

    rounds = []
    first = panel["rounds"][0]
    for target in panel["targets"]:
        start = backend.round_start(target["route"])
        source = first
        ticks = 0

        # Use horizontal centre distances to the proposed robot start. A blocked start would change
        # the initial collision risk.
        def gap(positions):
            delta = np.asarray(positions)[:, :2] - start["position"][:2]
            return np.linalg.norm(delta, axis=1).min()

        # Check the same spawn rule across the four crowds. Only the
        # first recorded crowd was used for the separate starts in this panel.
        if gap(first["crowd"]["positions"]) < 1:
            check(all(gap(r["crowd"]["positions"]) < 1 for r in panel["rounds"]), "Unexpected spawn")
            crowd = backend.pedestrians
            crowd.restore(first["crowd"], first["crowd_continuation_seed"], first["continuations"])
            # Advance only pedestrian trajectories in 1/60 s increments before restoring the robot.
            # Preserve the remaining paths at that precise offset.
            while gap(crowd.positions) < 1:
                check(ticks < 3600, "Spawn blocked for 60 s")
                crowd.step(1 / 60)
                ticks += 1
            source = dict(first, crowd=crowd.snapshot(),
                          continuations=[list(paths) for paths in crowd.frozen_routes])
        manifest = dict(robot_start=start, targets=[target], protocol=panel["protocol"])
        result = run_round(backend, policy, manifest, source)
        result.update(leg=target["index"], offset_ticks=ticks)
        rounds.append(result)
    return rounds


def compare(mode, rounds, output, steps):
    cursor = 0
    expected = read("validation.json")[mode]
    observed = []
    for r in rounds:
        for t in r["targets"]:
            if t["status"] == "attempted":
                # The wrapper logs actions continuously. Partition that stream by attempted leg
                # without allocating samples to any unvisited target.
                segment = steps[cursor:cursor + t["actions"]]
                cursor += t["actions"]
                observed.append({"start_distance_m": segment[0][0],
                                 "last_clearance_m": segment[-1][1],
                                 "min_forward": min(s[2] for s in segment),
                                 "max_forward": max(s[2] for s in segment),
                                 **{k: r[k] for k in ("round", "leg", "crowd_seed", "offset_ticks",
                                 "trace_sha256", "observation_sha256", "crowd_sha256") if k in r},
                                 **{k: t[k] for k in ("target", "actions", "time_s", "outcome",
                                                       "clearance_breach", "contact", "contact_body",
                                                       "final_goal_distance_m", "path_length_m")}})
    check(cursor == len(steps), "Unexpected extra actions")
    table10(mode, observed)
    differences = []
    if len(observed) != len(expected):
        differences.append(f"attempts: {len(observed)} vs {len(expected)}")
    for i, (new, old) in enumerate(zip(observed, expected), 1):
        for key in old:
            # Keep the historical equality test strict, including full-precision floats and all
            # trace digests. The saved comparison records differences before raising.
            if old[key] != new.get(key):
                differences.append(f"attempt {i} {key}: {new.get(key)} vs {old[key]}")
    report = dict(mode=mode, formal=False, attempts=observed, differences=differences)
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    check(not differences, f"{len(differences)} differences, see {output / 'comparison.json'}")
    print("MATCH", mode, len(observed), "attempts including all trace hashes", flush=True)


def drive(backend, panel, args):
    import numpy as np
    from stable_baselines3 import PPO
    from drl_baseline import sequential

    model = PPO.load(DATA / "turtlebot4_ppo.zip", device="cpu")
    check(model.num_timesteps == 1024 and model.seed == 10, "Unexpected checkpoint")
    with np.load(DATA / "inputs.npz") as samples:
        actions = model.predict(dict(samples), deterministic=True)[0]
    # This small fixed-input tolerance checks deserialisation only. A passing prediction check does
    # not imply equality of closed-loop trajectories.
    error = np.max(np.abs(actions - np.asarray(read("weights.json")["actions"][-1])))
    print("Maximum absolute prediction difference", error, flush=True)
    check(error <= 1e-6, "Reloaded commands differ")

    def policy(obs):
        check(set(obs) == {"goal", "lidar"} and backend.route_progress.lookahead == .5, "Policy inputs")
        return model.predict(obs, deterministic=True)[0]

    steps = []
    step = backend.step

    # Observe the state on both sides of the actual step. The initial distance precedes motion,
    # while clearance belongs to the resulting scan.
    def measure(command):
        start = math.dist(backend._pose()[:2], backend.goal[:2])
        result = step(command)
        steps.append((start, float(result[-1]["clearance_m"]), 0.25 * (1 + float(command[0]))))
        return result

    backend.step = measure
    if args.mode == "linked":
        rounds, errors = sequential.evaluate(backend, policy, panel)
        check(not errors, "Invalidated attempt")
    else:
        rounds = independent(backend, policy, panel)
    compare(args.mode, rounds, args.output, steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "linked", "independent"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this procedure")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.gpu < 0 or args.output.exists() or not __debug__:
        parser.error("Use a nonnegative GPU index, new output directory and normal Python mode")
    verify()
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from drl_baseline import evaluation_manifest as em, train
    # Restrict this diagnostic to the supplied validation panel. The separate formal evaluator owns
    # access to the reserved split.
    panel = em.load_archived_panel(DATA / "A.json.gz")
    check(panel["split"] == "validation" and panel["manifest_id"] == "screened-fresh-A",
          "Expected validation panel A")
    from isaacsim import SimulationApp
    args.output.mkdir(parents=True)
    extra = ["--portable-root", str(args.output / "kit")]
    for ext in ("isaacsim.core.api", "isaacsim.core.prims", "isaacsim.sensors.experimental.physics",
                "omni.anim.navigation.core"):
        extra.extend(["--enable", ext])
    app = SimulationApp(dict(headless=True, disable_viewport_updates=True, renderer="MinimalRendering",
                             active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False, extra_args=extra))
    status = 1
    try:
        from archived_episode import ArchivedEpisode
        from drl_baseline.isaac_episode import SCAN_HZ, HISTORY_FRAMES, ACTION_TICKS, PHYSICS_HZ
        from drl_baseline.usd_assets import fingerprint
        check((SCAN_HZ, HISTORY_FRAMES, ACTION_TICKS, PHYSICS_HZ) == (10, 5, 6, 60), "Timing")
        args.scene, args.crowd_config, args.crowd_count = train.SCENE, train.CROWD_CONFIG, None
        # Confirm that referenced meshes and layers resolve to the recorded bytes before comparing
        # motion.
        args.verified_asset_lock = fingerprint(args.scene)
        check(args.verified_asset_lock == read("assets.json"), "Asset fingerprints differ")
        check(train.manifest_environment(args) == panel["environment"], "Environment differs")
        backend = ArchivedEpisode(args.scene.resolve(), max_steps=600, crowd_config=args.crowd_config,
                                  pose_source="ground-truth")
        try:
            backend.check_routes(panel["targets"])
            check(len(backend.pedestrians.positions) == 34, "Crowd count")
            if args.mode == "train":
                from repeat_fit import repeat
                repeat(backend, panel, args.output)
            else:
                drive(backend, panel, args)
        finally:
            backend.close()
        status = 0
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    main()
