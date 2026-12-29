"""Verify the TurtleBot 4 Isaac backend, audit routes, freeze evaluation manifests,
and train or evaluate PPO.

``evaluate`` is the legacy independent-route diagnostic. The Meng comparison
protocol is ``evaluate-sequential`` on a frozen manifest; it is labelled formal
only with a checkpoint and a replay receipt from ``qualify-replay``.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
import traceback

from .compute import check_cuda, check_policy, select_device
from .evaluation_manifest import TARGET_DEADLINE_ACTIONS
from .navigation_reward import REWARD_VERSION

# Default assets are resolved from this module so the CLI works across checkouts. Isaac imports stay
# inside functions until the chosen mode needs a simulator.
SCENE = (Path(__file__).resolve().parents[2]
         / "Isaac/pharmarobot-main/simulator/bringup/TurtleBot4/turtlebot4_hospital.usda")


CROWD_CONFIG = SCENE.parents[2] / "data_generation/config.yaml"
# One independent policy per seed in the full study (Meng Table 5). A crowd seed changes an episode,
# not the policy initialisation.
MENG_SEEDS = (10, 3407, 1337, 2023)

SCENARIOS = Path(__file__).with_name("hospital_scenarios.json")


# Legacy fixture only. Each entry is a world-frame displacement from the same spawn. The populated
# hospital instead uses a complete path and a crowd schedule.
def read_scenarios(path):
    scenarios = json.loads(path.read_text())
    if set(scenarios) != {"train", "evaluation"}:
        raise ValueError("Expected train and evaluation scenario sets")
    offsets = []
    for split in scenarios.values():
        if not isinstance(split, dict) or not split:
            raise ValueError("Each scenario set must contain named goal offsets")
        for offset in split.values():
            if (not isinstance(offset, list) or len(offset) != 2
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in offset)
                    or not 0.3 < math.hypot(*offset) <= 5):
                raise ValueError(f"Invalid goal offset: {offset}")
            offsets.append(tuple(offset))
    if len(offsets) != len(set(offsets)):
        raise ValueError("Scenario offsets must be distinct across both splits")
    return scenarios


def audit_action(observation):
    """Steer directly toward the goal to check clearance on these short routes."""
    x, y = observation["goal"]
    heading = math.atan2(y, x)
    yaw = max(-1.0, min(1.0, heading))
    return [0.0 if abs(heading) < 0.35 else -1.0, yaw]


# Independent diagnostics reset at each route. For the four linked rounds in §4.6.2 follow
# evaluate_tour() and sequential.run_round().
def evaluate(backend, args, scenarios):
    if args.mode == "audit":
        predict = audit_action
    else:
        from stable_baselines3 import PPO

        policy = PPO.load(args.checkpoint, device=args.device)
        check_policy(policy, args.device)

        def predict(observation):
            return policy.predict(observation, deterministic=True)[0]

    fields = ("scenario", "outcome", "steps", "sim_time_s", "return",
              "contact", "goal_distance_m", "path_length_m", "average_speed_m_s")
    counts = Counter()
    with (args.output / "evaluation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, offset in scenarios.items():
            # Select the actual route when the NavMesh is active. The fixture accepts just a
            # displacement.
            reset = {"route": offset} if backend.navigation else {"goal_offset": offset}
            observation, initial = backend.reset(seed=args.seed, **reset)
            previous = initial["pose"]
            total_reward = path_length = 0.0
            for step in range(1, backend.max_steps + 1):
                action = predict(observation)
                observation, reward, terminated, truncated, info = backend.step(action)
                total_reward += reward
                pose = info["pose"]
                path_length += math.hypot(*(pose[:2] - previous[:2]))
                previous = pose
                if terminated or truncated:
                    break
            else:
                raise RuntimeError(f"Scenario {name} did not end inside the step budget")
            outcome = "timeout" if info["timeout"] else "success" if info["is_success"] else "collision"
            counts[outcome] += 1
            writer.writerow({"scenario": name, "outcome": outcome, "steps": step,
                             "sim_time_s": info["time_s"], "return": total_reward,
                             "contact": info["contact"], "goal_distance_m": backend.distance,
                             "path_length_m": path_length, "average_speed_m_s": path_length / info["time_s"]})
            stream.flush()
    summary = {"protocol": "independent-route-diagnostic", "formal": False,
               "note": "Independent resets on startup-regenerated routes; not Meng's four-round sequential protocol.",
               "episodes": len(scenarios), "outcomes": {
        outcome: {"count": counts[outcome], "rate": counts[outcome] / len(scenarios)}
        for outcome in ("success", "collision", "timeout")
    }}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if args.mode == "audit" and counts["success"] != len(scenarios):
        raise RuntimeError("At least one route failed the direct-goal reachability audit")


# Five actions are enough to fill the history and force the static fixture's time limit. This check
# also runs before the legacy training and independent evaluation paths.
def _verify_reset_scans(backend, info):
    stamps = [stamp for stamp, _ in backend.history]
    assert info["history_scans"] == 5 and info["scan_time_s"] == info["time_s"] == 0, info
    assert stamps == [-0.4, -0.3, -0.2, -0.1, 0.0], stamps
    return stamps


def verify(backend, *, test_room=False):
    import numpy as np

    # A zero normalized action requests forward motion. Check the physical displacement and the
    # guidance signal independently.
    first, first_info = backend.reset(seed=4)
    reset_stamps = _verify_reset_scans(backend, first_info)
    observation, reward, terminated, truncated, step = backend.step([0, 0])
    assert observation["lidar"].shape == (1, 80, 80)
    assert np.count_nonzero(observation["lidar"]) > 0 and np.isfinite(reward), step
    assert step["time_s"] == 0.1 and step["history_scans"] == 5
    assert step["scan_time_s"] == 0.1
    assert step["pose"][0] > first_info["pose"][0], step
    initial_step = step["pose"].copy()
    estimated_forward = float(step["guidance_xyyaw"][0] - first_info["guidance_xyyaw"][0])
    assert estimated_forward > 0, step
    fusion = step.get("fusion")
    if backend.pose_source == "ground-truth":
        assert fusion is None
        np.testing.assert_array_equal(step["guidance_xyyaw"], np.asarray(step["pose"])[[0, 1, 3]])
    if backend.pose_source == "wheel-imu":
        assert fusion["imu_ticks"] == 6 and fusion["wheel_m"] > 0, step
    second, second_info = backend.reset(seed=4)
    _verify_reset_scans(backend, second_info)
    np.testing.assert_allclose(first_info["pose"], second_info["pose"], atol=1e-4)
    np.testing.assert_array_equal(first_info["goal_world_xy"], second_info["goal_world_xy"])
    np.testing.assert_array_equal(first["lidar"], second["lidar"])
    _, _, _, _, repeated = backend.step([0, 0])
    np.testing.assert_allclose(initial_step, repeated["pose"], atol=1e-4)
    np.testing.assert_allclose(step["guidance_xyyaw"], repeated["guidance_xyyaw"], atol=1e-4)
    assert not (terminated or truncated), step
    # After the repeated first command use four zero-speed requests. Check simulation timestamps
    # even if wall-clock speed varies.
    stamps = [repeated["scan_time_s"]]
    for _ in range(4):
        _, _, terminated, truncated, step = backend.step([-1, 0])
        stamps.append(step["scan_time_s"])
    assert stamps == [0.1, 0.2, 0.3, 0.4, 0.5], stamps
    assert len(backend.heading_beams) == 360
    assert step["history_scans"] == 5 and step["time_s"] == 0.5
    assert truncated and not terminated, step

    backend.reset(seed=4, goal_offset=(0.1, 0.0))
    _, _, terminated, truncated, goal = backend.step([-1, 0])
    assert terminated and not truncated and goal["is_success"]
    turns = []
    if backend.pose_source == "wheel-imu":
        for sign in (-1, 1):
            _, start = backend.reset(seed=4)
            for _ in range(4):
                _, _, ended, limit, record = backend.step([-1, sign * 0.4])
                assert not ended and not limit, record
            yaw = record["pose"][3] - start["pose"][3]
            estimate = record["guidance_xyyaw"][2] - start["guidance_xyyaw"][2]
            yaw = math.remainder(yaw, 2 * math.pi)
            estimate = math.remainder(estimate, 2 * math.pi)
            assert sign * yaw > 0 and sign * estimate > 0, record
            assert abs(estimate - yaw) < 0.01, (estimate, yaw)
            assert record["fusion"]["imu_ticks"] == 24
            turns.append(dict(true_rad=float(yaw), fused_rad=float(estimate)))
    if test_room:
        backend.reset(seed=4)
        # Deliberately put the robot near the fixture wall. Direct ticks first exercise the
        # callback, then a complete action checks the terminal flags.
        position = backend.spawn + np.array((0.50, 0, 0))
        backend.robot.set_world_pose(position, backend.orientation)
        backend._drive(0.5, 0)
        for _ in range(60):
            backend.world.step(render=False)
            if backend.pose_source == "wheel-imu":
                backend._update_fusion()
            if backend.contact:
                break
        assert backend.contact, "Robot did not report side contact with the fixture wall"
        _, _, terminated, truncated, collision = backend.step([1, 0])
        assert terminated and not truncated and collision["contact"] and collision["collision"]
    print(json.dumps({
        "pose_source": backend.pose_source, "fusion": fusion, "turns": turns,
        "guidance_forward_m": estimated_forward,
        "forward_m": float(initial_step[0] - first_info["pose"][0]),
        "reset_scan_times_s": reset_stamps, "scan_times_s": stamps, "rays": len(backend.heading_beams),
        "repeated_reset": True, "history_scans": step["history_scans"],
        "time_limit": True, "goal_termination": True,
        "fixture_contact": True if test_room else None,
    }), flush=True)


def verify_meng(backend):
    """Advance the crowd and test reset, routes and sensing without an optimizer."""
    import numpy as np

    crowd = backend.pedestrians
    assert len(crowd.positions) == 34
    assert len(backend.evaluation_routes) == 25
    counts = []
    attempts = []
    # A walker may approach the stationary robot. Retain every outcome and look for one unobstructed
    # five-action horizon for the timing assertions.
    for seed in MENG_SEEDS:
        first, info = backend.reset(seed=seed)
        reset_stamps = _verify_reset_scans(backend, info)
        path = backend.route.copy()
        initial = crowd.positions.copy()
        np.testing.assert_allclose(crowd.rigid_bodies.get_transforms()[crowd.indices, :3],
                                   crowd.targets[crowd.indices, :3], atol=1e-4)
        counts.append(backend.crowd_beams)
        assert np.count_nonzero(first["lidar"]) > 0
        for _ in range(5):
            _, reward, terminated, truncated, step = backend.step([-1, 0])
            assert step["history_scans"] == 5 and np.isfinite(reward), step
            parts = step["reward_components"]
            assert set(parts) == {"goal", "obstacle", "rotation", "heading", "conflict", "avoidance"}
            assert reward == sum(parts.values()) and not step["reward_decision"]["worse"]
            assert parts["conflict"] == 0., "Holding still cannot worsen the hold forecast"
            if not (terminated or truncated):
                decision = step["reward_decision"]
                cap = 3.2 * max(0., min(decision["gain"], decision["sub_gain"]))
                capped = min(decision["raw_heading"], cap)
                assert 0. <= decision["progress_scale"] <= 1.
                assert parts["heading"] == (capped * decision["progress_scale"] if capped > 0 else capped)
            counts.append(backend.crowd_beams)
            if terminated or truncated:
                break
        attempts.append({"seed": seed, "collision": step["collision"], "time_s": step["time_s"]})
        if terminated and not truncated and step["timeout"]:
            break
    else:
        raise AssertionError(f"No seed completed the stationary horizon test: {attempts}")

    assert step["time_s"] == 0.5 and step["history_scans"] == 5, step
    # Read back the actual kinematic bodies. An updated NumPy trajectory alone cannot prove a
    # pedestrian moved in the physics scene.
    physics_positions = crowd.rigid_bodies.get_transforms()[crowd.indices, :2]
    np.testing.assert_allclose(physics_positions, crowd.positions[:, :2], atol=1e-4)
    movement = np.linalg.norm(physics_positions - initial[:, :2], axis=1)
    assert np.all(movement > 0.02), movement

    repeat, repeated_info = backend.reset(seed=seed)
    _verify_reset_scans(backend, repeated_info)
    np.testing.assert_allclose(info["pose"], repeated_info["pose"], atol=1e-4)
    np.testing.assert_array_equal(path, backend.route)
    np.testing.assert_array_equal(initial, crowd.positions)
    np.testing.assert_array_equal(first["lidar"], repeat["lidar"])
    _, other_info = backend.reset(seed=next(other for other in MENG_SEEDS if other != seed))
    _verify_reset_scans(backend, other_info)
    assert not np.allclose(path[0], backend.route[0])
    counts.append(backend.crowd_beams)

    # Natural scans can be occluded. Verify visibility independently at a
    # controlled pose near a real PhysX pedestrian, also using the normal scanner.
    for x, y, z in crowd.positions:
        if max(counts) > 0:
            break
        backend._scan((x - 0.65, y, z, -backend.sweep_yaw))
        counts.append(backend.crowd_beams)
    assert max(counts) > 0, "No pedestrian returned a valid PhysX LiDAR beam"
    print(json.dumps({"reset_scan_times_s": reset_stamps, "reward_version": REWARD_VERSION,
                      "history_scans": step["history_scans"], "rays": len(backend.heading_beams),
                      "crowd_count": len(initial), "minimum_moved_m": float(movement.min()),
                      "pedestrian_beams": max(counts), "repeat_reset": True,
                      "evaluation_routes": len(backend.evaluation_routes),
                      "stationary_checks": attempts}), flush=True)


# Training has three boundaries. Gym converts resets and actions into Isaac calls, SB3 collects and
# optimises rollouts, and a fresh load checks the saved policy after learning.
def train(backend, args, scenarios):
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    from .hospital_navigation import corridor_overlap, endpoint_conflict
    from .policy import MengFeatures, MengFigure2Features, MengRolloutMasks, MirroredYawPolicy
    from .ppo_config import MENG_PPO, StepLearningRate, effective_config, meng_policy_kwargs
    from .provenance import collect, record_checkpoint

    manifest = getattr(args, "loaded_manifest", None)
    if backend.navigation:
        from .evaluation_manifest import held_out_pairs
        from .training_paths import TrainingPaths

        # Reserve the endpoint pairs of both tours. Keep any existing diagnostic exclusions as well.
        # Corridor overlap is measured independently.
        splits = (manifest, args.loaded_validation)
        manifest_pairs = [pair for split in splits for pair in held_out_pairs(split)]
        manifest_routes = [target["route"] for split in splits for target in split["targets"]]
        backend.held_out_pairs = list(backend.held_out_pairs) + manifest_pairs
        # Large trajectory journals stay with the local run rather than the shared summaries.
        route_log = (args.output / "training-routes.jsonl").open("x", buffering=1)
        step_log = (args.output / "training-actions.jsonl").open("x")
        episode_index = 0
        # Closed after learning so the reload check below stays out of the training journals.
        journal = {"open": True, "episodes": 0, "actions": 0}

    # The episode adapter receives clipped actions. SB3 retains the original Gaussian samples for
    # the likelihood ratios used in PPO updates.
    class NavigationEnv(gym.Env):
        action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        observation_space = gym.spaces.Dict({
            "lidar": gym.spaces.Box(0.0, 1.0, (1, 80, 80), dtype=np.float32),
            "goal": gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32),
        })

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if backend.navigation:
                nonlocal episode_index
                episode_index += 1
                # One Gym seed controls two draws per episode. Giving each simulator stream its own
                # seed separates route and pedestrian sampling.
                route_seed, crowd_seed = self.np_random.integers(0, 2**31 - 1, size=2)
                self.scenario = f"route-{route_seed}"
                self.episode_crowd_seed = backend.crowd_seed + int(crowd_seed)
                # A terminal last action can trigger an automatic Gym reset. Exclude it and the
                # later reload check from the learning evidence.
                if not journal["open"] or journal["actions"] >= args.steps:
                    return backend.reset(seed=route_seed, crowd_seed=self.episode_crowd_seed)
                result = paths.reset(route_seed, self.episode_crowd_seed)
                route = backend.route
                if journal["open"]:
                    # Log the actual sampled coordinates: a seed alone does not pin a NavMesh bake.
                    route_log.write(json.dumps({
                        "episode": episode_index, "scenario": self.scenario, "route_seed": int(route_seed),
                        "crowd_seed": self.episode_crowd_seed, "route": route.tolist(),
                        "held_out_endpoint_conflict": endpoint_conflict(route[0], route[-1], manifest_pairs),
                        "evaluation_corridor_overlap": corridor_overlap(route, manifest_routes),
                    }) + "\n")
                    route_log.flush()
                    journal["episodes"] += 1
                return result
            names = tuple(scenarios)
            self.scenario = names[self.np_random.integers(len(names))]
            return backend.reset(goal_offset=scenarios[self.scenario])

        def step(self, action):
            observation, reward, terminated, truncated, info = backend.step(action)
            info["scenario"] = self.scenario
            if backend.navigation:
                info["crowd_seed"] = self.episode_crowd_seed
            if backend.navigation and journal["open"]:
                paths.record(action, (observation, reward, terminated, truncated, info))
                # Preserve the actual guidance and motion for each target, including early stops.
                # The command was chosen from the preceding observation. Pose, guidance, sub-goal
                # and reward in this row describe the state after execution.
                demand = {
                    "episode": episode_index, "action_index": backend.steps,
                    "sim_time_s": info["time_s"], "pose": info["pose"].tolist(),
                    "guidance_xyyaw": info["guidance_xyyaw"].tolist(),
                    "sub_goal": backend.sub_goal.tolist(), "command": action.tolist(),
                    "reward": float(reward), "reward_components": info["reward_components"],
                    "reward_decision": info["reward_decision"], "contact_body": info["contact_body"],
                    "clearance_m": info["clearance_m"] if math.isfinite(info["clearance_m"]) else None,
                    "collision": bool(info["collision"]), "contact": bool(info["contact"]),
                    "success": bool(info["is_success"]), "timeout": bool(info["timeout"]),
                }
                if "fusion" in info:
                    demand["fusion"] = info["fusion"]
                if "ros_odom" in info:
                    # Preserve both projections so a reader can audit the
                    # topic input and the true-pose heading reward separately.
                    demand["ros_odom"] = info["ros_odom"]
                    demand["reward_sub_goal"] = info["reward_sub_goal"].tolist()
                step_log.write(json.dumps(demand) + "\n")
                journal["actions"] += 1
                if terminated or truncated:
                    step_log.flush()
            return observation, reward, terminated, truncated, info

    # Monitor writes one summary at an episode ending. An unfinished final episode still contributes
    # its actions to the PPO buffer and path journal.
    monitor_fields = ("scenario", "is_success", "collision", "contact", "timeout")
    if backend.navigation:
        monitor_fields += ("crowd_seed",)
    env = Monitor(NavigationEnv(), filename=str(args.output / "episodes"), info_keywords=monitor_fields)
    # The raster already contains floats in [0, 1]. Dividing them by 255 as for camera pixels would
    # erase the intended scale.
    policy_kwargs = {"features_extractor_class": MengFeatures, "normalize_images": False}
    if backend.navigation:
        policy_kwargs = meng_policy_kwargs(MengFigure2Features)
    # The static fixture keeps its historical rate and disabled KL stopping.
    schedule = StepLearningRate(args.steps) if backend.navigation else None
    recipe = {key: MENG_PPO[key] for key in ("n_epochs", "gamma", "ent_coef", "vf_coef")}
    if backend.navigation:
        recipe["target_kl"] = MENG_PPO["target_kl"]
    # Four minibatches per epoch give at most 40 Adam steps per populated rollout.
    model = PPO(
        MirroredYawPolicy if backend.navigation else "MultiInputPolicy", env, device=args.device, seed=args.seed,
        n_steps=args.rollout, batch_size=args.batch_size,
        learning_rate=schedule if schedule is not None else 0.001, **recipe,
        policy_kwargs=policy_kwargs,
        verbose=1,
    )
    check_policy(model, args.device)
    (args.output / "effective-config.json").write_text(
        json.dumps(effective_config(model, schedule), indent=2) + "\n")
    files = {"scene": args.scene}
    if backend.navigation:
        files.update(crowd_config=args.crowd_config, evaluation_manifest=args.evaluation_manifest,
                     validation_manifest=args.validation_manifest, asset_lock=args.asset_lock)
    (args.output / "provenance.json").write_text(json.dumps(
        collect(sys.argv, args.recorded_parameters, files), indent=2) + "\n")
    # The callback runs during collection, before the update that uses the completed rollout. Only
    # the save after learn() contains the last update.
    callbacks = CheckpointCallback(
        save_freq=args.checkpoint_every, save_path=str(args.output / "checkpoints"),
        name_prefix="turtlebot4_ppo",
    ) if args.checkpoint_every else None
    if backend.navigation:
        callbacks = [MengRolloutMasks()] + ([callbacks] if callbacks else [])
        paths = TrainingPaths(backend, args.output, args.steps, args.seed, getattr(args, "replay_training", None))
    start = time.monotonic()
    # Close journals on both success and interruption. A final index certifies the path count only
    # after learning completed.
    learned = False
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks)
        learned = True
    except BaseException as error:
        (args.output / "learning-status.json").write_text(json.dumps({
            "status": "interrupted", "actions": model.num_timesteps,
            "wall_time_s": time.monotonic() - start, "error_type": type(error).__name__,
        }, indent=2) + "\n")
        raise
    finally:
        if not learned:
            env.close()
        if backend.navigation:
            step_log.close()
            route_log.close()
            paths.close(learned)
    training_wall_time = time.monotonic() - start
    if backend.navigation:
        journal["open"] = False
    checkpoint = args.output / "turtlebot4_ppo"
    model.save(checkpoint)
    stored = checkpoint.with_suffix(".zip")
    (args.output / "capacity.json").write_text(json.dumps({
        "actions": model.num_timesteps, "learning_wall_time_s": training_wall_time,
        "learning_actions_per_wall_second": model.num_timesteps / training_wall_time,
        "checkpoint_bytes": stored.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(stored.read_bytes()).hexdigest(),
        "parameter_count": sum(p.numel() for p in model.policy.parameters()),
    }, indent=2) + "\n")
    print(f"Saved final PPO checkpoint at {model.num_timesteps} steps", flush=True)
    # This one deterministic action checks the checkpoint interface. It does not contribute to the
    # training budget or the held-out scores.
    reloaded = PPO.load(checkpoint, env=env, device=args.device)
    try:
        check_policy(reloaded, args.device)
        observation = env.reset()[0]
        action, _ = reloaded.predict(observation, deterministic=True)
        assert env.action_space.contains(action)
        _, reward, _, _, info = env.step(action)
        assert np.isfinite(reward) and info["time_s"] == 0.1
    finally:
        env.close()
    training = None
    if backend.navigation:
        from .provenance import training_block

        # Cross-check the trainer's counters against the closed files before associating the
        # checkpoint with either reserved geometry.
        training = training_block(
            args.training_environment,
            {"test": (manifest, args.evaluation_manifest),
             "validation": (args.loaded_validation, args.validation_manifest)},
            journal, args.output, model.num_timesteps)
    record_checkpoint(args.output, model, stored, training)
    print(f"Reloaded checkpoint and executed an Isaac step: reward={reward:.6f}", flush=True)


def manifest_environment(args):
    """Fingerprint the entry files and the effective pedestrian count."""
    from .evaluation_manifest import file_sha256
    from .hospital_navigation import crowd_settings

    # The requested evaluation density can differ from training. Include the effective count in the
    # condition identity alongside the actual input bytes.
    count, *_ = crowd_settings(args.crowd_config, args.scene)
    asset_lock = getattr(args, "verified_asset_lock", None)
    return {
        "scene": args.scene.name, "scene_sha256": file_sha256(args.scene),
        "crowd_config": args.crowd_config.name,
        "crowd_config_sha256": file_sha256(args.crowd_config),
        "crowd_count": count if args.crowd_count is None else args.crowd_count,
        "asset_coverage": "complete" if asset_lock else "entry files only; external dependencies are unqualified",
        **({"asset_lock_sha256": asset_lock["sha256"]} if asset_lock else {}),
    }


def freeze_tour(backend, args, environment):
    """Generate an ordered tour, then freeze four independent crowd initial states."""
    from .evaluation_manifest import PROTOCOL, SCHEMA, seal, write, held_out_pairs
    from .hospital_navigation import endpoint_conflict

    excluded = [pair for tour in getattr(args, "excluded_tours", ()) for pair in held_out_pairs(tour)]
    # Join consecutive legs exactly at their nominal endpoints. During execution a successful robot
    # stays at its measured arrival pose.
    if args.tour_template is None:
        navigation = backend.navigation
        navigation.seed("formal_tour", args.seed)
        targets = []
        start = None
        for index in range(1, PROTOCOL["targets_per_round"] + 1):
            route = navigation.robot_route("formal_tour", backend._clear_endpoint, excluded, start=start)
            coordinates = route.tolist()
            if start is not None:
                coordinates[0] = start
            start = coordinates[-1]
            targets.append({"index": index, "route": coordinates, "goal": start})
            excluded.append((coordinates[0], start))
        robot_start = backend.round_start(targets[0]["route"])
        generator = {"name": "hospital_navmesh_tour_v1", "seed": args.seed}
    else:
        # Density comparisons keep the exact same robot geometry and ordered route.
        targets = args.tour_template["targets"]
        if any(endpoint_conflict(start, goal, excluded) for start, goal in held_out_pairs(args.tour_template)):
            raise ValueError("Copied tour overlaps an excluded route")
        robot_start = args.tour_template["robot_start"]
        generator = {"name": "copied_tour_v1", "source_sha256": args.tour_template["sha256"],
                     "seed": args.seed}

    if hasattr(backend, "check_routes"):
        backend.check_routes(targets)
    rounds = []
    for index in range(1, PROTOCOL["rounds"] + 1):
        # Use distinct, reproducible pairs of streams for the four rounds. All policies get the same
        # recorded starts for a given round.
        seed = (args.seed + 2 * index) % (2**31 - 1)
        backend.pedestrians.reset(seed, robot_start["position"])
        rounds.append({"round": index, "crowd_seed": seed,
                       "crowd_continuation_seed": seed + 1,
                       "crowd": backend.pedestrians.snapshot()})
    write(args.output, seal({
        "schema": SCHEMA, "manifest_id": args.output.stem, "purpose": args.purpose,
        "protocol": PROTOCOL, "environment": environment,
        "generator": generator,
        "robot_start": robot_start, "targets": targets, "rounds": rounds,
        **({"split": args.split} if getattr(args, "split", None) else {}),
    }))


def evaluate_tour(backend, args, manifest, environment):
    """Write every round attempt before proceeding, and publish a summary only on completion."""
    from .evaluation_manifest import TRACE_SCOPE, file_sha256
    from .sequential import evaluate, process_identity, route_follow_policy, summarize

    if hasattr(backend, "check_routes"):
        backend.check_routes(manifest["targets"])
    # Select the controller once. The scripted follower qualifies the environment. The optional
    # tracker and the learned actor are separate evaluation modes.
    policy = route_follow_policy
    identity = {"kind": "scripted"}
    if getattr(args, "avoid_pedestrians", False):
        from .avoidance import Avoidance
        controller = Avoidance()
        identity = {"kind": "scripted-avoidance", "inputs": "measured-scan+odometry+subgoal"}

        def policy(observation):
            stamp, points = backend.history[-1]
            return controller(observation, points, backend.odometry.pose, stamp)
    if args.checkpoint is not None:
        # main() checked the record before startup and classified the tour after resolving assets.
        training_record = args.training_record
        identity = {"kind": "checkpoint", "sha256": training_record["checkpoint_sha256"],
                    "training_record_sha256": training_record["sha256"],
                    "seed": training_record["seed"], "actions": training_record["actions"],
                    "scope": args.evaluation_scope}

    args.output.mkdir(parents=True, exist_ok=False)
    # Record the exact inputs and process identity before the first prediction. These are also
    # compared when issuing a replay receipt.
    metadata = {"manifest_sha256": manifest["sha256"], "manifest_id": manifest["manifest_id"],
                "manifest_file_sha256": file_sha256(args.evaluation_manifest), "split": manifest.get("split"),
                "final_test": bool(getattr(args, "final_test", False)),
                "environment": environment, "policy": identity, "process": process_identity(),
                "reward_version": REWARD_VERSION,
                "trace_scope": TRACE_SCOPE, "started_utc": datetime.now(timezone.utc).isoformat(),
                **args.evaluator_identity}
    if args.checkpoint is not None:
        metadata["replay_receipt_file_sha256"] = file_sha256(args.replay_receipt)
    # Record split access before any target runs, including evaluations interrupted later.
    with (args.output / "run.json").open("x") as access:
        json.dump(metadata, access, indent=2, allow_nan=False)
        access.write("\n")
        access.flush()
        os.fsync(access.fileno())
    if args.checkpoint is not None:
        from stable_baselines3 import PPO

        model = PPO.load(args.checkpoint, device=args.device)
        check_policy(model, args.device)
        if model.num_timesteps != training_record["actions"] or model.seed != training_record["seed"]:
            raise ValueError("The checkpoint contents differ from its training record")

        def policy(observation):
            return model.predict(observation, deterministic=True)[0]

    with (args.output / "round-attempts.jsonl").open("x") as journal:
        def record(attempt):
            journal.write(json.dumps(attempt, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        # The journal already contains every completed or invalidated attempt. Only a complete
        # evaluation gets a summary.
        rounds, invalidated = evaluate(backend, policy, manifest, on_round=record)
    result = {**metadata, "rounds": rounds, "invalidated_rounds": invalidated,
              "metrics": summarize(rounds, invalidated)}
    temporary = args.output / "summary.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output / "summary.json")


def guidance_source(mode, meng, requested):
    """Choose one guidance stream for the entire procedure, before opening Isaac."""
    if requested is not None:
        return "wheel-imu" if requested == "fused" else requested
    # Scripted qualification and checkpoint validation need identical inputs.
    # The static fixture, scene preparation and archived readers keep their own defaults.
    if meng and mode in ("train", "evaluate", "evaluate-sequential"):
        return "ros-odom"
    return "ground-truth"


# Dispatch in increasing order of cost. First handle offline reports, then check command arguments
# and frozen inputs, then start Kit and resolve the real scene.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "verify-meng", "audit", "train", "evaluate",
                                         "freeze-tour", "evaluate-sequential", "qualify-replay", "pin-assets",
                                         "aggregate-seeds"))
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--asset-lock", type=Path, help="Verify USD dependency bytes against this lock in Kit")
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--exclude-tour", type=Path, action="append", default=[])
    parser.add_argument("--tour-template", type=Path, help="Reuse exact target geometry across crowd counts")
    parser.add_argument("--replay-receipt", type=Path)
    parser.add_argument("--replay-runs", nargs=2, type=Path, metavar=("FIRST", "SECOND"))
    parser.add_argument("--final-test", action="store_true",
                        help="Confirm that this sequential evaluation uses the reserved test split")
    parser.add_argument("--summaries", nargs="+", type=Path,
                        help="One formal summary.json per Meng seed for aggregate-seeds")
    parser.add_argument("--purpose", choices=("diagnostic", "formal"), default="diagnostic")
    parser.add_argument("--qualification", choices=("routes", "contact", "timeout", "direction"))
    parser.add_argument("--meng", action="store_true", help="Use seeded NavMesh routes and YAML crowd")
    parser.add_argument("--crowd-config", type=Path, default=CROWD_CONFIG)
    parser.add_argument("--crowd-count", type=int, help="Override the YAML count for a comparison")
    parser.add_argument("--episode-steps", type=int, help="Override the episode horizon")
    parser.add_argument("--gpu", type=int, default=0, help="Isaac rendering and physics GPU")
    parser.add_argument("--avoid-pedestrians", action="store_true",
                        help="Use scan-based steering in scripted validation only")
    parser.add_argument("--pose-source", choices=("ros-odom", "wheel-imu", "wheel", "ground-truth", "fused"),
                        help="Meng PPO uses /turtlebot4/odom by default. Select ground-truth for direct-pose comparisons.")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--test-room", action="store_true", help="Local robot-only physics fixture for verify")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenarios", type=Path, default=SCENARIOS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=51200,
                        help="Training steps between snapshots, or zero to disable")
    parser.add_argument("--steps", type=int, default=512000)
    parser.add_argument("--rollout", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda",
                        help="PPO on the selected Isaac GPU by default. Use cpu for historical checks.")
    parser.add_argument("--portable-root", type=Path, required=False)
    args = parser.parse_args()
    args.pose_source = guidance_source(args.mode, args.meng, args.pose_source)
    from .evaluation_manifest import (FormalGateError, environment_mismatches, load, replay_receipt,
                                      require_formal)

    if args.avoid_pedestrians and args.mode != "evaluate-sequential":
        parser.error("--avoid-pedestrians requires evaluate-sequential")
    # Combine policy-level statistics without importing physics or loading any checkpoint.
    if args.mode == "aggregate-seeds":
        if not args.summaries or args.output is None:
            parser.error("Aggregation needs --summaries and a new --output file")
        from .reporting import aggregate_seeds

        try:
            table = aggregate_seeds([json.loads(path.read_text()) for path in args.summaries], MENG_SEEDS)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Cannot aggregate these summaries: {error}")
        with args.output.open("x") as stream:
            json.dump(table, stream, indent=2)
            stream.write("\n")
        return
    manifest = None
    if args.evaluation_manifest:
        try:
            manifest = load(args.evaluation_manifest)
        except ValueError as error:
            parser.error(str(error))
    # Compare two independent scripted summaries for exactly one frozen condition. This mode does
    # not execute the policy again.
    if args.mode == "qualify-replay":
        if manifest is None or not args.replay_runs or args.output is None:
            parser.error("Replay qualification needs a manifest, two summary files and a new output file")
        try:
            summaries = [json.loads(path.read_text()) for path in args.replay_runs]
            receipt = replay_receipt(manifest, *summaries)
        except (OSError, ValueError, FormalGateError) as error:
            parser.error(f"Replay not qualified: {error}")
        with args.output.open("x") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        return
    if args.portable_root is None:
        parser.error("--portable-root is required for Isaac modes")
    tour_mode = args.mode in ("freeze-tour", "evaluate-sequential")
    if tour_mode and not args.meng:
        parser.error("Tour modes require --meng")
    args.excluded_tours = []
    if args.mode == "freeze-tour":
        if args.purpose == "formal" and (not args.split or not args.asset_lock):
            parser.error("Formal tours require a split name and verified asset lock")
        args.excluded_tours = [load(path) for path in args.exclude_tour]
        if args.split == "test" and not any(tour.get("split") == "validation" for tour in args.excluded_tours):
            parser.error("The test split requires the frozen validation tour as an exclusion")
    if args.mode == "evaluate-sequential" and manifest is None:
        parser.error("Sequential evaluation requires --evaluation-manifest")
    if args.avoid_pedestrians and (args.checkpoint
                                   or args.pose_source not in ("wheel-imu", "wheel") or manifest.get("split") != "validation"):
        parser.error("--avoid-pedestrians requires scripted validation with estimated odometry")
    # Using the reserved split must be explicit, including scripted qualification of that split.
    if args.final_test != (args.mode == "evaluate-sequential" and manifest.get("split") == "test"):
        parser.error("Evaluating the test split requires --final-test; the flag is invalid anywhere else")
    if args.mode == "train" and args.meng:
        # The short reader example has a separate entry point. Production training checks the fixed
        # budget and both exclusions before collecting any experience.
        if manifest is None or manifest["purpose"] != "formal":
            parser.error("Meng training requires a frozen formal --evaluation-manifest")
        if (args.steps, args.rollout, args.batch_size, args.episode_steps) not in (
            (512000, 512, 128, None), (512000, 512, 128, TARGET_DEADLINE_ACTIONS)
        ):
            parser.error("Meng training uses 512,000 actions, rollout 512, batch 128 and deadline 1200")
        from .evaluation_manifest import held_out_pairs
        from .hospital_navigation import endpoint_conflict

        if manifest.get("split") != "test" or not args.validation_manifest or not args.asset_lock:
            parser.error("Meng training needs distinct test and validation manifests plus the USD asset lock")
        args.loaded_validation = load(args.validation_manifest)
        if args.loaded_validation.get("split") != "validation" or args.loaded_validation["purpose"] != "formal":
            parser.error("Expected a formal validation split")
        if any("continuations" not in round_spec for split in (manifest, args.loaded_validation)
               for round_spec in split["rounds"]):
            parser.error("Formal splits require full-round frozen pedestrian continuations")
        pairs = held_out_pairs(args.loaded_validation)
        if any(endpoint_conflict(start, goal, pairs) for start, goal in held_out_pairs(manifest)):
            parser.error("Validation and test endpoint pairs overlap")
        from .provenance import source_state
        if not source_state().get("clean"):
            parser.error("Meng training requires a reviewed clean Git revision")
    if tour_mode and args.episode_steps not in (None, TARGET_DEADLINE_ACTIONS):
        parser.error("Sequential tours use a 1,200-action deadline")
    if args.mode == "evaluate-sequential" and args.checkpoint:
        if not args.checkpoint.is_file():
            parser.error("Sequential checkpoint does not exist")
        if not args.asset_lock or not args.replay_receipt or not args.replay_receipt.is_file():
            parser.error("Formal checkpoint evaluation requires --asset-lock and a --replay-receipt file")
        from .provenance import verify_checkpoint

        # Fail on incomplete training evidence before paying for simulator start-up.
        try:
            args.training_record = verify_checkpoint(args.checkpoint, MENG_SEEDS)
        except FormalGateError as error:
            parser.error(str(error))
    environment = manifest_environment(args) if tour_mode else None
    if args.tour_template is not None:
        if args.mode != "freeze-tour":
            parser.error("--tour-template is only valid for freeze-tour")
        try:
            args.tour_template = load(args.tour_template)
        except ValueError as error:
            parser.error(str(error))
        mismatches = set(environment_mismatches(args.tour_template, environment)) - {"crowd_count"}
        if args.asset_lock:
            mismatches.discard("asset_lock_sha256")  # Verified inside Kit before any scenario is used.
        if mismatches or args.tour_template["purpose"] != args.purpose or args.tour_template.get("split") != args.split:
            parser.error("Tour template must use the same scene, YAML and purpose")
    if args.mode == "evaluate-sequential" and not args.asset_lock:
        mismatches = environment_mismatches(manifest, environment)
        if mismatches:
            parser.error(f"Manifest environment mismatch: {mismatches}")
    if args.mode == "train":
        if args.test_room or args.output is None or args.steps < 1 or args.batch_size < 2 or (
            args.rollout < args.batch_size or args.rollout % args.batch_size
        ):
            parser.error("Training requires a new output directory, hospital scene and valid PPO sizes")

    if args.qualification and args.mode != "verify-meng":
        parser.error("--qualification requires verify-meng")
    populated = args.meng or args.mode == "verify-meng"
    if populated and (args.test_room or args.mode in ("verify", "audit")):
        parser.error("Use verify-meng for populated verification")
    if args.crowd_count is not None and (not populated or args.crowd_count < 0):
        parser.error("--crowd-count needs the Meng setup and a nonnegative count")
    if args.mode == "verify-meng" and args.crowd_count is not None:
        parser.error("verify-meng uses the active YAML crowd count")
    if args.episode_steps is not None and args.episode_steps < 1:
        parser.error("--episode-steps must be positive")
    if args.mode == "train" and populated and args.seed not in MENG_SEEDS:
        parser.error(f"The Meng experiment uses one of {MENG_SEEDS}")
    scenarios = None
    if args.mode not in ("verify", "verify-meng"):
        if args.test_room or args.output is None or args.output.exists():
            parser.error("Use the hospital scene and a fresh --output directory")
        if args.checkpoint_every < 0:
            parser.error("--checkpoint-every must be nonnegative")
        if args.mode == "evaluate" and (args.checkpoint is None or not args.checkpoint.is_file()):
            parser.error("Evaluation requires a readable --checkpoint ZIP file")
        try:
            if not populated:
                scenarios = read_scenarios(args.scenarios)
        except (OSError, ValueError) as error:
            parser.error(f"Invalid scenario manifest: {error}")

    try:
        args.device = select_device(args.gpu, args.device)
    except ValueError as error:
        parser.error(str(error))
    from isaacsim import SimulationApp

    # Enable only the extra services selected by this configuration. Native chassis guidance needs
    # no IMU extension.
    extensions = ["--enable", "isaacsim.core.api", "--enable", "isaacsim.core.prims"]
    if args.pose_source == "ros-odom":
        # Load the same publisher implementation used by the interactive scene.
        extensions += ["--enable", "isaacsim.ros2.bridge"]
    if args.pose_source == "wheel-imu":
        extensions += ["--enable", "isaacsim.sensors.experimental.physics"]
    if populated:
        extensions += ["--enable", "omni.anim.navigation.core"]
    app = SimulationApp({
        "headless": True, "disable_viewport_updates": True, "renderer": "MinimalRendering",
        "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False,
        "extra_args": ["--portable-root", str(args.portable_root.resolve()), *extensions],
    })
    backend = None
    exit_code = 0
    try:
        check_cuda(args.device)
        if args.mode == "pin-assets" or args.asset_lock:
            from .usd_assets import fingerprint

            # A local USD can refer to external layers. Resolve the whole dependency graph inside
            # the same Kit runtime that will execute the episode.
            resolved_assets = fingerprint(args.scene)
            if args.mode == "pin-assets":
                with args.output.open("x") as stream:
                    json.dump(resolved_assets, stream, indent=2)
                return
            if resolved_assets != json.loads(args.asset_lock.read_text()):
                raise ValueError("Current USD dependencies differ from the asset lock")
            args.verified_asset_lock = resolved_assets
            if tour_mode:
                environment = manifest_environment(args)
            if args.mode == "freeze-tour":
                related = args.excluded_tours + ([args.tour_template] if args.tour_template else [])
                for tour in related:
                    if set(environment_mismatches(tour, environment)) - {"crowd_count"}:
                        raise ValueError(f"Incompatible reference tour: {tour['manifest_id']}")
            if args.mode == "train" and args.meng:
                training_environment = args.training_environment = manifest_environment(args)
                for split in (manifest, args.loaded_validation):
                    if split["environment"].get("asset_coverage") != "complete" or (
                        set(environment_mismatches(split, training_environment)) - {"crowd_count"}
                    ):
                        raise ValueError(f"Incompatible held-out split: {split['manifest_id']}")
            if args.mode == "evaluate-sequential":
                mismatches = environment_mismatches(manifest, environment)
                if mismatches:
                    raise ValueError(f"Manifest environment mismatch: {mismatches}")
        if args.mode == "evaluate-sequential":
            from .provenance import changed_modules, evaluation_scope, evaluator_identity

            # Bind the replay receipt to the active guidance source as well as the package and
            # runtime before loading the policy. This compares the two scripted runs with the
            # evaluator. It does not compare the training pose source with the evaluation one.
            args.evaluator_identity = evaluator_identity(args.gpu, args.device)
            args.evaluator_identity["compatibility"]["pose_source"] = args.pose_source
            if args.checkpoint:
                compatibility = args.evaluator_identity["compatibility"]
                receipt = json.loads(args.replay_receipt.read_text())
                require_formal(manifest, receipt, environment, compatibility)
                args.evaluation_scope = evaluation_scope(
                    args.training_record, manifest, environment,
                    changed_modules(args.checkpoint, compatibility))

        from .isaac_episode import IsaacEpisode

        # Begin with a five-action diagnostic horizon. Set the actual training or evaluation
        # deadline only after the relevant setup checks.
        backend = IsaacEpisode(args.scene.resolve(), max_steps=5, test_room=args.test_room,
                               crowd_config=args.crowd_config if populated else None,
                               crowd_count=args.crowd_count, pose_source=args.pose_source)
        if args.mode == "verify-meng":
            if args.qualification:
                from .qualification import qualify

                qualify(backend, args.qualification)
            else:
                verify_meng(backend)
        elif not populated:
            verify(backend, test_room=args.test_room)
        if args.mode not in ("verify", "verify-meng"):
            backend.max_steps = args.episode_steps or (TARGET_DEADLINE_ACTIONS if populated else 300)
            if args.mode == "freeze-tour":
                freeze_tour(backend, args, environment)
                return
            if args.mode == "evaluate-sequential":
                evaluate_tour(backend, args, manifest, environment)
                return
            if args.mode == "train" and populated:
                for split in (manifest, args.loaded_validation):
                    backend.check_routes(split["targets"])
            args.loaded_manifest = manifest
            if populated:
                scenarios = {"train": None, "evaluation": {
                    f"route-{i:02d}": route for i, route in enumerate(backend.evaluation_routes, 1)
                }}
            args.output.mkdir(parents=True, exist_ok=False)
            # Keep launch parameters and file digests in the run record. Large loaded manifests
            # are already stored as separate inputs.
            parameters = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                          if k not in ("loaded_manifest", "replay_runs", "exclude_tour", "excluded_tours",
                                       "verified_asset_lock", "loaded_validation", "summaries")}
            parameters["episode_max_steps"] = backend.max_steps
            with args.scene.open("rb") as scene_file:
                parameters["scene_sha256"] = hashlib.file_digest(scene_file, "sha256").hexdigest()
            if args.mode == "evaluate":
                with args.checkpoint.open("rb") as checkpoint_file:
                    parameters["checkpoint_sha256"] = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
            recorded = scenarios
            if populated:
                parameters["reward_version"] = REWARD_VERSION
                parameters["crowd_count"] = len(backend.pedestrians.positions)
                parameters["crowd_seed"] = backend.crowd_seed
                parameters["crowd_config_sha256"] = hashlib.sha256(args.crowd_config.read_bytes()).hexdigest()
                recorded = {"train": "Seeded online sampling", "evaluation": {
                    name: route.tolist() for name, route in scenarios["evaluation"].items()
                }}
            from .provenance import write_run_parameters

            args.recorded_parameters = write_run_parameters(args.output, parameters)
            (args.output / "scenarios.json").write_text(json.dumps(recorded, indent=2) + "\n")
            if args.mode == "train":
                train(backend, args, scenarios["train"])
            elif args.mode == "audit":
                evaluate(backend, args, {
                    f"{split}/{name}": offset for split, targets in scenarios.items()
                    for name, offset in targets.items()
                })
            else:
                evaluate(backend, args, scenarios["evaluation"])
    except BaseException:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        try:
            if backend is not None:
                backend.close()
        except BaseException:
            exit_code = 1
            traceback.print_exc()
            raise
        finally:
            # Propagate failures through Kit shutdown so a batch runner cannot mistake a failed
            # check for a completed run.
            app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
