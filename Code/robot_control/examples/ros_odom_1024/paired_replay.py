"""Isolate the odometry interface on the archived training and validation inputs.

'commands' applies the thesis commands without learning. 'linked' and 'independent'
let the original checkpoint choose actions. Each procedure starts its own Isaac world.
"""
import argparse
from collections import deque
import math
import os
from pathlib import Path
import traceback

from run import DATA, Experiment, check, read, save, verify


class CapturedMessages(deque):
    """Retain the actual packet selected by the normal subscriber, including its quaternion."""

    def popleft(self):
        self.last = super().popleft()
        return self.last


def compare_sample(world, obs, info, expected_hash, samples):
    """Change only the goal input, leaving the LiDAR grid from this instant untouched."""
    import numpy as np
    from drl_baseline.odometry import goal_input, yaw_wxyz
    from drl_baseline.training_paths import observation_hash

    truth = info["pose"][[0, 1, 3]]
    target = world.reward_progress.sub_goal
    direct = goal_input(truth, target)
    # A match proves that the archived observation can be recovered from this
    # very sweep by substituting the original direct-pose goal.
    check(observation_hash(dict(lidar=obs["lidar"], goal=direct)) == expected_hash,
          f"Direct observation differs at sample {len(samples) + 1}")
    raw = world.ros_odom.queue.last.pose.pose.orientation
    ros = np.array([raw.w, raw.x, raw.y, raw.z])
    _, q = world.robot.get_world_pose()
    # Quaternions q and -q encode the same rotation. Keep the two yaw
    # calculations independent so decoder rounding can be measured.
    if np.dot(q, ros) < 0:
        ros = -ros
    wrapped = lambda a, b: abs(math.remainder(float(a) - float(b), math.tau))
    check(world.ros_odom.origin[2] == 0., "This quaternion probe assumes the hospital's zero initial yaw")
    samples.append(dict(
        equal_packet_f32=bool(np.array_equal(ros.astype(np.float32), q)),
        quaternion_delta=float(np.max(np.abs(ros - q))),
        equal_goal=bool(np.array_equal(direct, obs["goal"])),
        goal_delta=float(np.max(np.abs(direct - obs["goal"]))),
        equal_projection=bool(np.array_equal(world.sub_goal, target)),
        same_decoder_yaw_rad=wrapped(yaw_wxyz(ros), yaw_wxyz(q)),
        decoder_only_yaw_rad=wrapped(yaw_wxyz(q), truth[2]),
        observed_yaw_rad=wrapped(info["guidance_xyyaw"][2], truth[2])))


def fixed_commands(world, output):
    """Replay all captured commands and compare the worlds before and after each motion."""
    import numpy as np
    from drl_baseline.training_paths import TrainingPaths, episodes, read_index

    check(world.ros_odom is not None, "Fixed comparison requires ROS")
    check(not world.ros_odom.queue, "Unexpected preexisting messages")
    world.ros_odom.queue = CapturedMessages(maxlen=10)
    paths = TrainingPaths(world, output, 1024, 10)
    samples = []
    try:
        # The existing training recorder checks six pedestrian frames per step.
        # Compare actual motion independently of both the reported pose and the policy.
        for ref in episodes(DATA):
            obs, info = paths.reset(ref["route_seed"], ref["crowd_seed"])
            check(info["pose"].tolist() == ref["reset_pose"], "Reset pose differs")
            compare_sample(world, obs, info, ref["reset_observation"], samples)
            for original in ref["steps"]:
                command = np.asarray(original["command"])
                result = world.step(command)
                obs, reward, terminated, truncated, info = result
                paths.record(command, result)
                check((info["pose"].tolist(), reward, terminated, truncated)
                      == tuple(original[k] for k in ("pose", "reward", "terminated", "truncated")),
                      f"Motion, reward or ending differs at action {paths.total}")
                compare_sample(world, obs, info, original["observation"], samples)
        paths.close(complete=True)
    finally:
        if not paths.stream.closed:
            paths.close(complete=False)
        world.inputs.close()
    check(read_index(output)["actions"] == 1024 and len(samples) == 1027, "Incomplete replay")
    for ref, new in zip(episodes(DATA), episodes(output), strict=True):
        check(all(ref[k] == new[k] for k in ("robot_start", "route", "crowd", "continuations")),
              "Episode geometry differs")
        check(all(x["xyz_f64le"] == y["xyz_f64le"] for x, y in zip(ref["steps"], new["steps"], strict=True)),
              "Recorded pedestrian coordinates differ")
    # Keep one compact report. The trace and compressed walk journal retain every step.
    counts = {k: sum(row[k] for row in samples) for k in samples[0] if k.startswith("equal_")}
    maxima = {k: max(row[k] for row in samples) for k in samples[0] if k not in counts}
    return dict(observations=len(samples), exact=counts, maxima=maxima,
                original_motion_and_reward=True, original_pedestrian_positions=1024 * 6 * 34)


def frozen_policy(world, panel, args):
    """Use one identical, immutable checkpoint for both interfaces on panel A."""
    from stable_baselines3 import PPO
    from heads import fingerprint, weights
    from drl_baseline import sequential
    from drl_baseline.evaluation_manifest import file_sha256
    from replay import independent

    path = DATA / "turtlebot4_ppo.zip"
    model = PPO.load(path, device="cpu")
    expected = read("weights.json")
    check(model.num_timesteps == 1024 and model.seed == 10 and file_sha256(path) == expected["checkpoint"]
          and fingerprint(weights(model)) == expected["after"], "Wrong archived policy")

    def policy(obs):
        return model.predict(obs, deterministic=True)[0]

    if args.mode == "linked":
        rounds, errors = sequential.evaluate(world, policy, panel)
        check(not errors and len(rounds) == 4, "Missing or invalidated round")
    else:
        rounds = independent(world, policy, panel)
        check(len(rounds) == 25, "Incomplete independent starts")
    check(fingerprint(weights(model)) == expected["after"], "Policy changed during validation")
    save(args.output / "rounds.json", rounds)
    return dict(checkpoint=expected["checkpoint"], final=expected["after"], archived_policy=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["commands", "linked", "independent"])
    parser.add_argument("--pose-source", choices=["ros-odom", "ground-truth"], default="ros-odom")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.gpu < 0 or args.output.exists() or not __debug__:
        parser.error("Use a fresh output directory, normal Python and a nonnegative GPU index")
    if args.mode == "commands" and args.pose_source != "ros-odom":
        parser.error("The command diagnostic compares ROS with the recorded direct path")
    verify()
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from drl_baseline import evaluation_manifest as em, train
    from isaacsim import SimulationApp
    panel = em.load_archived_panel(DATA / "A.json.gz")
    check(panel["split"] == "validation" and panel["manifest_id"] == "screened-fresh-A", "Panel A")
    # Match the reader's extension set and physics configuration. Never load a reserved split.
    extra = ["--portable-root", str(args.output / "kit")]
    for ext in ("isaacsim.core.api", "isaacsim.core.prims", "isaacsim.sensors.experimental.physics",
                "omni.anim.navigation.core"):
        extra.extend(["--enable", ext])
    if args.pose_source == "ros-odom":
        extra.extend(["--enable", "isaacsim.ros2.bridge"])
    args.output.mkdir(parents=True)
    app = SimulationApp(dict(headless=True, disable_viewport_updates=True, renderer="MinimalRendering",
                             active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False, extra_args=extra))
    status = 1
    try:
        from archived_episode import ArchivedEpisode
        from drl_baseline.isaac_episode import SCAN_HZ, HISTORY_FRAMES, ACTION_TICKS, PHYSICS_HZ
        from drl_baseline.usd_assets import fingerprint
        check((SCAN_HZ, HISTORY_FRAMES, ACTION_TICKS, PHYSICS_HZ) == (10, 5, 6, 60), "Timing")
        args.scene, args.crowd_config, args.crowd_count = train.SCENE, train.CROWD_CONFIG, None
        args.verified_asset_lock = fingerprint(args.scene)
        check(args.verified_asset_lock == read("assets.json"), "Asset fingerprints differ")
        check(train.manifest_environment(args) == panel["environment"], "Environment differs")
        backend = ArchivedEpisode(args.scene.resolve(), max_steps=600, crowd_config=args.crowd_config,
                                  pose_source=args.pose_source)
        try:
            backend.check_routes(panel["targets"])
            backend.held_out_pairs = list(em.held_out_pairs(panel))
            check(len(backend.pedestrians.positions) == 34, "Crowd count")
            with (args.output / "trace.jsonl").open("x") as stream:
                fixed = args.mode == "commands"
                world = Experiment(backend, stream, fixed)
                metrics = fixed_commands(world, args.output) if fixed else frozen_policy(world, panel, args)
                summary = dict(mode=args.mode, pose_source=args.pose_source, formal=False, seed=10,
                               **metrics, **world.summary())
            save(args.output / "summary.json", summary)
            print("COMPLETE", summary, flush=True)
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
