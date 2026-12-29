"""Fresh seed-10 training and validation against the archived Section 4.6.4 inputs.

Use a separate Isaac process and a new output directory for each procedure.
Only route and pedestrian inputs cross from the thesis archive into training.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

# Import the unchanged reference reader, the hospital Gym wrapper and the live backend.
EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLES / "thesis_4_4_4"), str(EXAMPLES), str(EXAMPLES.parent)]
from records import DATA, check, read, verify
from drl_baseline.compute import check_cuda, check_policy, select_device
from drl_baseline.evaluation_manifest import PROTOCOL, TARGET_DEADLINE_ACTIONS
from drl_baseline.navigation_reward import REWARD_VERSION
from drl_baseline.ppo_config import short_run_config


SCHEDULE = Path(__file__).with_name("schedule.json.gz")
SCHEDULE_SHA256 = "532d740c98a7d2d9ad0581fa8c65abc5e59022a2b069525840478e7151f54806"


def fixed_inputs(names):
    """Supply geometry and spawn states only. Never feed an action or an ending to PPO."""
    raw = SCHEDULE.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == SCHEDULE_SHA256, "Fixed schedule has changed")
    data = json.loads(gzip.decompress(raw))
    check(data["pedestrians"] == list(names), "Fixed crowd order")
    for number, row in enumerate(data["episodes"], 1):
        check(row["episode"] == number and set(row) == {
            "episode", "route_seed", "crowd_seed", "robot_start", "route", "crowd", "continuations"
        }, "Unexpected schedule fields")
        yield row


def save(path, data):
    """Refuse NaNs. A failed procedure must never look like a completed one."""
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


class Experiment:
    """Trace measurements at the environment boundary without changing the observation."""

    def __init__(self, backend, stream, training):
        from drl_baseline.training_paths import episodes, read_index
        self.backend, self.stream = backend, stream
        self.fixed = False
        self.inputs = episodes(DATA) if training else None
        self.steps = self.starts = 0
        self.extensions = []
        self.max_position_m = self.max_yaw_rad = 0.
        self.endings = []
        if training:
            check(read_index(DATA)["pedestrians"] == list(backend.pedestrians.names), "Crowd order")

    def __getattr__(self, name):
        # The existing training journal and evaluator still query the actual Isaac world.
        return getattr(self.backend, name)

    def record(self, kind, result, **extra):
        """Store the measurement, route target and independent scoring pose together."""
        obs, info = result[0], result[-1]
        check(set(obs) == {"lidar", "goal"} and self.route_progress.lookahead == .5, "Policy inputs")
        truth, guidance = info["pose"], info["guidance_xyyaw"]
        self.max_position_m = max(self.max_position_m, math.dist(truth[:2], guidance[:2]))
        self.max_yaw_rad = max(self.max_yaw_rad, abs(math.remainder(truth[3] - guidance[2], math.tau)))
        row = dict(kind=kind, action=self.steps, truth=truth.tolist(), guidance=guidance.tolist(),
                   destination=self.goal.tolist(), sub_goal=self.sub_goal.tolist(),
                   goal_input=obs["goal"].tolist(), **extra)
        if self.ros_odom is not None:
            row.update(ros=self.ros_odom.diagnostics(), reward_goal=self.reward_progress.sub_goal.tolist())
        if "reward_decision" in info:
            row["reward_decision"] = info["reward_decision"]
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        return result

    def reset(self, *, seed, crowd_seed):
        """Restore matched starting conditions while letting PPO draw every action anew."""
        row = next(self.inputs, None)
        if row is None:
            check(not self.fixed, "Fixed episode schedule exhausted")
            self.in_episode = 0
            # A different policy may finish more episodes than the archived one did.
            self.extensions.append(dict(episode=self.starts + 1, new_episode=True))
            self.starts += 1
            self.limit = None
            return self.record("reset", self.backend.reset(seed=seed, crowd_seed=crowd_seed))
        check((int(seed), crowd_seed) == (row["route_seed"], row["crowd_seed"]), "Seed stream")
        if self.fixed:
            # The original prefixes end at the old policy's stopping times. A new
            # policy can use the entire deadline without exhausting the walkers.
            row["continuations"] = self.pedestrians.plan_continuations(
                row["crowd"], crowd_seed, TARGET_DEADLINE_ACTIONS * PROTOCOL["action_period_s"],
                prefix=row["continuations"])
        self.limit = None if self.fixed else len(row["steps"])
        return self.start_round(row["robot_start"], row["crowd"], crowd_seed,
                                row["route"], row["continuations"])

    def start_round(self, *args, **kwargs):
        self.starts += 1
        self.in_episode = 0
        return self.record("reset", self.backend.start_round(*args, **kwargs))

    def set_target(self, route):
        # A linked success changes the route but does not advance physics or reset the odom origin.
        return self.record("target", self.backend.set_target(route))

    def step(self, action):
        if self.inputs is not None and self.limit == self.in_episode:
            # Past the archived episode duration, resume the seeded online walker.
            # Report this boundary so readers know exactly how much motion was paired.
            self.extensions.append(dict(episode=self.starts, after_actions=self.limit))
            self.pedestrians.frozen_routes = None
        distance = math.dist(self._pose()[:2], self.goal[:2])
        result = self.backend.step(action)
        _, reward, terminated, truncated, info = result
        self.steps += 1
        self.in_episode += 1
        if terminated or truncated:
            self.endings.append(self.steps)
        if self.steps % 128 == 0:
            print("ACTIONS", self.steps, flush=True)
        return self.record("step", result, command=action.tolist(), reward=float(reward),
                           components={k: float(v) for k, v in info["reward_components"].items()},
                           before_m=distance, clearance_m=float(info["clearance_m"]),
                           contact=bool(info["contact"]), success=bool(info["is_success"]),
                           timeout=bool(info["timeout"]), collision=bool(info["collision"]))

    def summary(self):
        """Count samples separately from action calls and target switches."""
        result = dict(actions=self.steps, starts=self.starts, endings=self.endings,
                      extensions=self.extensions, max_position_m=self.max_position_m,
                      max_yaw_rad=self.max_yaw_rad)
        if self.ros_odom is not None:
            check(self.ros_odom.samples == self.steps + self.starts, "ROS sample count")
            result.update(origin=self.ros_odom.origin, last_message=self.ros_odom.diagnostics())
        return result


def fit(world, output, device):
    """Use the current Meng policy with the short two-update budget."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from heads import fingerprint, weights
    from drl_baseline.evaluation_manifest import file_sha256
    from ppo_1024.experiment import (
        Hospital, MENG_PPO, MengFigure2Features, Monitor, SEED, STEPS,
        StepLearningRate, TrainingPaths, UpdateCheck, effective_config,
    )
    from drl_baseline.policy import MengRolloutMasks, MirroredYawPolicy
    from drl_baseline.ppo_config import meng_policy_kwargs
    paths = TrainingPaths(world, output, STEPS, SEED)
    env = Monitor(Hospital(world, paths), filename=str(output / "episodes"))
    schedule, checks = StepLearningRate(STEPS), UpdateCheck()
    try:
        model = PPO(MirroredYawPolicy, env, device=device, seed=SEED, learning_rate=schedule,
                    policy_kwargs=meng_policy_kwargs(MengFigure2Features),
                    **{k: v for k, v in MENG_PPO.items() if k != "total_timesteps"}, verbose=1)
        check_policy(model, device)
        config = effective_config(model, schedule)
        check(config == short_run_config(read("effective-config.json"), device), "PPO settings differ")
        save(output / "config.json", config)
        before = weights(model)
        model.learn(total_timesteps=STEPS, callback=[MengRolloutMasks(), checks])
        paths.close(complete=True)
        check([u["actions"] for u in checks.updates] == [512, STEPS], "Incomplete updates")
        save(output / "updates.json", checks.updates)
        after = weights(model)
        changed = [int(torch.count_nonzero(after[k] != v)) for k, v in before.items()]
        check(fingerprint(after) == checks.updates[-1]["parameters_sha256"], "Last update")
        # A checkpoint must preserve the trained policy across a fresh loader.
        checkpoint = output / "turtlebot4_ppo.zip"
        model.save(checkpoint)
        np.savez(output / "inputs.npz", **checks.inputs)
        restored = PPO.load(checkpoint, device=device)
        check_policy(restored, device)
        check(fingerprint(weights(restored)) == fingerprint(after), "Reload changed weights")
        check(restored.num_timesteps == STEPS and restored.seed == SEED, "Checkpoint metadata")
        commands = model.predict(checks.inputs, deterministic=True)[0]
        check(commands.shape == (16, 2) and np.array_equal(
            commands, restored.predict(checks.inputs, deterministic=True)[0]), "Reloaded commands")
        # KL stopping may shorten either rollout update. Verify the actual optimiser clock.
        adam = {int(s["step"]) for s in model.policy.optimizer.state.values()}
        reloaded = {int(s["step"]) for s in restored.policy.optimizer.state.values()}
        check(len(adam) == 1 and adam == reloaded, "Reload changed Adam steps")
        adam_steps = adam.pop()
        check(len(checks.updates) <= adam_steps <= STEPS // model.batch_size * model.n_epochs,
              "Adam steps outside rollout budget")
        return dict(checkpoint=file_sha256(checkpoint), initial=fingerprint(before),
                    final=fingerprint(after), adam_steps=adam_steps, reloaded_commands=16,
                    parameters=sum(v.numel() for v in before.values()), changed=sum(changed),
                    tensors=len(changed), tensors_changed=sum(x > 0 for x in changed))
    finally:
        if not paths.stream.closed:
            paths.close(complete=False)
        env.close()
        world.inputs.close()


def validate(world, panel, args):
    """Reload only a matching fresh checkpoint. Never train on panel A."""
    from stable_baselines3 import PPO
    from heads import fingerprint, weights
    from drl_baseline import sequential
    from drl_baseline.evaluation_manifest import file_sha256
    from replay import independent

    record = json.loads((args.training / "summary.json").read_text())
    checkpoint = args.training / "turtlebot4_ppo.zip"
    trained_on = record.get("device", "cpu")
    check(record["mode"] == "train" and record["pose_source"] == args.pose_source
          and record.get("reward_version") == REWARD_VERSION
          and trained_on.split(":")[0] == args.device.split(":")[0]
          and record["target_deadline_actions"] == TARGET_DEADLINE_ACTIONS
          and record["panel_sha256"] == panel["sha256"]
          and record["actions"] == 1024 and record["checkpoint"] == file_sha256(checkpoint)
          and json.loads((args.training / "config.json").read_text()) ==
          short_run_config(read("effective-config.json"), trained_on),
          "Training procedure, source, settings or checkpoint mismatch")
    model = PPO.load(checkpoint, device=args.device)
    check_policy(model, args.device)
    check(model.num_timesteps == 1024 and model.seed == 10
          and fingerprint(weights(model)) == record["final"], "Unexpected policy")

    def policy(obs):
        return model.predict(obs, deterministic=True)[0]

    if args.mode == "linked":
        rounds, errors = sequential.evaluate(world, policy, panel)
        check(not errors and len(rounds) == 4, "Invalidated or missing round")
    else:
        rounds = independent(world, policy, panel)
        check(len(rounds) == 25, "Incomplete independent panel")
    save(args.output / "rounds.json", rounds)
    return dict(checkpoint=record["checkpoint"], final=record["final"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "linked", "independent"])
    parser.add_argument("--pose-source", choices=["ros-odom", "ground-truth"], default="ros-odom")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda",
                        help="Train and reload on the Isaac GPU. Use cpu for historical reproduction.")
    parser.add_argument("--fixed-schedule", action="store_true",
                        help="Use the complete seed-10 training inputs and fail on exhaustion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training", type=Path, help="Trusted local train output for validation")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.gpu < 0 or args.output.exists() or not __debug__:
        parser.error("Use a nonnegative GPU index, new output directory and normal Python mode")
    if (args.mode == "train") != (args.training is None):
        parser.error("Supply --training only for linked or independent validation")
    if args.fixed_schedule and (args.mode != "train" or args.pose_source != "ros-odom"):
        parser.error("Use --fixed-schedule only for ROS training")
    args.device = select_device(args.gpu, args.device)
    verify()
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from drl_baseline import evaluation_manifest as em, train
    panel = em.load_archived_panel(DATA / "A.json.gz")
    check(panel["split"] == "validation" and panel["manifest_id"] == "screened-fresh-A", "Panel A")
    from isaacsim import SimulationApp
    args.output.mkdir(parents=True)
    extra = ["--portable-root", str(args.output / "kit")]
    for ext in ("isaacsim.core.api", "isaacsim.core.prims", "isaacsim.sensors.experimental.physics",
                "omni.anim.navigation.core"):
        extra.extend(["--enable", ext])
    if args.pose_source == "ros-odom":
        extra.extend(["--enable", "isaacsim.ros2.bridge"])
    app = SimulationApp(dict(headless=True, disable_viewport_updates=True, renderer="MinimalRendering",
                             active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False, extra_args=extra))
    status = 1
    try:
        check_cuda(args.device)
        from drl_baseline.isaac_episode import IsaacEpisode, SCAN_HZ, HISTORY_FRAMES, ACTION_TICKS, PHYSICS_HZ
        from drl_baseline.usd_assets import fingerprint
        check((SCAN_HZ, HISTORY_FRAMES, ACTION_TICKS, PHYSICS_HZ) == (10, 5, 6, 60), "Timing")
        args.scene, args.crowd_config, args.crowd_count = train.SCENE, train.CROWD_CONFIG, None
        args.verified_asset_lock = fingerprint(args.scene)
        check(args.verified_asset_lock == read("assets.json"), "Asset fingerprints differ")
        check(train.manifest_environment(args) == panel["environment"], "Environment differs")
        backend = IsaacEpisode(args.scene.resolve(), max_steps=TARGET_DEADLINE_ACTIONS, crowd_config=args.crowd_config,
                               pose_source=args.pose_source)
        try:
            if args.mode == "train":
                from drl_baseline.qualify_geometry import extend_panel
                panel = extend_panel(backend, panel)
                em.write(args.output / "validation.json.gz", panel)
            else:
                archived = panel
                panel = em.load(args.training / "validation.json.gz")
                check(panel.get("extended_from_sha256") == archived["sha256"]
                      and panel["split"] == "validation" and panel["environment"] == archived["environment"]
                      and em.tour_geometry_sha256(panel) == em.tour_geometry_sha256(archived),
                      "Expected the extended validation panel A")
            backend.check_routes(panel["targets"])
            backend.held_out_pairs = list(em.held_out_pairs(panel))
            check(len(backend.pedestrians.positions) == 34, "Crowd count")
            with (args.output / "trace.jsonl").open("x") as stream:
                world = Experiment(backend, stream, args.mode == "train")
                if args.fixed_schedule:
                    world.inputs.close()
                    world.fixed = True
                    world.inputs = fixed_inputs(backend.pedestrians.names)
                metrics = fit(world, args.output, args.device) if args.mode == "train" else validate(world, panel, args)
                if world.fixed:
                    metrics["schedule_sha256"] = SCHEDULE_SHA256
                summary = dict(mode=args.mode, pose_source=args.pose_source, formal=False, seed=10,
                               device=args.device, isaac_gpu=args.gpu, reward_version=REWARD_VERSION,
                               target_deadline_actions=backend.max_steps, panel_sha256=panel["sha256"],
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
