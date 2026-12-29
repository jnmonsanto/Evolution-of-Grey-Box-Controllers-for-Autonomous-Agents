"""Training and inference for the hospital example, separate from formal scoring."""
import hashlib
import json

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import torch

from drl_baseline.hospital_navigation import EVALUATION_SEED, endpoint_conflict
from drl_baseline.navigation_reward import REWARD_VERSION
from drl_baseline.policy import MengFigure2Features, MengRolloutMasks, MirroredYawPolicy
from drl_baseline.ppo_config import MENG_PPO, StepLearningRate, effective_config, meng_policy_kwargs
from drl_baseline.sequential import classify
from drl_baseline.training_paths import TrainingPaths, read_index

# Two 512-action rollouts exercise the optimiser twice. The single route after reload is an
# additional integration check.
STEPS = 1024
SEED = 10
CROWD_SEED = 88201


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Hospital(gym.Env):
    """Match the training interface and route/crowd seed stream of the Meng baseline."""
    action_space = gym.spaces.Box(-1., 1., (2,), dtype=np.float32)
    observation_space = gym.spaces.Dict({
        "lidar": gym.spaces.Box(0., 1., (1, 80, 80), dtype=np.float32),
        "goal": gym.spaces.Box(-1., 1., (2,), dtype=np.float32),
    })

    def __init__(self, backend, paths):
        self.backend = backend
        self.paths = paths
        self.routes = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Use the same two independent episode draws as train.py so a captured run can be compared
        # from its first reset.
        route_seed, crowd = self.np_random.integers(0, 2**31 - 1, size=2)
        crowd_seed = self.backend.crowd_seed + int(crowd)
        # SB3 can auto-reset after the last learning action. Exclude that unused observation from
        # the stored episode count.
        if self.paths.total == STEPS:
            return self.backend.reset(seed=route_seed, crowd_seed=crowd_seed)
        result = self.paths.reset(route_seed, crowd_seed)
        route = self.backend.route
        if endpoint_conflict(route[0], route[-1], self.backend.held_out_pairs):
            raise RuntimeError("Training route overlaps a held-out endpoint pair")
        self.routes.append(dict(route_seed=int(route_seed), crowd_seed=crowd_seed,
                                route=route.tolist()))
        return result

    def step(self, action):
        result = self.backend.step(action)
        self.paths.record(action, result)
        return result


class UpdateCheck(BaseCallback):
    """Observe the actual optimiser without overriding PPO.train."""
    def __init__(self):
        super().__init__()
        self.updates = []
        self.before = {}

    def _on_rollout_start(self):
        # A rollout ends before SB3 optimises it. At the start of the next rollout the previous
        # update is observable.
        if self.before:
            self.measure()
        self.before = {k: v.detach().clone() for k, v in self.model.policy.named_parameters()}

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if not self.updates:
            # Keep every 32nd observation from environment zero in rollout one. These 16 inputs
            # isolate checkpoint loading from simulation changes.
            self.inputs = {k: v[::32, 0].copy()
                           for k, v in self.model.rollout_buffer.observations.items()}

    # There is no subsequent rollout after update two. Measure that last change here.
    def _on_training_end(self):
        self.measure()

    def measure(self):
        # Count changed scalars in the shared network and the two output layers. The digest below
        # covers every named parameter, including the hidden layers and log standard deviations.
        groups = {"features_extractor": 0, "action_net": 0, "value_net": 0}
        for name, value in self.model.policy.named_parameters():
            if not torch.isfinite(value).all():
                raise RuntimeError(f"Nonfinite weights in {name}")
            key = name.split(".")[0]
            if key in groups:
                groups[key] += int(torch.count_nonzero(value.detach() != self.before[name]))
        if not all(groups.values()):
            raise RuntimeError(f"Missing encoder, actor or critic update: {groups}")
        digest = hashlib.sha256()
        for name, value in sorted(self.model.policy.named_parameters()):
            digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}:".encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        metrics = {k: float(v) for k, v in self.model.logger.name_to_value.items() if k.startswith("train/")}
        self.updates.append(dict(actions=self.num_timesteps, changed_parameters=groups,
                                 parameters_sha256=digest.hexdigest(), metrics=metrics))


def validate(backend, model, route, output):
    # Restart from a held-out diagnostic route with a dedicated crowd seed. Validation actions do
    # not enter the training buffer.
    obs, _ = backend.reset(route=route, crowd_seed=CROWD_SEED)
    initial = backend.pedestrians.positions.copy()
    if len(initial) != 34:
        raise RuntimeError("Expected 34 pedestrians")
    save(output / "sample.json", dict(route=route.tolist(), route_index=0,
         route_set_seed=EVALUATION_SEED, crowd_seed=CROWD_SEED, starts=initial.tolist()))
    with (output / "validation.jsonl").open("x") as stream:
        for step in range(1, backend.max_steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = backend.step(action)
            row = dict(step=step, action=action.tolist(), reward=float(reward),
                       pose=info["pose"].tolist(), guidance=info["guidance_xyyaw"].tolist(),
                       contact=bool(info["contact"]), clearance_m=float(info["clearance_m"]))
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if terminated or truncated:
                break
        else:
            raise RuntimeError(f"No terminal outcome by the {backend.max_steps}-action deadline")
    # Compare final positions to the initial snapshot. This is net displacement, so a walker
    # returning to its start may have travelled farther.
    moved = np.linalg.norm(backend.pedestrians.positions[:, :2] - initial[:, :2], axis=1)
    if not np.any(moved > 0):
        raise RuntimeError("No pedestrian motion observed")
    return dict(actions=step, outcome=classify(info), contact=bool(info["contact"]),
                pedestrians=len(initial), pedestrians_displaced=int(np.count_nonzero(moved > 0)),
                clearance_m=float(info["clearance_m"]))


def run(backend, output, replay_training=None, *, device):
    from drl_baseline.compute import check_policy

    route = backend.evaluation_routes[0].copy()
    # In replay mode restore the geometry and pedestrian walks. The actor still draws its own
    # actions, which must agree with the recorded commands.
    paths = TrainingPaths(backend, output, STEPS, SEED, replay_training)
    hospital = Hospital(backend, paths)
    env = Monitor(hospital, filename=str(output / "episodes"))
    schedule = StepLearningRate(STEPS)
    checks = UpdateCheck()
    try:
        model = PPO(MirroredYawPolicy, env, device=device, seed=SEED, learning_rate=schedule,
                    policy_kwargs=meng_policy_kwargs(MengFigure2Features),
                    **{k: v for k, v in MENG_PPO.items() if k != "total_timesteps"}, verbose=1)
        check_policy(model, device)
        save(output / "config.json", effective_config(model, schedule))
        model.learn(total_timesteps=STEPS, callback=[MengRolloutMasks(), checks])
        paths.close(complete=True)
        index = read_index(output)
        if [x["actions"] for x in checks.updates] != [512, STEPS]:
            raise RuntimeError("Expected two complete PPO rollouts")
        save(output / "training-routes.json", hospital.routes)
        save(output / "updates.json", checks.updates)
        if replay_training is not None:
            original = json.loads((replay_training / "updates.json").read_text())
            if original != checks.updates:
                raise RuntimeError("Training trajectories matched but PPO updates differed")
            print("TRAINING_REPLAY_MATCH", index["actions"], "actions and two updates", flush=True)
        checkpoint = output / "turtlebot4_ppo.zip"
        model.save(checkpoint)
        # Compare the trained and restored networks on the same saved batch before allowing the
        # restored actor to drive in Isaac.
        expected = model.predict(checks.inputs, deterministic=True)[0]
        restored = PPO.load(checkpoint, device=device)
        check_policy(restored, device)
        if restored.num_timesteps != STEPS or restored.seed != SEED:
            raise RuntimeError("Incorrect checkpoint metadata")
        restored_state = restored.policy.state_dict()
        for key, tensor in model.policy.state_dict().items():
            if not torch.equal(tensor, restored_state[key]):
                raise RuntimeError(f"Reload mismatch in {key}")
        actual = restored.predict(checks.inputs, deterministic=True)[0]
        if not np.isfinite(actual).all() or not np.array_equal(expected, actual):
            raise RuntimeError("Reloaded actions differ or are nonfinite")
        result = dict(device=device, formal=False, target_deadline_actions=backend.max_steps, pose_source=backend.pose_source, actions=STEPS, seed=SEED, updates=len(checks.updates),
                      reward_version=REWARD_VERSION,
                      training_paths_sha256=index["sha256"], replayed_training=replay_training is not None,
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      identical_predictions=len(actual),
                      validation=validate(backend, restored, route, output))
        save(output / "summary.json", result)
        print("PPO_EXAMPLE_COMPLETE", json.dumps(result), flush=True)
    finally:
        if not paths.stream.closed:
            paths.close(complete=False)
        env.close()
