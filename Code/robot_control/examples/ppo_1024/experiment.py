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
from drl_baseline.policy import MengFigure2Features
from drl_baseline.ppo_config import MENG_PPO, StepLearningRate, effective_config
from drl_baseline.sequential import classify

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

    def __init__(self, backend):
        self.backend = backend
        self.routes = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        route_seed, crowd = self.np_random.integers(0, 2**31 - 1, size=2)
        crowd_seed = self.backend.crowd_seed + int(crowd)
        result = self.backend.reset(seed=route_seed, crowd_seed=crowd_seed)
        route = self.backend.route
        if endpoint_conflict(route[0], route[-1], self.backend.held_out_pairs):
            raise RuntimeError("Training route overlaps a held-out endpoint pair")
        self.routes.append(dict(route_seed=int(route_seed), crowd_seed=crowd_seed,
                                route=route.tolist()))
        return result

    def step(self, action):
        return self.backend.step(action)


class UpdateCheck(BaseCallback):
    """Observe the actual optimiser without overriding PPO.train."""
    def __init__(self):
        super().__init__()
        self.updates = []
        self.before = {}

    def _on_rollout_start(self):
        if self.before:
            self.measure()
        self.before = {k: v.detach().clone() for k, v in self.model.policy.named_parameters()}

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if not self.updates:
            self.inputs = {k: v[::32, 0].copy()
                           for k, v in self.model.rollout_buffer.observations.items()}

    def _on_training_end(self):
        self.measure()

    def measure(self):
        groups = {"features_extractor": 0, "action_net": 0, "value_net": 0}
        for name, value in self.model.policy.named_parameters():
            if not torch.isfinite(value).all():
                raise RuntimeError(f"Nonfinite weights in {name}")
            key = name.split(".")[0]
            if key in groups:
                groups[key] += int(torch.count_nonzero(value.detach() != self.before[name]))
        if not all(groups.values()):
            raise RuntimeError(f"Missing encoder, actor or critic update: {groups}")
        self.updates.append(dict(actions=self.num_timesteps, changed_parameters=groups))


def validate(backend, model, route, output):
    obs, _ = backend.reset(route=route, crowd_seed=CROWD_SEED)
    initial = backend.pedestrians.positions.copy()
    if len(initial) != 34:
        raise RuntimeError("Expected 34 pedestrians")
    save(output / "sample.json", dict(route=route.tolist(), route_index=0,
         route_set_seed=EVALUATION_SEED, crowd_seed=CROWD_SEED, starts=initial.tolist()))
    with (output / "validation.jsonl").open("x") as stream:
        for step in range(1, 601):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = backend.step(action)
            row = dict(step=step, action=action.tolist(), reward=float(reward),
                       pose=info["pose"].tolist(), guidance=info["guidance_xyyaw"].tolist(),
                       contact=bool(info["contact"]), clearance_m=float(info["clearance_m"]))
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if terminated or truncated:
                break
        else:
            raise RuntimeError("No terminal outcome by the 600-action deadline")
    moved = np.linalg.norm(backend.pedestrians.positions[:, :2] - initial[:, :2], axis=1)
    if not np.any(moved > 0):
        raise RuntimeError("No pedestrian motion observed")
    return dict(actions=step, outcome=classify(info), contact=bool(info["contact"]),
                pedestrians=len(initial), pedestrians_displaced=int(np.count_nonzero(moved > 0)),
                clearance_m=float(info["clearance_m"]))


def run(backend, output):
    route = backend.evaluation_routes[0].copy()
    hospital = Hospital(backend)
    env = Monitor(hospital, filename=str(output / "episodes"))
    schedule = StepLearningRate(STEPS)
    checks = UpdateCheck()
    try:
        model = PPO("MultiInputPolicy", env, device="cpu", seed=SEED, learning_rate=schedule,
                    policy_kwargs=dict(features_extractor_class=MengFigure2Features,
                                       normalize_images=False, net_arch=dict(pi=[256], vf=[128])),
                    **{k: v for k, v in MENG_PPO.items() if k != "total_timesteps"}, verbose=1)
        save(output / "config.json", effective_config(model, schedule))
        model.learn(total_timesteps=STEPS, callback=checks)
        if [x["actions"] for x in checks.updates] != [512, STEPS]:
            raise RuntimeError("Expected two complete PPO rollouts")
        save(output / "training-routes.json", hospital.routes)
        save(output / "updates.json", checks.updates)
        checkpoint = output / "turtlebot4_ppo.zip"
        model.save(checkpoint)
        expected = model.predict(checks.inputs, deterministic=True)[0]
        restored = PPO.load(checkpoint, device="cpu")
        if restored.num_timesteps != STEPS or restored.seed != SEED:
            raise RuntimeError("Incorrect checkpoint metadata")
        restored_state = restored.policy.state_dict()
        for key, tensor in model.policy.state_dict().items():
            if not torch.equal(tensor, restored_state[key]):
                raise RuntimeError(f"Reload mismatch in {key}")
        actual = restored.predict(checks.inputs, deterministic=True)[0]
        if not np.isfinite(actual).all() or not np.array_equal(expected, actual):
            raise RuntimeError("Reloaded actions differ or are nonfinite")
        result = dict(formal=False, pose_source=backend.pose_source, actions=STEPS, seed=SEED, updates=len(checks.updates),
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      identical_predictions=len(actual),
                      validation=validate(backend, restored, route, output))
        save(output / "summary.json", result)
        print("PPO_EXAMPLE_COMPLETE", json.dumps(result), flush=True)
    finally:
        env.close()
