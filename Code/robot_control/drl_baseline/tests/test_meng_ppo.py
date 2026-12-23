"""Regression checks at the SB3 policy and rollout-buffer boundaries."""

import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
import torch

from drl_baseline.policy import MengFigure2Features
import test_isaac_episode


class ModeConsistencyTests(unittest.TestCase):
    def test_rollout_probabilities_and_values_match_optimization(self):
        observations = gym.spaces.Dict({
            "lidar": gym.spaces.Box(0, 1, (1, 80, 80), dtype=np.float32),
            "goal": gym.spaces.Box(-1, 1, (2,), dtype=np.float32),
        })
        actions = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        torch.manual_seed(10)
        policy = MultiInputActorCriticPolicy(
            observations, actions, lambda _: 0.001,
            features_extractor_class=MengFigure2Features,
            normalize_images=False, net_arch={"pi": [256], "vf": [128]},
        )
        batch = {"lidar": torch.rand(4, 1, 80, 80), "goal": torch.rand(4, 2)}
        # Reorder the same batch between collection and optimisation. With unchanged weights each
        # action should still have likelihood ratio one.
        order = torch.tensor([2, 0, 3, 1])
        policy.set_training_mode(False)
        with torch.no_grad():
            sampled, rollout_values, rollout_log_prob = policy(batch)
        policy.set_training_mode(True)
        values, log_prob, _ = policy.evaluate_actions(
            {key: value[order] for key, value in batch.items()}, sampled[order]
        )
        torch.testing.assert_close(values, rollout_values[order], atol=1e-6, rtol=1e-6)
        ratio = (log_prob - rollout_log_prob[order]).exp()
        torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-6, rtol=1e-6)
        (values.mean() + log_prob.mean()).backward()
        grads = [parameter.grad for parameter in policy.features_extractor.parameters()]
        self.assertTrue(all(gradient is not None and gradient.isfinite().all() for gradient in grads))


class DeadlineFixture(gym.Env):
    """Expose the real episode boundary through SB3 without launching Isaac."""

    observation_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

    def __init__(self, terminal_deadline):
        self.terminal_deadline = terminal_deadline
        self.observation = np.zeros(1, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode = test_isaac_episode.ClearanceTests().make_episode({})
        self.episode.max_steps = 600
        # Run the last two real episode steps with a stubbed physics/query layer.
        self.episode.steps = 598
        self.episode.ticks = 598 * 6
        self.episode.terminal_deadline = self.terminal_deadline
        return self.observation.copy(), {}

    def step(self, action):
        _, reward, terminated, truncated, info = self.episode.step(action)
        self.last_transition = (reward, terminated, truncated, info)
        return self.observation.copy(), reward, terminated, truncated, info


class ContinueRollout(BaseCallback):
    def _on_step(self):
        return True


# A wrapper truncation may bootstrap a final value. A Meng timeout is terminal, so that extra value
# must be absent in the stored rollout.
class DeadlineTests(unittest.TestCase):
    def test_sb3_collects_deadline_without_bootstrap(self):
        for terminal in (True, False):
            with self.subTest(terminal_deadline=terminal):
                env = DeadlineFixture(terminal)
                model = PPO("MlpPolicy", env, n_steps=2, batch_size=2, gamma=0.99,
                            seed=10, device="cpu")
                _, callback = model._setup_learn(2, ContinueRollout())
                with patch.object(model.policy, "predict_values",
                                  side_effect=lambda obs: torch.full((len(obs), 1), 7.0)):
                    model.collect_rollouts(model.env, callback, model.rollout_buffer, 2)
                reward, terminated, truncated, info = env.last_transition
                self.assertEqual((terminated, truncated), (terminal, not terminal))
                self.assertTrue(info["timeout"])
                self.assertFalse(info["collision"])
                self.assertFalse(info["is_success"])
                self.assertEqual(info["time_s"], 60.0)
                self.assertEqual(info["reward_components"]["goal"], -20.0)
                expected = reward if terminal else reward + 0.99 * 7
                self.assertAlmostEqual(float(model.rollout_buffer.rewards[-1, 0]), expected, places=5)


# Use SB3's progress clock around the midpoint to exercise the update boundary without a full
# training run.
class LearningRateTests(unittest.TestCase):
    def test_sb3_schedule_update_clock_survives_checkpoint_reload(self):
        import tempfile
        from pathlib import Path

        from drl_baseline.ppo_config import StepLearningRate

        total = 512000
        model = PPO("MlpPolicy", DeadlineFixture(True), n_steps=512, batch_size=128,
                    learning_rate=StepLearningRate(total), seed=10, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy"
            model.save(checkpoint)
            reloaded = PPO.load(checkpoint, device="cpu")
            from stable_baselines3.common.logger import configure

            reloaded.set_logger(configure(format_strings=[]))
            for actions, expected in ((255488, 0.001), (256000, 0.0003), (256512, 0.0003)):
                # Use SB3's post-rollout progress clock and LR setter, without an optimizer step.
                reloaded._update_current_progress_remaining(actions, total)
                reloaded._update_learning_rate(reloaded.policy.optimizer)
                self.assertEqual(reloaded.policy.optimizer.param_groups[0]["lr"], expected)
