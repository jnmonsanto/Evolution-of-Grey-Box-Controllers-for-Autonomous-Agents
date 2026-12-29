"""Regression checks at the SB3 policy and rollout-buffer boundaries."""

import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
import torch

from drl_baseline.evaluation_manifest import TARGET_DEADLINE_ACTIONS
from drl_baseline.odometry import goal_input
from drl_baseline.policy import MengFigure2Features, MengRolloutMasks, MirroredYawPolicy, RolloutDropout
from drl_baseline.ppo_config import meng_policy_kwargs
import test_isaac_episode


class GoalUnitsTests(unittest.TestCase):
    def test_new_and_legacy_goal_layers_receive_their_own_units(self):
        from examples.ppo_1024.experiment import Hospital

        space = Hospital.observation_space
        # Include a rotated frame, a point outside the lookahead and both clipping limits.
        cases = [(0., (.4, .3)), (0., (.4, -.3)), (np.pi / 2, (.4, .1)),
                 (0., (1.5, -2.)), (0., (-6., 8.))]
        encoded = torch.tensor(np.stack([goal_input((0., 0., yaw), xy) for yaw, xy in cases]))
        metres = torch.tensor([[.4, .3], [.4, -.3], [.1, -.4], [1.5, -2.], [-5., 5.]])
        obs = {"lidar": torch.zeros(len(cases), 1, 80, 80), "goal": encoded.clone()}
        current = meng_policy_kwargs()["features_extractor_kwargs"]
        self.assertEqual(current["goal_units"], "metres")
        # Both generations of older SB3 archives lack a goal_units keyword.
        for kwargs, expected in ((current, metres), ({"dropout": .1}, encoded), ({}, encoded)):
            with self.subTest(kwargs=kwargs), torch.no_grad():
                extractor = MengFigure2Features(space, **kwargs)
                seen = []
                hook = extractor.goal[0].register_forward_pre_hook(
                    lambda module, args: seen.append(args[0].clone()))
                try:
                    for training in (True, False):
                        extractor.train(training)
                        extractor(obs)
                        torch.testing.assert_close(seen[-1], expected)
                        torch.testing.assert_close(obs["goal"], encoded, rtol=0, atol=0)
                finally:
                    hook.remove()
        with self.assertRaisesRegex(ValueError, "sub-goal units"):
            MengFigure2Features(space, goal_units="unknown")


class ModeConsistencyTests(unittest.TestCase):
    def test_reflection_and_gaussian_mean_before_sampling(self):
        from examples.ppo_1024.experiment import Hospital

        args = (Hospital.observation_space, Hospital.action_space, lambda _: .001)
        kwargs = meng_policy_kwargs(MengFigure2Features)
        torch.manual_seed(3407)
        original = MultiInputActorCriticPolicy(*args, **kwargs)
        torch.manual_seed(3407)
        policy = MirroredYawPolicy(*args, **kwargs)
        torch.testing.assert_close(policy.state_dict(), original.state_dict(), atol=0, rtol=0)
        batch = {"lidar": torch.rand(3, 1, 80, 80),
                 "goal": torch.tensor([[.08, .06], [.06, -.08], [.1, 0.]])}
        batch["lidar"][2].zero_()
        reflected = {"lidar": batch["lidar"].flip(2), "goal": batch["goal"] * torch.tensor([1., -1.])}
        torch.testing.assert_close(policy.mirrored(batch), reflected)
        torch.testing.assert_close(policy.mirrored(reflected), batch)
        with torch.no_grad():
            normal, value, _ = original(batch, deterministic=True)
            flipped, _, _ = original(reflected, deterministic=True)
            expected = normal.clone()
            expected[:, 1] = (normal[:, 1] - flipped[:, 1]) / 2
            actual, values, _ = policy(batch, deterministic=True)
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
            torch.testing.assert_close(values, value)
            torch.testing.assert_close(policy.predict_values(batch), values)
            mirror_mean = policy.get_distribution(reflected).distribution.mean
            torch.testing.assert_close(mirror_mean[:, 1], -actual[:, 1], atol=1e-7, rtol=1e-5)
            self.assertAlmostEqual(actual[2, 1].item(), 0., places=7)
            dist = policy.get_distribution(batch).distribution
            torch.testing.assert_close(dist.mean, expected)
            torch.testing.assert_close(dist.stddev, torch.ones_like(actual))
            samples, _, log_prob = policy(batch)
            torch.testing.assert_close(log_prob, dist.log_prob(samples).sum(dim=-1))
            np.testing.assert_allclose(policy.predict({k: v.numpy() for k, v in batch.items()},
                                                      deterministic=True)[0], expected.numpy(), atol=1e-7)
        # Both views must participate in the gradient, including when learning from one sample.
        outputs = []
        handle = policy.action_net.register_forward_hook(lambda m, args, output: outputs.append(output))
        try:
            mean = policy.get_distribution({k: v[:1] for k, v in batch.items()}).distribution.mean
            gradient, = torch.autograd.grad(mean.sum(), outputs[0])
            torch.testing.assert_close(gradient, torch.tensor([[1., .5], [0., -.5]]))
        finally:
            handle.remove()

    def test_rollout_probabilities_and_values_match_optimization(self):
        observations = gym.spaces.Dict({
            "lidar": gym.spaces.Box(0, 1, (1, 80, 80), dtype=np.float32),
            "goal": gym.spaces.Box(-1, 1, (2,), dtype=np.float32),
        })
        actions = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        torch.manual_seed(10)
        policy = MirroredYawPolicy(
            observations, actions, lambda _: 0.001,
            **meng_policy_kwargs(MengFigure2Features),
        )
        extractor = policy.features_extractor
        self.assertIsInstance(extractor.ema.norm, torch.nn.GroupNorm)
        self.assertFalse(any(isinstance(m, torch.nn.GroupNorm) for m in extractor.mobile.modules()))
        self.assertEqual(extractor.mobile_embedding[0].in_features, 32 * 20 * 20)
        masks = MengRolloutMasks()
        masks.model = type("Agent", (), {"policy": policy})()
        masks.on_rollout_start()
        for block in extractor.mobile:
            self.assertIsInstance(block[-1], RolloutDropout)
            self.assertEqual(block[-1].p, .1)
            self.assertTrue((block[-1].mask == 0).any())
        self.assertFalse(torch.equal(extractor.mobile[0][-1].mask, extractor.mobile[1][-1].mask))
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
        first = extractor.mobile[0][-1].mask
        masks.on_rollout_start()
        self.assertFalse(torch.equal(first, extractor.mobile[0][-1].mask))
        masks.on_training_end()
        self.assertTrue(all(block[-1].mask is None for block in extractor.mobile))


    def test_sb3_uses_the_masks_then_reloads_without_them(self):
        import json
        from pathlib import Path
        import tempfile

        from drl_baseline.ppo_config import MENG_PPO, StepLearningRate, effective_config, short_run_config
        from examples.ppo_1024.experiment import Hospital

        class TinyEnv(gym.Env):
            observation_space = Hospital.observation_space
            action_space = Hospital.action_space

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self.observation_space.seed(seed)
                return self.observation_space.sample(), {}

            def step(self, action):
                return self.observation_space.sample(), float(action[0]), False, False, {}

        env = TinyEnv()
        schedule = StepLearningRate(1024)
        model = PPO(MirroredYawPolicy, env, seed=10, device="cpu", learning_rate=schedule,
                    policy_kwargs=meng_policy_kwargs(MengFigure2Features),
                    **{k: v for k, v in MENG_PPO.items() if k != "total_timesteps"})
        self.assertEqual(model.policy.log_std.detach().exp().tolist(), [1., 1.])
        data = Path(__file__).resolve().parents[2] / "examples/thesis_4_4_4/data"
        reference = json.loads((data / "effective-config.json").read_text())
        self.assertEqual(effective_config(model, schedule), short_run_config(reference, "cpu"))
        self.assertEqual(model.target_kl, .05)
        self.assertEqual(model.lr_schedule(1.), .0003)
        self.assertIsNone(reference["target_kl"])
        self.assertEqual(reference["learning_rate"], StepLearningRate(1024, initial=.001).describe())
        # Exercise SB3's actual collection and update lifecycle with a small synthetic rollout.
        model = PPO(MirroredYawPolicy, env, seed=10, device="cpu", n_steps=4, batch_size=4,
                    n_epochs=1, policy_kwargs=meng_policy_kwargs(MengFigure2Features))
        dropout = model.policy.features_extractor.mobile[0][-1]
        history = []
        hook = dropout.register_forward_hook(lambda m, x, y: history.append((m.training, m.mask)))
        model.learn(total_timesteps=8, callback=MengRolloutMasks())
        hook.remove()
        self.assertIsNone(dropout.mask)
        self.assertTrue(all(mask is not None for _, mask in history))
        trained = [mask for training, mask in history if training]
        self.assertEqual(len(trained), 2)
        self.assertIsNot(trained[0], trained[1])
        for mask in trained:
            self.assertTrue(any(not training and mask is v for training, v in history))
        obs, _ = env.reset(seed=10)
        expected = model.predict(obs, deterministic=True)[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            model.save(path)
            restored = PPO.load(path, device="cpu")
            self.assertIsInstance(restored.policy, MirroredYawPolicy)
            self.assertEqual(restored.policy.features_extractor.goal_units, "metres")
            np.testing.assert_array_equal(restored.predict(obs, deterministic=True)[0], expected)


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
        self.episode.max_steps = TARGET_DEADLINE_ACTIONS
        # Run the last two real episode steps with a stubbed physics/query layer.
        self.episode.steps = self.episode.max_steps - 2
        # Move the scan window along with the simulated clock when skipping to the deadline.
        for action in range(self.episode.steps - 4, self.episode.steps + 1):
            self.episode.ticks = action * 6
            self.episode._scan()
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
                self.assertEqual(info["time_s"], 120.0)
                self.assertEqual(info["reward_components"]["goal"], -20.0)
                expected = reward if terminal else reward + 0.99 * 7
                self.assertAlmostEqual(float(model.rollout_buffer.rewards[-1, 0]), expected, places=5)


# Use SB3's progress clock around the midpoint to exercise the update boundary without a full
# training run.
class LearningRateTests(unittest.TestCase):
    def test_sb3_schedule_update_clock_survives_checkpoint_reload(self):
        import tempfile
        from pathlib import Path

        from drl_baseline.ppo_config import MENG_PPO, StepLearningRate

        total = 512000
        model = PPO("MlpPolicy", DeadlineFixture(True), n_steps=512, batch_size=128,
                    learning_rate=StepLearningRate(total), target_kl=MENG_PPO["target_kl"], seed=10, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy"
            model.save(checkpoint)
            reloaded = PPO.load(checkpoint, device="cpu")
            from stable_baselines3.common.logger import configure

            reloaded.set_logger(configure(format_strings=[]))
            self.assertEqual(reloaded.target_kl, .05)
            for actions in (512, 255488, 256000, 256512, total):
                # Use SB3's post-rollout progress clock and LR setter, without an optimizer step.
                reloaded._update_current_progress_remaining(actions, total)
                reloaded._update_learning_rate(reloaded.policy.optimizer)
                self.assertEqual(reloaded.policy.optimizer.param_groups[0]["lr"], .0003)
