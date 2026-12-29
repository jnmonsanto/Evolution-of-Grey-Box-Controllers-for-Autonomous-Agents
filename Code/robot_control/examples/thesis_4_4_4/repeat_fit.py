"""Recompute both PPO updates from seed 10 with the recorded training inputs."""
from pathlib import Path
import sys
import zipfile

import numpy as np
from stable_baselines3 import PPO

from drl_baseline.evaluation_manifest import held_out_pairs
from records import DATA, check, read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppo_1024.experiment import (
    Hospital, MENG_PPO, MengFigure2Features, Monitor, SEED, STEPS,
    StepLearningRate, TrainingPaths, UpdateCheck, effective_config, save,
)


def repeat(backend, panel, output):
    """Use only the frozen routes and walks to recreate the training problem."""
    backend.held_out_pairs = list(held_out_pairs(panel))
    # Supply the stored paths, never the stored policy weights. A different first sampled command
    # should stop the comparison immediately.
    paths = TrainingPaths(backend, output, STEPS, SEED, DATA)
    env = Monitor(Hospital(backend, paths), filename=str(output / "episodes"))
    # Preserve the recorded initial rate and disabled KL stopping for the 21 December replay.
    schedule = StepLearningRate(STEPS, initial=0.001)
    checks = UpdateCheck()
    try:
        model = PPO("MultiInputPolicy", env, device="cpu", seed=SEED, learning_rate=schedule,
                    policy_kwargs=dict(features_extractor_class=MengFigure2Features,
                                       normalize_images=False, net_arch=dict(pi=[256], vf=[128])),
                    **{k: v for k, v in MENG_PPO.items() if k not in ("total_timesteps", "target_kl")},
                    verbose=1)
        # Compare effective SB3 defaults as well as the settings passed explicitly in the
        # constructor.
        check(effective_config(model, schedule) == read("effective-config.json"), "PPO settings differ")
        model.learn(total_timesteps=STEPS, callback=checks)
        paths.close(complete=True)
        save(output / "updates.json", checks.updates)
        expected = read("updates.json")
        check(len(checks.updates) == len(expected) == 2, "Update count")
        # Require equality after each update to detect an intermediate difference even if the final
        # actions happen to agree.
        for actual, ref in zip(checks.updates, expected):
            check(actual["actions"] == ref["step"] and actual["parameters_sha256"] == ref["after"]
                  and actual["metrics"] == ref["metrics"], f"Different update at {ref['step']}")
        with np.load(DATA / "inputs.npz") as inputs:
            for key, sample in checks.inputs.items():
                check(np.array_equal(sample, inputs[key]), f"Different first-rollout inputs for {key}")
        checkpoint = output / "turtlebot4_ppo.zip"
        model.save(checkpoint)
        restored = PPO.load(checkpoint, device="cpu")
        actions = restored.predict(checks.inputs, deterministic=True)[0]
        check(np.array_equal(actions, read("weights.json")["actions"][-1]), "Reloaded commands differ")
        # Some ZIP metadata depends on the run. Compare the learned tensors, optimiser moments and
        # PyTorch variables member by member.
        with zipfile.ZipFile(checkpoint) as result, zipfile.ZipFile(DATA / checkpoint.name) as reference:
            for name in ("policy.pth", "policy.optimizer.pth", "pytorch_variables.pth"):
                check(result.read(name) == reference.read(name), f"Checkpoint member differs: {name}")
        print("MATCH train: 1024 actions, 2 updates, policy, optimiser and 16 predictions", flush=True)
    finally:
        if not paths.stream.closed:
            paths.close(complete=False)
        env.close()
