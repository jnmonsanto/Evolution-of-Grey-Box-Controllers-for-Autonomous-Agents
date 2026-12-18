"""Run and save a short PPO training job against the synthetic backend."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=512, help="Minimum training steps")
    parser.add_argument("--rollout", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    if (args.steps < 1 or args.epochs < 1 or args.batch_size < 2
            or args.rollout < args.batch_size or args.rollout % args.batch_size):
        parser.error("Use positive steps/epochs and a rollout divisible by batch size >= 2")

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    from .policy import MengFeatures
    from .smoke_env import NavigationSmokeEnv

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(
        n_steps=args.rollout, batch_size=args.batch_size, n_epochs=args.epochs,
        gamma=0.99, learning_rate=1e-3, ent_coef=0.0, vf_coef=0.5,
        seed=args.seed, device=args.device,
    )
    manifest = {"backend": "synthetic", "requested_steps": args.steps, "ppo": settings}
    with Monitor(NavigationSmokeEnv(), str(args.output / "episodes")) as env:
        model = PPO(
            "MultiInputPolicy", env, **settings, verbose=1,
            policy_kwargs={"features_extractor_class": MengFeatures, "normalize_images": False},
        )
        model.learn(total_timesteps=args.steps)
        model.save(args.output / "policy")
    manifest["actual_steps"] = model.num_timesteps
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
