"""Meng PPO settings, the agreed learning-rate step and effective-config capture."""

import json

# Meng Table 1; batch 128 from the table, not the prose's 512 (decision log, 2 December 2026).
MENG_PPO = {"n_steps": 512, "batch_size": 128, "n_epochs": 10, "gamma": 0.99,
            "ent_coef": 0.0, "vf_coef": 0.5, "total_timesteps": 512000}
# Meng Fig. 7 compares these rates. The switch at a particular update is an Isaac study choice.
INITIAL_LR = 1e-3
FINAL_LR = 3e-4


# Fig. 3(a) specifies dropout, but gives no probability or mask lifetime.
MOBILE_DROPOUT = 0.1
MENG_POLICY_CLASS = "drl_baseline.policy.MirroredYawPolicy"


def meng_policy_kwargs(extractor="drl_baseline.policy.MengFigure2Features"):
    """Use the class when building SB3 and its qualified name in offline config checks."""
    return dict(features_extractor_class=extractor, normalize_images=False,
                features_extractor_kwargs={"dropout": MOBILE_DROPOUT, "goal_units": "metres"},
                net_arch={"pi": [256], "vf": [128]})


def short_run_config(reference, device):
    """Use the current actor, encoder and device with the two-rollout configuration."""
    parameters = 3_754_924
    return dict(reference, device=device, policy_class=MENG_POLICY_CLASS, policy_kwargs=meng_policy_kwargs(),
                parameter_count=parameters, trainable_parameter_count=parameters,
                parameter_bytes=4 * parameters)


class StepLearningRate:
    """1e-3 for updates on the first half of the action budget, then 3e-4.

    SB3 evaluates the schedule with progress_remaining = 1 - actions/total after
    each rollout. With 512-action rollouts and 512,000 actions, updates 1-499
    use 1e-3; the update at 256,000 actions (update 500) uses 3e-4. The midpoint
    is an Isaac operationalization of Meng's unspecified step decay.
    """

    def __init__(self, total_timesteps, boundary=None, initial=INITIAL_LR, final=FINAL_LR):
        if total_timesteps < 1:
            raise ValueError("total_timesteps must be positive")
        self.total_timesteps = int(total_timesteps)
        self.boundary = 256000 if boundary is None else int(boundary)
        self.initial = float(initial)
        self.final = float(final)

    def __call__(self, progress_remaining):
        # Recover whole collected actions from SB3's remaining fraction. Rounding avoids a one-step
        # error at a floating-point boundary.
        completed = round((1.0 - progress_remaining) * self.total_timesteps)
        return self.initial if completed < self.boundary else self.final

    def describe(self):
        return {"type": "step", "initial": self.initial, "final": self.final,
                "step_at_actions": self.boundary, "total_timesteps": self.total_timesteps}


# Policy configuration can contain nested classes, schedules or tuples. Convert it to readable JSON
# without changing the objects passed to SB3.
def _plain(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if hasattr(value, "describe"):
        return value.describe()
    return repr(value)


def effective_config(model, schedule=None):
    """Record the hyperparameters SB3 will actually use, including defaults."""
    policy = model.policy
    clip = model.clip_range(1.0) if callable(model.clip_range) else model.clip_range
    # Count shared encoder parameters once even though both heads use them.
    parameters = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    config = {
        "algorithm": type(model).__name__,
        "n_steps": model.n_steps, "batch_size": model.batch_size, "n_epochs": model.n_epochs,
        "gamma": model.gamma, "gae_lambda": model.gae_lambda, "clip_range_initial": clip,
        "clip_range_vf": _plain(model.clip_range_vf), "normalize_advantage": model.normalize_advantage,
        "ent_coef": model.ent_coef, "vf_coef": model.vf_coef, "max_grad_norm": model.max_grad_norm,
        "target_kl": model.target_kl, "use_sde": model.use_sde, "seed": model.seed,
        "device": str(model.device),
        "learning_rate": schedule.describe() if schedule is not None else _plain(model.learning_rate),
        "policy_class": _plain(type(policy)),
        "policy_kwargs": _plain(model.policy_kwargs),
        "optimizer_class": _plain(policy.optimizer_class),
        "optimizer_kwargs": _plain(policy.optimizer_kwargs),
        "parameter_count": int(parameters), "trainable_parameter_count": int(trainable),
        "parameter_bytes": int(sum(p.numel() * p.element_size() for p in policy.parameters())),
    }
    # Fail immediately if an unexpected library value cannot be saved with the run.
    json.dumps(config)
    return config
