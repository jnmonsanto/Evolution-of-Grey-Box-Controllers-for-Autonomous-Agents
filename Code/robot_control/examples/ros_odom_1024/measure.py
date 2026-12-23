"""Repeat the ROS diagnostic with per-update counts and the policy's leg 5 grids.

This optional entry point uses run.py's command line and process lifecycle.
Instrumentation is local to this process. It never writes to the original run.
"""
from pathlib import Path

import run


def install_counter(output):
    """Add read-only measurements at the same two update boundaries as the main callback."""
    import torch
    from ppo_1024 import experiment

    groups = {"convolution_ema": ("convolution", "ema"), "mobile_cbam": ("mobile", "cbam"),
              "goal_fusion": ("goal", "fusion"), "actor": ("action_net", "policy_net", "log_std"),
              "critic": ("value_net",)}

    class DetailedCounts(experiment.UpdateCheck):
        def measure(self):
            super().measure()
            totals = {name: 0 for name in groups}
            tensors = 0
            for name, value in self.model.policy.named_parameters():
                # Unpack exactly one row. A new parameter must not be omitted or counted twice.
                group, = (key for key, parts in groups.items() if any(part in name for part in parts))
                changed = int(torch.count_nonzero(value.detach() != self.before[name]))
                totals[group] += changed
                tensors += int(changed > 0)
            run.save(output / f"groups-{self.num_timesteps}.json",
                     dict(actions=self.num_timesteps, tensors=tensors, counts=totals, total=sum(totals.values())))

    # run.fit imports this callback after constructing the world. Inherit all
    # rollout, optimisation and sampling behaviour from the normal implementation.
    experiment.UpdateCheck = DetailedCounts


class Measurements(run.Experiment):
    """Save a copy of the raster before each action on the fifth separate start."""

    def __init__(self, backend, stream, training):
        super().__init__(backend, stream, training)
        self.output = Path(stream.name).parent
        self.capture = not training
        if training:
            install_counter(self.output)

    def record(self, kind, result, **extra):
        import numpy as np

        if self.capture and self.starts == 5:
            # Frame zero is the reset. The final scan ends the leg and is
            # never presented for another action. Store it separately by index.
            grid = result[0]["lidar"]
            with (self.output / f"leg5-{self.in_episode:03d}.npy").open("xb") as stream:
                np.save(stream, grid, allow_pickle=False)
        return super().record(kind, result, **extra)


if __name__ == "__main__":
    # Select the observer before Isaac is started. Only this process is affected.
    run.Experiment = Measurements
    run.main()
