"""Meng-inspired LiDAR and sub-goal encoder adapted from the archived smoke test."""

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .odometry import GOAL_SCALE_M


# Meng Fig. 3(b), Eqs. 16–19. Start with one weight per channel, then use the refined channels to
# compute one weight per spatial location. Both masks broadcast over the input.
class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # On a 1 × 1 map, these two pointwise convolutions implement the shared MLP.
        self.channel = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1), nn.ReLU(),
            nn.Conv2d(channels // 8, channels, 1),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        # Averages capture widespread responses. Maxima retain a strong response in a single cell.
        average = x.mean(dim=(2, 3), keepdim=True)
        maximum = x.amax(dim=(2, 3), keepdim=True)
        x = x * (self.channel(average) + self.channel(maximum)).sigmoid()
        # Reduce channels only after applying their weights. The 7 × 7 filter sees both summaries.
        spatial = torch.cat((x.mean(dim=1, keepdim=True),
                             x.amax(dim=1, keepdim=True)), dim=1)
        return x * self.spatial(spatial).sigmoid()


# Follow the two paths in Meng Fig. 4. Each group combines row and column context with local 3 × 3
# evidence. The final gate weights the original feature map.
class EMA(nn.Module):
    """Efficient multi-scale attention with grouped coordinate and local branches."""

    def __init__(self, channels, groups=8):
        super().__init__()
        self.groups = groups
        width = channels // groups
        self.coordinate = nn.Conv2d(width, width, 1)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.norm = nn.GroupNorm(width, width)

    def forward(self, x):
        batch, channels, height, width = x.shape
        # Fold the eight groups into the batch axis so each group uses the same filters.
        grouped = x.reshape(batch * self.groups, channels // self.groups, height, width)
        along_height = grouped.mean(dim=3, keepdim=True)
        # Turn the W axis into a column so the 1 × 1 convolution can process H + W entries.
        along_width = grouped.mean(dim=2, keepdim=True).transpose(2, 3)
        gates = self.coordinate(torch.cat((along_height, along_width), dim=2))
        gate_h, gate_w = gates.split((height, width), dim=2)
        # Restore the width axis before multiplying. The gates broadcast to the full 2-D map.
        coordinate = self.norm(grouped * gate_h.sigmoid() * gate_w.transpose(2, 3).sigmoid())
        local = self.local(grouped)
        coordinate_weights = coordinate.mean(dim=(2, 3)).softmax(dim=1).unsqueeze(1)
        local_weights = local.mean(dim=(2, 3)).softmax(dim=1).unsqueeze(1)
        # Each product is (1 × channels per group) times (channels per group × H·W). The two paths
        # weight each other's locations.
        attention = coordinate_weights @ local.flatten(2) + local_weights @ coordinate.flatten(2)
        return (grouped * attention.reshape(-1, 1, height, width).sigmoid()).reshape_as(x)


# Only the legacy static fixture uses the compact serial encoder below. Its layer names and
# dimensions also allow earlier checkpoints to load.
class MengFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=128)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.mbconv = nn.Sequential(
            nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64),
        )
        self.attention = nn.Sequential(CBAM(64), EMA(64))
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.embedding = nn.Sequential(nn.Linear(1026, 128), nn.SiLU())

    def forward(self, obs):
        features = self.stem(obs["lidar"])
        # The residual branch leaves 64 channels. Pooling yields 1,024 values before the two goal
        # coordinates enter.
        features = self.pool(self.attention(features + self.mbconv(features)))
        return self.embedding(torch.cat((features, obs["goal"]), dim=1))


class RolloutDropout(nn.Dropout):
    """Reuse a mask from sampling through all PPO epochs, including shuffled minibatches."""

    def __init__(self, p):
        super().__init__(p)
        # Exclude masks from saved policies. Inference and checkpoint reload use the full network.
        self.register_buffer("mask", None, persistent=False)

    def sample(self, reference):
        # The leading singleton shares one residual mask across all states in this rollout.
        ones = reference.new_ones((1, 32, 20, 20))
        self.mask = nn.functional.dropout(ones, p=self.p, training=True)

    def forward(self, x):
        # SB3 switches to eval mode during collection, then train mode during optimisation.
        return x if self.mask is None else x * self.mask


class MengRolloutMasks(BaseCallback):
    """Scope the two independent Fig. 3(a) masks to one rollout and its PPO update."""

    def _on_rollout_start(self):
        extractor = self.model.policy.features_extractor
        for block in extractor.mobile:
            block[-1].sample(block[0].weight)

    def _on_step(self):
        return True

    def _on_training_end(self):
        for block in self.model.policy.features_extractor.mobile:
            block[-1].mask = None


class MengFigure2Features(BaseFeaturesExtractor):
    """Parallel LiDAR attention branches with a separately embedded sub-goal."""

    def __init__(self, observation_space, *, dropout=None, goal_units="normalised"):
        super().__init__(observation_space, features_dim=256)
        # SB3 reconstructs older policies without this keyword. They learned from the
        # normalised observation directly, including the first models with dropout.
        if goal_units not in ("normalised", "metres"):
            raise ValueError(f"Unknown sub-goal units: {goal_units!r}")
        self.goal_units = goal_units
        # First branch. Two stride-2 convolutions turn one 80 × 80 grid into 64 maps of 20 × 20.
        self.convolution = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.ema = EMA(64)
        # Second branch. Start again from the same raster. This stride reaches 20 × 20 in one step.
        self.mobile_input = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=4, padding=1), nn.SiLU(),
        )
        # Checkpoints predating the Fig. 3(a) revision have no dropout argument. Rebuild
        # their exact modules and initialisation order for the archived readers only.
        if dropout is None:
            self.mobile = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(32, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
                    nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
                    nn.GroupNorm(8, 64), nn.SiLU(),
                    nn.Conv2d(64, 32, 1, bias=False), nn.GroupNorm(8, 32),
                ) for _ in range(2)
            ])
            mobile_width = 32 * 4 * 4
        else:
            # Fig. 3(a): expansion, depthwise filter, projection, dropout, then residual sum.
            self.mobile = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(32, 64, 1), nn.SiLU(),
                    nn.Conv2d(64, 64, 3, padding=1, groups=64), nn.SiLU(),
                    nn.Conv2d(64, 32, 1), RolloutDropout(dropout),
                ) for _ in range(2)
            ])
            mobile_width = 32 * 20 * 20
        self.cbam = CBAM(32)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        # Fig. 2 shows average pooling on the EMA path and a direct CBAM-to-FC projection.
        self.mobile_readout = self.pool if dropout is None else nn.Flatten()
        self.mobile_embedding = nn.Sequential(nn.Linear(mobile_width, 256), nn.ReLU())
        # Third branch. Embed two signed coordinates independently of the scan features.
        self.goal = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(64 + 64 * 16 + 256, 256), nn.ReLU())

    def forward(self, obs):
        lidar = obs["lidar"]
        spatial = self.pool(self.ema(self.convolution(lidar)))  # 1,024 values per sample
        mobile = self.mobile_input(lidar)  # 32 channels at 20 × 20
        for block in self.mobile:
            # The skip connection is valid because the block preserves height, width and channel
            # count.
            mobile = mobile + block(mobile)
        mobile = self.mobile_embedding(self.mobile_readout(self.cbam(mobile)))
        # Restore the clipped robot-relative displacement only inside the new goal
        # branch. Leave the observation and the rollout buffer in their original units.
        goal = obs["goal"]
        if self.goal_units == "metres":
            goal = goal * GOAL_SCALE_M
        # Concatenation order matters for saved weights. Goal 64 + EMA 1,024 + mobile 256 = 1,344
        # inputs to the shared 256-unit layer.
        return self.fusion(torch.cat((self.goal(goal), spatial, mobile), dim=1))


class MirroredYawPolicy(MultiInputActorCriticPolicy):
    """Share one actor across the original and reflected scene, keeping the critic unreflected."""

    @staticmethod
    def mirrored(obs):
        # temporal_raster uses rows for left and columns for forward. The goal is (forward, left).
        forward, left = obs["goal"].unbind(dim=-1)
        return {"lidar": obs["lidar"].flip(-2), "goal": torch.stack((forward, -left), dim=-1)}

    def _distribution_and_features(self, obs):
        if not self.share_features_extractor or not isinstance(self.action_dist, DiagGaussianDistribution):
            raise ValueError("Mirrored yaw requires a shared encoder and diagonal Gaussian actions")
        # The same rollout dropout masks apply to both halves. Pair before sampling so PPO
        # scores the actual behaviour distribution, including when it shuffles minibatches.
        reflected = self.mirrored(obs)
        paired = {key: torch.cat((obs[key], value), dim=0) for key, value in reflected.items()}
        features = self.extract_features(paired)
        raw = self.action_net(self.mlp_extractor.forward_actor(features))
        original, mirror = raw.chunk(2, dim=0)
        yaw = (original[:, 1] - mirror[:, 1]) * 0.5
        mean = torch.stack((original[:, 0], yaw), dim=-1)
        return self.action_dist.proba_distribution(mean, self.log_std), features[:len(original)]

    def get_distribution(self, obs):
        # SB3's predict() uses this path. Its predict_values() already uses the original view.
        return self._distribution_and_features(obs)[0]

    def forward(self, obs, deterministic=False):
        distribution, features = self._distribution_and_features(obs)
        values = self.value_net(self.mlp_extractor.forward_critic(features))
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, values, distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        distribution, features = self._distribution_and_features(obs)
        values = self.value_net(self.mlp_extractor.forward_critic(features))
        return values, distribution.log_prob(actions), distribution.entropy()
