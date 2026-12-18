"""Meng-inspired LiDAR and sub-goal encoder adapted from the archived smoke test."""

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1), nn.ReLU(),
            nn.Conv2d(channels // 8, channels, 1),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        average = x.mean(dim=(2, 3), keepdim=True)
        maximum = x.amax(dim=(2, 3), keepdim=True)
        x = x * (self.channel(average) + self.channel(maximum)).sigmoid()
        spatial = torch.cat((x.mean(dim=1, keepdim=True),
                             x.amax(dim=1, keepdim=True)), dim=1)
        return x * self.spatial(spatial).sigmoid()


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
        grouped = x.reshape(batch * self.groups, channels // self.groups, height, width)
        along_height = grouped.mean(dim=3, keepdim=True)
        along_width = grouped.mean(dim=2, keepdim=True).transpose(2, 3)
        gates = self.coordinate(torch.cat((along_height, along_width), dim=2))
        gate_h, gate_w = gates.split((height, width), dim=2)
        coordinate = self.norm(grouped * gate_h.sigmoid() * gate_w.transpose(2, 3).sigmoid())
        local = self.local(grouped)
        coordinate_weights = coordinate.mean(dim=(2, 3)).softmax(dim=1).unsqueeze(1)
        local_weights = local.mean(dim=(2, 3)).softmax(dim=1).unsqueeze(1)
        attention = coordinate_weights @ local.flatten(2) + local_weights @ coordinate.flatten(2)
        return (grouped * attention.reshape(-1, 1, height, width).sigmoid()).reshape_as(x)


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
        features = self.pool(self.attention(features + self.mbconv(features)))
        return self.embedding(torch.cat((features, obs["goal"]), dim=1))


class MengFigure2Features(BaseFeaturesExtractor):
    """Parallel LiDAR attention branches with a separately embedded sub-goal."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=256)
        self.convolution = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.ema = EMA(64)
        self.mobile_input = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=4, padding=1), nn.SiLU(),
        )
        self.mobile = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(32, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
                nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 32, 1, bias=False), nn.GroupNorm(8, 32),
            ) for _ in range(2)
        ])
        self.cbam = CBAM(32)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.mobile_embedding = nn.Sequential(nn.Linear(32 * 16, 256), nn.ReLU())
        self.goal = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(64 + 64 * 16 + 256, 256), nn.ReLU())

    def forward(self, obs):
        lidar = obs["lidar"]
        spatial = self.pool(self.ema(self.convolution(lidar)))
        mobile = self.mobile_input(lidar)
        for block in self.mobile:
            mobile = mobile + block(mobile)
        mobile = self.mobile_embedding(self.pool(self.cbam(mobile)))
        return self.fusion(torch.cat((self.goal(obs["goal"]), spatial, mobile), dim=1))
