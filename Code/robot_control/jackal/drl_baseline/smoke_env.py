"""Deterministic 2-D test backend for the observation, action and training path."""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .observations import GRID_SIZE, HISTORY_FRAMES, local_goal, scan_points, temporal_raster

DT = 0.05
BEAMS = 360
ANGLE_INCREMENT = 2 * np.pi / BEAMS
ANGLES = -np.pi + np.arange(BEAMS) * ANGLE_INCREMENT


class NavigationSmokeEnv(gym.Env):
    """Unicycle and analytical ray casting in a square room with one cylinder."""

    def __init__(self, max_steps=200):
        super().__init__()
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "lidar": spaces.Box(0.0, 1.0, (1, GRID_SIZE, GRID_SIZE), dtype=np.float32),
            "goal": spaces.Box(-1.0, 1.0, (2,), dtype=np.float32),
        })
        self.history = deque(maxlen=HISTORY_FRAMES)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pose = np.array((-2.0, self.np_random.uniform(-0.3, 0.3), 0.0))
        self.goal = np.array((2.0, self.np_random.uniform(-0.6, 0.6)))
        self.obstacle = np.array((0.0, self.np_random.uniform(-0.5, 0.5)))
        self.steps = 0
        self.history.clear()
        self.observe()
        return self.observation(), {}

    def observe(self):
        origin = self.pose[:2]
        angles = ANGLES + self.pose[2]
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        boundaries = np.where(directions > 0, 3.0, -3.0)
        wall_hits = np.full_like(directions, np.inf)
        np.divide(boundaries - origin, directions, out=wall_hits,
                  where=np.abs(directions) > 1e-12)
        to_center = self.obstacle - origin
        along = directions @ to_center
        discriminant = along**2 - (to_center @ to_center - 0.35**2)
        cylinder_hits = along - np.sqrt(np.maximum(discriminant, 0.0))
        cylinder_hits[(discriminant < 0) | (cylinder_hits < 0)] = np.inf
        ranges = np.minimum(wall_hits.min(axis=1), cylinder_hits)
        points = scan_points(ranges, -np.pi, ANGLE_INCREMENT, 0.0, 10.0)
        self.history.append((self.steps * DT, points))
        return float(ranges.min())

    def observation(self):
        return {
            "lidar": temporal_raster(self.history),
            "goal": np.clip(local_goal(self.pose, self.goal) / 5.0, -1.0, 1.0),
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Expected two finite normalized actions in [-1, 1]")
        distance_before = np.linalg.norm(self.goal - self.pose[:2])
        speed = 0.25 * (1 + action[0])
        yaw_rate = 2.0 * action[1]
        heading = self.pose[2] + yaw_rate * DT / 2
        self.pose[:2] += speed * DT * np.array((np.cos(heading), np.sin(heading)))
        self.pose[2] += yaw_rate * DT
        self.steps += 1
        clearance = self.observe()
        distance = np.linalg.norm(self.goal - self.pose[:2])
        collision = clearance <= 0.3
        reached = bool(distance <= 0.3) and not collision
        terminated = collision or reached
        truncated = self.steps >= self.max_steps and not terminated
        reward = 3.2 * (distance_before - distance)
        reward -= 0.2 * max(1.2 - clearance, 0.0)
        reward -= min(0.2 * max(abs(yaw_rate) - 0.5, 0.0), 0.5)
        if collision or truncated:
            reward = -20.0
        elif reached:
            reward = 20.0
        return self.observation(), float(reward), terminated, truncated, {
            "is_success": reached, "collision": collision, "goal_distance_m": float(distance),
        }
