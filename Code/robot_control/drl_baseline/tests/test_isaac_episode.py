import math
import unittest
from pathlib import Path
from collections import deque
from types import SimpleNamespace

import numpy as np

from drl_baseline.isaac_episode import IsaacEpisode, heading_reward, reward_outcome, sweep_yaw
from drl_baseline.meng_lidar import A1_PROFILE, A2_PROFILE, HOKUYO_PROFILE, SCAN_HZ
from drl_baseline.observations import HISTORY_FRAMES, temporal_raster


# Replace the world and raycaster only. Use the actual scan, raster, reward and termination logic to
# test a trace of distances indexed by physics tick.
class ClearanceTests(unittest.TestCase):
    def make_episode(self, hits_by_tick):
        episode = IsaacEpisode.__new__(IsaacEpisode)
        episode._pose = lambda: (0.0, 0.0, 0.0, 0.0)
        episode._drive = lambda linear, angular: None
        episode.world = SimpleNamespace(step=lambda *, render: None)
        episode.mount_xyz = (0.0, 0.0, 0.0)
        episode.mount_yaw = 0.0
        episode.lidar_profile = A1_PROFILE
        episode.sweep_yaw = 0.0
        episode.ticks = episode.steps = 0
        episode.history = deque(maxlen=HISTORY_FRAMES)
        episode.clearance = math.inf
        episode.goal = np.array((1.0, 0.0))
        episode.route = np.array(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
        episode.waypoint = 1
        episode.pedestrians = None
        episode.distance = 1.0
        episode.done = False
        episode.max_steps = 300
        episode.terminal_deadline = False

        def raycast_all(start, direction, limit, callback):
            if direction[0] > 0.99999 and episode.ticks in hits_by_tick:
                callback(SimpleNamespace(rigid_body="/wall", collision="/wall",
                                         distance=hits_by_tick[episode.ticks]))

        episode.query = SimpleNamespace(raycast_all=raycast_all)
        episode._scan()  # Match the reset sweep before the first action.
        return episode

    def test_sub_minimum_return_counts_for_collision_and_stays_out_of_observation(self):
        episode = self.make_episode({0: 0.05})

        self.assertAlmostEqual(episode.clearance, 0.05)
        self.assertEqual(len(episode.history[-1][1]), 0)
        self.assertTrue(np.isnan(episode.heading_beams).all())
        components, collision, _, _ = reward_outcome(
            1.0, 1.0, episode.clearance, 0.0, False, False, 0.0
        )
        self.assertTrue(collision)
        self.assertEqual(components["obstacle"], -20.0)

    def test_fresh_scan_triggers_clearance_termination(self):
        episode = self.make_episode({0: 1.0, 6: 0.25})
        _, _, terminated, truncated, info = episode.step([-1, 0])
        self.assertTrue(terminated and info["collision"])
        self.assertFalse(truncated or info["contact"])
        self.assertAlmostEqual(info["clearance_m"], 0.25)
        self.assertEqual(info["scan_time_s"], 0.1)

    def test_measurement_updates_every_action(self):
        episode = self.make_episode({0: 0.6, 6: 0.8, 12: 2.0, 18: 2.5, 24: 1.0, 30: 1.75, 36: 1.5})
        for i, expected in enumerate([0.8, 2.0, 2.5, 1.0, 1.75, 1.5], 1):
            _, _, ended, _, info = episode.step([-1, 0])
            self.assertFalse(ended)
            self.assertAlmostEqual(info["clearance_m"], expected)
            self.assertAlmostEqual(info["scan_time_s"], i / 10)
        self.assertEqual([t for t, _ in episode.history], [0.2, 0.3, 0.4, 0.5, 0.6])
        grid = temporal_raster(episode.history)
        np.testing.assert_allclose(sorted(grid[grid > 0]), [0.2, 0.4, 0.6, 0.8, 1])

class ScanFrameTests(unittest.TestCase):
    """Use the TurtleBot 4 mount: sensor x-axis rotated +90 degrees from the base."""

    MOUNT_XYZ = (-0.04, 0.0, 0.19)
    MOUNT_YAW = math.pi / 2

    def scan(self, profile, hits, robot_yaw=0.0):
        """Return cast base-frame ray angles after scanning with hits {base angle: range}."""
        episode = IsaacEpisode.__new__(IsaacEpisode)
        episode._pose = lambda: (1.0, 2.0, 0.0, robot_yaw)
        episode.mount_xyz = self.MOUNT_XYZ
        episode.mount_yaw = self.MOUNT_YAW
        episode.lidar_profile = profile
        episode.sweep_yaw = sweep_yaw(profile, self.MOUNT_YAW)
        episode.ticks = 0
        episode.history = deque(maxlen=HISTORY_FRAMES)
        episode.clearance = math.inf
        cast = []

        def raycast_all(start, direction, limit, callback):
            self.assertEqual(start, (1.0 - 0.04 * math.cos(robot_yaw), 2.0 - 0.04 * math.sin(robot_yaw), 0.19))
            relative = math.atan2(direction[1], direction[0]) - robot_yaw
            relative = math.atan2(math.sin(relative), math.cos(relative))
            cast.append(relative)
            for angle, distance in hits.items():
                if abs(relative - angle) < 1e-6:
                    callback(SimpleNamespace(rigid_body="/wall", collision="/wall", distance=distance))

        episode.query = SimpleNamespace(raycast_all=raycast_all)
        episode._scan()
        return episode, np.array(cast)

    def test_a1_profile_sees_front_sides_and_rear(self):
        self.assertEqual(SCAN_HZ, 10)
        self.assertEqual(A1_PROFILE, (360, -math.pi, math.pi / 180, 0.2, 12.0))
        episode, cast = self.scan(A1_PROFILE, {0.0: 1, math.pi: 1, -math.pi: 1,
                                             math.pi/2: 1, -math.pi/2: 1})
        self.assertEqual(len(cast), 360)
        self.assertEqual(len(episode.history[-1][1]), 4)
        self.assertEqual(len(np.unique(np.round(cast, 6))), 360)

    def test_meng_blind_sector_is_behind_robot_despite_sensor_mount_yaw(self):
        _, cast = self.scan(HOKUYO_PROFILE, {})
        self.assertEqual(len(cast), 1081)
        self.assertAlmostEqual(cast.min(), -3 * math.pi / 4)
        self.assertAlmostEqual(cast.max(), 3 * math.pi / 4)
        # The 90-degree blind sector is centred directly behind the robot.
        self.assertFalse(np.any(abs(cast) > 3 * math.pi / 4 + 1e-9))
        for visible in (0.0, -math.pi / 2, -math.pi / 3, math.pi / 2):
            self.assertLess(np.min(abs(cast - visible)), 1e-6)

    def test_meng_front_right_return_uses_sensor_origin_and_base_angles(self):
        right_front = -math.pi / 3
        episode, _ = self.scan(HOKUYO_PROFILE, {right_front: 0.25}, robot_yaw=0.7)

        point = (-0.04 + 0.25 * math.cos(right_front), 0.25 * math.sin(right_front))
        np.testing.assert_allclose(episode.history[-1][1], [point], atol=1e-9)
        np.testing.assert_allclose(episode.heading_beams[300], point, atol=1e-9)
        self.assertAlmostEqual(episode.clearance, math.hypot(*point))
        self.assertTrue(reward_outcome(1.0, 1.0, episode.clearance, 0.0, False, False, 0.0)[1])
        self.assertLess(heading_reward((math.cos(right_front), math.sin(right_front)),
                                       episode.heading_beams), 0.6 * math.pi / 6)

    def test_a2_profile_keeps_authored_mount_sweep(self):
        self.assertEqual(sweep_yaw(A2_PROFILE, self.MOUNT_YAW), self.MOUNT_YAW)
        episode, cast = self.scan(A2_PROFILE, {0.0: 1.0})

        self.assertAlmostEqual(cast[0], -math.pi / 2)
        self.assertEqual(len(cast), 800)
        np.testing.assert_allclose(episode.history[-1][1], [(0.96, 0.0)], atol=1e-9)


# Keep NaNs in their original beam slots. A compacted array could accidentally merge two different
# six-ray groups.
class HeadingRewardTests(unittest.TestCase):
    def test_nearest_beam_in_group_wins(self):
        beams = np.full((6, 2), np.nan)
        beams[0] = (2.0, 2.0)
        beams[1] = (1.0, 0.0)

        self.assertAlmostEqual(heading_reward((1, 0), beams), 0.6 * (math.pi / 6 - math.pi / 15))

    def test_missing_beams_preserve_group_boundary_and_partial_group(self):
        beams = np.full((7, 2), np.nan)
        beams[5] = (0.5, 0.5)
        beams[6] = (1.0, 0.0)

        self.assertAlmostEqual(heading_reward((1, 0), beams), 0.6 * (math.pi / 6 - math.pi / 15))

    def test_no_valid_obstacle_keeps_goal_heading(self):
        beams = np.array([[np.nan, np.nan], [5.0, 0.0], [-1.0, 0.0]])

        self.assertAlmostEqual(heading_reward((1, 0), beams), 0.6 * math.pi / 6)


# Inspect saved USD attributes directly. This checks the authored RTX profile independently of the
# PhysX tests above.
def test_authored_rtx_scan_rates():
    scene = Path(__file__).resolve().parents[3] / (
        "Isaac/pharmarobot-main/simulator/bringup/TurtleBot4/turtlebot4_hospital.usda"
    )
    source = scene.read_text()
    for attr, rate in (
        ("Core:patternFiringRateHz", SCAN_HZ * 360),
        ("Core:reportRateBaseHz", SCAN_HZ * 360),
        ("Core:scanRateBaseHz", SCAN_HZ),
        ("tickRate", SCAN_HZ),
    ):
        assert f"omni:sensor:{attr} = {int(rate)}\n" in source
