import math
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from drl_baseline.isaac_episode import (HEADING_GRID, IsaacEpisode, _nearest_heading_bearings,
                                        _select_heading, heading_reward, reward_outcome, sweep_yaw)
from drl_baseline.meng_lidar import A1_PROFILE, A2_PROFILE, HOKUYO_PROFILE, SCAN_HZ
from drl_baseline.observations import HISTORY_FRAMES, temporal_raster
from examples.thesis_4_4_4.archived_episode import ArchivedEpisode, archived_heading_reward


# Replace Isaac objects but use the actual reset, scan, raster, reward and termination logic.
class ClearanceTests(unittest.TestCase):
    def make_episode(self, hits_by_tick, episode_type=IsaacEpisode):
        episode = episode_type.__new__(episode_type)
        episode._pose = lambda: (0.0, 0.0, 0.0, 0.0)
        episode._drive = Mock()
        episode.world = Mock()
        episode.robot = Mock()
        episode.default_joints = np.zeros(2)
        episode.spawn = np.zeros(3)
        episode.orientation = np.array([1., 0., 0., 0.])
        episode.navigation = episode.imu = None
        episode.pose_source = "ground-truth"
        episode.mount_xyz = (0.0, 0.0, 0.0)
        episode.mount_yaw = 0.0
        episode.lidar_profile = A1_PROFILE
        episode.sweep_yaw = 0.0
        episode.history = deque(maxlen=HISTORY_FRAMES)
        episode.scan_ticks = []
        episode.pedestrians = None
        episode.max_steps = 300
        episode.terminal_deadline = False

        def raycast_all(start, direction, limit, callback):
            if direction[0] <= 0.99999:
                return
            episode.scan_ticks.append(episode.world.step.call_count)
            if episode.ticks in hits_by_tick:
                callback(SimpleNamespace(rigid_body="/wall", collision="/wall",
                                         distance=hits_by_tick[episode.ticks]))

        episode.query = SimpleNamespace(raycast_all=raycast_all)
        episode.reset(goal_offset=(1., 0.))
        return episode

    def test_reset_uses_five_real_sweeps_then_slides_one_per_action(self):
        hits = {-24: 0.5, -18: 1., -12: 1.5, -6: 2., 0: 2.5, 6: 3.}
        episode = self.make_episode(hits)
        self.assertEqual(episode.scan_ticks, [6, 12, 18, 24, 30])
        episode._drive.assert_called_once_with(0, 0)
        self.assertEqual((episode.steps, episode.ticks, episode.clearance), (0, 0, 2.5))
        self.assertEqual([t for t, _ in episode.history], [-.4, -.3, -.2, -.1, 0.])
        grid = episode._observation(np.zeros(3))["lidar"]
        np.testing.assert_allclose(grid[0, 40, 44:61:4], [.2, .4, .6, .8, 1.])
        obs, _, _, _, info = episode.step([-1, 0])
        self.assertEqual((episode.scan_ticks[-1], info["history_scans"], info["time_s"]), (36, 5, .1))
        np.testing.assert_allclose(obs["lidar"][0, 40, 44:65:4], [0, .2, .4, .6, .8, 1.])

        hits.clear()
        obs, info = episode.reset(goal_offset=(1., 0.))
        self.assertEqual(episode.scan_ticks[-5:], [42, 48, 54, 60, 66])
        self.assertEqual((info["history_scans"], info["scan_time_s"], episode.steps), (5, 0., 0))
        self.assertFalse(obs["lidar"].any())

    def test_round_reset_warms_up_with_frozen_crowd_and_target_switch_keeps_window(self):
        episode = self.make_episode({0: 1.})
        episode.navigation = True
        episode.pedestrians = Mock()
        episode.pedestrians.positions = np.empty((0, 3))
        start = episode.round_start(episode.route)
        _, info = episode.start_round(start, {}, 10, episode.route)
        self.assertEqual(episode.scan_ticks[-5:], [36, 42, 48, 54, 60])
        self.assertEqual(info["history_scans"], 5)
        episode.pedestrians.step.assert_not_called()
        obs, _, _, _, _ = episode.step([-1, 0])
        switched, info = episode.set_target([[0., 0., 0.], [2., 0., 0.]])
        self.assertEqual((episode.world.step.call_count, episode.steps, info["time_s"]), (66, 0, .1))
        self.assertEqual(info["history_scans"], 5)
        np.testing.assert_array_equal(switched["lidar"], obs["lidar"])

    def test_reject_incomplete_duplicate_or_stale_history(self):
        episode = self.make_episode({})
        episode.history.pop()
        episode.ticks = -6
        with self.assertRaisesRegex(RuntimeError, "while settling"):
            episode._observation(np.zeros(3))
        for defect in ("short", "duplicate", "stale"):
            with self.subTest(defect=defect):
                episode = self.make_episode({})
                if defect == "short":
                    episode.history.popleft()
                elif defect == "duplicate":
                    episode.history[2] = episode.history[1]
                else:
                    episode.ticks += 6
                with self.assertRaisesRegex(RuntimeError, "5 consecutive LiDAR scans"):
                    episode._observation(np.zeros(3))

    def test_archived_replay_only_starts_with_one_scan(self):
        episode = self.make_episode({}, ArchivedEpisode)
        self.assertEqual(episode.scan_ticks, [30])
        for expected in [2, 3, 4, 5, 5]:
            _, _, _, _, info = episode.step([-1, 0])
            self.assertEqual(info["history_scans"], expected)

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

    def corridor_scan(self, *, left=True, right=True, width=2.):
        # Infinite walls at y = ±width/2, no people. Preserve the A1 mount offset and beam order.
        half = width / 2
        angles = np.radians(np.arange(-180, 180))
        hits = {a: half / abs(math.sin(a)) for a in angles
                if abs(math.sin(a)) >= half / 12 and (left if a > 0 else right)}
        episode, _ = self.scan(A1_PROFILE, hits)
        return episode

    def test_a1_centred_in_a_two_metre_corridor(self):
        episode = self.corridor_scan()
        goal = (.5, 0.)
        self.assertAlmostEqual(episode.clearance, 1., places=4)
        self.assertAlmostEqual(archived_heading_reward(goal, episode.heading_beams), .6 * math.pi / 6)

        # Reindex the sweep to vary the group boundaries. Ending at slot 6 keeps the original order.
        for first in range(1, 7):
            with self.subTest(group_end=first):
                beams = np.roll(episode.heading_beams, 6 - first, axis=0)
                self.assertAlmostEqual(heading_reward(goal, beams), math.pi / 10)

    def test_narrow_corridor_can_still_block_all_candidates(self):
        # At this width an opening between grid points survives Eq. 9, but no grid point fits.
        beams = self.corridor_scan(width=1.8).heading_beams
        self.assertAlmostEqual(heading_reward((.5, 0.), beams), -math.pi / 5)

    def test_single_wall_and_empty_view_leave_straight_ahead_clear(self):
        for left, right in ((True, False), (False, True), (False, False)):
            beams = self.corridor_scan(left=left, right=right).heading_beams
            for first in range(1, 7):
                with self.subTest(left=left, right=right, group_end=first):
                    slots = np.roll(beams, 6 - first, axis=0)
                    self.assertAlmostEqual(heading_reward((.5, 0.), slots), math.pi / 10)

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
        right_front = math.radians(-60.25)  # Only return in slots 295–300.
        episode, _ = self.scan(HOKUYO_PROFILE, {right_front: 0.25}, robot_yaw=0.7)

        point = (-0.04 + 0.25 * math.cos(right_front), 0.25 * math.sin(right_front))
        np.testing.assert_allclose(episode.history[-1][1], [point], atol=1e-9)
        np.testing.assert_allclose(episode.heading_beams[299], point, atol=1e-9)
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


class HeadingRewardTests(unittest.TestCase):
    def test_eq8_fixed_grid(self):
        np.testing.assert_allclose(HEADING_GRID, np.radians(np.arange(-90, 90, 3)), rtol=0, atol=1e-15)
        self.assertEqual(HEADING_GRID[30], 0.)
        self.assertFalse(HEADING_GRID.flags.writeable)

    def test_nearest_eligible_return_can_occupy_any_slot(self):
        for slot in range(6):
            with self.subTest(slot=slot + 1):
                beams = np.tile((0., 2.), (6, 1))
                beams[slot] = (1., 0.)
                self.assertAlmostEqual(heading_reward((1, 0), beams), .6 * math.radians(18))
                beams[slot] = (3., 0.)  # A closer side return now wins.
                self.assertAlmostEqual(heading_reward((1, 0), beams), math.pi / 10)

    def test_missing_and_ineligible_returns_preserve_groups_and_short_tail(self):
        beams = np.full((19, 2), np.nan)
        beams[0] = (-.1, 0.)  # Rear return is closer than the valid one in this group.
        beams[5] = (0., 1.)
        beams[6] = (2., 0.)
        beams[12] = (5., 0.)  # The entire third group is ineligible.
        beams[18] = (0., -3.)
        np.testing.assert_allclose(_nearest_heading_bearings(beams), [math.pi / 2, 0., -math.pi / 2])

    def test_equal_ranges_keep_first_beam_in_original_order(self):
        beams = np.array([(1., 0.), (0., 1.)])
        np.testing.assert_allclose(_nearest_heading_bearings(beams), [0.])
        np.testing.assert_allclose(_nearest_heading_bearings(beams[::-1]), [math.pi / 2])

    def test_no_eligible_obstacle_keeps_off_grid_goal(self):
        beams = np.full((30, 2), np.nan)
        beams[5:24:6] = [(0., 0.), (5., 0.), (-1., 0.), (6., 1.)]
        self.assertAlmostEqual(heading_reward((1, .02), beams), math.pi / 10)

    def test_eq9_allows_equality_on_both_sides_and_rejects_smaller_gaps(self):
        for sign in (-1, 1):
            boundary = sign * .2
            candidates = np.array([math.nextafter(boundary, 0.), boundary, sign * .4])
            self.assertEqual(_select_heading(0., np.array([0.]), candidates), boundary)

    def test_last_equal_candidate_wins(self):
        for angle in (.3, -.3):
            self.assertEqual(_select_heading(0., np.array([-1.]), np.array([-angle, angle])), angle)

    def test_lateral_obstacle_does_not_exclude_straight_ahead(self):
        beams = np.full((6, 2), np.nan)
        for angle in np.radians([-90, -80, 80, 90]):
            beams[5] = [math.cos(angle), math.sin(angle)]
            self.assertAlmostEqual(heading_reward((1, 0), beams), math.pi / 10)

    def test_obstacle_straight_ahead_excludes_nine_degrees_and_ties_at_twelve(self):
        chosen = _select_heading(0., np.array([0.]), HEADING_GRID)
        self.assertAlmostEqual(chosen, math.radians(12))


# Keep NaNs in their original beam slots. A compacted array could accidentally merge two different
# six-ray groups.
class ArchivedHeadingRewardTests(unittest.TestCase):
    def test_nearest_beam_in_group_wins(self):
        beams = np.full((6, 2), np.nan)
        beams[0] = (2.0, 2.0)
        beams[1] = (1.0, 0.0)

        self.assertAlmostEqual(archived_heading_reward((1, 0), beams), 0.6 * (math.pi / 6 - math.pi / 15))

    def test_missing_beams_preserve_group_boundary_and_partial_group(self):
        beams = np.full((7, 2), np.nan)
        beams[5] = (0.5, 0.5)
        beams[6] = (1.0, 0.0)

        self.assertAlmostEqual(archived_heading_reward((1, 0), beams), 0.6 * (math.pi / 6 - math.pi / 15))

    def test_no_valid_obstacle_keeps_goal_heading(self):
        beams = np.array([[np.nan, np.nan], [5.0, 0.0], [-1.0, 0.0]])

        self.assertAlmostEqual(archived_heading_reward((1, 0), beams), 0.6 * math.pi / 6)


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
