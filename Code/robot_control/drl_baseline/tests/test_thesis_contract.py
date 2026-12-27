"""Numerical examples for thesis §§4.5–4.6.2, independent of Isaac and ROS."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from drl_baseline.isaac_episode import (IsaacEpisode, _nearest_heading_bearings, heading_reward,
                                        reward_outcome)
from drl_baseline.observations import temporal_raster
from drl_baseline.odometry import goal_input
from drl_baseline.route_progress import RouteProgress
from drl_baseline.training_paths import episodes
from examples.thesis_4_4_4.archived_episode import ArchivedEpisode, archived_heading_reward
import test_isaac_episode


class ObservationTests(unittest.TestCase):
    def test_partial_history_overwrite_and_half_open_edges(self):
        # The first column includes −5 m. +5 m lies just outside the last one.
        old = np.array([[-5., 0.], [5., 0.], [0., 0.], [1., 1.]])
        new = np.array([[0., 0.], [0., -1.]])
        history = [(0., old), (0.1, new)]
        expected = np.zeros((1, 80, 80), dtype=np.float32)
        expected[0, 40, 0] = expected[0, 48, 48] = 0.8
        expected[0, 40, 40] = expected[0, 32, 40] = 1.
        np.testing.assert_array_equal(temporal_raster(history), expected)

    def test_age_limit_is_independent_of_capacity(self):
        history = [(1., np.array([[1., 0.]])), (1.51, np.array([[0., 0.]]))]
        self.assertEqual(np.count_nonzero(temporal_raster(history)), 1)

    def test_lookahead_is_arc_length_and_goal_is_in_robot_axes(self):
        path = RouteProgress([[0., 0.], [.4, 0.], [.4, 2.]])
        path.update([0., 0.])
        np.testing.assert_allclose(path.sub_goal, [.4, .1])
        # Facing north, the turn is 0.1 m ahead and 0.4 m to the right.
        np.testing.assert_allclose(goal_input((0., 0., math.pi / 2), path.sub_goal), [.02, -.08])
        np.testing.assert_array_equal(goal_input((0., 0., 0.), [6., -8.]), [1., -1.])


class RewardTests(unittest.TestCase):
    def test_arrival_requires_strictly_less_than_thirty_centimetres(self):
        for distance, arrived in ((math.nextafter(.3, 0.), True), (.3, False),
                                  (math.nextafter(.3, math.inf), False)):
            with self.subTest(distance=distance):
                parts, hit, success, expired = reward_outcome(
                    .4, distance, 1.2, 0., False, False, 0.)
                self.assertEqual((hit, success, expired), (False, arrived, False))
                self.assertAlmostEqual(parts["goal"], 20. if arrived else 3.2 * (.4 - distance))

    def test_arrival_deadline_and_contact_priority(self):
        # Equalities matter. These all occur on the very last allowed action.
        for distance, clearance, contact, expected in (
            (.3, .3, False, (True, False, False, .32, -20.)),
            (.2, .3, False, (True, False, False, .64, -20.)),
            (.2, 1.2, True, (True, False, False, .64, 0.)),
            (.2, 1.2, False, (False, True, False, 20., 0.)),
            (.3, 1.2, False, (False, False, True, -20., 0.)),
            (.31, .7, False, (False, False, True, -20., -.1)),
        ):
            with self.subTest(distance=distance, clearance=clearance, contact=contact):
                parts, hit, arrived, expired = reward_outcome(
                    .4, distance, clearance, 0., contact, True, .12)
                self.assertEqual((hit, arrived, expired), expected[:3])
                self.assertAlmostEqual(parts["goal"], expected[3])
                self.assertAlmostEqual(parts["obstacle"], expected[4])
                self.assertEqual(parts["heading"], .12)

    def test_meng_eq3_depends_only_on_obstacle_distance(self):
        for clearance, expected in ((0., -20.), (.30, -20.),
                                    (math.nextafter(.30, math.inf), -.18),
                                    (.7, -.1), (1.2, 0.), (1.3, 0.), (math.inf, 0.)):
            for contact in (False, True):
                with self.subTest(clearance=clearance, contact=contact):
                    parts, hit, arrived, expired = reward_outcome(
                        1., 1., clearance, 0., contact, False, 0.)
                    self.assertAlmostEqual(parts["obstacle"], expected)
                    self.assertEqual(hit, contact or clearance <= .30)
                    self.assertFalse(arrived or expired)

    def test_meng_eq4_uses_a_signed_threshold(self):
        # The last case tests the paper's cap beyond the robot's ±2 rad/s action range.
        for rate, cost in ((-2., 0.), (-1., 0.), (-.5, 0.), (0., 0.), (.5, 0.),
                           (.51, -.002), (1., -.1), (2., -.3), (4., -.5)):
            with self.subTest(rate=rate):
                parts, *_ = reward_outcome(.8, .9, math.inf, rate, False, False, 0.)
                self.assertAlmostEqual(parts["rotation"], cost)
                self.assertAlmostEqual(parts["goal"], -.32)

    def test_no_feasible_heading_and_bearing_limit(self):
        beams = np.full((360, 2), np.nan)
        # Cover the full forward sector so every grid candidate is within 0.2 rad.
        angles = np.linspace(-math.pi / 2, math.pi / 2, 60)
        beams[5::6] = np.column_stack((np.cos(angles), np.sin(angles)))
        self.assertAlmostEqual(heading_reward((-1., -1.), beams), .6 * (math.pi / 6 - math.pi))
        self.assertAlmostEqual(heading_reward((-1., 1.), beams), .6 * math.pi / 6)

    def test_eq8_grid_and_eq9_clearance_against_scalar_reference(self):
        # Equation 9 checks absolute separation. Algorithm 1 still replaces equal minima.
        rng = np.random.default_rng(2023)
        for _ in range(100):
            bearing = rng.uniform(-math.pi, math.pi)
            goal = (math.cos(bearing), math.sin(bearing))
            target = min(math.pi / 2, max(-math.pi / 2, bearing))
            points = rng.uniform(-6., 6., (360, 2))
            points[rng.random(360) < rng.uniform(0., 1.)] = np.nan
            obstacles = []
            for start in range(0, len(points), 6):
                nearest = 5.
                for x, y in points[start:start + 6]:
                    distance = math.hypot(x, y)
                    if x >= 0 and 0 < distance < nearest:
                        nearest, angle = distance, math.atan2(y, x)
                if nearest < 5.:
                    obstacles.append(angle)
            np.testing.assert_allclose(_nearest_heading_bearings(points), obstacles, atol=1e-14, rtol=0)
            best = math.pi / 2 if obstacles else target
            minimum = math.inf
            if obstacles:
                for degrees in range(-90, 90, 3):
                    candidate = math.radians(degrees)
                    for obstacle in obstacles:
                        gap = candidate - obstacle
                        if abs(math.atan2(math.sin(gap), math.cos(gap))) < .2:
                            break
                    else:
                        if abs(candidate - target) <= minimum:
                            best, minimum = candidate, abs(candidate - target)
            expected = .6 * (math.pi / 6 - abs(best - target))
            self.assertAlmostEqual(heading_reward(goal, points), expected, places=12)

    def test_archived_six_ray_search_against_scalar_reference(self):
        # Independently enumerate beam groups and candidate headings using scalar geometry.
        rng = np.random.default_rng(2023)
        for _ in range(50):
            target = rng.uniform(-math.pi / 2, math.pi / 2)
            points = rng.uniform(-6., 6., (360, 2))
            points[rng.random(360) < .5] = np.nan
            obstacles = []
            for start in range(0, 360, 6):
                near = [(math.hypot(x, y), math.atan2(y, x)) for x, y in points[start:start+6]
                        if x >= 0 and 0 < math.hypot(x, y) < 5]
                if near:
                    obstacles.append(min(near)[1])
            feasible = [math.radians(a) for a in range(-90, 90, 3)
                        if all(abs(math.radians(a) - b) >= .2 for b in obstacles)]
            best = min(feasible, key=lambda a: abs(a - target), default=math.pi / 2)
            expected = .6 * (math.pi / 6 - (abs(best - target) if obstacles else 0.))
            score = archived_heading_reward((math.cos(target), math.sin(target)), points)
            self.assertAlmostEqual(score, expected, places=12)


class PhysicsBoundaryTests(unittest.TestCase):
    def test_side_contact_ends_the_step_even_outside_scan_threshold(self):
        # A low step can touch the robot while the scan still sees a more distant wall.
        for backend, cost in ((IsaacEpisode, -.1622), (ArchivedEpisode, -20.)):
            with self.subTest(backend=backend.__name__):
                episode = test_isaac_episode.ClearanceTests().make_episode({6: .389}, backend)
                episode.world.step.side_effect = lambda *, render: setattr(episode, "contact", True)
                _, reward, terminated, truncated, info = episode.step([-1., 0.])
                self.assertTrue(terminated and info["contact"] and info["collision"])
                self.assertFalse(truncated or info["is_success"] or info["timeout"])
                self.assertAlmostEqual(info["reward_components"]["obstacle"], cost)
                self.assertAlmostEqual(reward, sum(info["reward_components"].values()))

    def test_fresh_and_archived_steps_use_the_nearest_return_in_each_group(self):
        # The nearer first slot rules out straight ahead despite the lateral sixth return.
        expected = .6 * math.radians(18)
        for backend in (IsaacEpisode, ArchivedEpisode):
            with self.subTest(backend=backend.__name__):
                episode = test_isaac_episode.ClearanceTests().make_episode({}, backend)
                scan = episode._scan

                def scan_with_pair():
                    scan()
                    episode.heading_beams[0] = (1., 0.)
                    episode.heading_beams[5] = (0., 2.)

                episode._scan = scan_with_pair
                _, _, _, _, info = episode.step([-1., 0.])
                self.assertAlmostEqual(info["reward_components"]["heading"], expected)

    def test_archived_turn_cost_is_isolated_from_fresh_episodes(self):
        # A normalised yaw of -0.5 commands -1 rad/s on both paths.
        fresh = test_isaac_episode.ClearanceTests().make_episode({})
        archived = test_isaac_episode.ClearanceTests().make_episode({}, ArchivedEpisode)
        _, current, _, _, live_info = fresh.step([-1., -.5])
        _, recorded, _, _, old_info = archived.step([-1., -.5])
        self.assertEqual(live_info["reward_components"]["rotation"], 0.)
        self.assertAlmostEqual(old_info["reward_components"]["rotation"], -.1)
        self.assertAlmostEqual(current - recorded, .1)

    def test_action_mapping_and_tick_order(self):
        # The fake world records the real step loop's ordering without advancing a simulator.
        for action, expected in (((-1., 1.), (0., 2.)), ((0., 0.), (.25, 0.)),
                                 ((1., -1.), (.5, -2.))):
            episode = test_isaac_episode.ClearanceTests().make_episode({})
            events = []
            episode._drive = lambda v, w: events.append((v, w))
            episode.pedestrians = SimpleNamespace(step=lambda dt: events.append(("walk", dt)))
            episode.world.step.side_effect = lambda render: events.append("physics")
            observation, _, _, _, info = episode.step(action)
            self.assertEqual(events, [expected] + [("walk", 1/60), "physics"] * 6)
            self.assertAlmostEqual(info["reward_components"]["rotation"], -.3 if expected[1] == 2. else 0.)
            self.assertEqual(info["scan_time_s"], .1)
            self.assertEqual(set(observation), {"goal", "lidar"})

    def test_commanded_wheel_targets_use_joint_order(self):
        episode = IsaacEpisode.__new__(IsaacEpisode)
        episode.wheels = np.array([3, 1])
        episode.action_type = SimpleNamespace
        commands = []
        episode.robot = SimpleNamespace(apply_action=commands.append)
        episode._drive(.25, 2.)
        np.testing.assert_array_equal(commands[0].joint_indices, [3, 1])
        np.testing.assert_allclose(commands[0].joint_velocities, [(.25 - .233)/.03575,
                                                                 (.25 + .233)/.03575])

    def test_floor_normal_cutoff_and_contact_latch(self):
        episode = IsaacEpisode.__new__(IsaacEpisode)
        episode.path_from_id = {1: "/root/hospital/turtlebot4/bumper", 2: "/wall"}.__getitem__
        episode.contact = False
        episode.contact_body = None
        header = SimpleNamespace(actor0=1, actor1=2, contact_data_offset=0, num_contact_data=1)
        # Exact boundary is excluded. A later support event must not erase the side hit.
        for z, expected in ((1., False), (-.65, False), (.649, True), (1., True)):
            episode._on_contact([header], [SimpleNamespace(normal=(0., 0., z))])
            self.assertEqual(episode.contact, expected)
        self.assertEqual(episode.contact_body, "/wall")


class RecordedTrainingTests(unittest.TestCase):
    def test_published_commands_progress_and_sub_goals(self):
        # The second journal provides the three reset poses missing from the flat command log.
        # This lets us verify the first action of each episode as well as the next 1,021.
        data = Path(__file__).resolve().parents[2] / "examples/thesis_4_4_4/data"
        records = (data / "training-actions.jsonl").read_text().splitlines()
        count = 0
        for episode in episodes(data):
            previous = episode["reset_pose"]
            target = episode["route"][-1][:2]
            projection = RouteProgress(episode["route"])
            projection.update(previous[:2])
            for index, step in enumerate(episode["steps"], 1):
                row = json.loads(records[count])
                count += 1
                with self.subTest(episode=episode["episode"], action=index):
                    pose = row["pose"]
                    self.assertEqual((row["episode"], row["action_index"]), (episode["episode"], index))
                    self.assertEqual(pose, step["pose"])
                    self.assertEqual(row["guidance_xyyaw"], [pose[0], pose[1], pose[3]])
                    self.assertAlmostEqual(row["sim_time_s"], index / 10)
                    self.assertEqual(row["command"], step["command"])
                    a, b = row["command"]
                    self.assertTrue(-1 <= a <= 1 and -1 <= b <= 1)
                    projection.update(pose[:2])
                    np.testing.assert_allclose(projection.sub_goal, row["sub_goal"], rtol=0, atol=1e-10)

                    # This particular run has no arrivals. The first leg hits the clearance
                    # boundary, the second times out and the budget cuts the last one short.
                    self.assertFalse(row["success"] or row["contact"] or step["truncated"])
                    self.assertEqual(row["collision"], count == 216)
                    self.assertEqual(row["timeout"], count == 816)
                    self.assertEqual(step["terminated"], row["collision"] or row["timeout"])
                    parts = row["reward_components"]
                    progress = math.dist(previous[:2], target) - math.dist(pose[:2], target)
                    self.assertAlmostEqual(parts["goal"], -20 if row["timeout"] else 3.2 * progress)
                    # The archived checkpoint was trained with a symmetric threshold.
                    self.assertAlmostEqual(parts["rotation"], -.2 * max(0., abs(2 * b) - .5))
                    archived, *_ = ArchivedEpisode._reward_outcome(
                        1., 1., math.inf, 2 * b, False, False, 0.)
                    self.assertEqual(parts["rotation"], archived["rotation"])
                    self.assertEqual(parts["obstacle"] == -20, row["collision"])
                    # The saved hashes cannot recover the raw beams for an exact heading check.
                    self.assertTrue(-math.pi / 2 <= parts["heading"] <= math.pi / 10)
                    self.assertAlmostEqual(sum(parts.values()), row["reward"])
                    self.assertEqual(row["reward"], step["reward"])
                    previous = pose
        self.assertEqual(count, 1024)
        self.assertEqual(len(records), count)
