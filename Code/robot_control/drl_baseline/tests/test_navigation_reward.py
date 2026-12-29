"""Check both score arithmetic and the boundaries of a real IsaacEpisode step."""
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np

from drl_baseline.isaac_episode import reward_outcome
from drl_baseline.navigation_reward import (
    Crossings, NavigationReward, arc, current_velocity, forecast, progress_fraction, radii, score,
)
from examples.thesis_4_4_4.archived_episode import ArchivedEpisode
import test_isaac_episode as fixtures


class RewardTests(unittest.TestCase):
    def evaluate(self, gain=.02, local=.01, worst=0., credit=None, contact=False,
                 clearance=2., timeout=False, arrive=False, heading=.30):
        d = .2 if arrive else 5.
        base, collision, success, deadline = reward_outcome(d + gain, d, clearance, 0., contact, timeout, heading)
        parts = score(base, gain, local, worst, credit or {}, collision, success, deadline)
        self.assertAlmostEqual(base["heading"], heading)
        return parts

    def test_heading_requires_both_kinds_of_progress(self):
        for gain, local, cap in ((.02, .01, .032), (.02, .03, .064), (.01, 0, 0.), (-.02, .1, 0.), (0., 0., 0.)):
            terms = self.evaluate(gain, local)
            self.assertAlmostEqual(terms["heading"], cap)
            self.assertAlmostEqual(sum(terms.values()), 3.2 * gain + cap)
        self.assertEqual(self.evaluate(heading=-.7)["heading"], -.7)

    def test_incoming_walker_does_not_penalise_holding_or_rotating(self):
        x = np.zeros(2)
        feet = np.array([[1., 0., 0.]])
        v = np.array([[-.7, 0.]])
        for command in ((-1, 0), (-1, 1)):
            self.assertEqual(forecast(x, 0, x, feet, v, np.array([.25]), [0], command), ({}, {0}, set()))
        self.assertEqual(forecast(x, 0, x, feet, v, np.array([.25]), [], (1, 0)), ({}, set(), set()))

    def test_fraction_requires_a_shared_breach_and_improvement_on_both_alternatives(self):
        for hold, keep, chosen, expected in (
            (.10, .20, .23, .30), (.20, .10, .23, .30), (.27, .20, .23, 0.),
            (.12, .25, .24, 0.), (.20, .20, .20, 0.), (.31, .25, .26, 0.),
            (.30, .30, .30, 0.), (.10, .20, .30, 1.), (.10, .31, .20, 1.),
            (.10, .20, .31, 1.),
        ):
            self.assertAlmostEqual(progress_fraction(hold, keep, chosen), expected)

    def test_only_positive_nonterminal_progress_is_scaled_after_heading_cap(self):
        base = dict(goal=.064, heading=.3, obstacle=-.1, rotation=-.2)
        def scaled(worst=0., collision=False, arrival=False, timeout=False, fraction=.25):
            return score(base, .02, .01, worst, {0: .5, 1: 1.}, collision, arrival, timeout,
                         progress_scale=fraction)
        self.assertEqual(scaled(), dict(goal=.016, heading=.008, obstacle=-.1, rotation=-.2,
                                        conflict=0., avoidance=1.5))
        for flags in (dict(worst=.1), dict(collision=True), dict(arrival=True), dict(timeout=True)):
            self.assertEqual(scaled(**flags), scaled(**flags, fraction=1.))
        base.update(goal=-.04, heading=-.1)
        self.assertEqual(scaled(fraction=0.), scaled(fraction=1.))

    def test_least_recovered_visible_conflict_controls_the_logged_multiplier(self):
        # Two walkers approaching from behind. Holding, drifting and the command leave
        # 0.10/0.20/0.23 m for the first and 0.05/0.15/0.18 m for the second.
        old = dict(pose=np.zeros(4), subgoal=[.5, 0.], distance=4., progress=1.,
                   feet=np.array([[-1.35, 0., 0.], [-1.30, 0., 0.]]),
                   velocity=np.array([[.5, 0.], [.5, 0.]]), radius=np.array([.25, .25]),
                   gaps=np.array([1.10, 1.05]))
        new = dict(pose=np.array([.0065, 0., 0., 0.]), distance=3.9935, progress=1.0065,
                   gaps=np.array([1.0565, 1.0065]))
        raw = dict(goal=.0208, heading=.3, obstacle=-.1, rotation=0.)
        for ids, collision, expected in (([], False, 1.), ([0], False, .3), ([0, 1], False, .2),
                                         ([1, 0], False, .2), ([0, 1], True, 1.)):
            reward = NavigationReward()
            reward.drift = np.array([.05, 0.])
            parts, log = reward.evaluate(dict(old, visible=ids), new, [-.74, 0.], raw,
                                         collision, False, False)
            self.assertAlmostEqual(log["progress_scale"], expected)
            self.assertAlmostEqual(parts["goal"], .0208 * expected)
            self.assertAlmostEqual(parts["heading"], .3 if collision else .0208 * expected)
            self.assertEqual(parts["conflict"], 0.)
            json.dumps(log, allow_nan=False)

    def test_two_people_use_worst_extra_shortfall_and_veto_credit(self):
        x = np.zeros(2)
        feet = np.array([[1.25, 0., 0.], [1.35, 0., 0.]])
        motion = feet, np.zeros((2, 2)), np.array([.25, .25]), [0, 1]
        worse, prior, created = forecast(x, 0, x, *motion, [1, 0])
        self.assertEqual(created, {0, 1})
        self.assertFalse(prior)
        self.assertAlmostEqual(max(worse.values()), .30)
        t = self.evaluate(worst=max(worse.values()), credit={0: 1})
        self.assertAlmostEqual(sum(t.values()), -.96)
        self.assertLess(sum(self.evaluate(-.01, worst=.3, heading=-.1).values()), -.96)
        self.assertEqual(forecast(x, 0, np.array([.5, 0]), *motion, [-1, 0]), ({}, {0, 1}, set()))

    def test_terminals_take_precedence(self):
        for gap, contact in ((.3, False), (.2, True), (.45, True)):
            t = self.evaluate(contact=contact, clearance=gap, worst=1, credit={0: 1}, arrive=True, timeout=True)
            self.assertEqual(t["obstacle"], -20.)
            self.assertAlmostEqual(t["goal"], .064)
            self.assertAlmostEqual(sum(t.values()), -20 + .064 + .3)
        self.assertEqual(self.evaluate(timeout=True)["goal"], -20.)
        self.assertEqual(self.evaluate(arrive=True)["goal"], 20.)
        self.assertEqual(self.evaluate(arrive=True, credit={0: 1})["avoidance"], 0.)

    def test_kinematics_and_zero_length_segment(self):
        np.testing.assert_allclose(arc(math.pi / 2, [1, 0])[-1], [0., 1.], atol=1e-12)
        np.testing.assert_allclose(arc(0, [1, math.pi / 4])[-1], [0., 2 / math.pi], atol=1e-12)
        v = current_velocity(np.array([[0., 0., 0.], [1., 0., 0.]]), [[1., 0., 0.], [1., 0., 0.]], [.8, 1.])
        np.testing.assert_allclose(v, [[.8, 0.], [0., 0.]])
        np.testing.assert_allclose(radii(np.zeros((1, 3)), .25), [.25])

    def encounter(self, state, distance=3.9, progress=2.1, induced=False, new=False, terminal=False, veto=False):
        def step(old, now, prior=(), created=(), end=False, worse=False):
            return state.update(set(prior), set(created), {1: .2} if worse else {},
                                np.array([old, 2.]), np.array([now, 2.]), 4., distance, 2., progress, end)
        if induced:
            step(2., 2., created=[0])
        self.assertEqual(step(1.3, 1.1, [0]), {})
        self.assertEqual(step(1.1, .9, created=[1] if new else [], end=terminal), {})
        self.assertEqual(step(.9, 1.3), {})
        for _ in range(3):
            self.assertEqual(step(1.3, 1.3), {})
        self.assertEqual(step(1.3, 1.2), {})  # Equality breaks confirmation.
        for _ in range(4):
            self.assertEqual(step(1.3, 1.3), {})
        return step(1.3, 1.3, worse=veto)

    def test_once_and_recovery(self):
        c = Crossings()
        self.assertEqual(self.encounter(c), {0: 1.})
        self.assertEqual(self.encounter(c), {})
        self.assertEqual(self.encounter(Crossings(), distance=4.2), {0: .5})
        self.assertEqual(self.encounter(Crossings(), progress=2.), {0: .5})
        self.assertEqual(self.encounter(Crossings(), distance=4., progress=2.), {0: .5})

    def test_no_credit_for_collision_or_manufacture(self):
        for k in ("induced", "new", "terminal", "veto"):
            self.assertEqual(self.encounter(Crossings(), **{k: True}), {})

    def test_no_credit_for_random_retreat(self):
        c = Crossings()
        for gap in (.9, 1.1, 1.3, 1.4, 1.5, 1.6, 1.65):
            self.assertFalse(c.update(set(), set(), {}, np.array([gap]), np.array([gap]), 4., 3., 1., 2., False))


class EpisodeTests(unittest.TestCase):
    route = [[0., 0., 0.], [3., 0., 0.]]

    def test_contact_and_heading_in_current_and_archived_hospital(self):
        for archived in (False, True):
            kwargs = {"episode_type": ArchivedEpisode} if archived else {}
            robot = fixtures.ClearanceTests().make_episode({}, **kwargs)
            robot.navigation = True
            robot.set_target(self.route)
            _, _, _, _, info = robot.step([-1, 0])
            self.assertEqual("reward_decision" in info, not archived)
            self.assertAlmostEqual(info["reward_components"]["heading"], .1 * math.pi if archived else 0.)
            robot.world.step.side_effect = lambda *, render: setattr(robot, "contact", True)
            _, value, ended, _, info = robot.step([-1, 0])
            self.assertTrue(ended and info["collision"] and info["contact"])
            self.assertEqual(info["reward_components"]["obstacle"], -20.)
            self.assertAlmostEqual(value, sum(info["reward_components"].values()))

    def test_last_valid_nearest_hit_and_previous_frame_control_forecast(self):
        robot = fixtures.ClearanceTests().make_episode({})
        robot.navigation = True
        robot.mount_xyz = (0., 0., .3)
        name = "/MengPedestrians/person_00"
        feet = np.array([[1.25, 0., 0.]])
        crowd = robot.pedestrians = SimpleNamespace(names=[name], positions=feet, waypoints=[1],
                                                    paths=[[[1.25, 0., 0.], [2., 0., 0.]]], speeds=[0.])
        # Moving the pedestrian during the action must not change its pre-action forecast.
        def walk(dt):
            feet[0, 0] += dt
        crowd.step = walk

        def cast(start, direction, limit, callback):
            if direction[0] > .99999:
                callback(SimpleNamespace(distance=1., rigid_body="/other", collision=name + "/shape"))
                if robot.ticks >= 6:
                    callback(SimpleNamespace(distance=.8, rigid_body="/wall", collision="/wall"))
            elif direction[0] < -.99999:
                callback(SimpleNamespace(distance=.1, rigid_body=name, collision=name))

        robot.query.raycast_all = cast
        robot._scan()
        self.assertEqual(robot._visible_people, [0])
        self.assertEqual(robot.crowd_beams, 1)
        # Exclude the synthetic blind-zone return from subsequent physics actions.
        robot.query.raycast_all = lambda a, b, c, f: cast(a, b, c, f) if b[0] > 0 else None
        robot.history.clear()
        for robot.ticks in (-24, -18, -12, -6, 0):
            robot._scan()
        obs, _ = robot.set_target(self.route)
        self.assertEqual(set(obs), {"lidar", "goal"})
        _, value, _, _, info = robot.step([1, 0])
        self.assertAlmostEqual(info["reward_components"]["conflict"], -.96)
        self.assertLess(value, 0.)
        json.dumps(info["reward_decision"], allow_nan=False)
        self.assertEqual(robot._visible_people, [])
        np.testing.assert_allclose(robot._before["velocity"], [[1., 0.]])
        self.assertEqual(robot.step([1, 0])[-1]["reward_components"]["conflict"], 0.)
        old = robot._reward
        robot.set_target(self.route)
        self.assertIsNot(old, robot._reward)
        self.assertFalse(robot._reward.crossings.excluded)

    def test_hold_the_original_subgoal_when_guidance_advances(self):
        robot = fixtures.ClearanceTests().make_episode({})
        robot.navigation = True
        robot.set_target(self.route)
        robot._pose = lambda: np.array([.02, 0., 0., 0.])
        _, reward, _, _, info = robot.step([0, 0])
        self.assertAlmostEqual(robot.sub_goal[0], .52)
        self.assertAlmostEqual(info["reward_decision"]["sub_gain"], .02)
        self.assertAlmostEqual(info["reward_components"]["heading"], .064)
        self.assertAlmostEqual(reward, .128)
