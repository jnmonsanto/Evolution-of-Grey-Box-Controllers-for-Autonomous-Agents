import math
import unittest
from types import SimpleNamespace as NS

import numpy as np

from drl_baseline.isaac_episode import IsaacEpisode
from drl_baseline.odometry import WheelOdometry, ros_goal_input


# Exercise estimated and native guidance separately. Only the simulator pose determines true
# progress and arrival.
class OdometryTests(unittest.TestCase):
    def make(self):
        return WheelOdometry([1, 2], [1, 0, 0, 0], [0, 0], 1, 2)

    def test_native_default_and_optional_estimator_scoring(self):
        import inspect
        from drl_baseline.tests.test_isaac_episode import ClearanceTests
        self.assertEqual(inspect.signature(IsaacEpisode).parameters["pose_source"].default, "ground-truth")
        e = ClearanceTests().make_episode({})
        np.testing.assert_array_equal(e._guidance((1., 2., 3., 0.4)), [1., 2., 0.4])
        e.odometry = WheelOdometry([0, 0], [1, 0, 0, 0], [0, 0], 0.1, 0.2)
        e._wheel_angles = lambda: [1, 1]
        e._pose = lambda: (0.9, 0., 0., 0.)
        obs, _, terminated, _, info = e.step([0, 0])
        self.assertTrue(terminated and info["is_success"])
        self.assertAlmostEqual(e.distance, 0.1)
        np.testing.assert_allclose(obs["goal"], [0.18, 0])
        np.testing.assert_allclose(info["guidance_xyyaw"], [0.1, 0, 0])

    def test_motion_and_wrap(self):
        odom = self.make()
        odom.update([3, 3])
        odom.update([-3, -3])
        np.testing.assert_allclose(odom.pose, [1 + 2*math.pi - 3, 2, 0])
        with self.assertRaises(ValueError):
            odom.update([np.nan, 0])

    def test_turn_then_drive(self):
        odom = self.make()
        a = math.pi/2
        odom.update([-a, a])
        odom.update([1-a, 1+a])
        np.testing.assert_allclose(odom.pose, [1, 3, a])

    # Switching to a new route must not remove drift by resetting the estimated pose to ground
    # truth.
    def test_estimate_survives_target_switch_and_truth_disagreement(self):
        e = IsaacEpisode.__new__(IsaacEpisode)
        e.navigation = True
        e.pedestrians = None
        e._visible_people = []
        e.mount_xyz = (0., 0., .2)
        e.odometry = self.make()
        e._pose = lambda: np.array([4., 2., 0., 0.])
        e.history = [(i / 10, np.empty((0, 2))) for i in range(-4, 1)]
        e.ticks = 0
        e.odometry.update([0.5, 0.5])
        obs, info = e.set_target([[1, 2, 0], [6, 2, 0]])
        self.assertAlmostEqual(e.route_progress.progress, 0.5)
        self.assertEqual(e.distance, 2)
        self.assertEqual(set(obs), {"goal", "lidar"})
        np.testing.assert_allclose(obs["goal"], [0.1, 0])
        np.testing.assert_allclose(info["guidance_xyyaw"], [1.5, 2, 0])
        e.odometry = None
        e.set_target([[1, 2, 0], [6, 2, 0]])
        self.assertEqual(e.route_progress.progress, 2)  # Projection window caps each advance at 2 m.

    def test_ros_frame_and_heading(self):
        pose = NS(position=NS(x=1, y=2), orientation=NS(w=1, x=0, y=0, z=1))
        msg = NS(header=NS(frame_id="odom"), child_frame_id="base", pose=NS(pose=pose))
        np.testing.assert_allclose(ros_goal_input(msg, [2, 12], "odom", "base"), [1, -0.2])
        with self.assertRaises(ValueError):
            ros_goal_input(msg, [2, 12], "map", "base")
