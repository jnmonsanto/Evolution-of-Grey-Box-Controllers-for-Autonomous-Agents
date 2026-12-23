"""Test topic timing, frame alignment and the separation between policy and scoring."""
from collections import deque
import math
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

import numpy as np

from drl_baseline.ros_odometry import FRAMES, RosOdometry, decode, route_pose
from drl_baseline.tests import test_isaac_episode as fixtures


def message(ns=100_000_000):
    """Minimal nav_msgs/Odometry shape, with a quarter-turn about the vertical."""
    stamp = Record(sec=0, nanosec=ns)
    q = Record(x=0., y=0., z=math.sqrt(.5), w=math.sqrt(.5))
    pose = Record(position=Record(x=1., y=2.), orientation=q)
    return Record(header=Record(frame_id=FRAMES[0], stamp=stamp), child_frame_id=FRAMES[1],
                  pose=Record(pose=pose))


def receiver(*messages):
    """Exercise the actual queue and clock checks without enabling Kit or DDS."""
    sensor = RosOdometry.__new__(RosOdometry)
    sensor.tick, sensor.samples, sensor.discarded = 0, 0, 0
    sensor.hz, sensor.origin = 60, (0., 0., 0.)
    sensor.queue = deque(messages)
    sensor.graph, sensor.og, sensor.node, sensor.clock = object(), Mock(), Mock(), Mock()
    sensor.node.count_publishers.return_value = 1
    sensor.clock.get.return_value = .1
    sensor.executor = Mock()
    return sensor


class TopicTests(unittest.TestCase):
    def test_training_validation_and_replay_use_the_same_source(self):
        from drl_baseline.train import guidance_source
        for mode in ("train", "evaluate", "evaluate-sequential"):
            self.assertEqual(guidance_source(mode, True, None), "ros-odom")
            self.assertEqual(guidance_source(mode, True, "ground-truth"), "ground-truth")
            self.assertEqual(guidance_source(mode, True, "fused"), "wheel-imu")
        self.assertEqual(guidance_source("verify", False, None), "ground-truth")
        self.assertEqual(guidance_source("verify-meng", False, None), "ground-truth")

    def test_fixed_origin_rotation_and_ros_quaternion_order(self):
        stamp, pose = decode(message())
        self.assertEqual(stamp, 100_000_000)
        np.testing.assert_allclose(pose, [1., 2., math.pi / 2])
        result = route_pose((5., 8., math.pi / 2), pose)
        np.testing.assert_allclose(result[:2], [3., 9.])
        self.assertAlmostEqual(abs(result[2]), math.pi)

    def test_reject_bad_frames_time_position_and_orientation(self):
        for path, key, value in (("header", "frame_id", "map"), ("", "child_frame_id", "base"),
                                 ("header.stamp", "nanosec", 10**9), ("header.stamp", "sec", -1),
                                 ("pose.pose.position", "x", math.inf),
                                 ("pose.pose.orientation", "w", math.nan)):
            packet = message()
            obj = packet
            for field in path.split(".") if path else ():
                obj = getattr(obj, field)
            setattr(obj, key, value)
            with self.subTest(field=key), self.assertRaises(ValueError):
                decode(packet)

    def test_stale_then_current_and_same_tick_target_switch(self):
        sensor = receiver(message(1), message(99_999_999))
        pose = sensor.read(6)
        pose[0] = 100.  # A caller cannot change the saved measurement.
        self.assertEqual(sensor.read(6)[0], 1.)
        self.assertEqual((sensor.samples, sensor.discarded), (1, 1))
        sensor.og.Controller.evaluate_sync.assert_called_once_with(sensor.graph)
        with self.assertRaisesRegex(RuntimeError, "backwards"):
            sensor.read(5)

    def test_missing_and_future_messages_stop_guidance(self):
        with self.assertRaisesRegex(RuntimeError, "Future"):
            receiver(message(100_000_002)).read(6)
        sensor = receiver(message(50))
        with patch("drl_baseline.ros_odometry.time.monotonic", side_effect=[0., 0., 3.]):
            with self.assertRaises(TimeoutError):
                sensor.read(6)
        self.assertEqual(sensor.samples, 0)

    def test_ambiguous_source_and_wrong_graph_clock_stop_guidance(self):
        sensor = receiver(message())
        sensor.node.count_publishers.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "Multiple"):
            sensor.read(6)
        sensor.node.count_publishers.return_value = 1
        sensor.clock.get.return_value = .11
        with self.assertRaisesRegex(RuntimeError, "graph time"):
            sensor.read(6)


class GuidanceTests(unittest.TestCase):
    def episode(self, measured):
        # The real episode step and raycaster fixture keep the chassis at the origin.
        # Deliberately move only the reported odometry to expose an accidental shortcut.
        robot = fixtures.ClearanceTests().make_episode({0: 1., 6: 1.})
        robot.navigation = object()
        robot._pose = lambda: np.zeros(4)
        robot.world.current_time_step_index = 36
        robot.pose_source = "ros-odom"
        robot.ros_odom = Mock()
        robot.ros_odom.read.return_value = np.array(measured, dtype=float)
        robot.set_target([[0., 0.], [1., 0.], [1., 1.]])
        return robot

    def test_robot_follows_topic_while_reward_uses_true_projection(self):
        robot = self.episode([1., .25, math.pi / 2])
        obs, reward, ended, _, info = robot.step([-1, 0])
        reference = self.episode([0., 0., 0.]).step([-1, 0])
        self.assertEqual(set(obs), {"lidar", "goal"})
        np.testing.assert_allclose(obs["goal"], [.1, 0.], atol=1e-7)
        np.testing.assert_allclose(robot.sub_goal, [1., .75])
        np.testing.assert_allclose(info["reward_sub_goal"], [.5, 0.])
        self.assertEqual(info["reward_components"], reference[-1]["reward_components"])
        self.assertEqual(reward, reference[1])
        self.assertFalse(ended)
        robot.ros_odom.read.assert_called_with(36)

    def test_reported_arrival_cannot_end_the_episode(self):
        robot = self.episode([1., 1., 0.])
        obs, _, ended, _, info = robot.step([-1, 0])
        np.testing.assert_allclose(obs["goal"], [0., 0.])
        self.assertFalse(ended or info["is_success"])
        # A true arrival is scored even when guidance is far from the destination.
        robot._pose = lambda: np.array([1., 1., 0., 0.])
        robot.ros_odom.read.return_value = np.zeros(3)
        _, _, ended, _, info = robot.step([-1, 0])
        self.assertTrue(ended and info["is_success"])

    def test_missing_subscriber_or_message_never_selects_truth(self):
        robot = self.episode([1., .25, 0.])
        robot.ros_odom.read.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            robot.step([-1, 0])
        robot.ros_odom = None
        with self.assertRaises(RuntimeError):
            robot._guidance(np.zeros(4))
