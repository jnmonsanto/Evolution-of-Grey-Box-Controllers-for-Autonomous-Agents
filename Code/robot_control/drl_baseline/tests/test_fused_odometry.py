"""Regression tests for the wheel and IMU guidance path."""

import math
from types import SimpleNamespace
import unittest

import numpy as np

from drl_baseline.fused_odometry import FusedOdometry


# Synthetic sensor samples share the physics tick clock. Changing quaternion sign must leave the
# measured heading unchanged.
def sample(tick, yaw=0., rate=0., accel=0., sign=1):
    return SimpleNamespace(time=tick/60, is_valid=True, angular_velocity_z=rate,
                           linear_acceleration_x=accel, orientation_w=sign*math.cos(yaw/2),
                           orientation_z=sign*math.sin(yaw/2), orientation_x=0., orientation_y=0.)


def estimator(yaw=0., seed=706):
    return FusedOdometry([0, 0], [1, 0, 0, 0], [0, 0], .03575, .233, 1/60,
                         initial_imu=sample(0, yaw), calibration=np.zeros(600), seed=seed)


class SensorTests(unittest.TestCase):
    def test_both_channels_contribute(self):
        a, b, c = estimator(), estimator(), estimator()
        a.update([0, 0], sample(1))
        b.update([0, 0], sample(1, rate=1., accel=2.))
        c.update([.1, .2], sample(1))
        for e in [b, c]:
            self.assertGreater(e.pose[0], a.pose[0])
            self.assertGreater(e.pose[2], a.pose[2])

    def test_repeat_and_invalid_samples(self):
        a, b = estimator(), estimator()
        for bad in (sample(0), sample(2), sample(1, rate=np.nan), sample(1, yaw=np.nan),
                    SimpleNamespace(is_valid=False)):
            with self.assertRaises(RuntimeError):
                a.update([1, 1], bad)
        for e in (a, b):
            e.update([.2, .2], sample(1))
        np.testing.assert_array_equal(a.pose, b.pose)

    def test_relative_rotation_and_quaternion_sign(self):
        for offset in (0., math.pi-.01, -math.pi):
            e = estimator(offset)
            for k in range(1, 61):
                e.update([0, 0], sample(k, offset+(k-1)/60, 1., sign=(-1)**k))
            self.assertAlmostEqual(e.pose[2], .99, delta=.01)

    def test_rate_prediction_is_replaced_after_stopping(self):
        e = estimator()
        for k in range(1, 25):
            e.update([0, 0], sample(k, (k-1)/60, 1.1))
        self.assertAlmostEqual(e.pose[2], .99 * 24/60, delta=.004)
        e.update([0, 0], sample(25, 24/60))
        self.assertAlmostEqual(e.pose[2], .99 * 24/60, delta=.002)

    def test_bias_removal(self):
        for seed in (706, 707, 708):
            e = estimator(seed=seed)
            self.assertLess(abs(e.gyro_bias - e.bias[0]), .001)
            for k in range(1, 601):
                e.update([0, 0], sample(k))
            self.assertLess(abs(e.pose[2]), .01)
            self.assertEqual(e.diagnostics["imu_ticks"], 600)

    def test_stationary_window_and_motion_rejection(self):
        from drl_baseline.fused_odometry import stationary_rates, estimate_bias
        rows = np.zeros((601, 7))
        rows[:, 0] = np.arange(601) / 60
        rows[:, 1] = 1.
        rows[::2, 1] = -1.
        np.testing.assert_allclose(stationary_rates(rows, 1/60), 0.)
        self.assertAlmostEqual(estimate_bias(np.array([.001, .003])), .002)
        for column, value in [(0, 0.), (1, np.nan), (5, .02), (4, .001)]:
            bad = rows.copy()
            bad[300, column] = value
            with self.assertRaises(RuntimeError):
                stationary_rates(bad, 1/60)
        with self.assertRaises(RuntimeError):
            stationary_rates(rows[:-1], 1/60)

    def test_tilted_turn_projects_horizontal_heading_across_wrap(self):
        from drl_baseline.fused_odometry import interval_gyro, planar_heading

        def tilted(yaw, pitch):
            c, s = math.cos(yaw/2), math.sin(yaw/2)
            a, b = math.cos(pitch/2), math.sin(pitch/2)
            return np.array([c*a, -s*b, c*b, s*a])

        prev = tilted(math.pi-.01, -.09)
        cur = -tilted(-math.pi+.01, -.11)
        self.assertAlmostEqual(interval_gyro(prev, cur, 1/60), 1.2)
        with self.assertRaises(RuntimeError):
            planar_heading(tilted(0., math.pi/2))

    def test_gravity_on_inclined_sensor_causes_no_extra_travel(self):
        flat, tilted = estimator(), estimator()
        for k in range(1, 601):
            pitch = -.09
            row = sample(k, accel=-9.81*math.sin(pitch))
            row.orientation_w = math.cos(pitch/2)
            row.orientation_y = math.sin(pitch/2)
            flat.update([0, 0], sample(k))
            tilted.update([0, 0], row)
        np.testing.assert_allclose(tilted.pose, flat.pose, atol=1e-10)
        self.assertAlmostEqual(tilted.diagnostics['accel_m_s2'], flat.diagnostics['accel_m_s2'])

    def test_residual_bias_is_bounded_without_absolute_imu_alignment(self):
        a, b = estimator(), estimator(2.7)
        for e in (a, b):
            e.gyro_bias += .002  # Uncorrected integration would drift by ~0.06 rad.
        for k in range(1, 1801):
            a.update([k*.1, k*.1], sample(k))
            b.update([k*.1, k*.1], sample(k, 2.7, sign=(-1)**k))
        np.testing.assert_allclose(a.pose, b.pose, atol=1e-10)
        self.assertLess(abs(a.pose[2]), .01)
        self.assertLess(abs(a.pose[1]), .06)

    # Disagreement should reduce wheel influence without permanently disabling it when grip returns.
    def test_slip_reduces_encoder_weight_and_grip_restores_it(self):
        e = estimator()
        still, normal = e.forward_step(0., 0.)
        spin, reduced = e.forward_step(.4/60, 0.)
        self.assertAlmostEqual(still, 0.)
        self.assertAlmostEqual(normal, .8)
        self.assertLess(reduced, .01)
        self.assertLess(spin, .01/60)
        # When inertial and encoder speeds agree, keep constant motion.
        e.speed = .4
        travel, restored = e.forward_step(.4/60, 0.)
        self.assertAlmostEqual(restored, normal)
        self.assertAlmostEqual(travel, .4/60)
        self.assertAlmostEqual(e.forward_step(0., -24.)[0], 0.)

    def test_wheel_speed_disagreement_cannot_disable_encoders(self):
        e = estimator()
        forward, weight = e.forward_step(.5/60, 0.)
        reverse, reverse_weight = e.forward_step(-.5/60, 0.)
        self.assertGreaterEqual(weight, .005)
        self.assertEqual(reverse_weight, weight)
        self.assertAlmostEqual(forward, -reverse)
