"""Wheel encoders and a calibrated, simulated interval IMU for planar guidance."""

import math

import numpy as np

from .odometry import WheelOdometry


# This optional drift experiment runs at the physics rate. Read and normalise a scalar-first
# attitude before deriving a planar turn.
def imu_quaternion(reading):
    q = np.array([reading.orientation_w, reading.orientation_x,
                  reading.orientation_y, reading.orientation_z], dtype=float)
    norm = np.linalg.norm(q)
    if not reading.is_valid or not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("Invalid Isaac IMU orientation")
    return q / norm


def planar_heading(q):
    """Heading of the IMU forward axis projected onto the horizontal plane."""
    w, x, y, z = q
    forward = 1 - 2*(y*y + z*z)
    lateral = 2*(w*z + x*y)
    if math.hypot(forward, lateral) < 1e-6:
        raise RuntimeError("IMU forward axis is vertical")
    return math.atan2(lateral, forward)


def interval_gyro(previous, current, dt):
    """Mean planar turn rate, independent of the quaternion sign and tilt."""
    return math.remainder(planar_heading(current) - planar_heading(previous), math.tau) / dt


def forward_gravity(q):
    """Project the scene's upward specific force onto the sensor X axis."""
    w, x, y, z = q
    return 9.81 * 2 * (x*z - w*y)


def stationary_rates(samples, dt):
    """Check a stopped, settled robot before accepting a 10 s calibration window.

    Rows are IMU time, quaternion (wxyz) and both measured wheel angles.
    """
    rows = np.asarray(samples, dtype=float)
    if rows.shape != (round(10 / dt) + 1, 7) or not np.isfinite(rows).all():
        raise RuntimeError("Incomplete stationary IMU window")
    if not np.allclose(np.diff(rows[:, 0]), dt, rtol=.05, atol=0):
        raise RuntimeError("Missing stationary IMU tick")
    # Unwrap across the ±π seam before testing for actual wheel movement during the stopped
    # interval.
    if np.ptp(np.unwrap(rows[:, 5:], axis=0), axis=0).max() > .01:
        raise RuntimeError("Wheel movement during IMU calibration")
    q = rows[:, 1:5]
    norms = np.linalg.norm(q, axis=1)
    if not np.allclose(norms, 1, atol=.001):
        raise RuntimeError("Invalid stationary IMU quaternion")
    q = q / norms[:, None]
    rates = np.array([interval_gyro(a, b, dt) for a, b in zip(q, q[1:])])
    # Test both instantaneous rate and accumulated motion. A slow continuous turn can pass the rate
    # check alone.
    if np.max(np.abs(rates)) > .05 or np.ptp(np.cumsum(rates) * dt) > .005:
        raise RuntimeError("Rotation during IMU calibration")
    return rates


def estimate_bias(measured_rates):
    """Mean measured gyro rate for a verified zero-rate window."""
    if not np.isfinite(measured_rates).all() or len(measured_rates) == 0:
        raise RuntimeError("Invalid gyro measurements")
    return float(np.mean(measured_rates))


class FusedOdometry(WheelOdometry):
    """Estimate travel and heading from wheel joints and the native Isaac IMU."""

    # Simulator assumptions, not measured Create 3 specifications.
    HEADING_TIME_CONSTANT_S = 2.0
    ATTITUDE_STD_RAD = math.radians(.5)

    def __init__(self, position, orientation, joints, radius, track, dt, *,
                 initial_imu, calibration, seed=706):
        super().__init__(position, orientation, joints, radius, track)
        self.dt = dt
        self.speed = 0.
        self.rng = np.random.default_rng(seed)
        # Reproducible simulated biases in rad/s and m/s².
        self.bias = self.rng.normal(0, [0.002, 0.015])
        # Preserve the route noise stream across startup calibration.
        noise = np.random.default_rng([seed, 1]).normal(0, .005, len(calibration))
        self.gyro_bias = estimate_bias(np.asarray(calibration) + self.bias[0] + noise)
        self.previous_q = imu_quaternion(initial_imu)
        self.last_time = initial_imu.time
        self.last_rate = float(initial_imu.angular_velocity_z)
        if not np.isfinite([self.last_time, self.last_rate]).all():
            raise RuntimeError("Invalid initial IMU reading")
        # Anchor relative IMU motion to the known initial orientation only.
        # The attitude and interval gyro share a sensor, not independent fixes.
        self.heading_offset = self.pose[2] - planar_heading(self.previous_q)
        self.initial_rate = self.last_rate
        self.attitude_rng = np.random.default_rng([seed, 2])
        # Convert the correction time constant to a per-tick weight, retaining precision for short
        # steps.
        self.heading_gain = -math.expm1(-dt / self.HEADING_TIME_CONSTANT_S)
        self.samples = 0
        self.diagnostics = {}

    def forward_step(self, wheel, accel):
        """Correct the IMU speed prediction using a robust wheel residual.

        A fast wheel spin-up can precede translation. Use a Cauchy weight
        on speed disagreement with a small floor to limit inertial drift.
        The 0.025 m/s scale is provisional (5% of the simulator speed limit).
        """
        predicted = self.speed + accel * self.dt
        # Wheel input is distance in metres per tick. Compare speeds in m/s before converting back
        # to a displacement.
        residual = wheel / self.dt - predicted
        weight = .005 + .795 / (1. + (residual / .025)**2)
        return (predicted + weight * residual) * self.dt, weight

    def update(self, joints, reading):
        if not reading.is_valid or not np.isfinite([reading.time, reading.angular_velocity_z,
                                                   reading.linear_acceleration_x]).all():
            raise RuntimeError("Invalid Isaac IMU reading")
        if reading.time <= self.last_time:
            raise RuntimeError("Stale Isaac IMU reading")
        if not math.isclose(reading.time - self.last_time, self.dt, rel_tol=.05):
            raise RuntimeError("Missing Isaac IMU tick")
        current = imu_quaternion(reading)
        # Isaac 6.0.1 reports the previous tick's orientation. Advance each
        # endpoint by one measured rate sample, replacing the last prediction.
        rate = interval_gyro(self.previous_q, current, self.dt)
        rate += reading.angular_velocity_z - self.last_rate
        left, right = self.wheel_travel(joints)
        self.last_rate = float(reading.angular_velocity_z)
        self.previous_q = current
        self.last_time = reading.time
        gyro, accel = (np.array([rate, reading.linear_acceleration_x])
                       + self.bias + self.rng.normal(0, [0.005, 0.04]))
        gyro -= self.gyro_bias
        # The native acceleration includes gravity, even at constant speed.
        accel -= forward_gravity(current)
        wheel = (left + right) / 2
        # Predict heading before the slower relative-attitude correction.
        turn = .99 * gyro * self.dt + .01 * (right - left) / self.track
        # Bound accumulated gyro bias and wheel slip with a slow correction
        # from the same IMU's relative attitude. Account for the delayed sample
        # at both ends. No chassis pose, waypoint or goal distance is used.
        relative_heading = (self.heading_offset + planar_heading(current)
                            + (self.last_rate - self.initial_rate) * self.dt
                            + self.attitude_rng.normal(0., self.ATTITUDE_STD_RAD))
        # Choose the shortest signed correction across the ±π boundary, even when the two headings
        # have opposite signs.
        innovation = math.remainder(relative_heading - (self.pose[2] + turn), math.tau)
        correction = self.heading_gain * innovation
        turn += correction
        forward, wheel_weight = self.forward_step(wheel, accel)
        mid = self.pose[2] + turn / 2
        self.pose[:2] += [math.cos(mid)*forward, math.sin(mid)*forward]
        self.pose[2] = math.remainder(self.pose[2] + turn, 2*math.pi)
        self.speed = forward / self.dt
        self.samples += 1
        # Expose the most recent tick for diagnosis. The cumulative counter lets tests detect missed
        # ticks between decisions.
        self.diagnostics = dict(imu_ticks=self.samples, gyro_bias_rad_s=self.gyro_bias,
                                gyro_rad_s=float(gyro), accel_m_s2=float(accel),
                                turn_rad=float(turn), heading_correction_rad=float(correction),
                                wheel_m=float(wheel), wheel_weight=float(wheel_weight),
                                forward_m=float(forward))
