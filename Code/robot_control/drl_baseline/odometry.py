"""Planar TurtleBot 4 guidance from measured wheel motion or a ROS odometry pose."""

import math

import numpy as np

from .observations import local_goal

# Keep the observation contract common to new and archived checkpoints.
GOAL_SCALE_M = 5.0


# The simulator and ROS wrappers pass scalar-first components here. Normalise before extracting the
# yaw to avoid treating quaternion scale as rotation.
def yaw_wxyz(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Invalid orientation")
    w, x, y, z = q / np.linalg.norm(q)
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def goal_input(pose, goal):
    """Planar pose and target must share the same reference frame."""
    # Express displacement in the current base frame before scaling. One unit corresponds to 5 m, so
    # a waypoint half a metre straight ahead becomes (0.1, 0).
    return np.clip(local_goal(pose, goal) / GOAL_SCALE_M, -1, 1)


def ros_goal_input(msg, goal, frame, base):
    """Use a Create 3 nav_msgs/Odometry sample and a target in its odom frame."""
    # The coordinates have no meaning until both the odometry parent and the robot child frame agree
    # with the route.
    if not frame or not base or (msg.header.frame_id, msg.child_frame_id) != (frame, base):
        raise ValueError("Odometry frame mismatch")
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    if not np.isfinite([p.x, p.y, *goal]).all():
        raise ValueError("Non-finite odometry or goal")
    return goal_input((p.x, p.y, yaw_wxyz((q.w, q.x, q.y, q.z))), goal)


class WheelOdometry:
    """Integrate measured joint displacements from a known initial route pose."""

    def __init__(self, position, orientation, joints, radius, track):
        self.pose = np.array([position[0], position[1], yaw_wxyz(orientation)], dtype=float)
        self.radius, self.track = radius, track
        self.previous = self._read(joints)

    @staticmethod
    def _read(joints):
        # Copy the joint sample because the simulator can reuse its buffers on the next tick.
        angles = np.array(joints, dtype=float, copy=True)
        if angles.shape != (2,) or not np.isfinite(angles).all():
            raise ValueError("Expected finite left and right wheel angles")
        return angles

    def wheel_travel(self, joints):
        current = self._read(joints)
        # Sample each physics tick, well below half a revolution per tick.
        left, right = ((current - self.previous + math.pi) % (2*math.pi) - math.pi) * self.radius
        self.previous = current
        return left, right

    def update(self, joints):
        left, right = self.wheel_travel(joints)
        turn = (right - left) / self.track
        mid = self.pose[2] + turn / 2
        # Use the chord of the constant-curvature arc. NumPy's sinc includes π and gives the
        # straight-line limit without a division by zero.
        distance = (left + right) / 2 * np.sinc(turn / (2*math.pi))
        self.pose[:2] += distance * np.array([math.cos(mid), math.sin(mid)])
        self.pose[2] = math.remainder(self.pose[2] + turn, 2*math.pi)
