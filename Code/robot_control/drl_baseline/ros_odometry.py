"""Receive the hospital's native ROS 2 odometry at a requested physics tick.

The interactive graph owns the odometry calculation. This module is a consumer
of nav_msgs/Odometry. It never uses the robot's live world pose, wheel angles,
or a substitute measurement if the topic fails.
"""

from collections import deque
import math
import time

import numpy as np

from .odometry import yaw_wxyz

TOPIC = "/turtlebot4/odom"
FRAMES = ("turtlebot4_odom", "turtlebot4_base_link")
GRAPH = "/root/TurtleBot4_State"
NANOSECONDS = 1_000_000_000


def decode(message):
    """Check the parent and child frames and extract the signed planar heading."""
    if (message.header.frame_id, message.child_frame_id) != FRAMES:
        raise ValueError(f"{TOPIC} frame mismatch")
    stamp = message.header.stamp
    if stamp.sec < 0 or not 0 <= stamp.nanosec < NANOSECONDS:
        raise ValueError("Invalid odometry timestamp")
    p, q = message.pose.pose.position, message.pose.pose.orientation
    # ROS stores x,y,z,w. The common conversion expects the scalar component first.
    pose = np.array([p.x, p.y, yaw_wxyz((q.w, q.x, q.y, q.z))], dtype=float)
    if not np.isfinite(pose).all():
        raise ValueError("Nonfinite odometry position")
    return stamp.sec * NANOSECONDS + stamp.nanosec, pose


def route_pose(origin, local):
    """Express a measured pose in the route frame via the fixed odom origin.

    This is the inverse of putting the route into odom coordinates. It lets the
    existing planner and collision checks keep their original world polylines.
    The robot can be teleported at reset but the scene's odom origin stays fixed.
    """
    x, y, angle = origin
    dx, dy, yaw = local
    c, s = math.cos(angle), math.sin(angle)
    return np.array([x + c*dx - s*dy, y + s*dx + c*dy,
                     math.remainder(angle + yaw, 2 * math.pi)])


class RosOdometry:
    """One subscriber and one on-demand Isaac State graph per headless world."""

    def __init__(self, spawn, orientation, hz):
        # Offline checks and the archived direct-pose mode do not depend on ROS.
        import omni.graph.core as og
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor

        self.hz = hz
        # The State graph starts at the scene's authored base_link transform.
        # Never fit a transform to the current measured trajectory or at target switches.
        self.origin = (float(spawn[0]), float(spawn[1]), yaw_wxyz(orientation))
        self.og = og
        self.graph = og.get_graph_by_path(GRAPH)
        if not self.graph or not self.graph.is_valid():
            raise RuntimeError(f"Missing native odometry graph {GRAPH}")
        # render=False does not run playback graphs on every physics step. Explicitly
        # run just the existing State graph after motion, without advancing physics.
        self.graph.change_pipeline_stage(og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND)
        self.clock = og.Controller.attribute(GRAPH + "/Time.outputs:simulationTime")
        self.context = Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.create_node("ppo_odom", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.queue = deque(maxlen=10)
        self.subscription = self.node.create_subscription(Odometry, TOPIC, lambda msg: self.queue.append(msg), 10)
        self.tick = None
        self.samples = self.discarded = 0

    def _receive(self, expected, timeout):
        """Skip old samples, reject future data, and stop if simulation time is missing."""
        deadline = time.monotonic() + timeout
        while True:
            while self.queue:
                stamp, pose = decode(self.queue.popleft())
                # Conversion from double seconds to ROS integer nanoseconds can
                # truncate the last nanosecond. Adjacent ticks are ~16.7 ms apart.
                if stamp < expected - 1:
                    self.discarded += 1
                    continue
                if stamp > expected + 1:
                    raise RuntimeError(f"Future {TOPIC} stamp {stamp}, expected {expected}")
                return stamp, pose
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Missing {TOPIC} at {expected} ns")
            self.executor.spin_once(timeout_sec=remaining)

    def read(self, tick):
        """Sample once per distinct physics instant. A new leg can reuse that instant."""
        if self.tick == tick:
            return self.pose.copy()
        if self.tick is not None and tick < self.tick:
            raise RuntimeError("Physics clock moved backwards")
        expected = round(tick * NANOSECONDS / self.hz)
        if self.node.count_publishers(TOPIC) > 1:
            raise RuntimeError(f"Multiple {TOPIC} publishers. Use a separate ROS_DOMAIN_ID.")
        # Allow discovery on the first read only. Re-evaluating the graph while
        # physics is paused publishes the same measurement with the same stamp.
        deadline = time.monotonic() + 8.0
        while True:
            self.og.Controller.evaluate_sync(self.graph)
            clock_ns = round(self.clock.get() * NANOSECONDS)
            if abs(clock_ns - expected) > 1:
                raise RuntimeError(f"State graph time {clock_ns} differs from physics {expected}")
            try:
                stamp, local = self._receive(expected, .2 if self.tick is None else 2.)
                break
            except TimeoutError:
                if self.tick is not None or time.monotonic() >= deadline:
                    raise
        if self.node.count_publishers(TOPIC) != 1:
            raise RuntimeError(f"Expected one isolated {TOPIC} publisher")
        self.tick, self.stamp, self.local = tick, stamp, local
        self.pose = route_pose(self.origin, local)
        self.samples += 1
        return self.pose.copy()

    def diagnostics(self):
        """Keep raw topic data available to auditors, outside the agent's observation."""
        return dict(tick=self.tick, stamp_ns=self.stamp, local_xyyaw=self.local.tolist(),
                    sample=self.samples, stale_discarded=self.discarded)

    def close(self):
        """Stop the private executor and release its node before Isaac shuts down."""
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.shutdown()
