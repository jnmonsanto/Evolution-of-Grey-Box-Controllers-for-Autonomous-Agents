"""Check scan/odometry alignment during a manually reset Isaac episode."""

import argparse
from bisect import bisect_left
import json
import math
import time

from turtlebot4.control import finite, publish_for
from .probe_ros import stamp_seconds

# Each row gives a name, linear m/s, angular rad/s and duration in simulated seconds. Motion
# requires the explicit move option and a manually reset scene.
PHASES = (
    ("initial_rest", 0.0, 0.0, 2.0),
    ("forward", 0.10, 0.0, 1.0),
    ("rest_after_forward", 0.0, 0.0, 1.5),
    ("turn_left", 0.0, 0.30, 1.0),
    ("rest_after_left", 0.0, 0.0, 1.5),
    ("turn_right", 0.0, -0.30, 1.0),
    ("final_rest", 0.0, 0.0, 2.0),
)
DEFAULT_STALL_WALL_SECONDS = 1.0
PHASE_WALL_LIMIT_SECONDS = 15.0


def phase_report(scans, odom_by_stamp, odom_stamps, max_skew):
    sorted_scans = sorted(scans)
    skews = []
    for scan in sorted_scans:
        # The nearest odometry reading lies on one side of the insertion point. Check both even at
        # the edge of a phase.
        index = bisect_left(odom_stamps, scan)
        nearby = odom_stamps[max(0, index - 1):index + 1]
        if nearby:
            skews.append(min(abs(stamp - scan) for stamp in nearby))
    matched = sum(skew <= max_skew for skew in skews)
    poses = list(odom_by_stamp.values())
    motion = None
    if len(poses) >= 2:
        first, last = poses[0], poses[-1]
        heading_change = last[2] - first[2]
        motion = {
            "start_xy_m": first[:2],
            "end_xy_m": last[:2],
            "displacement_m": math.dist(first[:2], last[:2]),
            "yaw_change_rad": math.atan2(math.sin(heading_change), math.cos(heading_change)),
            "final_linear_speed_m_s": last[3],
            "final_yaw_rate_rad_s": last[4],
        }
    return {
        "unique_scans": len(scans),
        "unique_odom_samples": len(odom_by_stamp),
        "matched_scans": matched,
        "unmatched_scans": len(scans) - matched,
        "max_nearest_skew_ms": 1000 * max(skews) if skews else None,
        "odom_motion": motion,
        "timing_pass": len(scans) >= 2 and len(poses) >= 2 and matched == len(scans),
    }


def command_subscriber_fault(endpoints, matched_count):
    """Require one Twist drive and a DDS match beyond any passive recorders."""
    # A bag recorder can subscribe without actuating anything. A match with that subscriber alone is
    # insufficient to start motion.
    drive_endpoints = [endpoint for endpoint in endpoints
                       if endpoint.node_name != "rosbag2_recorder"]
    if len(drive_endpoints) != 1:
        return f"Expected one drive subscriber beside the bag recorder, found {len(drive_endpoints)}"
    if drive_endpoints[0].topic_type != "geometry_msgs/msg/Twist":
        return "Drive subscriber does not use geometry_msgs/msg/Twist"
    recorder_count = len(endpoints) - len(drive_endpoints)
    if matched_count <= recorder_count:
        return "DDS has not matched the drive subscriber alongside the recorder"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", default="/turtlebot4/scan")
    parser.add_argument("--odom", default="/turtlebot4/odom")
    parser.add_argument("--cmd", default="/turtlebot4/cmd_vel")
    parser.add_argument("--max-skew-ms", type=finite, default=25.0)
    parser.add_argument("--stall-wall-seconds", type=finite, default=DEFAULT_STALL_WALL_SECONDS,
                        help="Abort if clock, scan or odometry stops advancing for this long")
    parser.add_argument("--move", action="store_true",
                        help="Enable the supervised velocity pulses. Default only listens.")
    args = parser.parse_args()
    if args.max_skew_ms <= 0:
        parser.error("--max-skew-ms must be positive")
    if not 0 < args.stall_wall_seconds < PHASE_WALL_LIMIT_SECONDS:
        parser.error("--stall-wall-seconds must be positive and less than 15")
    max_skew = args.max_skew_ms / 1000

    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import LaserScan

    samples = {name: {"scan": set(), "odom": {}} for name, *_ in PHASES}
    for name in ("discovery", "cleanup"):
        samples[name] = {"scan": set(), "odom": {}}
    phase_timings = {}
    phase = "discovery"
    latest = {}
    last_advance = {}
    frames = {"scan": set(), "odom": set()}
    faults = []
    publisher = None
    command_qos = QoSProfile(depth=1)

    def record_stamp(stream, stamp):
        # Only a new simulation timestamp resets the wall-clock stall timer. Repeated delivery of a
        # frozen sample must not count as progress.
        previous = latest.get(stream)
        if previous is not None and stamp < previous:
            faults.append(f"{stream} timestamp went backwards during {phase}")
        if previous is None or stamp > previous:
            latest[stream] = stamp
            last_advance[stream] = time.monotonic()
            return stamp
        return None

    def on_clock(message):
        clock = message.clock
        record_stamp("clock", clock.sec + clock.nanosec * 1e-9)

    def on_scan(message):
        frames["scan"].add(message.header.frame_id)
        stamp = record_stamp("scan", stamp_seconds(message))
        if stamp is not None:
            samples[phase]["scan"].add(stamp)

    def on_odom(message):
        frames["odom"].add((message.header.frame_id, message.child_frame_id))
        stamp = record_stamp("odom", stamp_seconds(message))
        if stamp is None:
            return
        pose = message.pose.pose
        quat = pose.orientation
        yaw = math.atan2(2 * (quat.w * quat.z + quat.x * quat.y),
                         1 - 2 * (quat.y**2 + quat.z**2))
        twist = message.twist.twist
        reading = (pose.position.x, pose.position.y, yaw, twist.linear.x, twist.angular.z)
        if not all(math.isfinite(value) for value in reading):
            faults.append(f"Non-finite odometry during {phase}")
            return
        samples[phase]["odom"][stamp] = reading

    # Check frame names and freshness continuously. Discovery can change while a motion phase is
    # already running.
    def stream_fault():
        if faults:
            return faults[0]
        if frames["scan"] != {"turtlebot4_laser"} or frames["odom"] != {("turtlebot4_odom", "turtlebot4_base_link")}:
            return "Expected TurtleBot 4 scan frame and odometry frame pair"
        now = time.monotonic()
        for stream in ("clock", "scan", "odom"):
            if stream not in last_advance:
                return f"{stream} timestamp unavailable"
            if now - last_advance[stream] >= args.stall_wall_seconds:
                return f"{stream} timestamp stopped advancing during {phase}"
        if publisher is not None:
            endpoints = node.get_subscriptions_info_by_topic(args.cmd)
            if problem := command_subscriber_fault(endpoints, publisher.get_subscription_count()):
                return problem
            if node.count_publishers(args.cmd) != 1:
                return "Another velocity publisher was discovered"
        return None

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("meng_supervised_episode")
    status = 0
    try:
        node.create_subscription(Clock, "/clock", on_clock, qos_profile_sensor_data)
        node.create_subscription(LaserScan, args.scan, on_scan, qos_profile_sensor_data)
        node.create_subscription(Odometry, args.odom, on_odom, qos_profile_sensor_data)
        if args.move:
            publisher = node.create_publisher(Twist, args.cmd, command_qos)

        deadline = time.monotonic() + 8
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (len(samples["discovery"]["scan"]) >= 3
                    and len(samples["discovery"]["odom"]) >= 3 and not stream_fault()):
                break
        else:
            raise RuntimeError("Preflight failed: " + (stream_fault() or "insufficient samples"))

        for phase, linear, angular, duration in PHASES:
            message = Twist()
            message.linear.x = linear
            message.angular.z = angular
            # Use the simulation clock to measure the commanded phase and a monotonic wall clock to
            # bound a stalled simulation.
            sim_start = latest["clock"]
            wall_start = time.monotonic()
            next_publish = wall_start
            completed = False
            try:
                while rclpy.ok():
                    if problem := stream_fault():
                        raise RuntimeError(problem)
                    now = time.monotonic()
                    if latest["clock"] - sim_start >= duration - 1e-9:
                        completed = True
                        break
                    if now - wall_start >= PHASE_WALL_LIMIT_SECONDS:
                        raise RuntimeError(f"Wall-clock phase deadline exceeded during {phase}")
                    if publisher is not None and now >= next_publish:
                        publisher.publish(message)
                        next_publish = now + 0.05
                    rclpy.spin_once(node, timeout_sec=0.02)
                if not completed:
                    raise RuntimeError("ROS context stopped")
            finally:
                phase_timings[phase] = {
                    "target_sim_seconds": duration,
                    "elapsed_sim_seconds": latest["clock"] - sim_start,
                    "elapsed_wall_seconds": time.monotonic() - wall_start,
                    "completed": completed,
                }
    except KeyboardInterrupt:
        faults.append("Interrupted by operator")
        status = 130
    except RuntimeError as error:
        faults.append(str(error))
        status = 2
    finally:
        # Attempt a final zero Twist after an active test. A disconnected subscriber may never
        # receive it.
        can_stop = publisher is not None and phase != "discovery"
        phase = "cleanup"
        try:
            if can_stop and rclpy.ok():
                publish_for(node, publisher, Twist(), 0.5, rclpy)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()

    # Allow a scan near a phase boundary to match a neighbouring phase's odometry. Motion summaries
    # still use the samples for that phase alone.
    odom_stamps = sorted({stamp for name, window in samples.items()
                          if name != "cleanup" for stamp in window["odom"]})
    reports = {name: phase_report(samples[name]["scan"], samples[name]["odom"],
                                  odom_stamps, max_skew)
               for name, *_ in PHASES}
    for name, report in reports.items():
        report["phase_timing"] = phase_timings.get(name)
    passed = not faults and all(report["timing_pass"] for report in reports.values())
    print(json.dumps({
        "mode": "supervised_motion" if args.move else "listen_only",
        "max_skew_ms": args.max_skew_ms,
        "stall_wall_seconds": args.stall_wall_seconds,
        "phase_wall_limit_seconds": PHASE_WALL_LIMIT_SECONDS,
        "frames": {stream: sorted(values) for stream, values in frames.items()},
        "faults": faults,
        "phases": reports,
        "timing_pass": passed,
    }, indent=2, allow_nan=False))
    return status or (0 if passed else 1)


if __name__ == "__main__":
    raise SystemExit(main())
