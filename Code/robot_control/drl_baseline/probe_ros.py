"""Inspect live Isaac LiDAR and odometry timing without publishing commands."""

import argparse
import json
import time
from collections import deque

import numpy as np

from .odometry import ros_goal_input
from .observations import HISTORY_FRAMES, HISTORY_SECONDS, scan_points, temporal_raster


# Use message time for sensor alignment. Wall time below only limits how long the diagnostic
# listens.
def stamp_seconds(message):
    stamp = message.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", default="/turtlebot4/scan")
    parser.add_argument("--odom", default="/turtlebot4/odom")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--goal-odom", type=float, nargs=2, metavar=("X", "Y"),
                        help="Fixed waypoint in metres in the odometry frame")
    parser.add_argument("--odom-frame")
    parser.add_argument("--base-frame")
    args = parser.parse_args()
    if args.goal_odom and not (args.odom_frame and args.base_frame):
        parser.error("--goal-odom requires --odom-frame and --base-frame")
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    history = deque(maxlen=HISTORY_FRAMES)
    scan_stamps = []
    odom_stamps = []
    scan_frames = set()
    odom_frames = set()
    clock_reversals = 0

    def on_scan(msg):
        nonlocal clock_reversals
        stamp = stamp_seconds(msg)
        scan_frames.add(msg.header.frame_id)
        # A timeline rewind starts a new history. Comparing stamps across resets would create
        # artificial gaps and skew.
        if scan_stamps and stamp < scan_stamps[-1]:
            history.clear()
            scan_stamps.clear()
            odom_stamps.clear()
            clock_reversals += 1
        if not scan_stamps or stamp > scan_stamps[-1]:
            scan_stamps.append(stamp)
            # This timing probe leaves points in the laser frame. The headless policy applies the
            # mount transform in IsaacEpisode._scan().
            points = scan_points(msg.ranges, msg.angle_min, msg.angle_increment,
                                 msg.range_min, msg.range_max)
            history.append((stamp, points))

    latest_goal = None

    def on_odom(msg):
        nonlocal latest_goal
        # The optional example waypoint is already in the odometry frame. It has no connection to a
        # sampled training route.
        if args.goal_odom:
            latest_goal = ros_goal_input(msg, args.goal_odom, args.odom_frame, args.base_frame).tolist()
        odom_frames.add((msg.header.frame_id, msg.child_frame_id))
        odom_stamps.append(stamp_seconds(msg))

    rclpy.init()
    node = rclpy.create_node("meng_observation_probe")
    try:
        node.create_subscription(LaserScan, args.scan, on_scan, qos_profile_sensor_data)
        node.create_subscription(Odometry, args.odom, on_odom, qos_profile_sensor_data)
        deadline = time.monotonic() + args.seconds
        while rclpy.ok() and (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=min(0.2, remaining))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    gaps = np.diff(scan_stamps)
    skew = None
    if scan_stamps and odom_stamps:
        # Report the nearest odometry timestamp for the latest sweep. This single comparison cannot
        # certify synchronisation of the full stream.
        skew = min(abs(scan_stamps[-1] - stamp) for stamp in odom_stamps)
    window = sum(stamp >= history[-1][0] - HISTORY_SECONDS - 1e-9
                 for stamp, _ in history)
    print(json.dumps({
        "unique_scan_stamps": len(scan_stamps),
        "latest_normalized_goal": latest_goal,
        "odom_messages": len(odom_stamps),
        "scan_frames": sorted(scan_frames),
        "odom_frames": sorted(odom_frames),
        "median_scan_interval_s": float(np.median(gaps)) if gaps.size else None,
        "latest_scan_nearest_odom_skew_s": skew,
        "scans_in_latest_half_second": window,
        "occupied_cells_in_scan_frame": int(np.count_nonzero(temporal_raster(history))),
        "scan_stamp_reversals": clock_reversals,
    }, indent=2))
    return 0 if len(scan_stamps) >= 2 and odom_stamps else 1


if __name__ == "__main__":
    raise SystemExit(main())
