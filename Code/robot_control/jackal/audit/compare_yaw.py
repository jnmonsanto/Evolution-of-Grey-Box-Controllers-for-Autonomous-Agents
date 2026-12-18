"""Compare a local Isaac yaw trace with a wall-timestamped ROS bag."""

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
from statistics import median


def delta_yaw(first, last):
    difference = last - first
    return math.atan2(math.sin(difference), math.cos(difference))


def nearest(sample_times, target):
    index = bisect_left(sample_times, target)
    return min(range(max(0, index - 1), min(len(sample_times), index + 1)),
               key=lambda i: abs(sample_times[i] - target))


def summarize_graph(rows):
    result = {}
    for key in rows[0]["graph"]:
        values = [row["graph"][key] for row in rows if key in row["graph"]]
        example = values[0]
        if isinstance(example, (int, float)):
            result[key] = median(values)
        elif isinstance(example, list) and example and isinstance(example[0], (int, float)):
            if all(len(value) == len(example) for value in values):
                result[key] = [median(axis) for axis in zip(*values)]
        else:
            result[key] = example
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("bag", type=Path)
    args = parser.parse_args()

    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

    with args.trace.open() as source:
        rows = sorted((json.loads(line) for line in source), key=lambda row: row["wall_ns"])
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(args.bag), storage_id="mcap"),
                ConverterOptions("cdr", "cdr"))
    commands = []
    odometry = []
    while reader.has_next():
        topic, data, wall_ns = reader.read_next()
        if topic == "/cmd_vel":
            twist = deserialize_message(data, Twist)
            commands.append((wall_ns, twist.angular.z))
        elif topic == "/odom":
            msg = deserialize_message(data, Odometry)
            q = msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            odometry.append((wall_ns, yaw))
    if not rows or not commands or not odometry:
        parser.error("Need a nonempty trace and recorded /cmd_vel and /odom")
    commands.sort()
    odometry.sort()
    odom_times = [wall for wall, _ in odometry]
    windows = []
    start = None
    previous = 0.0
    for wall, wz in commands:
        if wz == previous:
            continue
        if start is not None:
            windows.append((start, wall, previous))
        start = wall if wz else None
        previous = wz
    if not windows or start is not None:
        parser.error("Need complete nonzero yaw pulses followed by a stop or command change")

    output = []
    for start, end, wz in windows:
        phase = [row for row in rows if start <= row["wall_ns"] < end]
        result = {"command_yaw_rad_s": wz, "trace_samples": len(phase)}
        if len(phase) >= 2:
            steady = phase[len(phase)//2:]
            result["late_pulse_graph_medians"] = summarize_graph(steady)
            wheel_rows = [row["wheel_speed_rad_s"] for row in steady if row["wheel_speed_rad_s"]]
            result["late_pulse_wheel_speed_medians_rad_s"] = (
                {name: median(wheels[name] for wheels in wheel_rows) for name in wheel_rows[0]}
                if wheel_rows else None
            )
            result["runtime_errors"] = {k: v for row in phase
                                        for k, v in row.get("runtime_errors", {}).items()}
            result["graph_errors"] = {k: v for row in phase for k, v in row["graph_errors"].items()}
            first, last = phase[0], phase[-1]
            first_odom, last_odom = (
                odometry[nearest(odom_times, row["wall_ns"])] for row in (first, last)
            )
            result["chassis_yaw_delta_deg"] = (
                math.degrees(delta_yaw(first["chassis_yaw_rad"], last["chassis_yaw_rad"]))
                if first["chassis_yaw_rad"] is not None and last["chassis_yaw_rad"] is not None
                else None
            )
            result["ros_odom_yaw_delta_deg"] = math.degrees(delta_yaw(first_odom[1], last_odom[1]))
            result["odom_endpoint_wall_skew_ms"] = [
                abs(row["wall_ns"] - odom[0]) / 1e6
                for row, odom in ((first, first_odom), (last, last_odom))
            ]
        output.append(result)
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if all(row["trace_samples"] >= 2 for row in output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
