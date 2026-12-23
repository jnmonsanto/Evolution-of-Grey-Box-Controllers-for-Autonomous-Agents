"""Control the simulated TurtleBot 4 from an external ROS 2 Python process."""
import argparse
import math
import time


def finite(value):
    """Convert one CLI value to float, rejecting NaN/infinity for argparse.

    Ordinary conversion failures propagate as ValueError; argparse reports them
    as invalid arguments. Non-finite floats get an explicit argument error.
    """
    # Convert first, then reject values unsuitable for velocities or deadlines.
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError('Expected a finite number')
    return result


def arguments():
    """Return parsed command options after enforcing bounded motion-test limits.

    Speeds are metres/second and radians/second. Duration and discovery timeout
    are wall seconds. Invalid options terminate through argparse before ROS starts.
    """
    # Declare actions and defaults; all numerical inputs use finite().
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['inspect', 'move', 'stop'])
    p.add_argument('--topic', default='/turtlebot4/cmd_vel')
    p.add_argument('--linear', type=finite, default=0., help='m/s')
    p.add_argument('--angular', type=finite, default=0., help='rad/s')
    p.add_argument('--duration', type=finite, default=2., help='Wall seconds')
    p.add_argument('--wait', type=finite, default=10., help='Discovery timeout')
    a = p.parse_args()
    # Validate positive time bounds and conservative test-speed limits.
    if not 0 < a.duration <= 30 or not 0 < a.wait <= 60:
        p.error('Duration must be in (0, 30]; wait in (0, 60]')
    # These conservative manual pulse limits are separate from the wider normalized PPO action
    # space.
    if abs(a.linear) > .2 or abs(a.angular) > .5:
        p.error('Test limits: |linear| <= 0.2, |angular| <= 0.5')
    return a


def publish_for(node, publisher, message, duration, ros):
    """Republish a ROS message until the wall-time deadline or ROS shutdown.

    The supplied node/publisher/message belong to the caller; ros is the rclpy
    interface. spin_once services callbacks with a 0.05-second timeout, giving
    approximate pacing, not a fixed simulation-step or guaranteed 20 Hz rate.
    """
    # Monotonic time avoids system-clock adjustments during the command window.
    deadline = time.monotonic() + duration
    # Continue publishing while the context is live; let ROS process discovery
    # and callbacks between sends. This does not acknowledge delivery.
    while ros.ok() and time.monotonic() < deadline:
        publisher.publish(message)
        ros.spin_once(node, timeout_sec=.05)


def main():
    """Inspect ROS discovery or publish a bounded Twist movement/stop command.

    Return 0 on completion, 2 on missing subscriber/context, or 130 on Ctrl+C
    inside the operational try block. Cleanup attempts a final zero Twist; it
    cannot guarantee stopping if Isaac is paused or ROS delivery is unavailable.
    """
    # Parse before importing ROS so --help works without a ROS installation.
    a = arguments()
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    # Initialize an independent ROS context/node; CLI options are not ROS args.
    rclpy.init(args=[])
    node = rclpy.create_node('dissertation_turtlebot4_control')
    publisher = None
    try:
        # Inspection performs discovery only: no velocity publisher is created.
        if a.action == 'inspect':
            # Allow discovery to populate graph information before reporting it.
            deadline = time.monotonic() + a.wait
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.1)
            # Report visible topic types and the selected topic's subscriber QoS.
            # A matching type is a discovery check, not proof of successful motion.
            for topic, types in sorted(node.get_topic_names_and_types()):
                print(f'{topic}: {", ".join(types)}')
            endpoints = node.get_subscriptions_info_by_topic(a.topic)
            print(f'{a.topic}: {len(endpoints)} subscriber(s)')
            for e in endpoints:
                print(f'{e.node_namespace}/{e.node_name}: {e.topic_type}; {e.qos_profile}')
            return 0 if any(e.topic_type == 'geometry_msgs/msg/Twist' for e in endpoints) else 2
        # Create a reliable, volatile publisher with only the newest queued command.
        # Keep only the latest command. A late subscriber should not receive an old movement pulse.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        publisher = node.create_publisher(Twist, a.topic, qos)
        # Wait for a compatible subscriber, bounded by the discovery timeout.
        deadline = time.monotonic() + a.wait
        while rclpy.ok() and publisher.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                print('No compatible subscriber. Check Isaac Play, bridge and ROS domain.')
                return 2
            rclpy.spin_once(node, timeout_sec=.1)
        if not rclpy.ok():
            return 2
        # Twist starts at zero: stop keeps it zero; move fills forward speed and yaw.
        # Other axes remain zero for the differential-drive interface.
        message = Twist()
        if a.action == 'move':
            message.linear.x, message.angular.z = a.linear, a.angular
        print(f'{a.topic}: linear={message.linear.x}, angular={message.angular.z}')
        publish_for(node, publisher, message, a.duration, rclpy)
        return 0
    # Convert an operational Ctrl+C into the conventional interrupted exit status.
    except KeyboardInterrupt:
        return 130
    finally:
        # Best effort: delivery requires a live ROS context and playing Isaac.
        if publisher is not None and rclpy.ok():
            publish_for(node, publisher, Twist(), .5, rclpy)
        # Release the node and ROS context after the best-effort stop window.
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# Run the CLI only when executed directly, returning its status to the shell.
if __name__ == '__main__':
    raise SystemExit(main())
