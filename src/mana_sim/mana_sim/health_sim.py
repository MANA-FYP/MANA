"""ROS 2 node: a simulated battery and drive health for the decision core.

    ros2 run mana_sim health_sim --ros-args -p drain_per_min:=0.05 -p start:=1.0
    ros2 param set /health_sim actuator_fault true

Publishes mana_msgs/HealthReport on `health` once a second. The battery drains at drain_per_min
(a share of full charge per minute, 0 for none); the three flags are parameters, so a fault can be
injected while it runs.
"""

import rclpy
from rclpy.node import Node

from mana_msgs.msg import HealthReport


class HealthSim(Node):
    def __init__(self) -> None:
        super().__init__("health_sim")
        self.battery = self.declare_parameter("start", 1.0).value
        self.drain = self.declare_parameter("drain_per_min", 0.0).value
        for flag in ("actuator_fault", "motor_hot", "overcurrent"):
            self.declare_parameter(flag, False)
        self.pub = self.create_publisher(HealthReport, "health", 10)
        self.create_timer(1.0, self.tick)

    def tick(self) -> None:
        self.battery = max(0.0, self.battery - self.drain / 60.0)
        flags = {
            f: self.get_parameter(f).value for f in ("actuator_fault", "motor_hot", "overcurrent")
        }
        msg = HealthReport(trust=1.0, battery=float(self.battery), battery_known=True, **flags)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = HealthSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
