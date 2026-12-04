"""Lets the test host drive the chair spawned from the URDF (chair_control.launch.py mana:=true).

host_node asks the SDF chair through Gazebo topics: a Twist for the wheels and a position for each
slide. The URDF chair takes the wheels as a TwistStamped on the diff drive controller and the
slides as one MultiDOFCommand on the PID. This node only converts the two; the tracks' Twist and
everything else stay as they are.
"""

import rclpy
from control_msgs.msg import MultiDOFCommand
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64

CHAIR = "/model/mana_chair"
SLIDES = ("wheel_lift", "track_lift_left", "track_lift_right")
TICK_S = 0.05


def lift_command(positions: dict[str, float]) -> MultiDOFCommand:
    """The PID's reference for the slides asked for so far (the others are left where they are)."""
    m = MultiDOFCommand()
    m.dof_names = [n for n in SLIDES if n in positions]
    m.values = [positions[n] for n in m.dof_names]
    return m


class Adapter(Node):
    def __init__(self):
        super().__init__("chair_control_adapter")
        self.slides: dict[str, float] = {}
        self.drive = self.create_publisher(TwistStamped, "/diff_drive_controller/cmd_vel", 10)
        self.lift = self.create_publisher(MultiDOFCommand, "/lift_pid/reference", 10)
        self.create_subscription(Twist, f"{CHAIR}/wheels_cmd_vel", self.on_wheels, 10)
        for name in SLIDES:
            self.create_subscription(
                Float64, f"{CHAIR}/joint/{name}/cmd_pos", lambda m, n=name: self.on_slide(n, m), 10
            )
        self.create_timer(TICK_S, self.send_lift)

    def on_wheels(self, m: Twist) -> None:
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        out.twist = m
        self.drive.publish(out)

    def on_slide(self, name: str, m: Float64) -> None:
        self.slides[name] = float(m.data)

    def send_lift(self) -> None:
        if self.slides:
            self.lift.publish(lift_command(self.slides))


def main(args=None):
    rclpy.init(args=args)
    node = Adapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
