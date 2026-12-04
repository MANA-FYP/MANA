"""ROS 2 node: puts MANA between any driver and a robot driven by a Twist (robot_gate.py).

Topics (remap them to the robot's, see launch/robot_gate.launch.py):
  cmd_vel_in      geometry_msgs/Twist, from the driver (keyboard, Nav2, a script)
  drive_request   mana_msgs/DriveRequest, from the core
  cmd_vel_out     geometry_msgs/Twist, to the robot: the driver's command capped by the request,
                  sent every 1/rate_hz s (zero with no fresh request or driver command)
  scan            sensor_msgs/LaserScan (optional): the nearest echo in the robot's path is sent
                  as an obstacle report (source LIDAR), as the simulated chair's sensors_node does
  imu             sensor_msgs/Imu (optional): the pitch and roll as a motion report; the scan is
                  not used while the robot is tilted more than scan_max_tilt_rad
  obstacle, motion  mana_msgs reports for the core

Parameters: top_mps, reverse_mps, watchdog_s (GateLimits), rate_hz (20), device_width_m (0.8),
path_clearance_m (0.05), passage_m (0.25), obstacle_cone_rad (0.6), obstacle_max_m (4.0),
obstacle_trust (0.9), scan_max_tilt_rad (0.17).
"""

import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import NARROW_PASSAGE
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan

from mana_msgs.msg import DriveRequest, MotionReport, ObstacleReport
from mana_sim import converters as conv
from mana_sim.robot_gate import GateLimits, gate


class RobotGate(Node):
    def __init__(self, **kwargs):
        super().__init__("mana_gate", **kwargs)
        p = self.declare_parameter
        d = GateLimits()
        self.lim = GateLimits(
            p("top_mps", d.top_mps).value,
            p("reverse_mps", d.reverse_mps).value,
            p("watchdog_s", d.watchdog_s).value,
        )
        self.path_half_m = p("device_width_m", 0.8).value / 2.0 + p("path_clearance_m", 0.05).value
        self.passage_m = p("passage_m", 0.25).value
        self.cone_rad = p("obstacle_cone_rad", 0.6).value
        self.obstacle_max_m = p("obstacle_max_m", 4.0).value
        self.obstacle_trust = p("obstacle_trust", 0.9).value
        self.scan_max_tilt_rad = p("scan_max_tilt_rad", 0.17).value
        self.driver, self.driver_at = None, 0.0
        self.request, self.request_at = None, 0.0
        self.tilt = None  # (pitch, roll, time) from the IMU
        self.out = self.create_publisher(Twist, "cmd_vel_out", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)
        self.motion = self.create_publisher(MotionReport, "motion", 10)
        self.create_subscription(Twist, "cmd_vel_in", self.on_driver, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(Imu, "imu", self.on_imu, 10)
        self.create_timer(1.0 / p("rate_hz", 20.0).value, self.tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_driver(self, m: Twist) -> None:
        self.driver, self.driver_at = (m.linear.x, m.angular.z), self.now()

    def on_request(self, m: DriveRequest) -> None:
        self.request, self.request_at = (int(m.mode), bool(m.stop), m.speed_limit), self.now()

    def tick(self) -> None:
        now = self.now()
        fwd, turn = gate(self.driver, self.driver_at, self.request, self.request_at, now, self.lim)
        self.out.publish(Twist(linear=Vector3(x=fwd), angular=Vector3(z=turn)))

    def on_imu(self, m: Imu) -> None:
        q = m.orientation
        pitch, roll = conv.tilt(q.x, q.y, q.z, q.w)
        self.tilt = (pitch, roll, self.now())
        r = MotionReport()
        r.header = m.header
        r.trust, r.pitch_rad, r.roll_rad, r.wheel_slip = 1.0, pitch, roll, False
        self.motion.publish(r)

    def on_scan(self, m: LaserScan) -> None:
        pitch, roll = conv.fresh_tilt(self.tilt, self.now())
        if not conv.scan_is_level(pitch, roll, self.scan_max_tilt_rad):
            return
        found = conv.nearest_in_path(
            list(m.ranges),
            m.angle_min,
            m.angle_increment,
            self.cone_rad,
            self.obstacle_max_m,
            m.range_min,
            self.path_half_m,
            self.passage_m,
        )
        if found is None:
            return
        r = ObstacleReport()
        r.header = m.header
        r.trust, r.source = self.obstacle_trust, ObstacleReport.LIDAR
        r.distance_m, r.bearing_rad, passage = found
        r.label = NARROW_PASSAGE if passage else ""
        self.obstacle.publish(r)


def main(args=None):
    rclpy.init(args=args)
    node = RobotGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
