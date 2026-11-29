"""Is the position to be trusted? Two odometry sources side by side (mana_sim.odom_logic).

    ros2 run mana_sim odom_check --ros-args -p use_sim_time:=true \
        -p odom_a:=/odometry/global -p odom_b:=/kiss/odometry -p csv:=trace.csv

Publishes position_trusted (Bool: False while the two sources' motions over the last window_s
seconds are more than limit_m apart) and odom_disagreement (Float64, metres). With a scan topic it
also publishes lidar_degenerate (Bool: the scan does not fix the chair along one direction, as in
a long corridor), and with a ground-truth topic the csv holds each source's own error over the
window. Rename the topics with remaps to run several checks side by side.
"""

import csv
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float64

from mana_sim.odom_logic import OdomCheck, body_delta, delta_gap, localisability

COLUMNS = ["t", "gap_m", "gap_yaw_rad", "trusted", "err_a_m", "err_b_m", "degenerate", "weak"]


def pose_of(m: Odometry) -> tuple[float, float, float]:
    q, p = m.pose.pose.orientation, m.pose.pose.position
    return p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class OdomCheckNode(Node):
    def __init__(self) -> None:
        super().__init__("odom_check")
        p = self.declare_parameter
        topics = {"a": p("odom_a", "odom").value, "b": p("odom_b", "kiss/odometry").value}
        topics["gt"] = p("ground_truth", "").value  # "" or "none": no error columns
        scan = p("scan", "scan").value
        self.check = OdomCheck(
            p("window_s", 10.0).value, p("limit_m", 0.3).value, p("min_span_s", 1.0).value
        )
        self.latest: dict[str, tuple | None] = {"a": None, "b": None, "gt": None}
        self.window: list[tuple[float, dict]] = []  # the poses over the same window, with truth
        self.degenerate, self.weak = False, math.nan
        for key, topic in topics.items():
            if topic and topic != "none":
                self.create_subscription(
                    Odometry, topic, lambda m, k=key: self.latest.update({k: pose_of(m)}), 10
                )
        if scan and scan != "none":
            self.create_subscription(LaserScan, scan, self.on_scan, 5)
        self.trusted = self.create_publisher(Bool, "position_trusted", 10)
        self.gap = self.create_publisher(Float64, "odom_disagreement", 10)
        self.lidar_degenerate = self.create_publisher(Bool, "lidar_degenerate", 10)
        path = p("csv", "").value
        self.file = open(path, "w", newline="") if path else None  # noqa: SIM115
        self.log = csv.writer(self.file) if self.file else None
        if self.log:
            self.log.writerow(COLUMNS)
        self.create_timer(0.1, self.tick)

    def on_scan(self, m: LaserScan) -> None:
        loc = localisability(m)
        self.degenerate, self.weak = loc.degenerate, loc.weak
        self.lidar_degenerate.publish(Bool(data=loc.degenerate))

    def errors(self, t: float) -> tuple[float, float]:
        """Each source's motion over the window against the ground truth's, in metres."""
        poses = {k: self.latest[k] for k in ("a", "b", "gt")}
        if poses["gt"] is None:
            return math.nan, math.nan
        self.window.append((t, poses))
        while t - self.window[0][0] > self.check.window_s:
            self.window.pop(0)
        t0, p0 = self.window[0]
        if t - t0 < self.check.min_span_s or any(v is None for v in p0.values()):
            return math.nan, math.nan
        move = {k: body_delta(p0[k], poses[k]) for k in poses}
        return delta_gap(move["a"], move["gt"])[0], delta_gap(move["b"], move["gt"])[0]

    def tick(self) -> None:
        a, b = self.latest["a"], self.latest["b"]
        if a is None or b is None:
            return
        t = self.get_clock().now().nanoseconds / 1e9
        v = self.check.update(t, a, b)
        self.trusted.publish(Bool(data=v.trusted))
        self.gap.publish(Float64(data=v.gap_m))
        if self.log:
            err_a, err_b = self.errors(t)
            self.log.writerow(
                [round(x, 3) for x in (t, v.gap_m, v.gap_yaw_rad)]
                + [int(v.trusted), round(err_a, 3), round(err_b, 3)]
                + [int(self.degenerate), round(self.weak, 3)]
            )
            self.file.flush()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OdomCheckNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.file:
            node.file.close()
        node.destroy_node()
