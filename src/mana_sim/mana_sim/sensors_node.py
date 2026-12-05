"""ROS 2 node: the simulated sensors, as the frames and the reports the rest of MANA reads.

- Transforms: map > odom (identity), odom > base_link (from the ground truth of the simulation) and
  base_link > each sensor frame (frames.SENSORS). Also publishes `odom` (nav_msgs/Odometry). With
  `odom_from: wheels` odom > base_link comes from the wheels and the gyro instead, and drifts as on
  a real chair; map > odom is then left to a localiser (slam_toolbox, #43).
- `motion` from the IMU orientation and the wheel encoders (slip is only judged in wheels mode:
  the speed of the wheels against the chair's speed, and their turn against the gyro).
- `obstacle` from the nearest echo of the lidar in the chair's own path (its width and a
  clearance each side, not the wall beside a doorway); an echo just beside that is sent as a
  "narrow passage", which only slows the chair. Only while the chair is level
  within `scan_max_tilt_rad` (0.17, about 10 degrees: steeper than the ramps it drives on wheels);
  pitched more, as on stairs, the scan plane runs into the ground and nothing is sent.
  With the rear lidar (`scan_rear`) the two see all round the chair (allround.py): a person walking
  at it is followed, and one about to meet it, in front, beside or behind, is sent as an obstacle
  as far off as the chair goes before they meet; with a driver (`cmd_vel`), so is what a turn or a
  reverse asked for would meet. Beside or behind, the label (beside, behind) has the core hold the
  turn and the reverse too. Two reports per scan, what is ahead and what is beside or behind (the
  core keeps them apart; the second is sent at an infinite distance when there is nothing). From
  the front scans, or from the rear ones while the front lidar is silent; a reverse or a turn asked
  while the rear lidar is silent is held.
  (`position` is made by mana_position's position_node from `gps/fix`, and `link` by
  mana_connectivity's link_node from the heartbeats of fault_node.)
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from mana_core.decision import BESIDE
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from mana_msgs.msg import DriveRequest, MotionReport, ObstacleReport
from mana_sim import allround
from mana_sim import converters as conv
from mana_sim.frames import BASE, MAP, ODOM, SENSORS, quaternion
from mana_sim.host import SWITCH_S, TOP_SPEED, TRACKS, WATCHDOG_S, WHEELS

SCAN_FRESH_S = 0.25  # a lidar whose last scan is older than this is silent (they come at 10 Hz)

GROUND_TRUTH = "/model/mana_chair/ground_truth"


class SensorsNode(Node):
    def __init__(self) -> None:
        super().__init__("sensors_node")
        p = self.declare_parameter
        # wide enough to hold the path band up to the tracks' tip: atan(0.45 / 0.7) = 0.57 rad
        self.cone_rad = p("obstacle_cone_rad", 0.6).value
        self.obstacle_max_m = p("obstacle_max_m", 4.0).value
        # the corridor the chair sweeps: its width (as depth_node's device_width_m in
        # world.launch) and a clearance each side. An echo beside it is a wall by a doorway, not an
        # obstacle: within passage_m of it the chair slows down, further out it is ignored
        self.path_half_m = p("device_width_m", 0.8).value / 2.0 + p("path_clearance_m", 0.05).value
        self.passage_m = p("passage_m", 0.25).value
        self.obstacle_trust = p("obstacle_trust", 0.9).value
        self.scan_max_tilt_rad = p("scan_max_tilt_rad", 0.17).value
        self.tilt: tuple[float, float, float] | None = None  # (pitch, roll, time) from the IMU
        # odom from the simulation's ground truth (exact), or from the wheels and the gyro
        # (drifts, as on a real chair: what a lidar localisation must correct, #43)
        self.odom_from = p("odom_from", "ground_truth").value
        if self.odom_from not in ("ground_truth", "wheels"):
            raise ValueError(f"odom_from is ground_truth or wheels, not {self.odom_from!r}")
        # wheel slip injected into the wheel odometry (a check for odom_check): from this
        # simulation time the wheels read wheel_gain times the speed the chair really has
        self.wheel_gain = p("wheel_gain", 1.0).value
        self.wheel_gain_from_s = p("wheel_gain_from_s", 0.0).value
        self.pose = (0.0, 0.0, 0.0)  # x, y, yaw of the dead reckoning
        self.imu_t: float | None = None

        self.mode = WHEELS
        self.limit = 0.0  # the last speed limit that was not a stop: how fast it drives on
        self.stopped = False  # the last request was a stop: a driver's forward is not driven
        self.asked: tuple[float, float, float] | None = None  # a driver's (forward, turn, time)
        self.front: tuple[float, allround.Returns, tuple | None] | None = None  # time, seen, band
        self.rear: tuple[float, allround.Returns] | None = None
        self.wheels_up_until = -math.inf  # the wheels are lifted into the lidars' plane till then
        self.where = (0.0, 0.0, 0.0)  # x, y, yaw in odom, for following what moves
        self.tracker = allround.Tracker()
        self.left_rad_s: list[float] = []
        self.right_rad_s: list[float] = []
        self.speed_mps = 0.0

        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.send_static()

        self.odom = self.create_publisher(Odometry, "odom", 10)
        self.motion = self.create_publisher(MotionReport, "motion", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)

        self.create_subscription(Odometry, GROUND_TRUTH, self.on_ground_truth, 10)
        self.create_subscription(Imu, "imu", self.on_imu, 10)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(LaserScan, "scan_rear", self.on_scan_rear, 10)
        self.create_subscription(Twist, "cmd_vel", self.on_driver, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)

    def send_static(self) -> None:
        now = self.get_clock().now().to_msg()
        out = [self.transform(now, BASE, name, pose) for name, pose in SENSORS.items()]
        if self.odom_from == "ground_truth":  # exact odom: the map is odom
            out.append(self.transform(now, MAP, ODOM, (0.0,) * 6))  # else a localiser gives it
        self.static_tf.sendTransform(out)

    @staticmethod
    def transform(stamp, parent: str, child: str, pose) -> TransformStamped:
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = pose[:3]
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = quaternion(*pose[3:])
        return t

    def on_request(self, m: DriveRequest) -> None:
        if int(m.mode) == TRACKS:
            self.wheels_up_until = math.inf
        elif self.mode == TRACKS:  # the wheels come down over the slides' switch time
            self.wheels_up_until = self.now() + SWITCH_S
        self.mode = int(m.mode)
        self.stopped = bool(m.stop)
        if not m.stop:
            self.limit = float(m.speed_limit)

    def on_driver(self, m: Twist) -> None:
        self.asked = (float(m.linear.x), float(m.angular.z), self.now())

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def returns(self, m: LaserScan, frame: str) -> allround.Returns:
        return allround.points(
            m.ranges,
            m.angle_min,
            m.angle_increment,
            m.range_min,
            m.range_max,
            frame,
            self.now() < self.wheels_up_until,
        )

    def level(self) -> bool:
        pitch, roll = conv.fresh_tilt(self.tilt, self.now())
        return conv.scan_is_level(pitch, roll, self.scan_max_tilt_rad)

    def fresh(self, scan) -> bool:
        return scan is not None and 0.0 <= self.now() - scan[0] <= SCAN_FRESH_S

    def on_scan_rear(self, m: LaserScan) -> None:
        if not self.level():
            return
        self.rear = (self.now(), self.returns(m, "lidar_rear_link"))
        if not self.fresh(self.front):  # the front lidar is silent: report from this one
            self.decide(m.header.stamp)

    def on_ground_truth(self, m: Odometry) -> None:
        self.speed_mps = m.twist.twist.linear.x
        if self.odom_from != "ground_truth":
            return
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.where = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = m.header.stamp, ODOM, BASE
        t.transform.translation.x = m.pose.pose.position.x
        t.transform.translation.y = m.pose.pose.position.y
        t.transform.translation.z = m.pose.pose.position.z
        t.transform.rotation = m.pose.pose.orientation
        self.tf.sendTransform(t)
        m.header.frame_id, m.child_frame_id = ODOM, BASE
        self.odom.publish(m)

    def on_joints(self, m: JointState) -> None:
        self.left_rad_s, self.right_rad_s = conv.wheel_sides(list(m.name), list(m.velocity))

    def on_imu(self, m: Imu) -> None:
        q = m.orientation
        pitch, roll = conv.tilt(q.x, q.y, q.z, q.w)
        self.tilt = (pitch, roll, self.get_clock().now().nanoseconds / 1e9)
        if self.odom_from == "wheels":
            self.dead_reckon(m)
        wheels = self.left_rad_s + self.right_rad_s
        slip = self.mode == WHEELS and (
            conv.wheel_slip(wheels, self.speed_mps)
            or conv.turn_slip(self.left_rad_s, self.right_rad_s, m.angular_velocity.z)
        )
        r = MotionReport()
        r.header.stamp, r.header.frame_id = m.header.stamp, BASE
        r.trust, r.pitch_rad, r.roll_rad, r.wheel_slip = 1.0, pitch, roll, slip
        self.motion.publish(r)

    def dead_reckon(self, m: Imu) -> None:
        """odom and odom > base_link from the wheels' speed and the gyro's turn rate."""
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        dt, self.imu_t = (0.0 if self.imu_t is None else t - self.imu_t), t
        wheels = self.left_rad_s + self.right_rad_s
        speed = sum(wheels) / len(wheels) * conv.WHEEL_RADIUS_M if wheels else 0.0
        if t >= self.wheel_gain_from_s:
            speed *= self.wheel_gain
        if 0 < dt < 0.5:
            self.pose = conv.dead_reckon(*self.pose, speed, m.angular_velocity.z, dt)
        x, y, yaw = self.where = self.pose
        tf = self.transform(m.header.stamp, ODOM, BASE, (x, y, 0.0, 0.0, 0.0, yaw))
        self.tf.sendTransform(tf)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = m.header.stamp, ODOM, BASE
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation = tf.transform.rotation
        o.twist.twist.linear.x, o.twist.twist.angular.z = speed, m.angular_velocity.z
        o.twist.covariance = conv.WHEEL_TWIST_COVARIANCE  # an EKF needs to know it is not exact
        self.odom.publish(o)

    def on_scan(self, m: LaserScan) -> None:
        if not self.level():
            return
        band = conv.nearest_in_path(
            list(m.ranges),
            m.angle_min,
            m.angle_increment,
            self.cone_rad,
            self.obstacle_max_m,
            m.range_min,
            self.path_half_m,
            self.passage_m,
        )
        self.front = (self.now(), self.returns(m, "lidar_link"), band)
        self.decide(m.header.stamp)

    def decide(self, stamp) -> None:
        """The two reports from both lidars' latest fresh scans, the walkers followed in odom."""
        parts = [scan[1] for scan in (self.front, self.rear) if self.fresh(scan)]
        band = self.front[2] if self.fresh(self.front) else None
        x, y, yaw = self.where
        c, s = math.cos(yaw), math.sin(yaw)
        found = [
            (x + c * cx - s * cy, y + s * cx + c * cy, radius)
            for seen in parts
            for cx, cy, radius in self.tracker.clusters(seen)
        ]
        self.tracker.update(self.now(), found)
        forward, turn, driven = self.motion_asked()
        rear_seen = self.fresh(self.rear)
        if driven and not rear_seen and (forward < 0.0 or turn != 0.0):
            self.get_logger().warning(
                "no fresh scan from the rear lidar: the reverse and the turn are held",
                throttle_duration_sec=5.0,
            )
        xy = np.concatenate([seen.xy for seen in parts]) if parts else np.zeros((0, 2))
        ahead, still = allround.report(
            band, xy, self.tracker.walkers(), self.where, forward, turn, driven, rear_seen
        )
        if ahead is not None:
            self.send(stamp, *ahead)
        if still is None:  # nothing beside or behind: said, so that a held stop lets go at once
            self.send(stamp, math.inf, 0.0, BESIDE)
        else:
            self.send(stamp, still[0], 0.0, still[1])

    def send(self, stamp, distance_m: float, bearing_rad: float, label: str) -> None:
        r = ObstacleReport()
        r.header.stamp, r.header.frame_id = stamp, "lidar_link"
        r.trust, r.source = self.obstacle_trust, ObstacleReport.LIDAR
        r.distance_m, r.bearing_rad, r.label = distance_m, bearing_rad, label
        self.obstacle.publish(r)

    def motion_asked(self) -> tuple[float, float, bool]:
        """(forward m/s, turn rad/s, driven): a driver's command while it is fresh, forward no
        faster than the last speed limit lets the host go; without one, straight on at that
        limit, as the host drives."""
        top = self.limit * TOP_SPEED
        if self.asked is not None and 0.0 <= self.now() - self.asked[2] <= WATCHDOG_S:
            # stopped, the host drives no forward: the arc swept is the turn and the reverse
            return min(self.asked[0], 0.0 if self.stopped else top), self.asked[1], True
        return top, 0.0, False


def main() -> None:
    rclpy.init()
    node = SensorsNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
