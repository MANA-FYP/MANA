"""ROS 2 node: MANA on the SAHARA wheelchair (mana_sim.sahara).

- drive_request (the core) -> sahara/mode: WHEELS is "drive", TRACKS is "stair", sent once the
  chair is reversing against the step on a request decided for reversing (behind) that asks for
  no stop. A request for tracks decided for forward is for SAHARA only the way down after the
  user's yes (sahara.DOWN_REASON); any other is not passed to the mode map. It sends nothing else
  to the chair: it neither drives nor stops it.
- sahara/imu and joint_states -> motion, for the core: the slope the chair is on, without the lean
  of Stair mode. And front/motion and rear/motion, for the two depth nodes: the pitch of the body
  the cameras are fixed to, mirrored for the one looking back.
- rear/ground and rear/obstacle, from the readers that look behind (a second depth_node, and the
  rear camera's classifier) -> ground and obstacle, marked behind, as the core reads them while
  the chair reverses. The rear 3D camera's only in Drive mode (sahara.rear_depth_reads).
- scan (the front lidar) -> obstacle, read as the simulated chair's (sensors_node, converters),
  only while the body is level.

All topic names are relative, so a namespace moves them.

Parameters:
  mounts  config/sahara_mounts.yaml (default: the one installed with mana_sim)
"""

import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from mana_core.decision import NARROW_PASSAGE, Mode
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import String

from mana_msgs.msg import DriveRequest, GroundReport, MotionReport, ObstacleReport
from mana_sim import converters as conv
from mana_sim import sahara

FRESH_S = 0.5  # a drive request or a command older than this is not acted on


class SaharaNode(Node):
    def __init__(self, **kwargs):
        super().__init__("mana_sahara", **kwargs)
        default = os.path.join(
            get_package_share_directory("mana_sim"), "config", "sahara_mounts.yaml"
        )
        config = sahara.load(self.declare_parameter("mounts", default).value)
        chair = config["chair"]
        self.lean = chair["stair_lean_rad"]
        self.lidar_half_m = chair["width_m"] / 2.0 + 0.05  # as sensors_node: a clearance each side
        self.map = sahara.ModeMap()
        self.share = 0.0  # of Stair mode, from the rear arm
        self.slope = 0.0
        self.speed = 0.0
        self.tilt: tuple[float, float, float] | None = None  # the body's (pitch, roll, time)
        self.request: tuple[int | None, bool, float] | None = None  # mode, stop, when
        self.command: tuple[float, float] = (0.0, 0.0)  # forward speed commanded, when

        self.mode_pub = self.create_publisher(String, "sahara/mode", 10)
        self.motion = self.create_publisher(MotionReport, "motion", 10)
        self.front = self.create_publisher(MotionReport, "front/motion", 10)
        self.rear = self.create_publisher(MotionReport, "rear/motion", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)
        self.ground = self.create_publisher(GroundReport, "ground", 10)
        self.create_subscription(GroundReport, "rear/ground", self.on_rear_ground, 10)
        self.create_subscription(ObstacleReport, "rear/obstacle", self.on_rear_obstacle, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(Twist, "cmd_vel", self.on_command, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.create_subscription(Imu, "sahara/imu", self.on_imu, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_timer(0.05, self.tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_request(self, m: DriveRequest) -> None:
        mode = int(m.mode)
        # SAHARA climbs backwards: a request for tracks decided for forward is not one to change
        # for, but for the way down after the user's yes, which is taken forward
        if mode == Mode.TRACKS and not m.behind and m.reason != sahara.DOWN_REASON:
            mode = None
        self.request = (mode, bool(m.stop), self.now())

    def on_command(self, m: Twist) -> None:
        self.command = (float(m.linear.x), self.now())

    def on_odom(self, m: Odometry) -> None:
        self.speed = float(m.twist.twist.linear.x)

    def on_joints(self, m: JointState) -> None:
        if "rear_arm_left_joint" in m.name:
            self.share = sahara.climb_share(m.position[list(m.name).index("rear_arm_left_joint")])

    def behind(self, m, to) -> None:
        """A report from a reader that looks behind the chair, passed on as one."""
        if m.source == m.DEPTH_CAMERA and not sahara.rear_depth_reads(self.share):
            return
        m.behind = True
        to.publish(m)

    def on_rear_ground(self, m: GroundReport) -> None:
        self.behind(m, self.ground)

    def on_rear_obstacle(self, m: ObstacleReport) -> None:
        self.behind(m, self.obstacle)

    def on_imu(self, m: Imu) -> None:
        q = m.orientation
        pitch, roll = conv.tilt(q.x, q.y, q.z, q.w)
        self.tilt = (pitch, roll, self.now())
        self.slope = sahara.ground_pitch(pitch, self.share, self.lean)
        slope_trust = 0.0 if sahara.arms_moving(self.share) else 1.0
        for pub, trust, p, r in (
            (self.motion, slope_trust, self.slope, roll),
            (self.front, 1.0, pitch, roll),
            (self.rear, 1.0, -pitch, -roll),
        ):
            out = MotionReport(trust=trust, pitch_rad=p, roll_rad=r)
            out.header.stamp, out.header.frame_id = m.header.stamp, "base_link"
            pub.publish(out)

    def on_scan(self, m: LaserScan) -> None:
        if not conv.scan_is_level(*conv.fresh_tilt(self.tilt, self.now()), 0.17):
            return
        found = conv.nearest_in_path(
            list(m.ranges),
            m.angle_min,
            m.angle_increment,
            0.6,
            4.0,
            m.range_min,
            self.lidar_half_m,
            0.25,
        )
        if found is None:
            return
        r = ObstacleReport(trust=0.9, source=ObstacleReport.LIDAR)
        r.header = m.header
        r.distance_m, r.bearing_rad, passage = found
        r.label = NARROW_PASSAGE if passage else ""
        self.obstacle.publish(r)

    def tick(self) -> None:
        now = self.now()
        request, stop = None, False
        if self.request is not None and 0.0 <= now - self.request[2] <= FRESH_S:
            request, stop = self.request[:2]
        command = self.command[0] if 0.0 <= now - self.command[1] <= FRESH_S else 0.0
        send = self.map.update(now, request, command, self.speed, self.slope, stop)
        if send:
            self.get_logger().info(f"t={now:.2f} sahara/mode {send} (slope {self.slope:.2f} rad)")
            self.mode_pub.publish(String(data=send))


def main(args=None):
    rclpy.init(args=args)
    node = SaharaNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
