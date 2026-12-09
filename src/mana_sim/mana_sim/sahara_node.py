"""ROS 2 node: MANA on the SAHARA wheelchair (mana_sim.sahara).

- drive_request (the core) -> sahara/mode: WHEELS is "drive", TRACKS is "stair", sent once the
  chair is reversing against the step on a request decided for reversing (behind) that asks for
  no stop. A request for tracks decided for forward is for SAHARA only the way down after the
  user's yes (sahara.DOWN_REASON); any other is not passed to the mode map. With drive false (the
  default) it sends nothing else to the chair: it neither drives nor stops it.
- With drive true it is also SAHARA's host (sahara.SaharaHost, issue #375): drive_request ->
  sahara/cmd_vel, which sahara_controller must be remapped to follow. With follow_driver true it
  follows cmd_vel from whoever drives, capped by MANA. Without it, it reverses at MANA's speed
  limit, since SAHARA climbs backwards, and says so on cmd_vel, from which the core knows which
  way to look.
- sahara/imu and joint_states -> motion, for the core: the slope the chair is on, without the lean
  of Stair mode. And front/motion and rear/motion, for the two depth nodes: the pitch of the body
  the cameras are fixed to, mirrored for the one looking back.
- rear/ground and rear/obstacle, from the readers that look behind (a second depth_node, and the
  rear camera's classifier) -> ground and obstacle, marked behind, as the core reads them while
  the chair reverses. The rear 3D camera's in Drive mode, and in Stair mode only when its reader
  has Stair settings (rear_stair_settings, sahara.rear_depth_reads); never between the modes.
- scan (the front lidar) -> obstacle, read as the simulated chair's (sensors_node, converters),
  only while the body is level.

All topic names are relative, so a namespace moves them.

Parameters:
  mounts         config/sahara_mounts.yaml (default: the one installed with mana_sim)
  drive          true: drive the chair as MANA's host (default false)
  follow_driver  with drive: follow cmd_vel; false (default): reverse at MANA's speed limit
  rear_stair_settings
                 true: the rear 3D camera's reader reads with Stair mode's settings there
                 (sahara_depth_node, as launch/sahara.launch.py runs it): its reports are passed
                 on in Stair mode too. false (default): they are not, as a plain depth_node
                 would read the leaning camera with Drive mode's height and tilt
  mode_map       true (default): the core's mode requests as SAHARA's modes (ModeMap) on
                 sahara/mode. false: another node sends sahara/mode (sahara_gate's flight in
                 launch/sahara_campus.launch.py) and the host takes the chair's mode from it
"""

import math
import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import NARROW_PASSAGE, Mode
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Float32, String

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
        self.mode_map = self.declare_parameter("mode_map", True).value
        self.rear_stair = self.declare_parameter("rear_stair_settings", False).value
        self.sent_mode = sahara.DRIVE  # what sahara/mode last said, from whichever node
        self.share = 0.0  # of Stair mode, from the rear arm
        self.slope = 0.0
        self.speed = 0.0
        self.tilt: tuple[float, float, float] | None = None  # the body's (pitch, roll, time)
        self.request: tuple[int | None, bool, float, str] | None = None  # mode, stop, when, reason
        self.command: tuple[float, float] = (0.0, 0.0)  # forward speed commanded, when
        self.host = sahara.SaharaHost() if self.declare_parameter("drive", False).value else None
        self.follow_driver = self.declare_parameter("follow_driver", False).value
        self.asked: tuple[float, float] | None = None  # forward, turn from whoever drives
        self.asked_at = 0.0
        self.decided: tuple[int, bool, float, bool, str] | None = None  # the last drive request
        self.decided_at = 0.0
        self.still = False  # DriveRequest.still: with its stop, no turn and no reverse either
        # the front 3D camera's stairs down and drops, where they were read (sahara.edge_m)
        self.camera_x = abs(config["sensors"]["depth_link"]["xyz"][0])
        self.xy, self.yaw = (0.0, 0.0), 0.0
        self.edges: list[tuple[float, float, float]] = []
        self.edge_view = (-math.inf, math.nan)  # the gate's all-round nearest edge: (time, m)

        self.mode_pub = self.create_publisher(String, "sahara/mode", 10)
        self.create_subscription(String, "sahara/mode", self.on_mode, 10)
        self.motion = self.create_publisher(MotionReport, "motion", 10)
        self.front = self.create_publisher(MotionReport, "front/motion", 10)
        self.rear = self.create_publisher(MotionReport, "rear/motion", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)
        self.ground = self.create_publisher(GroundReport, "ground", 10)
        self.create_subscription(GroundReport, "rear/ground", self.on_rear_ground, 10)
        self.create_subscription(GroundReport, "ground", self.on_ground, 10)
        # the front 3D camera reader's ground, when it comes here first: passed on to the core,
        # the drop under it on a flight going down front first as unknown (sahara.descent_drop)
        front_in = self.declare_parameter("front_ground_in", "").value
        self.drop_came = False  # a drop read further off on this flight: drops stay drops
        self.going_down = False  # going down a flight on the tracks (sahara.going_down)
        if front_in:
            self.create_subscription(GroundReport, front_in, self.on_front_ground, 10)
        self.create_subscription(
            Float32,
            "sahara/edge_near",
            lambda m: setattr(self, "edge_view", (self.now(), m.data)),
            10,
        )
        self.create_subscription(ObstacleReport, "rear/obstacle", self.on_rear_obstacle, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        # the game's new start (the gate's flight is reset on the same topic): the host's edge
        # and step memory is about where the chair was (sahara.SaharaHost.new_start)
        self.create_subscription(String, "reset_flight", self.on_reset, 1)
        if self.host is None:  # whoever drives the chair: what is commanded
            self.create_subscription(Twist, "cmd_vel", self.on_command, 10)
        else:
            self.out = self.create_publisher(Twist, "sahara/cmd_vel", 10)
            if self.follow_driver:
                self.create_subscription(Twist, "cmd_vel", self.on_driver, 10)
            else:  # the way the chair is driven, for the core
                self.wish = self.create_publisher(Twist, "cmd_vel", 10)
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
        self.request = (mode, bool(m.stop), self.now(), m.reason)
        self.decided = (int(m.mode), bool(m.stop), float(m.speed_limit), bool(m.behind), m.reason)
        self.decided_at = self.now()
        self.still = bool(m.still)

    def on_reset(self, m: String) -> None:
        if self.host is not None:
            self.host.new_start()
            self.edges = []  # the front 3D camera's edges were read where the chair was
            self.get_logger().info(f"host reset: {m.data}")

    def on_mode(self, m: String) -> None:
        if m.data in (sahara.DRIVE, sahara.STAIR):
            self.sent_mode = m.data

    def chair(self) -> str:
        """The mode SAHARA was told: the mode map's, or with mode_map false what was sent."""
        return self.map.mode if self.mode_map else self.sent_mode

    def on_command(self, m: Twist) -> None:
        self.command = (float(m.linear.x), self.now())

    def on_driver(self, m: Twist) -> None:
        self.asked, self.asked_at = (float(m.linear.x), float(m.angular.z)), self.now()

    def drive(self, now: float) -> None:
        """MANA's request, as the command sahara_controller follows."""
        if not self.follow_driver:
            self.asked, self.asked_at = (-sahara.WHEELS_TOP, 0.0), now
            self.wish.publish(Twist(linear=Vector3(x=-sahara.WHEELS_TOP)))
        forward, turn = self.host.drive(
            self.decided,
            self.decided_at,
            now,
            self.chair(),
            self.share,
            self.asked,
            self.asked_at,
            self.slope if conv.fresh_tilt(self.tilt, now)[0] is not None else math.nan,
            self.speed,
            self.still,
            sahara.edge_clear_m(sahara.edge_m(self.edges, self.xy, now), self.view_edge_m(now)),
        )
        self.out.publish(Twist(linear=Vector3(x=forward), angular=Vector3(z=turn)))
        self.command = (forward, now)

    def on_front_ground(self, m: GroundReport) -> None:
        fresh = conv.fresh_tilt(self.tilt, self.now())[0] is not None
        down = self.host is not None and self.host.down
        slope = self.slope if fresh else math.nan
        self.going_down = sahara.going_down(self.going_down, self.share, slope, down)
        if not self.going_down:
            self.drop_came = False
        elif m.ground == GroundReport.DROP and m.distance_m != 0.0:
            self.drop_came = True
        # the arms on the way at the foot (the chair held still), the body tilting through 0.6
        # rad: the reader, set for Drive mode's height and tilt, read the landing as a curb 0.19
        # m high at 0 m, MANA asked to turn round to climb it, and the chair stood on the landing
        # with its wheels down for good (Gazebo, campus5 flight B, 9 Dec), as rear_depth_reads
        if sahara.arms_moving(self.share) or (
            not self.drop_came
            and sahara.descent_drop(
                m.ground, m.distance_m, m.step_height_m, self.share, self.going_down
            )
        ):
            m.ground, m.trust = GroundReport.UNKNOWN, 0.0
            m.distance_m = m.step_height_m = math.nan
        self.ground.publish(m)

    def view_edge_m(self, now: float) -> float:
        """The gate's all-round nearest edge, NaN when not fresh (FRESH_S)."""
        at, m = self.edge_view
        return float(m) if 0.0 <= now - at <= FRESH_S else math.nan

    def on_odom(self, m: Odometry) -> None:
        self.speed = float(m.twist.twist.linear.x)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.xy = (p.x, p.y)
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def on_ground(self, m: GroundReport) -> None:
        """The front 3D camera's stairs down or drop ahead: kept where it was read, for the turn
        at the edge after the question (SaharaHost.drive's edge_m)."""
        down = m.ground in (GroundReport.STAIRS_DOWN, GroundReport.DROP)
        if m.behind or m.source != GroundReport.DEPTH_CAMERA or not down:
            return
        if not math.isfinite(m.distance_m):
            return
        now = self.now()
        x, y = sahara.edge_point(self.xy, self.yaw, self.camera_x, m.distance_m)
        keep = [e for e in self.edges if 0.0 <= now - e[0] <= sahara.EDGE_KEEP_S]
        self.edges = [*keep[-200:], (now, x, y)]

    def on_joints(self, m: JointState) -> None:
        if "rear_arm_left_joint" in m.name:
            self.share = sahara.climb_share(m.position[list(m.name).index("rear_arm_left_joint")])

    def behind(self, m, to) -> None:
        """A report from a reader that looks behind the chair, passed on as one."""
        if m.source == m.DEPTH_CAMERA and not sahara.rear_depth_reads(self.share, self.rear_stair):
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
        # how long a straight face it lies on: a wall rather than a person (core: static_clear_m)
        r.surface_m = conv.surface_m(
            m.ranges, m.angle_min, m.angle_increment, r.bearing_rad, m.range_min
        )
        self.obstacle.publish(r)

    def tick(self) -> None:
        now = self.now()
        request, stop, reason = None, False, ""
        if self.request is not None and 0.0 <= now - self.request[2] <= FRESH_S:
            request, stop, _at, reason = self.request
        command = self.command[0] if 0.0 <= now - self.command[1] <= FRESH_S else 0.0
        send = None
        if self.mode_map:
            send = self.map.update(now, request, command, self.speed, self.slope, stop, reason)
        if send:
            self.get_logger().info(f"t={now:.2f} sahara/mode {send} (slope {self.slope:.2f} rad)")
            self.mode_pub.publish(String(data=send))
        if self.host is not None:  # after the mode: a change holds the chair from this tick on
            self.drive(now)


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
