"""ROS 2 node: puts MANA between any driver and a robot driven by a Twist (robot_gate.py).

Topics (remap them to the robot's, see launch/robot_gate.launch.py):
  cmd_vel_in      geometry_msgs/Twist, from the driver (keyboard, Nav2, a script)
  drive_request   mana_msgs/DriveRequest, from the core
  cmd_vel_out     geometry_msgs/Twist, to the robot: the driver's command capped by the request,
                  sent every 1/rate_hz s (zero with no fresh request or driver command); with the
                  all-round view, also with what would bring the footprint within margin_m of
                  something taken out (surround.hold)
  scan            sensor_msgs/LaserScan (optional): the nearest echo in the robot's path is sent
                  as an obstacle report (source LIDAR), as the simulated chair's sensors_node does
  imu             sensor_msgs/Imu (optional): the pitch and roll as a motion report; the scan is
                  not used while the robot is tilted more than scan_max_tilt_rad
  odom            nav_msgs/Odometry (with the all-round view): where the robot is, so that the
                  lidar can tell what moves from what the robot's own motion makes look so
  <surround_prefix>/<name>/depth, .../camera_info   sensor_msgs/Image and CameraInfo of each
                  all-round 3D camera named in surround_cameras
  obstacle, motion  mana_msgs reports for the core: with the all-round view, a SURROUND report
                  each 1/surround_hz s (surround.report: distance from the front, inf when clear)
  gate_note       std_msgs/String: what the gate held back this tick ("" for nothing)

Parameters: top_mps, reverse_mps, watchdog_s (GateLimits), rate_hz (20), device_width_m (0.8),
path_clearance_m (0.05), passage_m (0.25), obstacle_cone_rad (0.6), obstacle_max_m (4.0),
obstacle_trust (0.9), scan_max_tilt_rad (0.17). The all-round view: surround_cameras (names; none:
off), surround_<name>_pose ([x, y, z, yaw, pitch] in the base frame, pitch positive looking
down), surround_<name>_hfov (used until camera info comes), surround_prefix ("/surround"),
lidar_pose ([x, y, z, yaw]), front_m (0.35), rear_m (0.53), surround_hz (10), surround_max_age_s
(0.3), surround_min_valid (0.2: the share of a camera's pixels with a reading), self_boxes (the
robot's parts outside the footprint, 6 numbers a box), and surround.Settings' side_m, beside_m,
person_beside_m (a person-sized thing the lidar has this near a side slows the robot, with or
without the cameras),
margin_m, horizon_s. With cameras named, a SURROUND report goes out only while every one of them
has a fresh frame with readings, and the gate holds the robot still while the view is not full
and fresh (gate_note says why).
"""

import bisect
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import NARROW_PASSAGE, WALKER
from mana_perception.depth import to_metres
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import String

from mana_msgs.msg import DriveRequest, MotionReport, ObstacleReport
from mana_sim import converters as conv
from mana_sim import surround as sr
from mana_sim.robot_gate import GateLimits, gate, held_why


def _stamp(m) -> float:
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def _to_msg(t: float):
    from builtin_interfaces.msg import Time

    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=int((t - sec) * 1e9))


def _boxes(flat) -> tuple:
    """self_boxes: a flat list of 6 numbers a box (x0, x1, y0, y1, z0, z1); [0.0]: none."""
    flat = [float(v) for v in flat]
    return tuple(tuple(flat[i : i + 6]) for i in range(0, len(flat) - len(flat) % 6, 6))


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
        width = p("device_width_m", 0.8).value
        self.path_half_m = width / 2.0 + p("path_clearance_m", 0.05).value
        self.passage_m = p("passage_m", 0.25).value
        self.cone_rad = p("obstacle_cone_rad", 0.6).value
        self.obstacle_max_m = p("obstacle_max_m", 4.0).value
        self.obstacle_trust = p("obstacle_trust", 0.9).value
        self.scan_max_tilt_rad = p("scan_max_tilt_rad", 0.17).value
        self.driver, self.driver_at = None, 0.0
        self.walker_held = None  # the move a walker report holds a stop against (walker_motion)
        self.request, self.request_at = None, 0.0
        self.tilt = None  # (pitch, roll, time) from the IMU
        self.sent = (0.0, 0.0)  # the last command the robot was sent
        self.turn_walker = -math.inf  # when a turn asked last swung the robot into a walker's way
        self.out = self.create_publisher(Twist, "cmd_vel_out", 10)
        self.obstacle = self.create_publisher(ObstacleReport, "obstacle", 10)
        self.motion = self.create_publisher(MotionReport, "motion", 10)
        self.note = self.create_publisher(String, "gate_note", 10)
        self.create_subscription(Twist, "cmd_vel_in", self.on_driver, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_subscription(Imu, "imu", self.on_imu, 10)
        self._surround_setup(width)
        self.create_timer(1.0 / p("rate_hz", 20.0).value, self.tick)

    # ---- the all-round view

    def _surround_setup(self, width: float) -> None:
        p = self.declare_parameter
        names = p("surround_cameras", Parameter.Type.STRING_ARRAY).value or []
        self.surround = bool(names)
        self.fp = sr.Footprint(p("front_m", 0.35).value, p("rear_m", 0.53).value, width / 2.0)
        d = sr.DEFAULTS
        self.sst = sr.Settings(
            side_m=p("side_m", d.side_m).value,
            beside_m=p("beside_m", d.beside_m).value,
            person_beside_m=p("person_beside_m", d.person_beside_m).value,
            margin_m=p("margin_m", d.margin_m).value,
            horizon_s=p("horizon_s", d.horizon_s).value,
            self_boxes=_boxes(p("self_boxes", [0.0]).value),
        )
        self.max_age_s = p("surround_max_age_s", 0.3).value
        lidar = list(p("lidar_pose", [0.0, 0.0, 0.0, 0.0]).value)
        self.lidar_mount = sr.Mount(lidar[0], lidar[1], lidar[2], lidar[3])
        self.cams: dict[str, dict] = {}
        # name: (its own stamp, base-frame points, enough readings to count as a view)
        self.clouds: dict[str, tuple[float, np.ndarray, bool]] = {}
        self.min_valid = p("surround_min_valid", 0.2).value  # share of pixels with a reading
        self.warned: set[str] = set()
        self.view_why = "all-round view: waiting for every camera"

        self.tracker = sr.Tracker()
        self.odom: list[tuple[float, float, float, float]] = []  # (t, x, y, yaw), by time
        self.solid = (-math.inf, np.zeros((0, 2)))  # (time, ground-plane points of solid things)
        self.narrow = (-math.inf, [])  # (time, the lidar's person-sized clusters, base frame)
        # the walkers are followed from the lidar and the odometry, with or without the cameras
        self.create_subscription(Odometry, "odom", self.on_odom, 20)
        if not self.surround:
            return
        prefix = p("surround_prefix", "/surround").value
        for name in names:
            pose = list(p(f"surround_{name}_pose", [0.0, 0.0, 0.0, 0.0, 0.0]).value)
            self.cams[name] = {
                "mount": sr.Mount(*pose[:5]),
                "hfov": p(f"surround_{name}_hfov", 1.75).value,
                "k": None,
            }
            self.create_subscription(
                Image, f"{prefix}/{name}/depth", lambda m, n=name: self.on_depth(n, m), 1
            )
            self.create_subscription(
                CameraInfo, f"{prefix}/{name}/camera_info", lambda m, n=name: self.on_info(n, m), 1
            )
        self.create_timer(1.0 / p("surround_hz", 10.0).value, self.report)

    def on_info(self, name: str, m: CameraInfo) -> None:
        if m.k[0] > 0 and m.k[4] > 0:
            self.cams[name]["k"] = (m.k[0], m.k[4], m.k[2], m.k[5])

    def on_depth(self, name: str, m: Image) -> None:
        cam = self.cams[name]
        # the depth reader's own conversion: row padding, byte order and the encodings it knows
        # (reshaped here, a padded row raised in the callback and ended the node that sends
        # cmd_vel: komail0's review of #371)
        try:
            depth = to_metres(m.encoding, m.height, m.width, m.step, m.data, bool(m.is_bigendian))
        except ValueError:  # data shorter than height x step: a broken frame
            depth = None
        if depth is None:
            if name not in self.warned:
                self.warned.add(name)
                self.get_logger().warning(f"surround {name}: encoding {m.encoding!r} not read")
            return
        k = cam["k"]
        if k is None:  # from the field of view until the camera info comes
            f = (m.width / 2.0) / math.tan(cam["hfov"] / 2.0)
            k = (f, f, (m.width - 1) / 2.0, (m.height - 1) / 2.0)
        ok = np.isfinite(depth) & (depth > 0.0)
        usable = depth.size > 0 and np.count_nonzero(ok) >= self.min_valid * depth.size
        self.clouds[name] = (_stamp(m) or self.now(), sr.points(depth, *k, cam["mount"]), usable)

    def on_odom(self, m: Odometry) -> None:
        q = m.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        t = _stamp(m) or self.now()
        if self.odom and t < self.odom[-1][0]:
            self.odom.clear()  # the clock went back
        self.odom.append((t, m.pose.pose.position.x, m.pose.pose.position.y, yaw))
        del self.odom[:-100]

    def pose_at(self, t: float) -> tuple[float, float, float] | None:
        """The robot's odometry pose at time t, between the two nearest; None when not known."""
        if not self.odom or t < self.odom[0][0] - 0.05 or t > self.odom[-1][0] + 0.1:
            return None
        i = bisect.bisect_left([o[0] for o in self.odom], t)
        if i <= 0 or i >= len(self.odom):
            return self.odom[min(max(i, 0), len(self.odom) - 1)][1:]
        (t0, x0, y0, a0), (t1, x1, y1, a1) = self.odom[i - 1], self.odom[i]
        w = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        da = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
        return x0 + w * (x1 - x0), y0 + w * (y1 - y0), a0 + w * da

    def view(self, now: float) -> tuple[float, list[np.ndarray], str]:
        """(time of the oldest input, the clouds, "") when every all-round camera has a fresh
        frame with readings enough; else (-inf, [], why). The lidar is added when fresh, but never
        stands in for a camera: alone it reported a clear path under a person lying in front
        (komail0's review of #371)."""
        missing = []
        for name in self.cams:
            c = self.clouds.get(name)
            if c is None or not 0.0 <= now - c[0] <= self.max_age_s:
                missing.append(f"{name} not fresh")
            elif not c[2]:
                missing.append(f"{name} has no readings")
        if missing:
            return -math.inf, [], "all-round view: " + ", ".join(missing)
        parts = [self.clouds[n] for n in self.cams]
        lidar = self.clouds.get("lidar")
        if lidar is not None and 0.0 <= now - lidar[0] <= self.max_age_s:
            parts.append(lidar)
        return min(c[0] for c in parts), [c[1] for c in parts], ""

    def report(self) -> None:
        """The SURROUND report for the core, from the full view and the lidar's walkers; none
        without a full view, so that the core holds an obstacle stop."""
        now = self.now()
        at, clouds, why = self.view(now)
        self.view_why = why
        if why:
            self.solid = (-math.inf, np.zeros((0, 2)))
            return
        xy = sr.solid(np.concatenate(clouds), self.fp, self.sst)
        self.solid = (at, xy)
        found = sr.report(xy, self.fp, self.sst)
        if found == sr.NOTHING:
            found = self.narrow_beside(now)
        pose = self.pose_at(now)
        motion = self.walker_motion(now)
        met = False
        if pose is not None and motion is not None:
            if sr.turn_meets_walker(self.tracker.moving(), pose, self.fp, motion[1], self.sst):
                self.turn_walker = now
            ahead = sr.meeting(self.tracker.moving(), pose, self.fp, *motion, self.sst)
            if ahead < found.distance_m or (found.label and ahead <= self.sst.ahead_max_m):
                # a walker coming into the path: never taken for a wall (CloseApproach)
                found = sr.Report(ahead, 0.0, WALKER)
                met = True
        self.walker_held = motion if met else None
        r = ObstacleReport()
        r.header.stamp = _to_msg(at)  # as old as the oldest input
        r.header.frame_id = "base_link"
        r.trust, r.source = self.obstacle_trust, ObstacleReport.SURROUND
        r.distance_m, r.bearing_rad, r.label = found.distance_m, found.bearing_rad, found.label
        self.obstacle.publish(r)

    # ---- the gate

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_driver(self, m: Twist) -> None:
        self.driver, self.driver_at = (m.linear.x, m.angular.z), self.now()

    def on_request(self, m: DriveRequest) -> None:
        self.request, self.request_at = (int(m.mode), bool(m.stop), m.speed_limit), self.now()

    def tick(self) -> None:
        now = self.now()
        args = (self.driver, self.driver_at, self.request, self.request_at, now, self.lim)
        fwd, turn = gate(*args)
        why = "" if fwd or turn else held_why(*args)
        if self.surround:
            at, xy = self.solid
            if 0.0 <= now - at <= self.max_age_s:
                seen = [self.moved(xy, at, now), xy]  # moved by odometry, and as seen
                fwd, turn, why = sr.hold_either(seen, self.fp, fwd, turn, self.sst)
            elif fwd or turn:
                # no full, fresh view: stand still and say why (it was let through unchecked, and
                # a frozen camera took the side protection away unseen: komail0's review of #371)
                fwd, turn, why = 0.0, 0.0, f"held: {self.view_why or 'all-round view not fresh'}"

        if turn and 0.0 <= now - self.turn_walker <= self.max_age_s:
            turn, why = 0.0, why or "turn held: a person coming"  # surround.turn_meets_walker
        self.sent = (fwd, turn)
        self.out.publish(Twist(linear=Vector3(x=fwd), angular=Vector3(z=turn)))
        self.note.publish(String(data=why))

    def moved(self, xy: np.ndarray, at: float, now: float) -> np.ndarray:
        """The view's points as seen from where the robot is now (odometry since the view's
        time); as they are when the odometry does not tell."""
        a, b = self.pose_at(at), self.pose_at(now)
        if a is None or b is None or not len(xy):
            return xy
        c0, s0 = math.cos(a[2]), math.sin(a[2])
        wx, wy = a[0] + c0 * xy[:, 0] - s0 * xy[:, 1], a[1] + s0 * xy[:, 0] + c0 * xy[:, 1]
        c1, s1 = math.cos(b[2]), math.sin(b[2])
        dx, dy = wx - b[0], wy - b[1]
        return np.stack([c1 * dx + s1 * dy, -s1 * dx + c1 * dy], 1)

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
        self.track(m)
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
        label = ""
        if not self.surround:
            found = self.walker_ahead(_stamp(m) or self.now(), found)
            if found is None and (side := self.narrow_beside(self.now())) != sr.NOTHING:
                # from the front to the lidar's distance, as the core reads a lidar report
                ahead = side.distance_m + max(0.0, self.fp.front_m - self.lidar_mount.x)
                found, label = (ahead, side.bearing_rad, False), side.label
        if found is None:
            return
        r = ObstacleReport()
        r.header = m.header
        r.trust, r.source = self.obstacle_trust, ObstacleReport.LIDAR
        r.distance_m, r.bearing_rad, passage = found
        r.label = label or (NARROW_PASSAGE if passage else "")
        self.obstacle.publish(r)

    def narrow_beside(self, now: float) -> sr.Report:
        """A person-sized thing the lidar has close beside the robot (surround.beside_narrow),
        from a fresh scan; NOTHING otherwise. Only ever a slow-down, with or without the view."""
        at, clusters = self.narrow
        if not 0.0 <= now - at <= self.max_age_s:
            return sr.NOTHING
        return sr.beside_narrow(clusters, self.fp, self.sst)

    def walker_ahead(self, t: float, found):
        """Without the all-round view, the lidar's report also tells of a walker coming into the
        robot's path (surround.meeting, at the driver's asked speed), as from the lidar: on the
        SAHARA chair a walker crossing its way at 1.3 m/s was in no report till 0.7 m from its
        centre, and then the 3D camera read them as "Drop ahead" (Gazebo, campus5 plaza, 5 Dec).
        A turn that swings the robot into a walker's way is held, as with the view (tick)."""
        pose = self.pose_at(t)
        now = self.now()
        motion = self.walker_motion(now)
        self.walker_held = None
        if pose is None or motion is None:
            return found
        walkers = self.tracker.moving()
        if sr.turn_meets_walker(walkers, pose, self.fp, motion[1], self.sst):
            self.turn_walker = now
        ahead = sr.meeting(walkers, pose, self.fp, *motion, self.sst)
        if not math.isfinite(ahead):
            return found
        ahead += max(0.0, self.fp.front_m - self.lidar_mount.x)  # from the front to the lidar's
        if found is None or ahead < found[0]:
            self.walker_held = motion
            return ahead, 0.0, False
        return found

    def walker_motion(self, now: float) -> tuple[float, float] | None:
        """The move walkers are checked against: the driver's asked move (surround.walker_check),
        or, while the driver stands with a walker report already holding the stop, the move it
        holds against, until the walker no longer meets it. Let go of the stick, the stop was
        released, and the next push went out as one tick of 0.5 m/s towards the walker before the
        stop came back (komail0's review of #371). A robot that stands with no walker stop held
        is still not stopped for people walking by."""
        fresh = self.driver is not None and 0.0 <= now - self.driver_at <= self.lim.watchdog_s
        asked = sr.walker_check(self.driver if fresh else (0.0, 0.0))
        return asked if asked is not None else self.walker_held

    def track(self, m: LaserScan) -> None:
        """The scan into the all-round view (as points) and the walker tracker (in the odometry
        frame, at the scan's own time)."""
        pts = sr.scan_points(
            m.ranges,
            m.angle_min,
            m.angle_increment,
            self.lidar_mount,
            m.range_min,
            min(m.range_max, self.obstacle_max_m),
        )
        self.clouds["lidar"] = (_stamp(m) or self.now(), pts, True)
        t = _stamp(m) or self.now()
        ranges = np.hypot(pts[:, 0] - self.lidar_mount.x, pts[:, 1] - self.lidar_mount.y)
        beams = sr.scan_beams(m.ranges, m.range_min, min(m.range_max, self.obstacle_max_m))
        self.narrow = (t, self.tracker.clusters(pts[:, :2], ranges, beams))
        pose = self.pose_at(t)
        if pose is None:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        world = np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], 1)
        self.tracker.update(t, world, ranges, beams)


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
