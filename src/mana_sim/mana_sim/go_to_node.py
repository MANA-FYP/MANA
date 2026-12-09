"""ROS 2 node: go_to. "room 305" in, the chair there, across floors, every command through MANA.

    ros2 launch mana_sim multifloor.launch.py level:=0 x:=20.5 y:=10.0 yaw:=1.571
    ros2 run mana_sim go_to room 305            # or the page on http://localhost:8095

It carries mana_sim.go_to.GoTo out on the real topics (launch/multifloor.launch.py starts it with
Nav2, a map server and AMCL):

- a place on this level is a Nav2 NavigateToPose goal. Nav2's cmd_vel is remapped to the gate's
  input (cmd_topic), so MANA caps or stops it like any driver's;
- the chair's own short moves (into the lift, on a landing, a flight) are Twists on the same
  topic: nothing here publishes to the chair's own command;
- on arrival on another level the map server is given that level's map (load_map), AMCL the
  chair's place on it (initialpose) and the costmaps are cleared;
- the lift is called on its Gazebo topic (bridged, std_msgs/Int32); its door and doorway are
  read from the lidar (mana_sim.scan_checks);
- tracks, wheels and the yes before stairs down go to MANA as mana_msgs/UserCommand; what go_to
  says goes out as mana_msgs/UserMessage on user_message, beside MANA's own lines.

Topics: go_to (std_msgs/String in: a place, "cancel", "yes", "no"; "<place> by stairs" or
"by lift" to choose; "point <level> <x> <y>": a point on that level's map; "here <level> <x> <y>
<yaw>": the chair was moved there, as a game's start point does), go_to/status
(std_msgs/String out, JSON, latched), and the page's /api/status, /api/places, /api/go on
web_port (0: no page; 127.0.0.1 only; /api/go takes JSON from the page's own origin only,
go_to.post_allowed).

Parameters: graph_dir (destinations.yaml, floor_graph.yaml and the level maps), level, x, y, yaw
(where the chair starts), use ("lift,stairs"), auto_yes, the topics
(cmd_topic, odom_topic, scan_topic, imu_topic, status_topic, flight_topic, plan_topic: Nav2's
plan, for the turn round what MANA holds the chair before), the frames
(map_frame, base_frame), the chair's sizes (front_m, rear_m, pivot_m), where MANA's obstacles are
measured from along it (depth_x_m, camera_x_m, lidar_x_m) and gate_flights (false:
go_to does a flight up itself, asking MANA for the tracks; true: MANA's gate takes it).
"""

import json
import math
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearCostmapAroundRobot, ClearEntireCostmap, LoadMap
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as NavPath
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan, PointCloud2, PointField
from std_msgs.msg import Int32, String
from tf2_ros import Buffer, TransformListener

from mana_msgs.msg import DriveRequest, ObstacleReport, UserCommand, UserMessage
from mana_sim import scan_checks
from mana_sim.floor_graph import FloorGraph
from mana_sim.go_to import TICK_S, GoTo, Mana, Profile, Robot, post_allowed

COMMANDS = {
    "tracks": UserCommand.TRACKS,
    "wheels": UserCommand.WHEELS,
    "automatic": UserCommand.AUTOMATIC,
    "yes": UserCommand.YES,
    "no": UserCommand.NO,
    "slower": UserCommand.SLOW_DOWN,
    "faster": UserCommand.SPEED_UP,
}
FRESH_S = 1.0  # a scan, a drive request or an odometry older than this is not used
CLOUD_REACH_M = 4.0  # MANA's obstacles nearer than this go to Nav2 (mana_cloud)
# the detector's last thing in the way is kept from the 3D camera's clearing this long (the
# core's GLASS_S, mana_core.decision: the camera reads through glass)
HELD_S = 5.0
DEPTH_SEES_M = 3.0  # the 3D camera's reach (structure max_range_m): its nothing clears to there
# the 3D camera and the detector (what is marked: scan_checks.mana_marks; not the all-round view)
CLOUD_SOURCES = (ObstacleReport.DEPTH_CAMERA, ObstacleReport.DETECTOR)
MAX_BODY = 1024


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def pitch_of(q) -> float:
    return math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))


def quat(yaw: float) -> tuple[float, float]:
    return math.sin(yaw / 2), math.cos(yaw / 2)


class GoToNode(Node, Robot):
    def __init__(self):
        super().__init__("go_to")
        p = self.declare_parameter
        share = Path(get_package_share_directory("mana_sim"))
        self.dir = Path(p("graph_dir", str(share / "config" / "campus5")).value)
        self.graph = FloorGraph.load(self.dir)
        self.map_frame = p("map_frame", "map").value
        # AMCL's base frame this far ahead of base_frame (multifloor.launch.py turn_centre_x): the
        # place given it (initialpose) is that frame's
        self.amcl_base_x = p("amcl_base_x_m", 0.0).value
        self.base_frame = p("base_frame", "base_footprint").value
        d = Profile()
        profile = Profile(
            front_m=p("front_m", d.front_m).value,
            rear_m=p("rear_m", d.rear_m).value,
            pivot_m=p("pivot_m", d.pivot_m).value,
            gate_flights=p("gate_flights", d.gate_flights).value,
        )
        use = tuple(u for u in p("use", "lift,stairs").value.split(",") if u)
        self.go = GoTo(
            self.graph,
            self,
            level=p("level", 0).value,
            profile=profile,
            use=use,
            auto_yes=p("auto_yes", False).value,
            wait_s=p("wait_s", 90.0).value,
        )
        self.use = use
        self.start = (p("x", math.nan).value, p("y", math.nan).value, p("yaw", 0.0).value)
        self.lock = threading.Lock()
        self.inbox: list[str] = []  # what the topic and the page asked for, taken by the timer
        self._odom = self._scan = self._imu = self._request = None
        self._status, self._flight, self._mount = "", "", None
        self._lift: dict[str, int] = {}
        self._goal = None
        self._nav = "reached"
        self._nav_id = 0
        self._plan: list[tuple[float, float]] = []  # Nav2's plan for the goal it drives to
        self._started = False
        self._place = None  # the pose to give AMCL, and when (set_level)
        # the detector's last thing in the way: (time, its place in the odometry's frame); and
        # until when glass it named holds the 3D camera's clearing off
        self._held, self._glass_until = None, -math.inf

        self.cmd = self.create_publisher(Twist, p("cmd_topic", "/cmd_vel_driver").value, 10)
        self.user = self.create_publisher(UserCommand, "user_command", 10)
        self.message = self.create_publisher(UserMessage, "user_message", 10)
        self.initial = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, "go_to/status", latched)
        self.create_subscription(Odometry, p("odom_topic", "/sahara/odom").value, self.on_odom, 10)
        self.create_subscription(LaserScan, p("scan_topic", "/scan").value, self.on_scan, 10)
        self.create_subscription(Imu, p("imu_topic", "/sahara/imu").value, self.on_imu, 10)
        self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self.on_amcl, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(
            String, p("status_topic", "/sahara/status").value, self.on_status, latched
        )
        self.create_subscription(
            String, p("flight_topic", "/sahara/flight").value, self.on_flight, 10
        )
        self.create_subscription(String, "go_to", lambda m: self.ask(m.data), 10)
        # what MANA's 3D sensors find in the way, as points for Nav2's costmaps (mana_cloud):
        # things between the floor finder's height and the lidar's plane (a box, a bag) that
        # neither shows Nav2, so that it plans round them instead of standing behind MANA's stop
        self.cloud = self.create_publisher(PointCloud2, "mana_cloud", 10)
        # and the 3D camera's free corridor before its nearest thing, only to clear (mana_clear)
        self.free_cloud = self.create_publisher(PointCloud2, "mana_clear", 10)
        self.create_subscription(ObstacleReport, "obstacle", self.on_obstacle, 20)
        # each source's distances are from its own sensor (sahara_mounts.yaml: the 3D camera and
        # the detector's camera 0.45 m ahead of base_link, the all-round view's from the lidar)
        self.origin = {
            ObstacleReport.DEPTH_CAMERA: p("depth_x_m", 0.45).value,
            ObstacleReport.DETECTOR: p("camera_x_m", 0.45).value,
            ObstacleReport.SURROUND: p("lidar_x_m", 0.80).value,
        }
        # Nav2's plan (map frame), for go_to's turn the way it goes round what MANA stops for
        self.create_subscription(NavPath, p("plan_topic", "/plan").value, self.on_plan, 10)
        self.lift_cmd = {}
        for name, c in self.graph.connectors.items():
            if c["kind"] == "lift":
                self.lift_cmd[name] = self.create_publisher(Int32, c["cmd"], 10)
                self.create_subscription(
                    Int32, c["state"], lambda m, n=name: self._lift.__setitem__(n, m.data), 10
                )
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.load_map = self.create_client(LoadMap, "map_server/load_map")
        self.clear = [
            self.create_client(ClearEntireCostmap, f"{c}/clear_entirely_{c}")
            for c in ("global_costmap", "local_costmap")
        ]
        self.clear_round = [
            self.create_client(ClearCostmapAroundRobot, f"{c}/clear_around_{c}")
            for c in ("global_costmap", "local_costmap")
        ]
        self.create_timer(TICK_S, self.tick)
        self.create_timer(0.5, self.publish_status)
        port = p("web_port", 8095).value
        self.server = serve(self, port) if port else None

    # ---- in
    def ask(self, text: str) -> None:
        with self.lock:
            self.inbox.append(text.strip())

    def on_odom(self, m: Odometry) -> None:
        q = m.pose.pose
        self._odom = (self.now(), q.position.x, q.position.y, yaw_of(q.orientation))
        if self._imu is None:  # no IMU yet: the odometry's own attitude
            self._pitch = pitch_of(q.orientation)

    def on_imu(self, m: Imu) -> None:
        self._imu = self.now()
        self._pitch = pitch_of(m.orientation)

    def on_scan(self, m: LaserScan) -> None:
        self._scan = (self.now(), m)

    def on_obstacle(self, m: ObstacleReport) -> None:
        """A front report of MANA's 3D sensors (or the detector) as points for Nav2: a thing
        within CLOUD_REACH_M is a short line across the way at its place, which marks the
        costmap; nothing there is a fan of points past that reach, whose rays only clear it, so
        that what has gone (a car past the crossing, a box taken away) does not stay marked."""
        d = float(m.distance_m)
        if m.behind or m.source not in CLOUD_SOURCES or m.trust < 0.3:
            return
        at = self.origin.get(m.source, self.go.profile.front_m)
        depth = m.source == ObstacleReport.DEPTH_CAMERA
        scan = self._points() if depth and m.label.lower() == "wall" else None
        marks = None
        half = self.go.profile.half_width_m
        # the detector's last thing in the way, kept from the camera's clearing (glass: all of it)
        held = self.held_x()
        glass = self.now() < self._glass_until
        if depth and math.isfinite(d) and d <= DEPTH_SEES_M:
            band = scan_checks.clear_band(d, at, half, held, glass)
            self._send(self.free_cloud, [(x, y, 0.3) for x, y in band])
        if math.isfinite(d) and d <= CLOUD_REACH_M:
            marks = scan_checks.mana_marks(
                depth, m.label, d, m.bearing_rad, at, half, None if scan is None else scan[1]
            )
        if marks is not None and not depth:
            x0 = min(x for x, _y in marks)
            ox, oy, oyaw = self.odom()
            self._held = (self.now(), (ox + x0 * math.cos(oyaw), oy + x0 * math.sin(oyaw)))
            if "glass" in m.label.lower():
                self._glass_until = self.now() + HELD_S
        if marks is not None:
            pts = [(x, y, 0.3) for x, y in marks]
        elif depth and held is None and not glass and (not math.isfinite(d) or d > DEPTH_SEES_M):
            # only the 3D camera's "nothing ahead" clears (the all-round view reports nothing
            # past 2 m on: its rays took MANA's box off the costmap as fast as the 3D camera put
            # it there, and Nav2 planned straight at it; Gazebo, 9 Dec). The points lie past the
            # layer's obstacle_max_range (never marked); its raytrace_max_range, 3.5 m, keeps the
            # clearing within what the camera reads (nav2_multifloor.yaml)
            r = at + CLOUD_REACH_M + 0.5
            pts = [(r * math.cos(b), r * math.sin(b), 0.3) for b in (-0.4, -0.2, 0.0, 0.2, 0.4)]
        else:
            return
        self._send(self.cloud, pts)

    def held_x(self) -> float | None:
        """How far ahead of base_link (along the chair's heading now) the detector's last thing
        in the way lies, kept HELD_S: its place was fixed in the odometry's frame when reported,
        so a chair that went on since does not clear past it (review of #415)."""
        if self._held is None or self.now() - self._held[0] >= HELD_S:
            return None
        (px, py), (ox, oy, oyaw) = self._held[1], self.odom()
        return (px - ox) * math.cos(oyaw) + (py - oy) * math.sin(oyaw)

    def _send(self, pub, pts: list) -> None:
        if not pts:
            return
        out = PointCloud2(height=1, width=len(pts), is_bigendian=False, is_dense=True)
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.base_frame
        out.fields = [
            PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate("xyz")
        ]
        out.point_step, out.row_step = 12, 12 * len(pts)
        out.data = struct.pack(f"<{3 * len(pts)}f", *(v for p in pts for v in p))
        pub.publish(out)

    def on_plan(self, m: NavPath) -> None:
        if self._nav == "active" and m.header.frame_id in ("", self.map_frame):
            self._plan = [(q.pose.position.x, q.pose.position.y) for q in m.poses]

    def on_request(self, m: DriveRequest) -> None:
        self._request = (self.now(), m)

    def on_status(self, m: String) -> None:
        self._status = m.data.upper()

    def on_flight(self, m: String) -> None:
        self._flight = m.data

    # ---- the timer
    def tick(self) -> None:
        if not self._started:
            self._begin()
            return
        self.place()
        with self.lock:
            asked, self.inbox = self.inbox, []
        for text in asked:
            self.on_text(text)
        self.go.tick()

    def _begin(self) -> None:
        """Once the map server and the chair's odometry are there: the start level's map and
        the chair's place on it."""
        if self._odom is None or not self.load_map.service_is_ready():
            return
        x, y, yaw = self.start
        if math.isnan(x) or math.isnan(y):  # not given: where the odometry says (Gazebo's pose)
            _t, x, y, yaw = self._odom
        self.set_level(self.go.level, x, y, yaw)
        self._started = True
        self.get_logger().info(f"go_to ready on level {self.go.level} at {x:.1f}, {y:.1f}")

    def on_text(self, text: str) -> None:
        low = text.lower()
        if low in ("cancel", "stop"):
            self.go.cancel()
        elif low in ("yes", "no"):
            self.go.answer(low == "yes")
        elif text:
            use = self.use
            for word, only in (("stairs", ("stairs",)), ("lift", ("lift",))):
                if low.endswith(f" by {word}"):
                    text, use = text[: -len(f" by {word}")], only
            if text.lower().split()[:1] in (["point"], ["here"]):
                self.on_place(text.lower().split(), use)
                return
            self.go.use = use
            self.go.start(text)

    def on_place(self, words: list[str], use: tuple = ()) -> None:
        """'point <level> <x> <y>': go there; 'here <level> <x> <y> <yaw>': the chair is there
        now (moved by hand): any trip ends and the level's map and localisation are set."""
        try:
            level, *xy = int(words[1]), *(float(w) for w in words[2:])
        except (IndexError, ValueError):
            return
        if level not in self.graph.levels or len(xy) < 2 or not all(map(math.isfinite, xy)):
            return
        if words[0] == "point":
            self.graph.set_point("map_point", level, xy[0], xy[1])
            self.go.use = use or self.use
            self.go.start("map_point")
        elif len(xy) == 3:
            self.go.cancel()
            self.go.level = level
            self.set_level(level, *xy)

    def publish_status(self) -> None:
        s = self.go.status()
        m = self.mana()
        s.update(mana={"stop": m.stop, "reason": m.reason, "tracks": m.tracks}, t=self.now())
        pose = self.pose()
        s["pose"] = [round(v, 2) for v in pose] if pose else None
        self._last_status = s
        self.status_pub.publish(String(data=json.dumps(s)))

    # ---- Robot
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:  # noqa: BLE001  (tf2's LookupException and friends)
            return None
        tr = t.transform
        return tr.translation.x, tr.translation.y, yaw_of(tr.rotation)

    def odom(self):
        return self._odom[1:] if self._odom is not None else (0.0, 0.0, 0.0)

    def on_amcl(self, m: PoseWithCovarianceStamped) -> None:
        c = m.pose.covariance
        self._spread = math.sqrt(max(0.0, c[0]) + max(0.0, c[7]))

    def pose_spread(self) -> float:
        return getattr(self, "_spread", 0.0)

    def pitch(self) -> float:
        return getattr(self, "_pitch", 0.0)

    def mana(self) -> Mana:
        if self._request is None:
            return Mana(True, "MANA is silent", False)
        m = self._request[1]
        # the user's choices as MANA last told them, also once it has gone silent
        user = dict(
            automatic=m.automatic,
            user_speed=m.user_speed,
            user_tracks=m.user_mode == DriveRequest.TRACKS,
        )
        if self.now() - self._request[0] > FRESH_S:
            return Mana(True, "MANA is silent", False, **user)
        return Mana(
            m.stop, m.reason, m.mode == DriveRequest.TRACKS, behind=m.behind, still=m.still, **user
        )

    def drive(self, v: float, w: float) -> None:
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd.publish(m)

    def command(self, name: str) -> None:
        m = UserCommand(command=COMMANDS[name], source=UserCommand.TOUCH, trust=1.0)
        m.header.stamp = self.get_clock().now().to_msg()
        self.user.publish(m)

    def on_tracks(self):
        if self._status.startswith("STAIR"):
            return True
        return False if self._status.startswith("DRIVE") else None

    def flight(self) -> str:
        return self._flight

    def nav_start(self, x: float, y: float, yaw: float | None) -> None:
        if yaw is None:  # any heading: the one the chair comes with
            here = self.pose()
            yaw = math.atan2(y - here[1], x - here[0]) if here else 0.0
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.map_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = quat(yaw)
        self._nav_id += 1
        mine = self._nav_id
        self._nav, self._goal, self._plan = "active", None, []
        if not self.nav.server_is_ready():
            self._nav = "failed"
            return

        def accepted(future):
            handle = future.result()
            if mine != self._nav_id:
                return
            if not handle.accepted:
                self._nav = "failed"
                return
            self._goal = handle
            handle.get_result_async().add_done_callback(done)

        def done(future):
            if mine == self._nav_id:
                ok = future.result().status == GoalStatus.STATUS_SUCCEEDED
                self._nav = "reached" if ok else "failed"

        self.nav.send_goal_async(goal).add_done_callback(accepted)

    def nav_state(self) -> str:
        return self._nav

    def nav_path(self):
        return list(self._plan) if self._nav == "active" else []

    def nav_cancel(self) -> None:
        if self._goal is not None and self._nav == "active":
            self._goal.cancel_goal_async()
        self._nav_id += 1
        self._nav = "failed" if self._nav == "active" else self._nav

    def set_level(self, level: int, x: float, y: float, yaw: float) -> None:
        name = self.graph.levels[level]["map"]
        req = LoadMap.Request(map_url=str(self.dir / name))
        odom = self.odom()  # the pose given is carried on from here by the odometry

        def loaded(_future):
            # AMCL starts again on the new map and may not be listening yet: the chair's place
            # is given now and twice more (and until it has a pose at all, see place())
            self._place = [(x, y, yaw), odom, [self.now() + d for d in (0.3, 2.0, 4.0)]]
            for client in self.clear:
                if client.service_is_ready():
                    client.call_async(ClearEntireCostmap.Request())

        self.load_map.call_async(req).add_done_callback(loaded)
        self.get_logger().info(f"level {level}: map {name}, chair at {x:.2f}, {y:.2f}")

    def clear_costmaps(self) -> None:
        for client in self.clear:
            if client.service_is_ready():
                client.call_async(ClearEntireCostmap.Request())

    def clear_near(self, size_m: float) -> None:
        for client in self.clear_round:
            if client.service_is_ready():
                client.call_async(ClearCostmapAroundRobot.Request(reset_distance=float(size_m)))

    def relocalise(self, x: float, y: float, yaw: float) -> None:
        self._place = [(x, y, yaw), self.odom(), [self.now()]]

    def place(self) -> None:
        """Give AMCL the chair's place on the level's map: at the times set_level asked for,
        and every 2 s for as long as there is no pose in the map at all. The place is where
        the chair was then, carried on by the odometry since (it may have driven on)."""
        if self._place is None:
            return
        (x, y, yaw), (ox, oy, oyaw), times = self._place
        if times and self.now() >= times[0]:
            times.pop(0)
        elif not times and self.pose() is None:
            times.append(self.now() + 2.0)
        else:
            return
        nx, ny, nyaw = self.odom()
        d = yaw - oyaw
        c, sn = math.cos(d), math.sin(d)
        x, y = x + c * (nx - ox) - sn * (ny - oy), y + sn * (nx - ox) + c * (ny - oy)
        yaw = math.atan2(math.sin(nyaw + d), math.cos(nyaw + d))
        x, y = x + self.amcl_base_x * math.cos(yaw), y + self.amcl_base_x * math.sin(yaw)
        m = PoseWithCovarianceStamped()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = float(x), float(y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = quat(yaw)
        m.pose.covariance[0] = m.pose.covariance[7] = 0.15**2
        m.pose.covariance[35] = 0.15**2
        self.initial.publish(m)

    def lift_call(self, connector: dict, level: int) -> None:
        for name, c in self.graph.connectors.items():
            if c is connector:
                self.lift_cmd[name].publish(Int32(data=int(level)))

    def lift_level(self, connector: dict):
        for name, c in self.graph.connectors.items():
            if c is connector:
                return self._lift.get(name)
        return None

    def _points(self):
        """The latest scan as (bearings, points) from base_link, or None when it is old."""
        if self._scan is None or self.now() - self._scan[0] > FRESH_S:
            return None
        m = self._scan[1]
        if self._mount is None:
            try:
                t = self.tf.lookup_transform(self.base_frame, m.header.frame_id, Time()).transform
            except Exception:  # noqa: BLE001
                return None
            self._mount = (t.translation.x, t.translation.y, yaw_of(t.rotation))
        return scan_checks.to_base(
            m.ranges, m.angle_min, m.angle_increment, m.range_max, self._mount
        )

    def way_clear(self, depth_m: float, half_width_m: float, left_m: float = 0.0):
        scan = self._points()
        if scan is None or abs(self.pitch()) > 0.1:  # a tilted lidar reads the floor
            return None
        front = self.go.profile.front_m
        return scan_checks.way_clear(*scan, depth_m, half_width_m, front, left_m)

    def sees_past(self, depth_m: float, half_width_m: float):
        scan = self._points()
        if scan is None or abs(self.pitch()) > 0.1:
            return None
        return scan_checks.sees_past(scan[1], depth_m, half_width_m)

    def door_ahead(self, near_m: float, far_m: float):
        scan = self._points()
        if scan is None or abs(self.pitch()) > 0.1:
            return None
        return scan_checks.door_ahead(scan[1], near_m, far_m)

    def wall_beside(self, left: bool, near_m: float, far_m: float):
        scan = self._points()
        if scan is None or abs(self.pitch()) > 0.1:  # a 1:12 ramp is 0.083 rad
            return None
        return scan_checks.wall_beside(scan[1], left, near_m, far_m)

    def wall_turn(self, near_m: float, far_m: float, half_width_m: float):
        scan = self._points()
        if scan is None or abs(self.pitch()) > 0.1:
            return None
        return scan_checks.wall_angle(scan[1], near_m, far_m, half_width_m)

    def box_fix(self, box, guess):
        scan = self._points()
        if scan is None or abs(self.pitch()) > 0.1 or self.on_tracks() is not False:
            return None
        return scan_checks.box_fix(scan[1], guess, box)

    def say(self, text: str, urgent: bool = False) -> None:
        m = UserMessage(text=text, speak=True)
        m.priority = UserMessage.URGENT if urgent else UserMessage.INFO
        m.header.stamp = self.get_clock().now().to_msg()
        self.message.publish(m)
        self.get_logger().info(f"go_to: {text}")


def load_page() -> str:
    share = Path(get_package_share_directory("mana_sim"))
    return (share / "web" / "go_to.html").read_text(encoding="utf-8")


def serve(node: GoToNode, port: int, page: str | None = None) -> ThreadingHTTPServer:
    """The page and its three calls, on this computer only."""
    page = load_page() if page is None else page

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # not into the node's log
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, page.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                body = json.dumps(getattr(node, "_last_status", node.go.status()))
                self._send(200, body.encode(), "application/json")
            elif self.path == "/api/places":
                self._send(200, json.dumps(list(node.graph.places)).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            # JSON from the page itself only: a page on another site could send a yes
            if not post_allowed(self.headers.get("Content-Type"), self.headers.get("Origin"), port):
                self._send(403, b"forbidden", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            if self.path != "/api/go" or not 0 < length <= MAX_BODY:
                self._send(400, b"bad request", "text/plain")
                return
            try:
                text = str(json.loads(self.rfile.read(length))["to"])[:80]
            except (ValueError, KeyError, TypeError):
                self._send(400, b"bad request", "text/plain")
                return
            node.ask(text)
            self._send(200, b"{}", "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    rclpy.init()
    node = GoToNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.server is not None:
            node.server.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
