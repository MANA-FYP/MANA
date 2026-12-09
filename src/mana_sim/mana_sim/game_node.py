"""The browser game on the SAHARA chair under MANA: a ROS 2 node, a Gazebo client and a web server.

    ros2 launch mana_sim game.launch.py ...   (starts this node too)

The page (web/game.html) shows a chase camera that Gazebo renders (a camera model this node moves
behind the chair), the chair's own camera and 3D camera (the rear ones while it travels
backwards), a map, and what MANA decides. Keys come back over the websocket and become the
driver's Twist on cmd_vel_driver (MANA's SAHARA gate's input); in autopilot the driver is go_to
(Nav2 and its own moves, on auto_cmd), until a drive key takes over. With MANA on, the chair's
controller (chair_cmd, chair_mode) gets what MANA sends it (gate_out: the SAHARA host's command;
mana_mode: the gate's flight's mode); with MANA off the driver's command and the player's mode.
The rules are in game.py.

Every request needs the access key (?k= once, then the mana_k cookie), read from key_file; the
server only listens where the launch says (the lab maps it to 127.0.0.1 and Tailscale serves it).
Websocket: binary frames are one byte of channel (1 chase, 2 front camera, 3 depth), an 8-byte
little-endian double (the server's clock when the image came from Gazebo) and a JPEG; the page
acknowledges each one it has drawn or dropped ({"t": "ack"}), and at most WINDOW are on the way.
Text frames are JSON (the state, 10 times a second, and pongs). From the page: keys (every
150 ms, so a page that goes quiet for KEYS_QUIET_S, or closes, stops the chair and ends "go to"),
stop (Space: ends "go to"), and actions; those that call Gazebo or plan a path run one at a time,
in order, on an executor, so that the loop keeps reading keys and the MANA switch meanwhile.
"""

import asyncio
import json
import math
import multiprocessing as mp
import os
import queue
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from aiohttp import WSMsgType, web
from geometry_msgs.msg import Twist, Vector3
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.odometry_pb2 import Odometry as GzOdometry
from gz.msgs10.pose_pb2 import Pose as GzPose
from gz.transport13 import Node as GzNode
from nav_msgs.msg import Path as NavPath
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from mana_msgs.msg import DriveRequest, GroundReport, ObstacleReport, UserCommand, UserMessage
from mana_sim import campus_world as cw
from mana_sim import game as g
from mana_sim import game_map as gm
from mana_sim.floor_graph import FloorGraph, Leg
from mana_sim.floor_graph import Node as GraphNode

WEB = "game.html"
CHASE, FRONT, DEPTH = 1, 2, 3
REAR, REAR_DEPTH = 4, 5  # sent on the FRONT and DEPTH channels while the chair goes backwards
BACKWARDS = ("back", "deploy", "climb", "top")  # sahara_flight.REVERSED: the gate's phases
GOTO_FRESH_S = 3.0  # go_to's status (every 0.5 s) older than this: go_to is not running
AUTO_SILENT_S = 0.5  # in autopilot, nothing from go_to for this long: stand still
PLACES_EVERY_S = 10.0  # the places go to the page with the state this often
ANSWERS = {"yes": UserCommand.YES, "no": UserCommand.NO}
WINDOW = 6  # frames sent to a page and not yet shown there (3 kept the video near 10 fps)
KEYS_QUIET_S = 0.6  # no keys from the page for this long: stand still and end "go to"
GATE_SILENT_S = 0.5  # MANA on and nothing from the gate for this long: stand still
NOTE_S = 6.0  # a note stays on the page this long


def _quat(roll: float, pitch: float, yaw: float) -> tuple:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _pose(x, y, z, roll=0.0, pitch=0.0, yaw=0.0) -> GzPose:
    p = GzPose()
    p.position.x, p.position.y, p.position.z = x, y, z
    w, qx, qy, qz = _quat(roll, pitch, yaw)
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = w, qx, qy, qz
    return p


CHASE_SDF = """<sdf version="1.9"><model name="game_chase_cam"><pose>{x} {y} {z} 0 0 0</pose>
<link name="l"><gravity>false</gravity><sensor name="cam" type="camera"><topic>/game/chase</topic>
<update_rate>{hz}</update_rate><always_on>true</always_on><camera><horizontal_fov>1.15</horizontal_fov>
<image><width>{w}</width><height>{h}</height></image><clip><near>0.1</near><far>300</far></clip>
</camera></sensor></link></model></sdf>"""

CABLE_SDF = """<sdf version="1.9"><model name="{name}"><static>true</static><link name="l">
<collision name="c"><geometry><box><size>0.03 1.6 0.02</size></box></geometry></collision>
<visual name="v"><geometry><box><size>0.03 1.6 0.02</size></box></geometry>
<material><diffuse>0.05 0.05 0.05 1</diffuse><ambient>0.05 0.05 0.05 1</ambient></material>
</visual></link></model></sdf>"""


# a person standing: the standing clip's own file as the skin. With the walking skin and the
# standing clip added (campus_world.idle), the renderer did not find the clip ("Skeleton animation
# name not found: stand") and the person walked on the spot.
PERSON_SDF = """<sdf version="1.9"><actor name="{name}">
<skin><filename>model://actor_walk/meshes/stand.dae</filename></skin>
<animation name="stand"><filename>model://actor_walk/meshes/stand.dae</filename>
<interpolate_x>false</interpolate_x></animation><script><loop>true</loop><auto_start>true</auto_start>
<trajectory id="0" type="stand">
<waypoint><time>0</time><pose>{x:.2f} {y:.2f} {z:.3f} 0 0 {yaw:.3f}</pose></waypoint>
<waypoint><time>60</time><pose>{x:.2f} {y:.2f} {z:.3f} 0 0 {yaw:.3f}</pose></waypoint>
</trajectory></script></actor></sdf>"""


def load_maps(maps: Path) -> tuple:
    """The levels and destinations (destinations.yaml), each level's map as a grid (True:
    occupied, rows from the north) and its resolution and origin."""
    dest = yaml.safe_load((maps / "destinations.yaml").read_text())
    levels = {int(k): v for k, v in dest["levels"].items()}
    grids, ginfo = {}, {}
    for k, lv in levels.items():
        info = yaml.safe_load((maps / lv["map"]).read_text())
        img = cv2.imread(str(maps / info["image"]), cv2.IMREAD_GRAYSCALE)
        grids[k] = img < 128  # occupied (dark)
        ginfo[k] = {"resolution": info["resolution"], "origin": info["origin"][:2]}
    return levels, dest["destinations"], grids, ginfo


def indoors(lvl: int, x: float, y: float) -> bool:
    """In the building (under a ceiling): the chase camera stays under it."""
    return lvl < 5 and cw.BX[0] - 0.5 < x < cw.BX[1] + 0.5 and cw.BY[0] - 0.5 < y < cw.BY[1] + 0.5


def stairwell_cam(x: float, y: float, z: float, orbit: g.Orbit) -> tuple | None:
    """The stairwell camera's pose (game.stairwell_pose) while the chase camera is where it starts
    (C): once the player drags or zooms, theirs (and the top view's)."""
    if orbit != g.Orbit():
        return None
    return g.stairwell_pose(x, y, z, cw.STAIR, sum(cw.STAIR_SPINE) / 2, cw.Z0, cw.STOREY)


def gz_worker(world: str, maps: str, chase_sdf: str, shared, jobs, results, trees=()) -> None:
    """A process of its own for Gazebo's service calls: the Python binding holds the interpreter's
    lock while it waits for an answer, which starved the image callbacks and the web server when
    it ran in a thread. Moves the chase camera 30 times a second (shared: the chair's x, y, z,
    heading, a flag that they are known, and the orbit's yaw, pitch, distance) and runs the calls
    queued on jobs: (service, request bytes, request type, response type, timeout ms), answering
    each with its result on results. trees: their (x, y), for the camera to stay under them."""
    node = GzNode()
    levels, _, grids, ginfo = load_maps(Path(maps))
    spawned, cam = False, None
    while True:
        t0 = time.time()
        while True:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                break
            ok, _ = node.request_raw(*job)
            results.put(ok)
        x, y, z, h, known, oyaw, opitch, odist = shared[:]
        if not known:
            time.sleep(0.1)
            continue
        if not spawned:
            req = EntityFactory()
            req.sdf = chase_sdf.format(x=x, y=y, z=z + 3)
            spawned, _ = node.request(f"/world/{world}/create", req, EntityFactory, Boolean, 5000)
            continue
        o = g.Orbit(oyaw, opitch, odist)
        lvl = g.level_of(z, levels)
        back = g.clear_dist(grids[lvl], ginfo[lvl], x, y, h + o.yaw, o.dist * math.cos(o.pitch))
        up = math.inf
        inside = indoors(lvl, x, y)
        if inside:
            up = levels[lvl]["z"] + 2.9 - (z + g.TARGET_UP)  # indoors: under the ceiling
        target = stairwell_cam(x, y, z, o) or g.chase_pose(x, y, z, h, o, back, up)
        if not inside and o.pitch < g.STEEP_PITCH and g.under_tree(target[:2], trees):
            up = min(up, g.CANOPY_UNDER_M - g.TARGET_UP)  # outdoors: under a tree's leaves
            target = g.chase_pose(x, y, z, h, o, back, up)
        if cam is None or math.dist(cam[:3], target[:3]) > 8.0:
            cam = list(target)  # the first time, or after a jump (a new start point)
        else:  # follow smoothly
            for i in range(4):
                cam[i] += 0.35 * (target[i] - cam[i])
            cam[4] += 0.35 * math.atan2(math.sin(target[4] - cam[4]), math.cos(target[4] - cam[4]))
        pose = _pose(cam[0], cam[1], cam[2], 0.0, cam[3], cam[4])
        pose.name = "game_chase_cam"
        node.request(f"/world/{world}/set_pose", pose, GzPose, Boolean, 200)
        time.sleep(max(0.0, 1.0 / 30 - (time.time() - t0)))


def trip_legs(status: dict, graph: FloorGraph) -> list[Leg]:
    """go_to's legs from its status JSON (go_to/status: "legs" names, "route" points), as
    floor_graph legs for game_map.route_from_legs."""
    out = []
    for words, r in zip(status.get("legs", []), status.get("route", []), strict=False):
        name, lvl = words.split()[-1], r["level"]
        pts = [GraphNode(f"p{i}", lvl, x, y) for i, (x, y) in enumerate(r["pts"])]
        if not pts:
            continue
        last = graph.nodes.get(name) or GraphNode(name, lvl, pts[-1].x, pts[-1].y, None, "pin")
        if r["kind"] == "drive":
            start, nodes = pts[0], (*pts[1:-1], last) if len(pts) > 1 else (last,)
        else:
            start, nodes = None, (pts[0], last)
        out.append(Leg(r["kind"], lvl, r["to"], tuple(nodes), (), start=start))
    return out


class GoToTrip:
    """go_to's status as the GoTo attributes game_map.GoToView reads: state, goal, text, legs
    (the same list while go_to's plan stays the same)."""

    def __init__(self):
        self.state, self.goal, self.text, self.legs, self.key = "idle", "", "", [], None

    def set(self, status: dict, graph: FloorGraph) -> None:
        self.state = status.get("state", "idle")
        self.goal, self.text = status.get("goal", ""), status.get("text", "")
        key = (status.get("trip"), tuple(status.get("legs", [])))
        if key != self.key:
            self.key, self.legs = key, trip_legs(status, graph)


class Game(Node):
    def __init__(self):
        super().__init__("mana_game")
        p = self.declare_parameter
        self.world = p("world_name", cw.WORLD).value
        self.robot = p("robot_name", "sahara").value
        self.key_file = p("key_file", "").value
        self.port = p("port", 8450).value
        self.host = p("host", "127.0.0.1").value
        self.maps = Path(p("maps_dir", "").value)
        self.web = Path(p("web_dir", "").value)
        self.cw, self.ch = p("chase_width", 800).value, p("chase_height", 450).value
        self.chase_hz = p("chase_hz", 30).value
        self.quality = p("jpeg_quality", 60).value
        self.start = p("start", "plaza").value
        log_file = p("log_file", "").value
        self.topics = {
            FRONT: p("front_image", "/camera/image_raw").value,
            DEPTH: p("depth_image", "/depth/image_raw").value,
            REAR: p("rear_image", "/rear/camera/image_raw").value,
            REAR_DEPTH: p("rear_depth_image", "/rear/depth/image_raw").value,
        }

        self.levels, self.dests, self.grids, self.ginfo = load_maps(self.maps)
        site = cw.build()
        self.walkers = site.walkers
        trees = [(x, y) for _, kind, x, y, *_ in site.statics if kind.endswith("_tree")]
        # g2 map: the places, the route and the autopilot's stand-in (mana_sim.game_map)
        self.graph = FloorGraph.load(self.maps)
        self.places = gm.places(self.dests, self.levels)
        planner = gm.Planner(self.grids, self.ginfo)
        self.navi = gm.Navigator(self.graph, planner, self.places,
                                 self.levels, self.grids, self.ginfo, self.note)  # fmt: skip
        # go_to's trip as the map's route and nav (game_map.GoToView), kept up in a thread: a new
        # plan's paths take the planner a second or two
        self.goto_view = gm.GoToView(planner, self.places, self.levels)
        self.goto_trip = GoToTrip()
        self.fp = g.Footprint()

        # state shared with the web side (plain values, set from the ROS and Gazebo threads)
        self.pose = None  # (x, y, z, heading, pitch) from Gazebo's odometry
        self.speed = 0.0
        self.sim_t = 0.0
        self.keys = (0.0, 0.0, False, 0.0)  # fwd, turn, fast, when (wall)
        self.mana_on = True
        self.request = None  # (stop, limit, reason, mode)
        self.request_at = 0.0
        self.gate_out = None
        self.gate_at = 0.0
        self.gate_note = ""
        self.mobility = ""
        self.chair_mode = "drive"
        self.sent = (0.0, 0.0)
        self.drv = (0.0, 0.0)  # the driver's command (keys or "go to"), last tick
        self.spoken: list[dict] = []
        self.spoken_n = 0
        self.notes: list[tuple[float, str]] = []  # (wall time, text)
        self.key_text = ""  # the driving keys held, as letters
        self.log_lock = threading.Lock()
        self.drive_log = open(log_file, "a", buffering=1, encoding="utf-8") if log_file else None
        self.counters = g.Counters()
        self.score_from = 0.0  # nothing is counted before this (wall) time: just after a start
        self.orbit = g.Orbit()
        self.view = "chase"  # the page's main view (game.VIEWS), the same for every page
        self.saved_orbit = None  # the chase orbit while the top view has the camera
        self.banner = g.StageBanner()
        self.drops: dict[str, tuple] = {}  # name: (kind, x, y, level)
        self.drop_n = 0
        self.goal = None  # (name, level, x, y)
        self.path: list = []
        self.nav = threading.RLock()  # path and goal: set from the ROS thread, loop and executor
        self.mission = None  # (id, started wall time, done time or None)
        # the autopilot: go_to drives (auto_cmd) while auto; its status; Nav2's plan here
        self.auto = False
        self.auto_cmd, self.auto_at = (0.0, 0.0), 0.0
        self.goto_status, self.goto_at = None, 0.0
        self.trip_from = 0  # go_to's trips before this number are not the autopilot's
        self.last_goal = None  # the page's last goto message, to resume
        self.plan_pts: list = []
        self.flight = "drive"
        self.mana_mode = "drive"  # the mode MANA's gate sends the chair
        self.posture = None  # stand or recline, let by MANA: held until the chair is to move
        self.frames = {CHASE: None, FRONT: None, DEPTH: None, REAR: None, REAR_DEPTH: None}
        self.fps = {CHASE: 0.0, FRONT: 0.0, DEPTH: 0.0}
        self._fcount = {CHASE: 0, FRONT: 0, DEPTH: 0, REAR: 0, REAR_DEPTH: 0}
        self.latency_ms: list[float] = []
        self.key_to_cmd_ms: list[float] = []
        self._key_wait = None  # wall time of a new forward key press, until the chair moves

        # ROS
        self.driver_pub = self.create_publisher(Twist, "cmd_vel_driver", 10)
        self.chair_pub = self.create_publisher(Twist, "chair_cmd", 10)
        self.mode_pub = self.create_publisher(String, "chair_mode", 10)
        self.goto_pub = self.create_publisher(String, "go_to", 10)
        self.reset_pub = self.create_publisher(String, "reset_flight", 1)
        self.user_pub = self.create_publisher(UserCommand, "user_command", 10)
        self.create_subscription(Twist, "gate_out", self.on_gate, 10)
        self.create_subscription(String, "mana_mode", self.on_mana_mode, 10)
        self.create_subscription(String, "flight", self.on_flight, 10)
        self.create_subscription(Twist, "auto_cmd", self.on_auto_cmd, 10)
        self.create_subscription(NavPath, "plan", self.on_plan, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(UserMessage, "user_message", self.on_message, 10)
        self.create_subscription(String, "gate_note", self.on_note, 10)
        self.create_subscription(String, "mobility_state", self.on_mobility, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "sahara/status", self.on_status, latched)
        self.create_subscription(String, "go_to/status", self.on_goto_status, latched)
        # what MANA's sensors report now, for the camera views' "MANA sees" panel
        self.seen: dict = {}
        for topic in ("/obstacle", "/rear/obstacle", "/mana_detector/obstacle"):
            self.create_subscription(ObstacleReport, topic, self.on_seen_obstacle, 10)
        for topic in ("/ground", "/rear/ground"):
            self.create_subscription(GroundReport, topic, self.on_seen_ground, 10)
        self.create_timer(0.05, self.tick)

        # Gazebo: the images and the odometry here, one node each; the service calls and the
        # chase camera in a process of their own (gz_worker)
        self._subs = [GzNode() for _ in range(2 + len(self.topics))]
        self._subs[0].subscribe(GzOdometry, f"/{self.robot}/odom", self.on_odom)
        self._subs[1].subscribe(GzImage, "/game/chase", lambda m: self.on_image(CHASE, m))
        for node, (ch, topic) in zip(self._subs[2:], self.topics.items(), strict=True):
            node.subscribe(GzImage, topic, lambda m, ch=ch: self.on_image(ch, m))
        self._last_img = dict.fromkeys(self.topics, 0.0)
        ctx = mp.get_context("spawn")
        self.shared = ctx.Array("d", 8, lock=False)
        self.jobs, self.results = ctx.Queue(), ctx.Queue()
        self.call_lock = threading.Lock()
        chase = CHASE_SDF.replace("{hz}", str(self.chase_hz)).replace("{w}", str(self.cw))
        chase = chase.replace("{h}", str(self.ch))
        ctx.Process(
            target=gz_worker,
            args=(self.world, str(self.maps), chase, self.shared, self.jobs, self.results, trees),
            daemon=True,
        ).start()
        self.sync_orbit()
        threading.Thread(target=self.view_loop, daemon=True).start()
        self.write_log(event="game started", start=self.start)

    def call(self, service: str, req, timeout_ms: int = 3000) -> bool:
        """A Gazebo service call (Boolean answer), made by gz_worker; blocks this thread only."""
        with self.call_lock:
            name = req.DESCRIPTOR.full_name
            self.jobs.put((service, req.SerializeToString(), name, "gz.msgs.Boolean", timeout_ms))
            try:
                return bool(self.results.get(timeout=timeout_ms / 1000 + 2))
            except queue.Empty:
                return False

    def sync_orbit(self) -> None:
        o = self.orbit
        self.shared[5:8] = [o.yaw, o.pitch, o.dist]

    # ---- Gazebo in

    def on_odom(self, m: GzOdometry) -> None:
        q = m.pose.orientation
        heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        p = m.pose.position
        self.pose = (p.x, p.y, p.z, heading, pitch)
        self.shared[0:5] = [p.x, p.y, p.z, heading, 1.0]
        self.speed = m.twist.linear.x
        self.sim_t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
        if self._key_wait and abs(self.speed) > 0.02:
            self.key_to_cmd_ms.append(1000 * (time.time() - self._key_wait))
            del self.key_to_cmd_ms[:-50]
            self._key_wait = None

    def backwards(self) -> bool:
        """The chair travels backwards (up a flight): the page shows its rear cameras."""
        return self.flight in BACKWARDS

    def rear_shown(self) -> bool:
        """The page gets the rear cameras: the view asks for them, or the chair backs up."""
        return g.facing(self.view, self.backwards()) == "rear"

    def on_image(self, ch: int, m: GzImage) -> None:
        now = time.time()
        if ch != CHASE and now - self._last_img[ch] < 0.09:  # the small views at 10 fps at most
            return
        if ch in (REAR, REAR_DEPTH, FRONT, DEPTH) and self.rear_shown() != (
            ch in (REAR, REAR_DEPTH)
        ):
            return  # the other way's cameras: not shown now
        if ch != CHASE:
            self._last_img[ch] = now
        if ch in (DEPTH, REAR_DEPTH):
            d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            u8 = (255 * (1.0 - np.clip(d / 5.0, 0, 1))).astype(np.uint8)
            img = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
            img[d <= 0] = 0
        else:
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1]
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            ch = {REAR: FRONT, REAR_DEPTH: DEPTH}.get(ch, ch)  # on the page's two small views
            seq = (self.frames[ch] or (0,))[0] + 1
            self.frames[ch] = (seq, now, jpg.tobytes())
            self._fcount[ch] += 1

    # ---- ROS in

    SEEN_BY = {
        0: "camera",
        1: "3D camera",
        2: "lidar",
        3: "stairs model",
        4: "detector",
        5: "all-round view",
        6: "stair sensors",
        7: "cliff sensor",
        8: "ultrasonic",
    }
    SEEN_GROUND = {1: "ramp", 2: "stairs up", 3: "stairs down", 4: "kerb", 5: "drop"}

    def on_seen_obstacle(self, m) -> None:
        try:
            if m.trust < 0.3 or not math.isfinite(m.distance_m):
                return
            name = m.label or "obstacle"
            key = ("o", bool(m.behind), int(m.source), name)
            self.seen[key] = (time.time(), name, float(m.distance_m), float(m.bearing_rad))
        except Exception:  # the panel only: never the node
            pass

    def on_seen_ground(self, m) -> None:
        try:
            name = self.SEEN_GROUND.get(int(m.ground))
            if name is None or m.trust < 0.3:
                return
            if int(m.source) == 3:  # the stairs model: stairs, not which way
                name = "stairs"
            key = ("g", bool(m.behind), int(m.source), name)
            self.seen[key] = (time.time(), name, float(m.distance_m), math.nan)
        except Exception:
            pass

    def seen_now(self) -> dict:
        """The reports of the last 0.8 s, front and rear, nearest first (the page's panel)."""
        out: dict = {"front": [], "rear": []}
        try:
            now = time.time()
            for key, (t, name, dist, bearing) in list(self.seen.items()):
                if now - t > 0.8:
                    self.seen.pop(key, None)
                    continue
                kind, behind, src, _ = key
                where = ""
                if not behind and math.isfinite(bearing):
                    where = "ahead" if abs(bearing) < 0.25 else ("left" if bearing > 0 else "right")
                out["rear" if behind else "front"].append(
                    {
                        "what": name,
                        "m": round(dist, 1) if math.isfinite(dist) else None,
                        "where": where,
                        "by": self.SEEN_BY.get(src, "sensor"),
                        "ground": kind == "g",
                    }
                )
            for side in out.values():
                # the stairs model alone is one sensor: shown as a question until the 3D camera
                # (or the stair sensors) also reads a step there, as MANA's own rule has it
                steps = {"stairs up", "stairs down", "kerb", "drop"}
                depth = any(r["ground"] and r["by"] != "stairs model" and r["what"] in steps
                            for r in side)  # fmt: skip
                for r in side:
                    if r["by"] == "stairs model":
                        if depth:
                            r["what"] += " (confirmed)"
                        else:
                            r["what"] = r["what"].replace("stairs", "stairs?")
                            r["by"] = "camera only, not confirmed"
                            r["ground"] = False
                            r["unsure"] = True
                side.sort(key=lambda r: 99.0 if r["m"] is None else r["m"])
                del side[7:]
        except Exception:
            pass
        return out

    def on_gate(self, m: Twist) -> None:
        self.gate_out, self.gate_at = (m.linear.x, m.angular.z), time.time()
        if self.mana_on:
            self.route()  # at once, not at the next tick

    def on_request(self, m: DriveRequest) -> None:
        self.request = (bool(m.stop), float(m.speed_limit), m.reason, int(m.mode))
        self.request_at = time.time()

    def on_message(self, m: UserMessage) -> None:
        self.spoken_n += 1
        self.spoken.append({"n": self.spoken_n, "text": m.text, "speak": bool(m.speak),
                            "urgent": m.priority == UserMessage.URGENT})  # fmt: skip
        del self.spoken[:-8]

    def on_mana_mode(self, m: String) -> None:
        """The mode MANA's gate sends the chair (drive, stair): passed on with MANA on, unless a
        posture MANA let (stand, recline) is held."""
        self.mana_mode = m.data
        if m.data == "stair":  # MANA's gate takes the tracks: no posture holds them off
            self.posture = None
        if self.mana_on and self.posture is None:
            self.mode_pub.publish(String(data=m.data))

    def release_posture(self) -> None:
        """The chair is to move (a key, the autopilot, any drive command): a held stand or
        recline ends and MANA's mode goes to the chair again."""
        if self.posture is None:
            return
        self.posture = None
        if self.mana_on:
            self.mode_pub.publish(String(data=self.mana_mode))

    def on_flight(self, m: String) -> None:
        self.flight = m.data

    def on_auto_cmd(self, m: Twist) -> None:
        self.auto_cmd, self.auto_at = (m.linear.x, m.angular.z), time.time()

    def on_plan(self, m) -> None:
        self.plan_pts = [(p.pose.position.x, p.pose.position.y) for p in m.poses]

    def on_goto_status(self, m: String) -> None:
        try:
            s = json.loads(m.data)
        except ValueError:
            return
        if not isinstance(s, dict):
            return
        self.goto_status, self.goto_at = s, time.time()
        mine = s.get("trip", 0) >= self.trip_from
        if self.auto and mine and s.get("state") in ("arrived", "failed", "cancelled"):
            self.auto = False
            self.note(f"Autopilot: {s.get('text') or s.get('state')}")

    def view_loop(self) -> None:
        while True:
            time.sleep(0.3)
            s = self.goto_status
            if not (self.auto and s and self.pose):
                continue
            mine = s.get("trip", 0) >= self.trip_from
            try:
                self.goto_trip.set(s if mine else {"state": "running"}, self.graph)
                self.goto_view.update(self.goto_trip, *self.here())
            except Exception as e:  # noqa: BLE001  (a bad status must not end the thread)
                self.get_logger().warn(f"route view: {e!r}", throttle_duration_sec=10.0)

    def goto_ready(self) -> bool:
        return self.goto_status is not None and time.time() - self.goto_at < GOTO_FRESH_S

    def on_note(self, m: String) -> None:
        self.gate_note = m.data

    def on_mobility(self, m: String) -> None:
        self.mobility = m.data

    def on_status(self, m: String) -> None:
        self.chair_mode = m.data

    # ---- out

    def send_chair(self, cmd: tuple[float, float]) -> None:
        self.sent = cmd
        self.chair_pub.publish(Twist(linear=Vector3(x=cmd[0]), angular=Vector3(z=cmd[1])))

    def note(self, text: str, **extra) -> None:
        self.notes.append((time.time(), text))
        del self.notes[:-5]
        self.get_logger().info(text)
        self.write_log(event=text, **extra)

    def shown_notes(self) -> list[str]:
        return [n for t, n in self.notes if time.time() - t < NOTE_S]

    def write_log(self, **rec) -> None:
        """A line of the log_file (JSON): the wall and simulated time, then rec."""
        if self.drive_log:
            line = json.dumps({"t": round(time.time(), 3), "sim": round(self.sim_t, 3), **rec})
            with self.log_lock:
                self.drive_log.write(line + "\n")

    def fresh_request(self):
        return self.request if time.time() - self.request_at < 1.0 else None

    def fresh_gate(self):
        return self.gate_out if time.time() - self.gate_at <= GATE_SILENT_S else None

    def cancel_goto(self, why: str) -> None:
        """Ends "go to": the autopilot's trip (go_to cancels it, Nav2's goal with it) and the
        same-floor path driven here when go_to is not running."""
        if self.auto:
            self.auto = False
            self.goto_pub.publish(String(data="cancel"))
            self.note(f"{why}: autopilot off")
        with self.nav:
            if self.path or self.goal:
                self.path, self.goal = [], None
                self.note(f"{why}: go-to cancelled")

    def driver(self) -> tuple[float, float]:
        fwd, turn, fast, at = self.keys
        quiet = time.time() - at > KEYS_QUIET_S  # the page went quiet or closed: stand still
        if quiet:
            fwd, turn, fast = 0.0, 0.0, False
        self.key_text = g.key_letters(fwd, turn, fast)
        if fwd or turn:
            self.release_posture()  # driving off: MANA's mode again
        # the page closed (Web.ws sets the keys' time 0): every trip ends. A page that is only
        # slow (Chrome starved on a loaded machine) stops the keys and the page's own path, not
        # go_to's autopilot, which drives on through MANA as on the real chair
        closed = at == 0.0
        with self.nav:
            if closed or fwd or turn or (quiet and not self.auto):  # a key takes over
                self.cancel_goto("You took over" if fwd or turn else "The page went quiet")
            if self.auto:  # go_to's command (Nav2's, or its own moves); none for a while: stand
                return self.auto_cmd if time.time() - self.auto_at <= AUTO_SILENT_S else (0.0, 0.0)
            if self.path and self.pose:
                x, y, _, h, _ = self.pose
                v, w, self.path = g.pursue(self.path, (x, y, h))
                if not self.path:
                    self.note(f"Arrived at {self.goal[0].replace('_', ' ')}")
                    self.goal = None
                return v, w
        # g2 map: a key takes over from the autopilot and the route stays; else it drives
        if closed or fwd or turn:
            self.navi.set_auto(False, "The page closed" if closed else "Manual driving")
        elif self.pose and self.mana_on and (cmd := self.navi.command(*self.here())) is not None:
            return cmd
        return g.drive_command(fwd, turn, fast)

    def here(self) -> tuple:  # g2 map: (level, x, y, heading)
        x, y, z, h, _ = self.pose
        return g.level_of(z, self.levels), x, y, h

    def route(self) -> None:
        """The chair's command (game.chair_command): MANA's gate output with MANA on (zero once
        the gate is silent), the driver's command with MANA off."""
        self.send_chair(g.chair_command(self.mana_on, self.drv, self.fresh_gate()))

    def tick(self) -> None:
        self.drv = drv = self.driver()
        if drv[0] or drv[1]:  # the chair is asked to move: never in a held stand or recline
            self.release_posture()
        self.driver_pub.publish(Twist(linear=Vector3(x=drv[0]), angular=Vector3(z=drv[1])))
        self.route()
        self.score()
        if self.pose:  # g2 map: where the chair is on the route, the next turn
            self.navi.update(*self.here())
        if self.drive_log:  # every tick: what the player asked, what MANA let through, the keys
            d = self.drive_state()
            del d["text"]
            state = g.decision(self.fresh_request()).state
            self.write_log(mana=self.mana_on, decision=state, speed=round(self.speed, 3), **d)

    def drive_state(self) -> dict:
        """The keys held, the driver's command (keys or "go to"), the gate's latest output (None
        when it is silent), what the chair was sent, and the HUD's line for them."""
        text, holds = g.drive_line(self.drv, self.sent, self.mana_on)
        gate = self.fresh_gate()
        return {
            "keys": self.key_text,
            "goto": bool(self.path) or self.auto or self.navi.auto,
            "asked": [round(v, 2) for v in self.drv],
            "gate": [round(v, 2) for v in gate] if gate else None,
            "sent": [round(v, 2) for v in self.sent],
            "text": text,
            "holds": holds,
        }

    def score(self) -> None:
        if not self.pose or time.time() < self.score_from:
            return
        x, y, z, h, _ = self.pose
        lvl = g.level_of(z, self.levels)
        touching, people = {}, dict(self.people(lvl))
        for name, (px, py) in people.items():
            if g.touches((x, y, h), self.fp, px, py, 0.25):
                # a walker walking into the chair (standing, or from behind) is not its doing
                touching[name] = g.contact_kind((x, y, h), self.speed, px, py)
        for name, (kind, px, py, plvl) in list(self.drops.items()):
            if plvl == lvl and g.touches((x, y, h), self.fp, px, py, g.DROP_RADIUS_M[kind]):
                touching[name] = kind
        req = self.fresh_request()
        on = self.mana_on  # with MANA off its stops are not counted: they do not happen
        stop = bool(on and req and (req[0] or req[3] == 1))
        slow = bool(on and req and req[1] < 0.6)
        self.counters.update(stop, slow, (x, y, h), people, touching)
        if self.mission and self.mission[2] is None:
            m = g.MISSIONS[self.mission[0]]
            why = req[2] if req and req[0] and self.mana_on else ""
            pushing = self.keys[0] > 0 or bool(self.path) or self.auto or self.navi.auto
            if g.mission_done(m, lvl, x, y, why, pushing):
                self.mission = (self.mission[0], self.mission[1], time.time())
                self.note(f"Mission done: {m.title} in {time.time() - self.mission[1]:.0f} s")

    def people(self, lvl: int) -> list:
        out = [(w.name, w.where(self.sim_t)) for w in self.walkers if w.level == lvl]
        out += [(n, (px, py)) for n, (k, px, py, pl) in self.drops.items()
                if k == "person" and pl == lvl]  # fmt: skip
        return out

    # ---- actions from the page

    def drop(self, kind: str) -> None:
        if not self.pose or kind not in g.DROP_AHEAD_M:
            return
        x, y, z, h, _ = self.pose
        lvl, fz = g.level_of(z, self.levels), z  # base_footprint: on the floor
        px, py = g.ahead(x, y, h, g.DROP_AHEAD_M[kind])
        self.drop_n += 1
        name = f"game_{kind}_{self.drop_n}"
        req = EntityFactory()
        if kind == "person":
            req.sdf = PERSON_SDF.format(name=name, x=px, y=py, z=fz + cw.SKINS["actor_walk"][1],
                                        yaw=h + math.pi)  # fmt: skip
        elif kind == "cable":
            req.sdf = CABLE_SDF.format(name=name)
            req.pose.CopyFrom(_pose(px, py, fz + 0.01, yaw=h))
        else:
            req.sdf_filename = {"box": "model://cardboard_box", "bottle": "model://water_bottle"}[
                kind
            ]
            req.name = name
            req.pose.CopyFrom(_pose(px, py, fz + (0.0 if kind == "box" else 0.02), yaw=h))
        if self.call(f"/world/{self.world}/create", req):
            self.drops[name] = (kind, px, py, lvl)
            self.note(f"Dropped a {kind} {g.DROP_AHEAD_M[kind]:.1f} m ahead",
                      at=[round(px, 2), round(py, 2)], level=lvl)  # fmt: skip
        else:
            self.note(f"Could not drop a {kind}")

    def clear_drops(self) -> None:
        """X: takes the dropped things away. Gazebo cannot take a person (an actor) away, so a
        dropped person stays, and is still counted if the chair drives into them."""
        people = 0
        for name, (kind, *_) in list(self.drops.items()):
            if kind == "person":
                people += 1
                continue
            e = Entity()
            e.name, e.type = name, Entity.MODEL
            if self.call(f"/world/{self.world}/remove", e, 2000):
                self.drops.pop(name, None)
        self.note(
            "Cleared the dropped things"
            + (f" (a dropped person stays: {people})" if people else "")
        )

    def teleport(self, where: str) -> bool:
        if where not in g.STARTS:
            return False
        lvl, x, y, z, yaw = g.STARTS[where]
        with self.nav:
            self.path, self.goal = [], None
        self.keys = (0.0, 0.0, False, time.time())
        p = _pose(x, y, z + 0.05, yaw=yaw)
        p.name = self.robot
        self.cancel_goto("A new start")
        ok = self.call(f"/world/{self.world}/set_pose", p)
        if not ok:
            self.note(f"Could not move to {where}")
        else:
            self.reset_pub.publish(String(data=where))  # the gate's flight phase: drive again
            # go_to: the level's map, and the chair's place on it for the localisation, once
            # the odometry has the chair there (go_to carries the place on by the odometry since)
            t0 = time.time()
            while time.time() - t0 < 5.0 and not (
                self.pose and math.hypot(self.pose[0] - x, self.pose[1] - y) < 0.5
            ):
                time.sleep(0.1)
            time.sleep(0.5)
            self.goto_pub.publish(String(data=f"here {lvl} {x:.3f} {y:.3f} {yaw:.4f}"))
        return ok

    def set_mode(self, want: str) -> None:
        """MANA off: the mode goes to the chair. MANA on: the tracks or wheels are asked of MANA
        (UserCommand TRACKS: its manual mode on tracks, which its gate then drives; drive:
        AUTOMATIC, MANA's own choice again); standing or reclining, where MANA lets it, is held
        until a drive key."""
        if not self.mana_on:
            if want in g.MODES:
                self.posture = None
                self.mode_pub.publish(String(data=want))
                self.note(f"Mode: {want} (MANA off)")
            return
        if want in ("stair", "drive"):
            self.posture = None
            self.mode_pub.publish(String(data=self.mana_mode))
            self.user_command(UserCommand.TRACKS if want == "stair" else UserCommand.AUTOMATIC)
            self.note(
                "Asked MANA for the tracks" if want == "stair" else "MANA chooses wheels or tracks"
            )
            return
        pitch = self.pose[4] if self.pose else 0.0
        ok, why = g.mode_allowed(want, self.speed, pitch, self.fresh_request())
        if not ok:
            self.note(f"MANA: no {want} mode now: {why}")
            self.spoken_n += 1
            self.spoken.append({"n": self.spoken_n, "text": f"No {want} mode: {why}",
                                "speak": True, "urgent": False})  # fmt: skip
            return
        self.posture = want
        self.mode_pub.publish(String(data=want))
        self.note(f"Mode: {want}")

    def user_command(self, command: int) -> None:
        m = UserCommand(command=command, source=UserCommand.TOUCH, trust=1.0)
        m.header.stamp = self.get_clock().now().to_msg()
        self.user_pub.publish(m)

    def question(self) -> str | None:
        """A question waiting for the player's yes or no: go_to's (asking), or MANA's own (its
        stop before stairs down asks for a yes)."""
        s = self.goto_status if self.goto_ready() else None
        if s and s.get("state") == "asking" and not self.auto:
            return s.get("text") or "Go on?"  # (with the autopilot: the map's card asks)
        req = self.fresh_request()
        if self.mana_on and req and "say yes" in req[2].lower():
            return req[2]
        return None

    def answer(self, yes: bool) -> None:
        """Y or N: to go_to when it asks (it passes the yes on to MANA), else to MANA."""
        s = self.goto_status if self.goto_ready() else None
        word = "yes" if yes else "no"
        if s and s.get("state") == "asking":
            self.goto_pub.publish(String(data=word))
        else:
            self.user_command(ANSWERS[word])
        self.note(f"You said {word}")

    def auto_goto(self, m: dict) -> None:
        """The autopilot to a place ({"place": "room 305"}) or a map point ({"level", "x", "y"}),
        through go_to; without go_to running, a place on this floor is driven to here."""
        if m.get("cancel"):
            self.cancel_goto("Cancelled")
            return
        if not self.mana_on:  # the autopilot drives only through MANA
            self.note("The autopilot needs MANA on")
            return
        self.release_posture()
        place = str(m.get("place") or m.get("name") or "").strip()[:80]
        if not self.goto_ready():
            if place:
                self.go_to(place)
            else:
                self.note("The autopilot is not ready yet (Nav2 starting)")
            return
        if place:
            text = place
        else:
            lvl = m.get("level")
            x, y = g.finite(m.get("x"), math.nan), g.finite(m.get("y"), math.nan)
            if not (isinstance(lvl, int) and lvl in self.levels and math.isfinite(x + y)):
                return
            text = f"point {lvl} {x:.2f} {y:.2f}{m.get('via', '')}"
        with self.nav:
            self.path, self.goal = [], None
        self.trip_from = (self.goto_status or {}).get("trip", 0) + 1
        self.last_goal = m
        self.auto = True
        self.goto_pub.publish(String(data=text))
        self.note(f"Autopilot: {place or 'the point on the map'}, through MANA")

    def go_to(self, text: str) -> None:
        name = g.destination_key(text, self.dests)
        if not name:
            self.note(f"No place called '{text}'")
            return
        d = self.dests[name]
        if not self.pose:
            return
        x, y, z, _, _ = self.pose
        lvl = g.level_of(z, self.levels)
        if d["level"] != lvl:
            floor = self.levels[d["level"]]["name"]
            self.note(f"{name.replace('_', ' ')} is on {floor}: take the lift or a start point")
            return
        path = self.plan(lvl, (x, y), (d["x"], d["y"]))
        if not path:
            self.note(f"No way to {name.replace('_', ' ')} on this floor's map")
            return
        with self.nav:
            self.goal, self.path = (name, lvl, d["x"], d["y"]), path
        self.note(f"Going to {name.replace('_', ' ')} ({len(path)} points), through MANA")

    def plan(self, lvl: int, a: tuple, b: tuple) -> list:
        pts = g.plan_path(self.grids[lvl], self.ginfo[lvl], a, b)
        return pts[::3] + pts[-1:] if pts else []

    # ---- the state for the page

    def state(self) -> dict:
        d = g.decision(self.fresh_request())
        x, y, z, h, pitch = self.pose or (0.0, 0.0, 0.0, 0.0, 0.0)
        lvl = g.level_of(z, self.levels)
        near = [(round(px, 2), round(py, 2)) for _, (px, py) in self.people(lvl)
                if abs(px - x) < 40 and abs(py - y) < 40]  # fmt: skip
        m = None
        if self.mission:
            mm = g.MISSIONS[self.mission[0]]
            end = self.mission[2] or time.time()
            m = {
                "id": self.mission[0],
                "title": mm.title,
                "hint": mm.hint,
                "goal": mm.goal,
                "s": round(end - self.mission[1]),
                "done": bool(self.mission[2]),
            }
        req = self.fresh_request()
        return {
            "t": "state",
            "now": time.time(),
            "flight": self.flight,
            "cam": "rear" if self.rear_shown() else "front",
            "view": self.view,
            "indoors": indoors(lvl, x, y),
            "stairwell_cam": stairwell_cam(x, y, z, self.orbit) is not None,
            # the stairs banner: the gate's phase, MANA's request and question, the height
            "stage": (
                stage := self.banner.update(self.flight, req, self.question(), z, time.time())
            ),
            "auto": self.auto,
            "ask": self.question(),
            "mana": {"stop": bool(req[0]), "reason": req[2], "tracks": req[3] == 1}
            if req
            else None,
            "sim": round(self.sim_t, 2),
            "pose": [round(x, 2), round(y, 2), round(z, 2), round(h, 3)],
            "level": lvl,
            "floor": self.levels[lvl]["name"],
            "speed": round(self.speed, 2),
            "sent": [round(v, 2) for v in self.sent],
            "mana_on": self.mana_on,
            "decision": {"state": d.state, "percent": d.percent, "why": d.why},
            "why_shown": g.reason_shown(stage, d),  # MANA's reason under the pill
            "seen": self.seen_now(),  # the camera views' "MANA sees" panel
            # the big line: STOP only for a chair MANA holds still (game.headline)
            "headline": g.headline(
                d,
                self.flight,
                self.sent,
                g.drive_line(self.drv, self.sent, self.mana_on)[1],
                self.mana_on,
            ),
            "gate_note": self.gate_note,
            "mobility": self.mobility,
            "chair_mode": g.chair_mode_text(self.chair_mode),
            "drive": self.drive_state(),
            "spoken": self.spoken[-4:],
            "notes": self.shown_notes()[-3:],
            "counters": self.counters.as_dict(),
            "people": near,
            "drops": [
                [k, round(px, 2), round(py, 2)]
                for k, px, py, pl in self.drops.values()
                if pl == lvl
            ],  # fmt: skip
            "goal": list(self.goal) if self.goal else None,
            "path": [[round(a, 1), round(b, 1)] for a, b in self.path[::3]],
            "mission": m,
            # g2 map: the route per floor; nav (goal, state, leg, eta_s, dist_m, next...); the
            # people and dropped things on every floor for the full map
            # the route and nav: go_to's while the autopilot drives, else the map's own
            **(self.goto_view.state_fields() if self.auto else self.navi.state_fields()),
            **self.map_things(),
            "fps": {str(k): round(v, 1) for k, v in self.fps.items()},
            "latency_ms": self.median(self.latency_ms),
            "key_to_motion_ms": self.median(self.key_to_cmd_ms),
        }

    def map_things(self) -> dict:
        """g2 map: people [level, x, y] and dropped things [level, kind, x, y] on every floor."""
        people = [[w.level, *(round(v, 2) for v in w.where(self.sim_t))] for w in self.walkers]
        drops = [[pl, k, round(px, 2), round(py, 2)] for k, px, py, pl in self.drops.values()]
        people += [[pl, px, py] for pl, k, px, py in drops if k == "person"]
        return {"map_people": people, "map_drops": drops}

    @staticmethod
    def median(v: list) -> float | None:
        return round(float(np.median(v)), 1) if v else None

    def new_scene(self) -> None:
        """A start point or a mission: a new drive. The notes of the set-up go, the counters
        start from zero (a stop already going on is not counted), and nothing is counted for a
        second, once the chair is there (the odometry may still give the pose from before)."""
        self.notes = []
        self.counters, self.score_from = g.Counters(), time.time() + 1.0
        self.write_log(event="new scene: notes cleared, counters from zero")

    @staticmethod
    def normalise(m: dict) -> dict:
        """The flat message forms ({"t": "goto", "place": ...}, {"t": "goto", "cancel": true},
        {"t": "answer", "yes": true}, {"t": "auto", "on": true}) as this node takes them."""
        if "t" in m:
            return m
        if isinstance(m.get("goto"), dict):
            return {"t": "goto", **m["goto"]}
        if m.get("goto") == "cancel":
            return {"t": "goto", "cancel": True}
        return m

    def on_map(self, kind: str, v) -> None:
        """The page's map messages (game_map.page_message): go to a place or a point on any
        floor (with the autopilot: go_to drives, through MANA; without: the route is shown
        and the player drives), or cancel; the autopilot on or off; the answer to a question."""
        if kind == "goto" and v == "cancel":
            self.cancel_goto("Cancelled")
            self.navi.cancel("Cancelled")
        elif kind == "goto" and self.pose:
            if v["auto"] and not self.mana_on:  # the route is shown; the autopilot needs MANA
                self.note("The autopilot needs MANA on: the route is shown, you drive")
                v = {**v, "auto": False}
            if v["auto"]:
                self.release_posture()
            if v["auto"] and self.goto_ready():
                self.navi.cancel("")
                via = f" by {v['via']}" if v.get("via") else ""
                goal = {"place": v["place"] + via} if "place" in v else {**v, "via": via}
                self.auto_goto(goal)
                return
            target = v["place"] if "place" in v else (v["level"], v["x"], v["y"])
            if why := self.navi.set_goal(self.here()[:3], target, v["auto"], v.get("via")):
                self.note(why)
        elif kind == "auto":
            if v and not self.mana_on:
                self.note("The autopilot needs MANA on")
                v = False
            if v:
                self.release_posture()
            if v and self.last_goal and self.goto_ready() and not self.auto:
                self.auto_goto(self.last_goal)
            elif not v:
                self.cancel_goto("Autopilot off")
            self.navi.set_auto(v and not self.auto, "Stopped")
        elif kind == "answer":
            self.answer(v == "yes")

    def on_page(self, m: dict) -> None:
        if nm := gm.page_message(m):  # the map page's messages
            return self.on_map(*nm)
        m = self.normalise(m)
        t = m.get("t")
        if t == "keys":
            fwd, turn = g.finite(m.get("fwd")), g.finite(m.get("turn"))
            if fwd > 0 and self.keys[0] <= 0 and abs(self.speed) < 0.02:
                self._key_wait = time.time()
            self.keys = (fwd, turn, bool(m.get("fast")), time.time())
        elif t == "stop":
            self.cancel_goto("Stop")
            self.navi.set_auto(False, "Stop")  # g2 map
        elif t == "mana":
            if not isinstance(m.get("on"), bool):
                return
            self.mana_on = m["on"]
            if not self.mana_on:  # the autopilot drives only through MANA: it ends here
                self.cancel_goto("MANA off")
                self.navi.set_auto(False, "MANA off")
            if self.mana_on and self.posture is None:  # the chair in MANA's mode again
                self.mode_pub.publish(String(data=self.mana_mode))
            self.note("MANA ON: every command goes through MANA" if self.mana_on
                      else "MANA OFF: commands go straight to the chair")  # fmt: skip
        elif t == "mode":
            self.set_mode(str(m.get("mode")))
        elif t == "drop":
            self.drop(str(m.get("what")))
        elif t == "clear":
            self.clear_drops()
        elif t == "start":  # the new scene once the chair is there; a failed move keeps the old
            where = str(m.get("where"))
            if self.teleport(where):
                self.new_scene()
                self.note(f"Moved to {where}")
        elif t == "mission":
            mid = str(m.get("id"))
            if mid in g.MISSIONS and self.teleport(g.MISSIONS[mid].start):
                self.new_scene()
                self.mission = (mid, time.time(), None)
                self.note(f"Mission: {g.MISSIONS[mid].title}. {g.MISSIONS[mid].hint}")
        elif t == "goto":
            self.auto_goto(m)
        elif t == "answer":
            if isinstance(m.get("yes"), bool):
                self.answer(m["yes"])
        elif t == "auto":
            if m.get("on") is False:
                self.cancel_goto("Autopilot off")
            elif m.get("on") is True and self.last_goal and not self.auto:
                self.auto_goto(self.last_goal)
        elif t == "cam":
            o = self.orbit
            o.yaw += g.finite(m.get("dyaw"))
            o.pitch += g.finite(m.get("dpitch"))
            o.dist *= g.finite(m.get("zoom"), 1.0) or 1.0
            if m.get("reset"):  # C: the chase view as at the start
                self.orbit = o = g.Orbit()
                self.saved_orbit, self.view = None, "chase"
            o.clamp()
            self.sync_orbit()
        elif t == "view":
            if (v := g.view_of(m.get("view"))) is not None:
                self.orbit, self.saved_orbit = g.orbit_after_view(
                    self.orbit, self.saved_orbit, self.view, v
                )
                self.view = v
                self.orbit.clamp()
                self.sync_orbit()
        elif t == "latency":
            v = g.finite(m.get("ms"), -1.0)
            if 0 <= v < 5000:
                self.latency_ms.append(v)
                del self.latency_ms[:-100]


class Web:
    """The aiohttp side: the page, the maps, and one websocket per player."""

    def __init__(self, game: Game):
        self.g = game
        self.window: dict = {}  # websocket: frames on the way
        self.driver_ws = None
        self.pool = ThreadPoolExecutor(max_workers=1)  # the page's actions: in order, off the loop
        self.app = web.Application(middlewares=[self.keyed])
        self.app.add_routes([
            web.get("/", self.page),
            web.get("/ws", self.ws),
            web.get("/maps.json", self.maps),
            web.get("/map/{level}.png", self.map_png),
            web.get("/static/{name}", self.static),  # g2 map: game_map.js, game_map.css
            web.post("/api/restart", self.restart),  # the page's Restart button
        ])  # fmt: skip

    def key(self) -> str | None:
        try:
            return Path(self.g.key_file).read_text(encoding="utf-8").strip() or None
        except OSError:
            return None

    @web.middleware
    async def keyed(self, request, handler):
        key = self.key()
        given = request.query.get("k", "")
        if not g.key_ok(key, given, request.cookies.get("mana_k", "")):
            return web.Response(status=403, text="This page needs the demo's access key.\n")
        if given and request.method == "GET" and request.path == "/":
            resp = web.Response(
                status=302, headers={"Location": "/"}
            )  # the cookie from now on, and the key off the address bar
            resp.set_cookie("mana_k", key, httponly=True, secure=True, samesite="Strict")
            return resp
        return await handler(request)

    async def page(self, request):
        r = web.FileResponse(self.g.web / WEB)
        r.headers["Cache-Control"] = "no-store"
        return r

    async def maps(self, request):
        out = {}
        for k, lv in self.g.levels.items():
            info, grid = self.g.ginfo[k], self.g.grids[k]
            out[k] = {"name": lv["name"], "z": lv["z"], "res": info["resolution"],
                      "origin": info["origin"], "w": grid.shape[1], "h": grid.shape[0]}  # fmt: skip
        dests = {n: [d["level"], d["x"], d["y"]] for n, d in self.g.dests.items()}
        missions = {k: m.title for k, m in g.MISSIONS.items()}
        return web.json_response({"levels": out, "dests": dests, "missions": missions,
                                  "starts": list(g.STARTS),
                                  # sent once: the page's places and the connectors
                                  "places": self.g.places,
                                  "connectors": gm.connectors(self.g.graph)})  # fmt: skip

    async def restart(self, request):
        """The page's Restart: a request file in the game's out folder, which the lab's
        restart watcher (scripts/restart_watch.sh) turns into a full stop and start of the
        game. The key is checked as for every request (keyed)."""
        out = Path(os.environ.get("MANA_GAME_OUT", "/ws/out"))
        (out / "RESTART").write_text(f"{time.time():.0f}\n", encoding="utf-8")
        return web.json_response({"ok": True})

    async def static(self, request):  # the map's own script and style, nothing else
        name = request.match_info["name"]
        if name not in ("game_map.js", "game_map.css"):
            raise web.HTTPNotFound()
        r = web.FileResponse(self.g.web / name)
        r.headers["Cache-Control"] = "no-store"
        return r

    async def map_png(self, request):
        k = int(request.match_info["level"])
        if k not in self.g.levels:
            raise web.HTTPNotFound()
        info = yaml.safe_load((self.g.maps / self.g.levels[k]["map"]).read_text())
        return web.FileResponse(self.g.maps / info["image"])

    async def ws(self, request):
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=1 << 16, compress=False)  # JPEGs
        await ws.prepare(request)
        self.window[ws] = 0  # frames sent and not yet shown by the page
        sender = asyncio.create_task(self.send_loop(ws))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                except ValueError:
                    continue
                if not isinstance(m, dict):
                    continue
                t = m.get("t")
                if t == "ping":
                    await ws.send_str(json.dumps({"t": "pong", "c": m.get("c"), "s": time.time()}))
                elif t == "ack":
                    self.window[ws] = max(0, self.window[ws] - 1)
                elif t == "keys":
                    # the last page to press a key drives; the others' idle heartbeats do not
                    # stop it
                    if m.get("fwd") or m.get("turn") or self.driver_ws in (None, ws):
                        self.driver_ws = ws if (m.get("fwd") or m.get("turn")) else self.driver_ws
                        self.g.on_page(m)
                elif t in ("cam", "view", "latency", "mana") or any(
                    k in m for k in ("answer", "auto")
                ):
                    self.g.on_page(m)
                elif t == "stop":  # now, and again after a "go to" still being planned
                    self.g.on_page(m)
                    self.submit(m)
                else:  # Gazebo service calls and path plans: not awaited, the loop reads on
                    self.submit(m)
        finally:
            sender.cancel()
            self.window.pop(ws, None)
            if self.driver_ws in (None, ws):
                self.driver_ws = None
                self.g.keys = (0.0, 0.0, False, 0.0)
        return ws

    def submit(self, m: dict) -> None:
        self.pool.submit(self.g.on_page, m).add_done_callback(self.failed)

    def failed(self, f) -> None:
        if f.exception():
            self.g.get_logger().error(f"page action failed: {f.exception()!r}")

    async def send_loop(self, ws):
        """The newest frame of each view whenever the page has shown the ones before (at most
        WINDOW frames on the way), so that a slow link gets fewer frames, not older ones; the
        state 10 times a second."""
        seen = {CHASE: 0, FRONT: 0, DEPTH: 0}
        last_state = last_places = 0.0
        while not ws.closed:
            sent = False
            for ch in (CHASE, FRONT, DEPTH):
                f = self.g.frames[ch]
                if f and f[0] != seen[ch] and self.window.get(ws, 0) < WINDOW:
                    seen[ch] = f[0]
                    self.window[ws] += 1
                    await ws.send_bytes(bytes([ch]) + struct.pack("<d", f[1]) + f[2])
                    sent = True
            if time.time() - last_state >= 0.1:
                last_state = time.time()
                st = self.g.state()
                if last_state - last_places >= PLACES_EVERY_S:
                    st["places"], last_places = self.g.places, last_state
                await ws.send_str(json.dumps(st))
                sent = True
            if not sent:
                await asyncio.sleep(0.004)

    async def fps_loop(self):
        while True:
            await asyncio.sleep(2.0)
            for ch in self.g.fps:
                self.g.fps[ch] = self.g._fcount[ch] / 2.0
                self.g._fcount[ch] = 0
            if int(time.time()) % 20 < 2:
                st = self.g.state()
                self.g.get_logger().info(
                    f"fps {st['fps']} frame delay {st['latency_ms']} ms "
                    f"key to motion {st['key_to_motion_ms']} ms"
                )

    async def run(self):
        g.redact_logs()  # a malformed request's headers are logged by aiohttp: never the key
        runner = web.AppRunner(self.app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, self.g.host, self.g.port).start()
        self.g.get_logger().info(f"game page on http://{self.g.host}:{self.g.port}/ (key needed)")
        await self.fps_loop()


def main(args=None):
    rclpy.init(args=args)
    game = Game()
    threading.Thread(target=rclpy.spin, args=(game,), daemon=True).start()
    try:
        asyncio.run(Web(game).run())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        game.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
