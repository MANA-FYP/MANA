"""ROS 2 node: MANA between a driver and the SAHARA chair (sahara_bringup), robot_gate_node's gate
with the chair's two undercarriages and its way of taking stairs (sahara_flight).

The gate of robot_gate_node (the core's drive request, the all-round view, the lidar, the walkers)
with, for the SAHARA chair:

- the core's TRACKS is the chair's stair mode, taken as sahara_flight.Flight decides: turned
  round at the foot of a flight and up it backwards, down it front first after the user's yes;
- what it sends goes to the SAHARA host (sahara_node drive, follow_driver, mode_map false:
  sahara.SaharaHost), the last gate before the chair: the core's stop and speed limit, the
  chair's speeds, the watchdog, the way a request was decided for, the wheels held until stair
  mode is in and no turn on the tracks on a flight are the host's, not repeated here;
- the travel frame: while the chair goes backwards up a flight the driver's forward is the
  chair's backwards; the gate asks the chair to go back (asked), so the core looks behind it
  (core_node rear_sensors, the SAHARA node marking the rear readers' reports behind), the
  all-round view is turned round with it and reported behind (sahara_view.surround_way: the way
  the core looks, also while the driver backs up on the wheels), and a drive request decided for
  the other way is not applied (DriveRequest.behind);
- the posture: in stair mode the chassis leans back about 46 degrees on level ground, so the
  3D camera readers are told their height above the ground, and the all-round points are put
  in the ground's frame before they are read (the core's slope and the readers' pitch come from
  the SAHARA node);
- the object detector's reports pass while the chair goes forwards, when a 3D sensor bears them
  out (sahara_view.detector_passes);
- behind in stair mode on a flight, the backrest's levelled lidar, and atop it its 3D camera too,
  to the core as STAIR_REAR (sahara_flight.stair_rear_on, stair_camera_on,
  sahara_view.stair_rear_pick);
- no turning on the tracks while the chassis is pitched (on a flight).

Topics, beyond robot_gate_node's (remapped in launch/sahara_campus.launch.py):
  cmd_vel_out (/sahara/cmd_vel)   the chair's command (its own frame)
  sahara_mode (/sahara/mode)      std_msgs/String "drive" or "stair", on each change and each 1 s
  sahara_status (/sahara/status)  the chair's mode ("DRIVE", "STAIR", "MOVING ...")
  asked (/sahara/asked)           geometry_msgs/Twist: the move asked of the chair, in its frame
  joint_states                    the rear arm's angle: how far the chair is into stair mode
  ground, obstacle                the core's reports, read: where a step up begins, and what the
                                  3D sensors have in the path
  detector                        the object detector's reports, passed on to obstacle
  flight                          std_msgs/String: the flight's phase ("drive" when none)

The lidar's obstacle reports are the SAHARA node's; here the lidar feeds the all-round view.
"""

import math
from dataclasses import replace

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import NARROW_PASSAGE
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Float32, String

from mana_msgs.msg import DriveRequest, GroundReport, ObstacleReport
from mana_sim import converters as conv
from mana_sim import flight_witness as fw
from mana_sim import sahara_flight as fl
from mana_sim import sahara_view as sv
from mana_sim import surround as sr
from mana_sim.robot_gate_node import RobotGate

ARM_JOINT = "rear_arm_left_joint"
STEP_KEEP_S = 30.0  # a step up read this long ago still counts where it was seen
TOUCH, EDGE = "touch something", "go over an edge"  # in surround's held notes
EDGE_SIDE_M = 3.0  # edges this near decide which way round the chair turns (edge_side)
EDGE_LOW_M = 0.12  # the floor this far below the chair's: an edge (a flight down, a kerb)
DOWN_FRESH_S = 1.0  # the front 3D camera's stairs down this recent: the flight is ahead


class SaharaGate(RobotGate):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        p = self.declare_parameter
        d = fl.FlightSettings()
        self.flight = fl.Flight(
            fl.FlightSettings(
                flat_pitch_rad=p("stair_pitch_rad", d.flat_pitch_rad).value,
                park_m=p("park_m", d.park_m).value,
                back_max_m=p("back_max_m", d.back_max_m).value,
            )
        )
        self.stair_h0 = p("stair_origin_m", -0.206).value  # base origin above the ground
        # on its wheels the chair turns about this point ahead of base_link (sahara_mounts.yaml)
        self.turn_centre_m = p("turn_centre_m", 0.22).value
        # the front 3D camera reader's body_m on the wheels and in stair mode (set_heights)
        self.body_m = tuple(p("front_body_m", [0.29, 0.85]).value)
        self.arm_max = p("stair_arm_rad", math.radians(87.0)).value
        # the 3D cameras (config/sahara_mounts.yaml depth_link, rear_depth_link)
        self.rgbd = {
            "front": list(p("front_camera_xz", [0.45, 1.20]).value),
            "rear": list(p("rear_camera_xz", [-0.45, 1.55]).value),
        }
        # in stair mode the chair leans back: on the ground it reaches 0.38 m ahead of the base
        # origin (the lidar) and 1.33 m behind it (the backrest's top), from the collision shapes
        front, rear = p("stair_footprint", [0.40, 1.34]).value
        self.fp_stair = sr.Footprint(front, rear, self.fp.half_m)
        st = self.sst
        top = p("top_m", 1.6).value  # the chair is 1.55 m high: higher than this passes over it
        self.sst = sr.Settings(
            side_m=st.side_m,
            beside_m=st.beside_m,
            margin_m=st.margin_m,
            horizon_s=st.horizon_s,
            top_m=top,
        )
        # on tracks (a flight ahead, or on it) the floor may rise a riser at once and the
        # flight's slope on from there: the steps are not obstacles, a person on them is
        self.sst_tracks = sr.Settings(
            side_m=st.side_m,
            beside_m=st.beside_m,
            margin_m=st.margin_m,
            horizon_s=st.horizon_s,
            top_m=top,
            min_height_m=p("tracks_rise_m", 0.28).value,
            climb_per_m=p("tracks_climb_per_m", 0.7).value,
        )
        self.step = None  # (time, x, y in odometry) where a step up was read to begin
        self.down_at = -math.inf  # when the front 3D camera last read stairs down or a drop ahead
        self.down_m = math.nan  # and how far from the chair's middle that edge was
        self.status = ""
        self.arm = 0.0  # 0 on the wheels, 1 with the tracks down
        self.reason = ""
        self.pitch = self.roll = 0.0
        self.imu_at = -math.inf
        self.yaw, self.xy, self.speed = 0.0, (0.0, 0.0), 0.0
        self.reversed = False
        self.asked_x = 0.0  # the forward speed asked of the chair, in its frame (/sahara/asked)
        self.behind = False  # the way of the SURROUND report: the way the core looks
        self.held = False
        self.mode_sent, self.mode_at = "", -math.inf
        self.heights: dict[str, float] = {}
        self.solid = (-math.inf, np.zeros((0, 2)), False)  # (time, travel-frame points, reversed)
        self.asked = (0.0, 0.0)
        self.turn_walker = -math.inf  # when a turn asked last swung the chair into a walker's way
        self.seen3d: dict[str, tuple[float, float, str]] = {}  # 3D reports: (time, m, label)
        self.drops = (-math.inf, np.zeros((0, 2)), False)  # the same for edges (sahara_view.drops)
        self.floor = (None, np.zeros((0, 2)))  # (odometry pose, level floor seen: kept_floor)
        self.move_held = (0.0, 0.0)  # (forward, turn) ways held last: sahara_view.gate_hold
        pub = self.create_publisher
        self.mode_pub = pub(String, "sahara_mode", 10)
        self.flight_pub = pub(String, "flight", 10)
        # the all-round view's nearest edge from the chair's middle, for the host's turn at a
        # stairs-down edge (sahara.edge_clear_m)
        self.edge_pub = pub(Float32, "sahara/edge_near", 10)
        self.asked_pub = pub(Twist, "asked", 10)
        self.ground_pub = pub(GroundReport, "ground", 10)  # the kept camera's (flight_witness)
        # behind in Stair mode (urdf/sahara_campus.urdf.xacro): [x, z] of the backrest's 3D camera
        # and of its lidar on the chassis; where the core takes reports from behind from
        self.stair_rear = {
            "camera": tuple(p("stair_rear_camera_xz", [-0.36, 1.40]).value),
            "lidar": tuple(p("stair_rear_lidar_xz", [-0.42, 1.23]).value),
        }
        self.stair_seen: dict[str, tuple[float, ObstacleReport]] = {}  # each sensor's latest
        self.witness = fw.FlightWitness()
        # the front 3D camera's reader only: the rear one is sahara_depth_node, with Stair mode's
        # settings of its own (#401)
        self.readers = {
            "front": AsyncParameterClient(self, p("front_reader", "mana_depth_ground").value)
        }
        sub = self.create_subscription
        sub(String, "sahara_status", lambda m: setattr(self, "status", m.data), 10)
        sub(JointState, "joint_states", self.on_joints, 10)
        if not self.surround:  # robot_gate_node subscribes to odometry only for the view
            sub(Odometry, "odom", self.on_odom, 20)
        sub(GroundReport, "ground", self.on_ground, 10)
        sub(ObstacleReport, "obstacle", self.on_seen, 10)
        sub(ObstacleReport, "detector", self.on_detector, 10)
        sub(LaserScan, "stair_rear/scan", self.on_stair_scan, 10)
        sub(ObstacleReport, "stair_rear/obstacle", self.on_stair_camera, 10)
        sub(String, "reset_flight", self.on_reset, 1)
        self.create_timer(0.5, self.set_heights)

    def on_reset(self, msg: String) -> None:
        """The chair was put somewhere else (the game's new start): drive again from there. Left
        in a flight phase (Gazebo, 9 Dec: a start after a climb kept "climb" and every run after
        it stood with "Drop behind, stopping")."""
        self.flight = fl.Flight(self.flight.st)
        self.step = None
        self.floor = (None, np.zeros((0, 2)))
        self.move_held = (0.0, 0.0)
        self.get_logger().info(f"flight reset: {msg.data}")

    # ---- what the chair is doing

    def facing(self) -> str:
        return "rear" if self.reversed else "front"

    def camera_x(self, name: str) -> float:
        """The camera's place ahead of the base origin on the ground, in the travel frame."""
        x, z = self.rgbd[name]
        gx = float(sv.posture(np.array([[x, 0.0, z]]), *self.lean())[0, 0])
        return -gx if self.reversed else gx

    def on_ground(self, m: GroundReport) -> None:
        """Where a step up the 3D camera looking the way the chair goes reads begins, kept on the
        ground (odometry) for when it is out of sight: the riser while the tracks come down. And
        the camera's stairs going forwards, kept with that place, as the camera's report for the
        same riser read behind (flight_witness)."""
        now, behind = self.now(), bool(m.behind)
        if behind != self.reversed:
            return
        if m.source == GroundReport.CLASSIFIER and m.ground == GroundReport.STAIRS_UP:
            if not behind:
                self.witness.camera_stairs(now, m.trust)
            return
        if m.source != GroundReport.DEPTH_CAMERA:
            return
        if not behind and m.ground in (GroundReport.STAIRS_DOWN, GroundReport.DROP):
            self.down_at = now
            self.down_m = self.camera_x("front") + m.distance_m
        yaw = self.yaw + (math.pi if self.reversed else 0.0)
        cx = self.camera_x(self.facing())
        at = sv.step_ahead(m.ground, m.distance_m, m.step_height_m, cx)
        if at is not None:
            wx, wy = self.xy[0] + at * math.cos(yaw), self.xy[1] + at * math.sin(yaw)
            self.step = (now, wx, wy)
            if not behind:
                had = self.witness.sight
                self.witness.depth_step(now, (wx, wy), yaw, m.step_height_m)
                if self.witness.sight is not had:
                    self.get_logger().info(
                        f"flight seen: riser ({wx:.2f}, {wy:.2f}), {m.step_height_m:.3f} m high",
                        throttle_duration_sec=2.0,
                    )
        if behind and m.ground in (GroundReport.STAIRS_UP, GroundReport.CURB):
            cam = (self.xy[0] + cx * math.cos(yaw), self.xy[1] + cx * math.sin(yaw))
            trust = self.witness.confirms(now, cam, yaw, m.distance_m, m.step_height_m)
            self.get_logger().info(
                f"step behind {m.distance_m:.2f} m, {m.step_height_m:.3f} m high, camera "
                f"({cam[0]:.2f}, {cam[1]:.2f}): kept camera's stairs {trust}",
                throttle_duration_sec=1.0,
            )
            if trust is not None:
                r = GroundReport(source=GroundReport.CAMERA, ground=GroundReport.STAIRS_UP)
                r.header.stamp = self.get_clock().now().to_msg()
                r.header.frame_id = "base_link"
                r.trust, r.behind = float(trust), True
                r.distance_m = r.step_height_m = r.seen_to_m = math.nan
                self.ground_pub.publish(r)

    def on_seen(self, m: ObstacleReport) -> None:
        """The 3D camera's obstacle reports, the way the chair goes: what bears a picture out."""
        if m.source == ObstacleReport.DEPTH_CAMERA and bool(m.behind) == self.reversed:
            self.seen3d["depth"] = (self.now(), m.distance_m, m.label)

    def on_detector(self, m: ObstacleReport) -> None:
        """The front camera's object detector, while the chair goes forwards: a report the 3D
        sensors do not bear out is dropped (sahara_view.detector_confirmed)."""
        now = self.now()
        if sv.detector_passes(self.reversed, now, m.label, m.distance_m, self.seen3d, self.arm):
            self.obstacle.publish(m)

    # ---- behind in Stair mode, atop a flight

    def stair_rear_on(self) -> bool:
        """The Stair-mode rear sensors count: backing up a flight (once the tracks are all on it)
        or on its top landing, the arms all down. They look at the floor, the sky or, at the foot,
        into the steps in any other posture."""
        return fl.stair_rear_on(self.flight.phase, self.flight.on_steps, self.reversed, self.arm)

    def stair_rear_report(self, name: str, m: ObstacleReport) -> None:
        """A Stair-mode rear sensor's obstacle, to the core as one behind from their own source
        (STAIR_REAR, the gap from the chair's end): the nearer of the two sensors' fresh ones, so
        that one does not take the other's place, nor the rear 3D camera's (#401)."""
        lean, h0 = -self.flight.st.flat_pitch_rad, self.stair_h0
        r = ObstacleReport()
        r.header = m.header
        r.trust, r.label, r.bearing_rad = m.trust, m.label, m.bearing_rad
        r.source = ObstacleReport.STAIR_REAR
        r.distance_m = sv.stair_rear_gap(
            m.distance_m, self.stair_rear[name], lean, h0, self.fp_stair.rear_m
        )
        r.behind = True
        now = self.now()
        self.stair_seen[name] = (now, r)
        self.obstacle.publish(sv.stair_rear_pick(self.stair_seen, now, self.max_age_s))

    def on_stair_scan(self, m: LaserScan) -> None:
        if not self.stair_rear_on():
            return
        ranges = list(m.ranges)
        found = conv.nearest_in_path(
            ranges, m.angle_min, m.angle_increment, self.cone_rad, self.obstacle_max_m,
            m.range_min, self.path_half_m, self.passage_m,
        )  # fmt: skip
        if found is None:
            return
        d, bearing, passage = found
        # for the measurement (#398 behind): how long a face the lidar sees round the nearest
        near = [r for r in ranges if math.isfinite(r) and abs(r - d) < 0.15]
        face = len(near) * d * abs(m.angle_increment)
        self.get_logger().info(
            f"stair rear lidar: nearest {d:.2f} m at {bearing:+.2f} rad, face about {face:.2f} m",
            throttle_duration_sec=1.0,
        )
        r = ObstacleReport(trust=self.obstacle_trust, source=ObstacleReport.LIDAR)
        r.header = m.header
        r.distance_m, r.bearing_rad = d, bearing
        r.label = NARROW_PASSAGE if passage else ""
        self.stair_rear_report("lidar", r)

    def on_stair_camera(self, m: ObstacleReport) -> None:
        f, stair = self.flight, self.status.upper().startswith("STAIR")
        pitched = f.pitched(self.pitch, stair)
        if not fl.stair_camera_on(f.phase, f.on_steps, self.reversed, self.arm, pitched):
            return
        if not math.isfinite(m.distance_m):
            return
        self.get_logger().info(
            f"stair rear camera: {m.label or 'obstacle'} {m.distance_m:.2f} m at "
            f"{m.bearing_rad:+.2f} rad",
            throttle_duration_sec=1.0,
        )
        self.stair_rear_report("camera", m)

    def on_joints(self, m: JointState) -> None:
        if ARM_JOINT in m.name and self.arm_max > 0.0:
            a = m.position[m.name.index(ARM_JOINT)]
            self.arm = max(0.0, min(1.0, a / self.arm_max))

    def on_request(self, m: DriveRequest) -> None:
        super().on_request(m)
        self.reason = m.reason

    def on_odom(self, m: Odometry) -> None:
        super().on_odom(m)
        q = m.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.xy = (m.pose.pose.position.x, m.pose.pose.position.y)
        self.speed = m.twist.twist.linear.x

    def lean(self) -> tuple[float, float]:
        """(pitch to the ground, origin height above it) of the chassis in its posture now."""
        return self.arm * self.flight.st.flat_pitch_rad, self.arm * self.stair_h0

    def set_heights(self) -> None:
        """The front 3D camera reader's camera_height_m for the posture (stair mode lowers it:
        the chassis leans back), and its body_m: in stair mode the chair's own raised front is
        in the leaning camera's view (Gazebo, 9 Dec: a "wall" 0.7 m ahead stopped every descent
        that began back from the top edge)."""
        phi, h0 = self.lean()
        body = self.body_m[1] if self.arm > 0.5 else self.body_m[0]
        for n in self.readers:
            x, z = self.rgbd[n]
            h = round(float(sv.posture(np.array([[x, 0.0, z]]), phi, h0)[0, 2]), 2)
            if not self.readers[n].services_are_ready():
                continue
            if abs(h - self.heights.get(n, math.inf)) >= 0.02:
                self.readers[n].set_parameters([Parameter("camera_height_m", value=h)])
                self.heights[n] = h
            if body != self.heights.get(f"{n} body"):
                self.readers[n].set_parameters([Parameter("body_m", value=body)])
                self.heights[f"{n} body"] = body

    def on_imu(self, m: Imu) -> None:
        q = m.orientation
        self.pitch, self.roll = conv.tilt(q.x, q.y, q.z, q.w)
        self.imu_at = self.now()
        self.tilt = (self.pitch, self.roll, self.imu_at)

    def on_scan(self, m: LaserScan) -> None:
        """Into the all-round view and the walker tracker only: the SAHARA node reports what the
        lidar has in the path."""
        if self.surround:
            self.track(m)

    # ---- the all-round view in the travel frame

    def settings(self) -> sr.Settings:
        on_tracks = self.request is not None and self.request[0] == fl.TRACKS
        return self.sst_tracks if on_tracks or self.arm > 0.05 else self.sst

    def footprint(self, reversed_: bool | None = None) -> sr.Footprint:
        """The footprint for the posture: on the wheels, in stair mode, or both while the arms
        move; in the travel frame, or turned round as reversed_ says (False: the chair's frame)."""
        a, b = self.fp, self.fp_stair
        if self.arm > 0.95:
            a = b
        elif self.arm > 0.05:
            a = sr.Footprint(max(a.front_m, b.front_m), max(a.rear_m, b.rear_m), a.half_m)
        rev = self.reversed if reversed_ is None else reversed_
        return sr.Footprint(a.rear_m, a.front_m, a.half_m) if rev else a

    def step_x(self, now: float, reversed_: bool) -> float | None:
        """Where the step up last read begins, ahead in the travel frame now: from where it was
        seen on the ground (odometry), for STEP_KEEP_S, so that it still counts at the riser
        and while the tracks come down, out of the camera's sight; None once behind."""
        if self.step is None or not 0.0 <= now - self.step[0] <= STEP_KEEP_S:
            return None
        yaw = self.yaw + (math.pi if reversed_ else 0.0)
        ahead = (self.step[1] - self.xy[0]) * math.cos(yaw) + (
            self.step[2] - self.xy[1]
        ) * math.sin(yaw)
        return ahead if ahead > -0.5 else None

    def report(self) -> None:
        """The SURROUND report for the way the core looks (sahara_view.surround_way): the points
        in the ground's frame, turned round when that way is behind, so that solid() reads the
        flight's rise ahead; sent with behind set then, to the core's memory of that way."""
        now = self.now()
        # every fresh cloud, with readings or not (RobotGate.view() wants each camera's: not yet
        # measured in the stair posture, where the front ones lean back 0.8 rad)
        fresh = [(n, c[1]) for n, c in self.clouds.items() if 0.0 <= now - c[0] <= self.max_age_s]
        if not fresh:
            return
        # each point's camera (the lidar's points are its own), for the holes the wheels cross
        mount = lambda n: self.cams.get(n, {}).get("mount", self.lidar_mount)  # noqa: E731
        origins = [np.tile([mount(n).x, mount(n).y, mount(n).z], (len(c), 1)) for n, c in fresh]
        pts = sv.posture(np.concatenate([c for _, c in fresh]), *self.lean())
        pose = self.pose_at(now)
        self.floor = (pose, sv.kept_floor(self.floor[1], self.floor[0], pose, pts))
        cams = sv.posture(np.concatenate(origins), *self.lean())
        pts = pts[~sv.slit(pts, cams, self.floor[1])]  # a lift's running clearance: no drop
        # the floor falling away within EDGE_SIDE_M (the chair's own frame): which side it is on
        low = pts[(pts[:, 2] < -EDGE_LOW_M) & (np.abs(pts[:, 0]) < EDGE_SIDE_M)]
        low = low[np.abs(low[:, 1]) < EDGE_SIDE_M]
        self.edge_y = (now, float(np.mean(low[:, 1])) if len(low) >= 20 else 0.0)
        rev, pts, fp = sv.surround_way(pts, self.footprint(False), self.asked_x, self.behind)
        self.behind, st = rev, self.settings()
        xy = sv.solid(pts, fp, st, self.sst_tracks, self.step_x(now, rev))
        self.solid = (now, xy, rev)
        self.drops = (now, sv.drops(pts, sv.contact(self.arm, rev)), rev)
        self.edge_pub.publish(Float32(data=sv.nearest_m(self.drops[1])))
        found = sr.report(xy, fp, st)
        pose = self.pose_at(now)
        motion = sv.walker_check(self.asked)  # in the travel frame
        if motion is not None and rev != self.reversed:
            motion = (-motion[0], motion[1])
        if pose is not None and motion is not None:
            x, y, yaw = pose
            yaw += math.pi if rev else 0.0
            if sv.turn_meets_walker(self.tracker.moving(), (x, y, yaw), fp, motion[1], st):
                self.turn_walker = now
            ahead = sr.meeting(self.tracker.moving(), (x, y, yaw), fp, *motion, st)
            if ahead < found.distance_m or (found.label and ahead <= st.ahead_max_m):
                found = sr.Report(ahead, 0.0, "")
                walkers = [
                    (round(w.x, 2), round(w.y, 2), round(w.vx, 2), round(w.vy, 2), w.seen)
                    for w in self.tracker.moving()
                ]
                self.get_logger().info(
                    f"walker coming into the path {ahead:.2f} m on: {walkers}",
                    throttle_duration_sec=1.0,
                )
        r = ObstacleReport()
        r.header.stamp = self.get_clock().now().to_msg()
        r.header.frame_id = "base_link"
        r.trust, r.source = self.obstacle_trust, ObstacleReport.SURROUND
        r.distance_m, r.bearing_rad, r.label = found.distance_m, found.bearing_rad, found.label
        r.behind = rev
        if not rev:  # what bears the front camera's detector out
            self.seen3d["surround"] = (now, found.distance_m, found.label)
        self.obstacle.publish(r)

    def kept_view(self, kept: tuple, now: float) -> np.ndarray | None:
        """A kept view (time, points, whether turned round) in the travel frame now; None when
        old. The report's way may be other than the travel frame's: the driver backing up on the
        wheels, or the chair standing after a change of way."""
        at, xy, rev = kept
        if not self.surround or not 0.0 <= now - at <= self.max_age_s:
            return None
        return sv.flip(xy) if rev != self.reversed else xy

    def room(self, now: float) -> tuple[float, float] | None:
        """How far the edges are ahead and behind the wheels along the chair (sahara_view.room),
        for the flight's turning round on a landing; None when the view is old."""
        low = self.kept_view(self.drops, now)
        if low is None:
            return None
        edges = sv.room(low, sv.contact(self.arm, self.reversed))
        xy = self.kept_view(self.solid, now)  # and what stands: a wall ahead or behind
        if xy is None:
            return edges
        things = sv.room(xy, self.footprint())
        return min(edges[0], things[0]), min(edges[1], things[1])

    def edge_side(self, now: float) -> float:
        """The side (+1 left, -1 right, 0 none) of the edges the all-round view has within
        EDGE_SIDE_M of the chair, in the chair's own frame."""
        at, y = getattr(self, "edge_y", (-math.inf, 0.0))
        if not 0.0 <= now - at <= self.max_age_s or abs(y) < 0.3:
            return 0.0
        return math.copysign(1.0, y)

    # ---- the gate

    def turn_views(self, now: float) -> list:
        """The all-round view's solid points and edges (None when not fresh), each with the
        footprint and settings a turn on the spot is checked with: about the wheels' pivot on
        the wheels (turn_centre_m ahead in the chair's frame), about the middle in stair mode."""
        c = self.turn_centre_m
        pivot = (-c if self.reversed else c) if self.arm <= 0.05 else 0.0
        return [
            (
                self.kept_view(self.solid, now),
                self.footprint(),
                replace(self.settings(), pivot_m=pivot),
            ),
            (
                self.kept_view(self.drops, now),
                sv.contact(self.arm, self.reversed),
                replace(self.sst, pivot_m=pivot),
            ),
        ]

    def tick(self) -> None:
        now = self.now()
        fresh = self.driver is not None and 0.0 <= now - self.driver_at <= self.lim.watchdog_s
        req = self.request
        req_fresh = req is not None and 0.0 <= now - self.request_at <= self.lim.watchdog_s
        # which way round clears: the same either way the travel frame faces (a half turn keeps
        # left on the left)
        clears = sv.turn_clears(self.turn_views(now)) if self.surround else None
        plan = self.flight.step(
            fl.Sensed(
                now=now,
                driver=self.driver if fresh else None,
                request=(req[0], req[1], self.reason) if req_fresh else None,
                status=self.status,
                pitch=self.pitch,
                yaw=self.yaw,
                xy=self.xy,
                speed=self.speed,
                held=self.held,
                sent=self.sent[0],
                room=self.room(now),
                edge_side=self.edge_side(now),
                down_ahead=0.0 <= now - self.down_at <= DOWN_FRESH_S,
                edge_ahead_m=self.down_m if 0.0 <= now - self.down_at <= DOWN_FRESH_S else math.nan,
                clears=clears,
            )
        )
        self.reversed = plan.reversed
        self.asked = (plan.forward, plan.turn)  # what the driver (or the flight) asks for
        back = -plan.forward if plan.reversed else plan.forward
        self.asked_x = back
        self.behind = sv.way(back, self.behind)  # as core_node takes it, on each ask
        self.asked_pub.publish(Twist(linear=Vector3(x=back), angular=Vector3(z=plan.turn)))
        stair = self.status.upper().startswith("STAIR")
        # the plan, with what the all-round view holds; the core's decision is the host's
        # held in the frame the plan travels in now: the views after the reversal (review of
        # #521: on the tick from TURN to BACK a wall behind was checked as if ahead)
        pitched = self.flight.pitched(self.pitch, stair)
        fwd, turn, why, self.move_held = sv.gate_hold(
            plan.forward,
            plan.turn,
            self.turn_views(now),
            self.flight.edge_holds_forward(plan.phase, pitched),
            self.move_held,
            -1.0 if self.reversed else 1.0,
        )
        self.held = why in (
            sr.HELD_TURN,
            sr.HELD_TURN.replace("touch something", "go over an edge"),
        )
        if turn and 0.0 <= now - self.turn_walker <= self.max_age_s:
            turn, why = 0.0, why or "turn held: a person coming"  # sahara_view.turn_meets_walker
        self.sent = (fwd, turn)
        out = -fwd if self.reversed else fwd
        self.out.publish(Twist(linear=Vector3(x=out), angular=Vector3(z=turn)))
        if not why and 0.0 <= now - self.flight.gave_up_at <= 5.0:
            why = "no room to turn round here: steer the chair"  # sahara_flight, FACE
        self.note.publish(String(data=why))
        if plan.mode != self.mode_sent or now - self.mode_at >= 1.0:
            self.mode_pub.publish(String(data=plan.mode))
            self.mode_sent, self.mode_at = plan.mode, now
        self.flight_pub.publish(String(data=plan.phase))


def main(args=None):
    rclpy.init(args=args)
    node = SaharaGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
