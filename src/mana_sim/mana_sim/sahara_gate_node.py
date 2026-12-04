"""ROS 2 node: MANA between a driver and the SAHARA chair (sahara_bringup), robot_gate_node's gate
with the chair's two undercarriages and its way of taking stairs (sahara_flight).

The gate of robot_gate_node (the core's drive request, the all-round view, the lidar, the walkers)
with, for the SAHARA chair:

- the core's TRACKS is the chair's stair mode, taken as sahara_flight.Flight decides: turned
  round at the foot of a flight and up it backwards, down it front first after the user's yes;
  on tracks the forward speed is capped at tracks_mps (the chair's own cap, 0.15 m/s);
- the travel frame: while the chair goes backwards up a flight, the core is told what the rear
  3D camera sees (the front one's reports while going forwards), the all-round view is turned
  round with it, the lidar (at the front) reports nothing in the path, and the driver's forward
  is the chair's backwards;
- the posture: in stair mode the chassis leans back about 46 degrees on level ground, so the
  core is told the slope the chair stands on (the chassis' pitch less its lean in that mode),
  the 3D camera readers the chassis' own pitch and their height above the ground, and the
  all-round points are put in the ground's frame before they are read;
- no turning on the tracks while the chassis is pitched (on a flight).

Topics, beyond robot_gate_node's (remapped in launch/sahara_campus.launch.py):
  cmd_vel_out (/sahara/cmd_vel)   the chair's command (its own frame)
  sahara_mode (/sahara/mode)      std_msgs/String "drive" or "stair", on each change and each 1 s
  sahara_status (/sahara/status)  the chair's mode ("DRIVE", "STAIR", "MOVING ...")
  joint_states                    the rear arm's angle: how far the chair is into stair mode
  front/ground, front/obstacle, front/way, rear/...   the two 3D camera readers' reports, passed
                                  on as ground, obstacle and way for the way the chair travels
  front/motion, rear/motion       to the readers: the chassis' pitch and roll as each camera sees
  flight                          std_msgs/String: the flight's phase ("drive" when none)
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import String

from mana_msgs.msg import DriveRequest, GroundReport, MotionReport, ObstacleReport, WayReport
from mana_sim import converters as conv
from mana_sim import sahara_flight as fl
from mana_sim import sahara_view as sv
from mana_sim import surround as sr
from mana_sim.robot_gate import GateLimits, gate
from mana_sim.robot_gate_node import RobotGate

ARM_JOINT = "rear_arm_left_joint"
STEP_KEEP_S = 30.0  # a step up read this long ago still counts where it was seen
TOUCH, EDGE = "touch something", "go over an edge"  # in surround's held notes


class SaharaGate(RobotGate):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        p = self.declare_parameter
        self.lim = GateLimits(
            self.lim.top_mps,
            self.lim.reverse_mps,
            self.lim.watchdog_s,
            p("tracks_mps", 0.15).value,
        )
        d = fl.FlightSettings()
        self.flight = fl.Flight(
            fl.FlightSettings(
                flat_pitch_rad=p("stair_pitch_rad", d.flat_pitch_rad).value,
                park_m=p("park_m", d.park_m).value,
                back_max_m=p("back_max_m", d.back_max_m).value,
            )
        )
        self.stair_h0 = p("stair_origin_m", -0.206).value  # base origin above the ground
        self.arm_max = p("stair_arm_rad", math.radians(87.0)).value
        self.rgbd = {
            "front": list(p("front_camera_xz", [0.45, 0.95]).value),
            "rear": list(p("rear_camera_xz", [-0.36, 1.40]).value),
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
        self.fronts = sv.Fronts()
        # the core's front ahead of its 3D camera (config: front_wheels_m less depth_camera_m)
        self.core_lead_m = p("core_lead_m", 0.29).value
        self.status = ""
        self.arm = 0.0  # 0 on the wheels, 1 with the tracks down
        self.reason = ""
        self.pitch = self.roll = 0.0
        self.imu_at = -math.inf
        self.yaw, self.xy, self.speed = 0.0, (0.0, 0.0), 0.0
        self.reversed = False
        self.held = False
        self.mode_sent, self.mode_at = "", -math.inf
        self.heights: dict[str, float] = {}
        self.solid = (-math.inf, np.zeros((0, 2)), False)  # (time, travel-frame points, reversed)
        self.asked = (0.0, 0.0)
        self.seen3d: dict[str, tuple[float, float, str]] = {}  # 3D reports: (time, m, label)
        self.drops = (-math.inf, np.zeros((0, 2)), False)  # the same for edges (sahara_view.drops)
        pub = self.create_publisher
        self.mode_pub = pub(String, "sahara_mode", 10)
        self.flight_pub = pub(String, "flight", 10)
        self.ground_pub = pub(GroundReport, "ground", 10)
        self.way_pub = pub(WayReport, "way", 10)
        self.cam_motion = {n: pub(MotionReport, f"{n}/motion", 10) for n in self.rgbd}
        self.readers = {
            n: AsyncParameterClient(self, p(f"{n}_reader", f"mana_depth_ground_{n}").value)
            for n in self.rgbd
        }
        sub = self.create_subscription
        sub(String, "sahara_status", lambda m: setattr(self, "status", m.data), 10)
        sub(JointState, "joint_states", self.on_joints, 10)
        if not self.surround:  # robot_gate_node subscribes to odometry only for the view
            sub(Odometry, "odom", self.on_odom, 20)
        for n in self.rgbd:
            sub(GroundReport, f"{n}/ground", lambda m, n=n: self.relay(n, self.ground_pub, m), 10)
            sub(ObstacleReport, f"{n}/obstacle", lambda m, n=n: self.relay(n, self.obstacle, m), 10)
            sub(WayReport, f"{n}/way", lambda m, n=n: self.relay(n, self.way_pub, m), 10)
        self.create_timer(0.5, self.set_heights)

    # ---- what the chair is doing

    def facing(self) -> str:
        return "rear" if self.reversed else "front"

    def camera_x(self, name: str) -> float:
        """The camera's place ahead of the base origin on the ground, in the travel frame."""
        x, z = self.rgbd[name]
        gx = float(sv.posture(np.array([[x, 0.0, z]]), *self.lean())[0, 0])
        return -gx if self.reversed else gx

    def relay(self, name: str, pub, m) -> None:
        """A report of the camera that looks the way the chair goes, on to the core, its distance
        from the chair's own front in the posture now (to_core); the others are dropped."""
        if name != self.facing():
            return
        ground = isinstance(m, GroundReport)
        stair = self.status.upper().startswith("STAIR")
        if (
            ground
            and m.source == GroundReport.DEPTH_CAMERA
            and self.flight.pitched(self.pitch, stair)
        ):
            # pitched on a flight the camera's height above the ground it looks at is not known
            # (Gazebo, stairs.sdf, 5 Dec: near the top the rear camera was 0.84 m above the landing,
            # read as 0.51 m, the height above the steps; the landing was a "drop" and the core
            # stopped the climb): unknown, as the reader says of a drop read while tipping over
            m.ground, m.trust = GroundReport.UNKNOWN, 0.0
            m.distance_m = m.step_height_m = math.nan
        if hasattr(m, "distance_m") and math.isfinite(m.distance_m):
            front = self.fronts.at(self.arm, self.reversed, body=not ground)
            m.distance_m = sv.to_core(m.distance_m, self.camera_x(name), front, self.core_lead_m)
        if isinstance(m, ObstacleReport):
            now = self.now()
            if m.source == ObstacleReport.DETECTOR:
                seen = [(d, lab) for at, d, lab in self.seen3d.values() if 0.0 <= now - at <= 0.5]
                if not sv.detector_confirmed(m.label, m.distance_m, seen):
                    return  # a picture the 3D sensors do not bear out (sahara_view)
            elif m.source == ObstacleReport.DEPTH_CAMERA:
                self.seen3d["depth"] = (now, m.distance_m, m.label)
        pub.publish(m)
        if ground and m.source == GroundReport.DEPTH_CAMERA:
            # where the step begins, in the travel frame: from the distance as measured
            d = m.distance_m - self.core_lead_m + self.fronts.at(self.arm, self.reversed, False)
            at = sv.step_ahead(m.ground, d, m.step_height_m, 0.0)
            if at is not None:  # kept where it is on the ground, for when it is out of sight
                yaw = self.yaw + (math.pi if self.reversed else 0.0)
                wx, wy = self.xy[0] + at * math.cos(yaw), self.xy[1] + at * math.sin(yaw)
                self.step = (self.now(), wx, wy)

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
        """Each 3D camera reader's camera_height_m for the posture (stair mode lowers the front
        camera and the rear one: the chassis leans back)."""
        phi, h0 = self.lean()
        for n, (x, z) in self.rgbd.items():
            h = round(float(sv.posture(np.array([[x, 0.0, z]]), phi, h0)[0, 2]), 2)
            ready = self.readers[n].services_are_ready()
            if ready and abs(h - self.heights.get(n, math.inf)) >= 0.02:
                self.readers[n].set_parameters([Parameter("camera_height_m", value=h)])
                self.heights[n] = h

    def on_imu(self, m: Imu) -> None:
        q = m.orientation
        pitch, roll = conv.tilt(q.x, q.y, q.z, q.w)
        self.pitch, self.roll, self.imu_at = pitch, roll, self.now()
        self.tilt = (pitch, roll, self.imu_at)
        for n, sign in (("front", 1.0), ("rear", -1.0)):  # the chassis as each camera sees it
            self.cam_motion[n].publish(self._motion(m, sign * pitch, sign * roll))
        slope = pitch - self.lean()[0]  # the ground's slope under the chair
        sign = -1.0 if self.reversed else 1.0
        self.motion.publish(self._motion(m, sign * slope, sign * roll))

    @staticmethod
    def _motion(m: Imu, pitch: float, roll: float) -> MotionReport:
        r = MotionReport()
        r.header = m.header
        r.trust, r.pitch_rad, r.roll_rad, r.wheel_slip = 1.0, pitch, roll, False
        return r

    def on_scan(self, m: LaserScan) -> None:
        if self.reversed:  # the lidar looks the other way: its points only
            if self.surround:
                self.track(m)
            return
        super().on_scan(m)

    # ---- the all-round view in the travel frame

    def settings(self) -> sr.Settings:
        on_tracks = self.request is not None and self.request[0] == fl.TRACKS
        return self.sst_tracks if on_tracks or self.arm > 0.05 else self.sst

    def footprint(self) -> sr.Footprint:
        """The footprint in the travel frame, for the posture: on the wheels, in stair mode, or
        both while the arms move."""
        a, b = self.fp, self.fp_stair
        if self.arm > 0.95:
            a = b
        elif self.arm > 0.05:
            a = sr.Footprint(max(a.front_m, b.front_m), max(a.rear_m, b.rear_m), a.half_m)
        return sr.Footprint(a.rear_m, a.front_m, a.half_m) if self.reversed else a

    def step_x(self, now: float) -> float | None:
        """Where the step up last read begins, ahead in the travel frame now: from where it was
        seen on the ground (odometry), for STEP_KEEP_S, so that it still counts at the riser
        and while the tracks come down, out of the camera's sight; None once behind."""
        if self.step is None or not 0.0 <= now - self.step[0] <= STEP_KEEP_S:
            return None
        yaw = self.yaw + (math.pi if self.reversed else 0.0)
        ahead = (self.step[1] - self.xy[0]) * math.cos(yaw) + (
            self.step[2] - self.xy[1]
        ) * math.sin(yaw)
        return ahead if ahead > -0.5 else None

    def report(self) -> None:
        """The SURROUND report in the travel frame: the points in the ground's frame, turned
        round while the chair goes backwards, so that solid() reads the flight's rise ahead."""
        now = self.now()
        fresh = [c for t, c in self.clouds.values() if 0.0 <= now - t <= self.max_age_s]
        if not fresh:
            return
        pts = sv.posture(np.concatenate(fresh), *self.lean())
        if self.reversed:
            pts = sv.flip(pts)
        fp, st = self.footprint(), self.settings()
        xy = sv.solid(pts, fp, st, self.sst_tracks, self.step_x(now))
        self.solid = (now, xy, self.reversed)
        self.drops = (now, sv.drops(pts, sv.contact(self.arm, self.reversed)), self.reversed)
        found = sr.report(xy, fp, st)
        pose = self.pose_at(now)
        motion = sv.walker_check(self.asked)
        if pose is not None and motion is not None:
            x, y, yaw = pose
            yaw += math.pi if self.reversed else 0.0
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
        self.seen3d["surround"] = (now, found.distance_m, found.label)
        self.obstacle.publish(r)

    # ---- the gate

    def tick(self) -> None:
        now = self.now()
        fresh = self.driver is not None and 0.0 <= now - self.driver_at <= self.lim.watchdog_s
        req = self.request
        req_fresh = req is not None and 0.0 <= now - self.request_at <= self.lim.watchdog_s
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
            )
        )
        self.reversed = plan.reversed
        self.asked = (plan.forward, plan.turn)  # what the driver (or the flight) asks for
        stair = self.status.upper().startswith("STAIR")
        # the plan as the driver's command for the gate: fresh while the plan is
        fwd, turn = gate((plan.forward, plan.turn), now, req, self.request_at, now, self.lim)
        why = ""
        at, xy, rev = self.solid
        if self.surround and 0.0 <= now - at <= self.max_age_s and rev == self.reversed:
            fwd, turn, why = sr.hold(xy, self.footprint(), fwd, turn, self.settings())
        at, low, rev = self.drops
        if self.surround and 0.0 <= now - at <= self.max_age_s and rev == self.reversed:
            # an edge beside or behind: no move that brings the wheels or the tracks nearer it
            # (going down a flight and on one, only the turn: Flight.edge_holds_forward)
            pitched = self.flight.pitched(self.pitch, stair)
            f2, t2, why2 = sr.hold(low, sv.contact(self.arm, self.reversed), fwd, turn, self.sst)
            if not self.flight.edge_holds_forward(plan.phase, pitched):
                f2 = fwd
            if (f2, t2) != (fwd, turn):
                fwd, turn, why = f2, t2, why or why2.replace("touch something", "go over an edge")
        self.held = why in (
            sr.HELD_TURN,
            sr.HELD_TURN.replace("touch something", "go over an edge"),
        )
        if turn and self.flight.pitched(self.pitch, stair):
            turn, why = 0.0, why or "turn held: on the tracks"
        self.sent = (fwd, turn)
        out = -fwd if self.reversed else fwd
        self.out.publish(Twist(linear=Vector3(x=out), angular=Vector3(z=turn)))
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
