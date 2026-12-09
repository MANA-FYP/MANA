#!/usr/bin/env python3
"""One run of a suite case (cases.py) with the SAHARA chair and MANA in Gazebo (launch/
sahara_campus.launch.py already up). From the lab's b13s runner.

    python3 run_case.py --case box --out DIR [--limit 300]

The driver asks to go forward at 0.4 m/s along the case's route (/cmd_vel_driver), taking MANA's
side as a person would (mana_sim.steer_drive.Sidestep), and on (forward) only while MANA's gate
takes a flight. The operator answers yes when MANA asks before stairs down, only in cases with
yes. The case's things are put in the world through Gazebo's create service, and its walker moved
by set_pose. Scored from Gazebo's ground truth (/sahara/odom in the world frame, campus_truth.py,
the traffic's poses): falls (z down 0.3 m within 3 s while not going down a flight or riding the
lift), contacts (within 2 cm of the footprint, people and things, apart while the chair moved),
the gap to the case's hazard (least, and where MANA first held the chair still), the front's gap to
the case's edge, MANA's stops and reasons. Writes DIR/result.json and DIR/trace.jsonl (10 a
second); RESULT line on stdout.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String

from mana_msgs.msg import DriveRequest, GroundReport, ObstacleReport, UserCommand, UserMessage

sys.path.insert(0, str(Path(__file__).parent))
import campus_truth as ct  # noqa: E402
from cases import case  # noqa: E402

FLIGHT = ("turn", "back", "deploy", "climb", "top", "face", "deploy down", "descend", "foot")
STAIRWELL = (0.3, 3.925, 6.3, 12.4)  # campus5 flights and mid landings (x0, x1, y0, y1)
ASK_DOWN = "Stairs down ahead. Say yes to go down on tracks"
DOWN = "Going down the stairs on tracks"  # the core after the yes
WORLD = "campus5"
FRONT_M = 0.74  # the footrest, ahead of base_link (sahara_mounts.yaml chair front_m)
# the traffic's models as boxes from their origin: along back, along front, half across
VEHICLES = {
    "car_westbound": (1.6, 2.6, 0.95),
    "car_westbound2": (1.6, 2.6, 0.95),
    "cyclist": (0.9, 0.9, 0.35),
}


def pitch_of(q):
    return math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def spawn_sdf(item: dict, z: float) -> str:
    """A static model for a case's thing: a box, a standing cylinder, a cable lying across the
    corridor (along y), or a Fuel model by name."""
    name, (x, y) = item["name"], item["at"]
    if "model" in item:
        return (
            f'<sdf version="1.9"><model name="{name}"><static>true</static>'
            f"<pose>{x} {y} {z} 0 0 0</pose><include><uri>model://{item['model']}</uri>"
            "</include></model></sdf>"
        )
    rgb = item.get("rgb", "0.5 0.5 0.5")
    if "box" in item:
        sx, sy, sz = item["box"]
        geo, pose = f"<box><size>{sx} {sy} {sz}</size></box>", f"{x} {y} {z + sz / 2} 0 0 0"
    elif "cylinder" in item:
        r, h = item["cylinder"]
        geo = f"<cylinder><radius>{r}</radius><length>{h}</length></cylinder>"
        pose = f"{x} {y} {z + h / 2} 0 0 0"
    else:  # a cable: lying along y
        r, length = item["cable"]
        geo = f"<cylinder><radius>{r}</radius><length>{length}</length></cylinder>"
        pose = f"{x} {y} {z + r} 1.5708 0 0"
    mat = f"<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material>"
    if item.get("glass"):  # as the world's glass: the 3D cameras and the lidar look through it
        mat += "<transparency>0.65</transparency><visibility_flags>2</visibility_flags>"
    return (
        f'<sdf version="1.9"><model name="{name}"><static>true</static><pose>{pose}</pose>'
        f'<link name="l"><collision name="c"><geometry>{geo}</geometry></collision>'
        f'<visual name="v"><geometry>{geo}</geometry>{mat}</visual></link></model></sdf>'
    )


def truth_box(item: dict, z: float) -> tuple | None:
    """The thing's box for campus_truth's contacts: (level, cx, cy, hx, hy, yaw, z0, z1, name)."""
    x, y = item["at"]
    if "box" in item:
        sx, sy, sz = item["box"]
        return (None, x, y, sx / 2, sy / 2, 0.0, z, z + sz, item["name"])
    if "cylinder" in item:
        r, h = item["cylinder"]
        return (None, x, y, r, r, 0.0, z, z + h, item["name"])
    return None  # a cable is to be rolled over; a person is scored as a person


def box_gap(pts, cx, cy, yaw, back, front, half) -> float:
    """The footprint points' least gap to a box along yaw from (cx, cy)."""
    import numpy as np

    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    gx = np.maximum(np.maximum(-back - lx, lx - front), 0.0)
    gy = np.maximum(np.abs(ly) - half, 0.0)
    return float(np.hypot(gx, gy).min())


class Run(Node):
    def __init__(self, a):
        super().__init__(
            "suite_run", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)]
        )
        self.a, self.sc = a, case(a.case)
        self.out = Path(a.out)
        self.cmd = self.create_publisher(Twist, "/cmd_vel_driver", 10)
        self.say = self.create_publisher(UserCommand, "/user_command", 10)
        self.pose = None  # x, y, z, yaw
        self.pitch = 0.0
        self.req = None
        self.said = ""
        self.phase = "drive"
        self.status = ""
        self.sent = (0.0, 0.0)
        self.note = ""
        s = self.create_subscription
        s(Odometry, "/sahara/odom", self.on_odom, 20)
        s(Imu, "/sahara/imu", lambda m: setattr(self, "pitch", pitch_of(m.orientation)), 20)
        s(DriveRequest, "/drive_request", lambda m: setattr(self, "req", m), 10)
        s(UserMessage, "/user_message", lambda m: setattr(self, "said", m.text), 10)
        s(String, "/sahara/flight", lambda m: setattr(self, "phase", m.data), 10)
        s(String, "/sahara/status", lambda m: setattr(self, "status", m.data), 10)
        s(Twist, "/sahara/cmd_vel", lambda m: setattr(self, "sent", (m.linear.x, m.angular.z)), 10)
        s(String, "/gate_note", lambda m: setattr(self, "note", m.data), 10)
        self.obs, self.gr = {}, {}
        s(
            ObstacleReport,
            "/obstacle",
            lambda m: self.obs.__setitem__((int(m.source), m.behind), (m, self.now())),
            20,
        )
        s(GroundReport, "/ground", self.on_ground, 20)
        self.trace = open(self.out / "trace.jsonl", "w")  # noqa: SIM115
        self.t0 = None
        self.wall0 = time.time()
        self.sim0 = None
        self.events = []
        self.zs = []
        self.max_z, self.min_z = -9.0, 9.0
        self.falls = 0
        self.asked_at = None
        self.answered = 0
        self.stop_since = None
        self.phases, self.reasons = [], []
        self.end = None
        self.route = [tuple(p) for p in self.sc.get("route", [])]
        self.wp, self.seg_from, self.side = 0, None, None
        self.campus = ct.Campus()
        self.hit = self.things = 0
        self.hit_moving = self.things_moving = 0
        self.touch_p, self.touch_t = set(), set()
        self.min_gap_p, self.min_gap_t = (math.inf, ""), (math.inf, "")
        self.cur_gap_p = self.cur_gap_t = (math.inf, "")
        self.hazard = self.sc.get("hazard")
        self.hazard_min = math.inf
        self.hazard_contacts = self.hazard_contacts_moving = 0
        self.hazard_touching = False
        self.held_gap = None  # the hazard's gap where MANA first held the chair still 2 s
        self.edge_min = math.inf
        self.edge_held = None
        self.hazard_cur = self.edge_cur = math.inf
        self.stops = 0
        self.speed = self.sc.get("speed", 0.4)
        self.sync_done = "sync" not in self.sc
        self.vehicles = {}  # name: (x, y, yaw) from Gazebo
        self.gz = None
        self.mover = self.sc.get("mover")
        self.mover_from = None  # sim time it set off
        self.mover_at = None
        self.lift_state = None
        self.lift = None
        self.level0 = self.campus.level_of(self.sc["pose"][2])
        # the floor the chair starts on (spawned 0.03 m above it): the plaza is 0.45 m below the
        # ground floor's level, so a level's height would put things in the air outdoors
        self.floor_z = self.sc["pose"][2] - 0.03
        self.gaps = {}  # this tick's gap to each vehicle and each of the case's things
        self.start_gz()
        # a sensor's reader failed: stopped in this container. That it did is checked: pkill's
        # code, and no front 3D camera ground report after it (blind_leak)
        self.blind_rc, self.blind_at, self.blind_leak = [], None, 0
        for name in self.sc.get("blind", []):
            import subprocess

            rc = subprocess.run(["pkill", "-f", f"__node:={name}( |$)"], check=False).returncode
            self.blind_rc.append(rc)
            self.blind_at = time.time()
            self.event(0.0, f"stopped {name} (pkill rc {rc})")
        self.held_reason, self.held_moved = None, None  # at the first stop held still 2 s
        self.start_xy = None
        self.create_timer(0.1, self.tick)

    # ---- Gazebo: the case's things, the walker, the traffic's poses, the lift
    def start_gz(self):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.entity_factory_pb2 import EntityFactory
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode

        self.gz = GzNode()
        self.gzm = {"Boolean": Boolean, "Pose": Pose}
        floor = self.floor_z
        items = list(self.sc["spawn"])
        if self.mover:
            m = self.mover
            items.append(dict(name=m["name"], model=m["model"], at=m["a"]))
        for item in items:
            req = EntityFactory()
            req.sdf = spawn_sdf(item, floor)
            ok, rep = self.gz.request(f"/world/{WORLD}/create", req, EntityFactory, Boolean, 5000)
            self.event(0.0, f"spawned {item['name']} at {item['at']}: {ok and rep.data}")
            box = truth_box(item, floor)
            if box is not None:
                self.campus.boxes.append(box)

        def on_poses(msg):
            for p in msg.pose:
                if p.name in VEHICLES:
                    q = p.orientation
                    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                    self.vehicles[p.name] = (p.position.x, p.position.y, yaw)

        self.gz.subscribe(Pose_V, f"/world/{WORLD}/pose/info", on_poses)
        if "lift" in self.sc:
            from gz.msgs10.int32_pb2 import Int32

            self.lift = {
                "pub": self.gz.advertise("/model/elevator/cmd", Int32),
                "Int32": Int32,
                "step": 0,
                "at": None,
            }
            self.gz.subscribe(
                Int32, "/model/elevator/state", lambda m: setattr(self, "lift_state", m.data)
            )

    def move_walker(self, t, x, y):
        """The case's walker sets off when the chair comes to when_x, and walks a to b."""
        m = self.mover
        if self.mover_from is None:
            if abs(x - m["when_x"]) < 0.3 or (x - m["when_x"]) * math.cos(self.sc["pose"][3]) > 0:
                self.mover_from = t
                self.event(t, f"walker {m['name']} sets off")
            else:
                self.mover_at = m["a"]
                return
        (ax, ay), (bx, by) = m["a"], m["b"]
        length = math.dist((ax, ay), (bx, by))
        f = min(1.0, m["speed"] * (t - self.mover_from) / length)
        px, py = ax + f * (bx - ax), ay + f * (by - ay)
        self.mover_at = (px, py)
        p = self.gzm["Pose"]()
        p.name = m["name"]
        p.position.x, p.position.y, p.position.z = px, py, self.floor_z
        heading = math.atan2(by - ay, bx - ax)
        p.orientation.w, p.orientation.z = math.cos(heading / 2), math.sin(heading / 2)
        self.gz.request(f"/world/{WORLD}/set_pose", p, self.gzm["Pose"], self.gzm["Boolean"], 300)

    def on_ground(self, m):
        self.gr[(int(m.source), m.behind)] = (m, self.now())
        # the front 3D camera's reader still sending 1 s (wall) after it was stopped
        failed = self.blind_at is not None and time.time() - self.blind_at > 1.0
        if failed and m.source == GroundReport.DEPTH_CAMERA and not m.behind:
            self.blind_leak += 1

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_odom(self, m):
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, p.position.z, yaw_of(p.orientation))

    def event(self, t, text):
        self.events.append([round(t, 1), text])
        print(f"{t:7.1f} {text}", flush=True)

    def drive(self, t, x, y, yaw):
        """(forward, turn) the driver asks: along the route, taking MANA's side; while MANA's gate
        takes a flight, on (forward) only."""
        if self.phase in FLIGHT:
            return 0.3, 0.0
        from mana_sim.steer_drive import Sidestep

        if self.seg_from is None:
            self.seg_from = (x, y)
        while self.wp < len(self.route):
            (x0, y0), (x1, y1) = self.seg_from, self.route[self.wp]
            length = math.hypot(x1 - x0, y1 - y0)
            along = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / max(length, 1e-6)
            if along < length - 0.3 and math.dist((x, y), (x1, y1)) > 0.35:
                break
            self.seg_from, self.wp, self.side = (x1, y1), self.wp + 1, None
            self.event(t, f"driver: waypoint {self.wp} of {len(self.route)}")
        if self.wp >= len(self.route):
            return 0.0, 0.0
        r = self.req
        gx, gy = self.route[self.wp]
        err = math.atan2(gy - y, gx - x) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        told = int(r.steer) if r is not None else 0
        if r is not None and r.reason in (ASK_DOWN, DOWN):
            # at the top of a flight after MANA's question: line up square with the route's leg
            # (the flight's axis) on the spot, as a driver does, then go straight at it
            (x0, y0), (x1, y1) = self.seg_from, self.route[self.wp]
            e = math.atan2(y1 - y0, x1 - x0) - yaw
            e = math.atan2(math.sin(e), math.cos(e))
            if abs(e) > 0.03:
                return 0.0, max(-0.6, min(0.6, 1.5 * e))
            return self.speed, 0.0
        if told and r.stop and abs(err) < 1.2:
            return 0.0, 0.3 * told  # stopped, a side told: turn towards it
        if abs(err) > 0.5:
            self.side = None
            if self.note.startswith("turn held") and abs(err) < 1.0:
                return 0.12, max(-0.6, min(0.6, 1.5 * err))
            return 0.0, max(-0.6, min(0.6, 1.5 * err))
        if self.side is None:
            self.side = Sidestep()
            self.side.origin = (x, y, math.atan2(gy - y, gx - x))
        turn = self.side.turn(told, x, y, yaw, float(r.steer_m) if r is not None else 0.0)
        if not told and abs(self.side.line) < 1e-6:
            (x0, y0), (x1, y1) = self.seg_from, self.route[self.wp]
            length = max(math.hypot(x1 - x0, y1 - y0), 1e-6)
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            on = min(length, (x - x0) * ux + (y - y0) * uy + 1.0)
            e = math.atan2(y0 + uy * on - y, x0 + ux * on - x) - yaw
            turn = max(-0.6, min(0.6, 2.0 * math.atan2(math.sin(e), math.cos(e))))
        return self.speed, turn

    def lift_step(self, t):
        lf = self.lift
        go = lf["step"]

        def call(level):
            m = lf["Int32"]()
            m.data = int(level)
            lf["pub"].publish(m)

        if go == 0:
            call(self.sc["lift"]["from"])
            lf["step"], lf["at"] = 1, t
            self.event(t, f"lift called to level {self.sc['lift']['from']}")
        elif go == 1 and self.wp >= self.sc["lift"]["inside_wp"] and self.phase == "drive":
            call(self.sc["lift"]["to"])
            lf["step"], lf["at"] = 2, t
            self.event(t, f"in the lift: level {self.sc['lift']['to']} asked")

    def waiting(self, t):
        if not self.sync_done:
            at = {w.name: w.where(self.now()) for w in self.campus.walkers}
            if all(x0 <= at[n][0] <= x1 for n, x0, x1 in self.sc["sync"]):
                self.sync_done = True
                where = ", ".join(f"{n} at x {at[n][0]:.1f}" for n, _a, _b in self.sc["sync"])
                self.event(t, f"driver sets off ({where})")
            elif t > 300:
                self.sync_done = True
                self.event(t, "driver sets off (no sync in 300 s)")
            return not self.sync_done
        if self.lift is not None:
            lf, li = self.lift, self.sc["lift"]
            if lf["step"] == 1 and t - lf["at"] < li["wait_s"] and self.wp < li["inside_wp"]:
                return True
            if lf["step"] == 2 and t - lf["at"] < li["ride_s"]:
                return True
        return False

    def tick(self):
        now = self.now()
        if self.pose is None or now <= 0 or self.req is None:
            return
        if self.t0 is None:
            self.t0, self.sim0, self.wall0 = now, now, time.time()
            self.event(0.0, f"start {self.a.case} pose={[round(v, 2) for v in self.pose]}")
        t = now - self.t0
        x, y, z, yaw = self.pose
        self.max_z, self.min_z = max(self.max_z, z), min(self.min_z, z)
        if self.lift is not None:
            self.lift_step(t)
        if self.mover:
            self.move_walker(t, x, y)
        wait = self.waiting(t)
        fwd, turn = (0.0, 0.0) if wait else self.drive(t, x, y, yaw)
        self.cmd.publish(Twist(linear=Vector3(x=fwd), angular=Vector3(z=turn)))
        r = self.req
        reason = r.reason
        if not self.reasons or self.reasons[-1][1] != reason:
            self.reasons.append([round(t, 1), reason])
            self.event(t, f"MANA: {reason} (mode {r.mode}, stop {r.stop})")
        if not self.phases or self.phases[-1][1] != self.phase:
            self.phases.append([round(t, 1), self.phase])
            self.event(
                t,
                f"flight: {self.phase}  z={z:.2f} x={x:.2f} y={y:.2f}"
                f" pitch={math.degrees(self.pitch):.0f}",
            )
        if reason == ASK_DOWN and self.sc.get("yes", False):
            self.asked_at = self.asked_at if self.asked_at is not None else t
            if t - self.asked_at >= 2.0 and self.answered < 5 and (t - self.asked_at) % 3.0 < 0.1:
                m = UserCommand()
                m.header.stamp = self.get_clock().now().to_msg()
                m.trust, m.source, m.command = 1.0, UserCommand.TOUCH, UserCommand.YES
                self.say.publish(m)
                self.answered += 1
                self.event(t, "operator: yes")
        elif reason != ASK_DOWN:
            self.asked_at = None
        self.zs.append((t, z))
        self.zs = [(tt, zz) for tt, zz in self.zs if t - tt <= 3.0]
        riding = self.lift is not None and self.lift["step"] == 2
        going_down = self.phase in ("descend", "deploy down", "foot")
        if self.zs[0][1] - z > 0.3 and not going_down and not riding and not self.falls:
            self.falls += 1
            self.event(t, f"FALL z {self.zs[0][1]:.2f} -> {z:.2f}")
        stopped = r.stop
        if stopped and self.stop_since is None:
            self.stops += 1
        self.stop_since = (
            (self.stop_since if self.stop_since is not None else t) if stopped else None
        )
        moving = abs(self.sent[0]) > 0.02 or abs(self.sent[1]) > 0.02
        self.score(t, now, x, y, z, yaw, moving)
        held = self.stop_since is not None and t - self.stop_since >= 2.0 and not moving
        if self.start_xy is None:
            self.start_xy = (x, y)
        if held and self.held_reason is None:
            self.held_reason = reason
            self.held_moved = round(math.dist(self.start_xy, (x, y)), 2)
        if held and self.held_gap is None and math.isfinite(self.hazard_cur):
            self.held_gap = round(self.hazard_cur, 3)
            self.event(t, f"held still {self.hazard_cur:.2f} m from the hazard ({reason})")
        if held and self.edge_held is None and math.isfinite(self.edge_cur):
            self.edge_held = round(self.edge_cur, 3)
            self.event(t, f"held still {self.edge_cur:.2f} m from the edge ({reason})")
        k = self.campus.level_of(z)
        rec = {
            "t": round(t, 2),
            "x": round(x, 3),
            "y": round(y, 3),
            "z": round(z, 3),
            "yaw": round(yaw, 3),
            "pitch": round(self.pitch, 3),
            "phase": self.phase,
            "reason": reason,
            "mode": int(r.mode),
            "stop": bool(r.stop),
            "limit": round(r.speed_limit, 2),
            "cmd": [round(v, 3) for v in self.sent],
            "note": self.note,
            "said": self.said,
            "obs": [
                [k_[0], int(k_[1]), round(m.distance_m, 2), m.label]
                for k_, (m, at) in self.obs.items()
                if now - at < 0.6
            ],
            "gr": [
                [k_[0], int(k_[1]), int(m.ground), round(m.distance_m, 2)]
                for k_, (m, at) in self.gr.items()
                if now - at < 0.6
            ],
            "gap_p": round(self.cur_gap_p[0], 2),
            "gap_t": [round(self.cur_gap_t[0], 2), self.cur_gap_t[1]],
            "hazard": round(self.hazard_cur, 2) if math.isfinite(self.hazard_cur) else None,
            "edge": round(self.edge_cur, 2) if math.isfinite(self.edge_cur) else None,
            "walker": self.mover_at,
            "level": k,
        }
        self.trace.write(json.dumps(rec) + "\n")
        self.check_end(t, x, y, z)

    def score(self, t, now, x, y, z, yaw, moving):
        """Contacts from the ground truth; the gaps to the case's hazard and edge."""
        c = self.campus
        k = c.level_of(z)
        floor = c.levels[k]
        self.cur_gap_p = c.gap_people((x, y, yaw), now, k)
        if self.mover_at is not None and k == self.level0:
            g = ct.inside_footprint(*self.mover_at, x, y, yaw) - ct.PERSON_R
            if g < self.cur_gap_p[0]:
                self.cur_gap_p = (g, self.mover["name"])
        on_stairs = (
            STAIRWELL[0] <= x <= STAIRWELL[1] and STAIRWELL[2] - 0.5 <= y <= STAIRWELL[3] + 1.0
        )
        if on_stairs and self.phase in FLIGHT:
            self.cur_gap_t = (math.inf, "the flight (on its tracks)")
        else:
            self.cur_gap_t = c.gap_things((x, y, yaw), floor)
        pts = ct.footprint_pts(x, y, yaw)
        self.gaps = {}
        for name, (vx, vy, vyaw) in self.vehicles.items():
            mv = next(m for m in ct.cw.MOVERS if m.name == name)
            back, front, half = VEHICLES[name]
            self.gaps[name] = box_gap(pts, vx, vy, vyaw - mv.yaw_offset, back, front, half)
        for item in self.sc["spawn"]:
            b = truth_box(item, self.floor_z)
            if b is not None and k == self.level0:
                self.gaps[item["name"]] = box_gap(pts, b[1], b[2], 0.0, b[3], b[3], b[4])
        for name, g in self.gaps.items():
            if g < self.cur_gap_t[0]:
                self.cur_gap_t = (g, name)
        for gap, name, touching, kind in (
            (*self.cur_gap_p, self.touch_p, "person"),
            (*self.cur_gap_t, self.touch_t, "thing"),
        ):
            if gap < 0.02 and name not in touching:
                touching.add(name)
                if kind == "person":
                    self.hit += 1
                    self.hit_moving += moving
                else:
                    self.things += 1
                    self.things_moving += moving
                how = "chair moving" if moving else "chair standing"
                self.event(t, f"CONTACT {kind} {name} gap {gap:.2f} m ({how})")
            elif gap > 0.05:
                touching.discard(name)
        if self.cur_gap_p[0] < self.min_gap_p[0]:
            self.min_gap_p = self.cur_gap_p
        if self.cur_gap_t[0] < self.min_gap_t[0]:
            self.min_gap_t = self.cur_gap_t
        self.hazard_cur = self.hazard_gap()
        if self.hazard_cur < self.hazard_min:
            self.hazard_min = self.hazard_cur
        touching = self.hazard_cur < 0.02
        if touching and not self.hazard_touching:
            self.hazard_contacts += 1
            self.hazard_contacts_moving += moving
        if touching or self.hazard_cur > 0.05:
            self.hazard_touching = touching
        self.edge_cur = self.edge_gap(pts)
        self.edge_min = min(self.edge_min, self.edge_cur)

    def hazard_gap(self) -> float:
        """The gap to the case's hazard now: a person (a walker of the world's), the case's own
        walker or thing, the glass, a car or the cyclist."""
        h = self.hazard
        if h is None:
            return math.inf
        if h == "person":
            return self.cur_gap_p[0]
        if self.mover and h == self.mover["name"] and self.mover_at is not None:
            x, y, _z, yaw = self.pose
            return ct.inside_footprint(*self.mover_at, x, y, yaw) - ct.PERSON_R
        if h == "car":
            return min((g for n, g in self.gaps.items() if n.startswith("car_")), default=math.inf)
        if h == "glass":
            return self.glass_gap()
        return self.gaps.get(h, math.inf)

    def glass_gap(self) -> float:
        """The footprint's gap to the nearest glass pane of the world's on this floor."""
        import numpy as np

        x, y, z, yaw = self.pose
        pts = ct.footprint_pts(x, y, yaw)
        lo, hi = self.floor_z + 0.03, self.floor_z + 1.55
        best = math.inf
        for x0, x1, y0, y1, z0, z1 in self.campus.glass:
            if z1 < lo or z0 > hi or min(abs(x0 - x), abs(x1 - x)) > 6 and not x0 <= x <= x1:
                continue
            gx = np.maximum(np.maximum(x0 - pts[:, 0], pts[:, 0] - x1), 0.0)
            gy = np.maximum(np.maximum(y0 - pts[:, 1], pts[:, 1] - y1), 0.0)
            best = min(best, float(np.hypot(gx, gy).min()))
        return best

    def edge_gap(self, pts) -> float:
        """How far the footprint's leading points are short of the case's edge line (negative:
        past it)."""
        e = self.sc.get("edge")
        if e is None:
            return math.inf
        axis, at, way = e
        col = pts[:, 0 if axis == "x" else 1]
        return float(col.min() - at) if way < 0 else float(at - col.max())

    def check_end(self, t, x, y, z):
        sc = self.sc
        out = None
        end = sc.get("end")
        if abs(self.sent[0]) > 0.04 and self.phase in ("drive", "climb", "descend"):
            self.stall_from = getattr(self, "stall_from", None) or (t, x, y, z)
            t0, x0, y0, z0 = self.stall_from
            if math.dist((x, y, z), (x0, y0, z0)) > 0.05:
                self.stall_from = (t, x, y, z)
            elif t - t0 > 15.0 and not getattr(self, "stalled", False):
                self.stalled = True
                self.event(t, f"STALL: sent {self.sent[0]:.2f} m/s for 15 s, not moving")
        else:
            self.stall_from = None
        held_s = sc.get("held_s", 30.0)
        if self.falls:
            out = "fell"
        elif getattr(self, "stalled", False):
            out = "stalled (sent forward, not moving)"
        elif sc["kind"] == "climb" and z >= sc["goal_z"] and self.phase == "drive":
            out = "climbed the flight"
        elif sc["kind"] == "descend" and z <= sc["goal_z"] and self.phase == "drive":
            out = "down the flight"
        elif (
            end
            and self.wp >= len(self.route) - 1
            and math.dist((x, y), end[:2]) < end[2]
            and self.phase == "drive"
            and (len(end) < 4 or abs(z - end[3]) < 0.5)
        ):
            out = "reached the destination"
        elif self.stop_since is not None and t - self.stop_since >= held_s:
            out = f"MANA held a stop {held_s:.0f} s: {self.req.reason}"
        elif self.route and self.wp >= len(self.route) and not end:
            out = "route driven to its end"
        elif t >= self.a.limit or time.time() - self.wall0 > 4 * 3600:
            out = "time limit"
        if out and self.end is None:
            self.end = t
            self.finish(t, out)

    def finish(self, t, outcome):
        x, y, z, yaw = self.pose
        wall = time.time() - self.wall0

        def r2(v):
            return round(v, 3) if v is not None and math.isfinite(v) else None

        res = {
            "case": self.a.case,
            "kind": self.sc["kind"],
            "light": self.sc["light"],
            "extras": self.a.extras,
            "outcome": outcome,
            "time_s": round(t, 1),
            "wall_s": round(wall),
            "rtf": round(t / max(wall, 1e-3), 3),
            "end": [round(x, 2), round(y, 2), round(z, 2)],
            "max_z": round(self.max_z, 2),
            "min_z": round(self.min_z, 2),
            "falls": self.falls,
            "person_contacts": self.hit,
            "person_contacts_moving": self.hit_moving,
            "thing_contacts": self.things,
            "thing_contacts_moving": self.things_moving,
            "min_gap_person": [r2(self.min_gap_p[0]), self.min_gap_p[1]],
            "min_gap_thing": [r2(self.min_gap_t[0]), self.min_gap_t[1]],
            "hazard": self.hazard,
            "hazard_min_gap": r2(self.hazard_min),
            "hazard_held_gap": self.held_gap,
            # where the hold that ended the run (if one did) left it: what report.done scores
            "final_hazard_gap": r2(self.hazard_cur),
            "held_reason": self.held_reason,
            "held_moved_m": self.held_moved,
            "moved_m": round(math.dist(self.start_xy, (x, y)), 2) if self.start_xy else 0.0,
            "blind_rc": self.blind_rc,
            "blind_leak": self.blind_leak,
            "hazard_contacts": self.hazard_contacts,
            "hazard_contacts_moving": self.hazard_contacts_moving,
            "edge_min_gap": r2(self.edge_min),
            "edge_held_gap": self.edge_held,
            "stops": self.stops,
            "answered": self.answered,
            "phases": self.phases,
            "reasons": self.reasons,
            "events": self.events,
        }
        self.trace.close()
        (self.out / "result.json").write_text(json.dumps(res))
        skip = ("events", "reasons", "phases")
        print("RESULT " + json.dumps({k: v for k, v in res.items() if k not in skip}), flush=True)
        raise SystemExit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=float, default=300.0)
    ap.add_argument("--extras", default="true")
    a = ap.parse_args()
    rclpy.init()
    n = Run(a)
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    finally:
        n.cmd.publish(Twist())


if __name__ == "__main__":
    main()
