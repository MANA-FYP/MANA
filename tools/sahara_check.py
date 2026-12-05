#!/usr/bin/env python3
"""Checks MANA's sensors on SAHARA in the running simulation (issue #374).

    ros2 launch mana_sim sahara.launch.py headless:=true asked_topic:=drive_wish
    python3 tools/sahara_check.py look          # what the sensors read at the start of each lane
    python3 tools/sahara_check.py climb         # reverse to the stairs under MANA's requests

`route` watches MANA drive SAHARA along mana_route (issue #375):

    ros2 launch mana_sim world.launch.py chair:=sahara headless:=true
    ros2 run mana_core core_node --ros-args --params-file <as the launch says>
    python3 tools/sahara_check.py route         # watch, and stand in for the camera classifiers

`look` moves the chair to a few places in worlds/sahara_sensors.sdf and prints what each sensor
reader reported there.

`climb` is the user and the test bench for one climb, from the origin:
- it asks to reverse (drive_wish) and commands the chair (cmd_vel) with MANA's stop and speed
  limit put on that. Nothing in the repo does this for SAHARA yet: here it is only the test's;
- it stands in for the two cameras' ground classifiers (source CAMERA), as the simulated chair's
  Gazebo scenarios do (mana_sim/scenario_runner.py), from the chair's true place: level ground
  ahead; behind, stairs up until the chair is on the landing (--no-cameras: no stand-in). The 3D
  cameras are the real simulated ones, read by depth_node.
It writes one line a second and every change of request, reason and mode.

`route` commands nothing: MANA's host drives the chair. The program only stands in for the two
cameras' ground classifiers as above (level ground ahead of the front camera; behind, what lies
on mana_route within 5 m of the rear camera, and stairs up until the chair is on their top), and
writes what happens. The run ends well when SAHARA has climbed, is in Drive mode again and the
core asks about the stairs down; it ends badly when the chair leaves the route, falls, is on
wheels on the stairs, or the time runs out.
"""

import argparse
import collections
import math
import statistics
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import ASK_DOWN, Ground
from mana_core.world import Route, Stretch
from mana_sim.gazebo_scenarios import camera_ground
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import String

from mana_msgs.msg import DriveRequest, GroundReport, MotionReport, ObstacleReport

KINDS = {0: "flat", 1: "ramp", 2: "stairs up", 3: "stairs down", 4: "curb", 5: "drop", 255: "?"}
SOURCES = {0: "camera", 1: "3D camera", 2: "lidar", 3: "classifier", 4: "detector"}
# worlds/sahara_sensors.sdf: where `look` puts the chair (name, x, y, z of base_link)
LOOKS = [
    ("start of the obstacle lane, stairs behind", 0.0, 0.0, 0.03),
    ("obstacle lane, nearer the box", 1.0, 0.0, 0.03),
    ("curb lane, curb 2.5 m ahead", 0.0, 6.0, 0.03),
    ("curb lane, curb 1.5 m ahead", 1.0, 6.0, 0.03),
    ("drop lane, edge 2.5 m ahead", 0.0, -6.0, 0.43),
    ("drop lane, edge 1.5 m ahead", 1.0, -6.0, 0.43),
]
FIRST_RISER_X = -1.3
TOP_NOSING_X = FIRST_RISER_X - 7 * 0.28
LANDING_Z = 1.4
# worlds/mana_route.sdf, in world x: what a camera looking along +x can name (route)
ROUTE = (
    (8.0, 12.0, Ground.RAMP),
    (14.0, 18.0, Ground.RAMP),
    (26.0, 26.66, Ground.STAIRS_DOWN),
    (31.0, 31.3, Ground.CURB),
    (38.0, 46.0, Ground.DROP),
)
RISER_1_X, TOP_RISER_X, TOP_Z = 22.0, 22.66, 0.51
REAR_CAMERA_M, REAR_M = 0.45, 0.46  # behind base_link (config/sahara_mounts.yaml)


class Check(Node):
    def __init__(self):
        super().__init__(
            "sahara_check", parameter_overrides=[Parameter("use_sim_time", value=True)]
        )
        self.seen: list = []
        self.odom = None
        self.request = None
        self.status = ""
        self.slope = math.nan
        self.body = math.nan
        self.fix = None
        self.create_subscription(GroundReport, "ground", self.seen.append, 50)
        self.create_subscription(ObstacleReport, "obstacle", self.seen.append, 50)
        self.create_subscription(Odometry, "odom", lambda m: setattr(self, "odom", m), 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(String, "sahara/status", self.on_status, 10)
        self.create_subscription(
            MotionReport, "motion", lambda m: setattr(self, "slope", m.pitch_rad), 10
        )
        self.create_subscription(
            MotionReport, "front/motion", lambda m: setattr(self, "body", m.pitch_rad), 10
        )
        self.create_subscription(NavSatFix, "gps/fix", lambda m: setattr(self, "fix", m), 10)
        self.ground = self.create_publisher(GroundReport, "ground", 10)
        self.rear_ground = self.create_publisher(GroundReport, "rear/ground", 10)
        self.wish = self.create_publisher(Twist, "drive_wish", 10)
        self.cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.last_line = None

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def x(self) -> float:
        return self.odom.pose.pose.position.x

    def z(self) -> float:
        return self.odom.pose.pose.position.z

    def on_request(self, m: DriveRequest) -> None:
        key = (m.mode, m.stop, round(m.speed_limit, 2), m.reason)
        if self.request is None or key != (
            self.request.mode,
            self.request.stop,
            round(self.request.speed_limit, 2),
            self.request.reason,
        ):
            mode = "TRACKS" if m.mode else "WHEELS"
            self.say(f"core: {mode} stop={m.stop} speed={m.speed_limit:.2f} {m.reason!r}")
        self.request = m

    def on_status(self, m: String) -> None:
        word = m.data.split()[0]
        if word != self.status:
            self.say(f"SAHARA: {word}")
        self.status = word

    def say(self, text: str) -> None:
        at = "" if self.odom is None else f" x={self.x():+.2f} z={self.z():.2f}"
        print(f"t={self.now():7.2f}{at}  {text}", flush=True)

    def spin(self, seconds: float, each=None) -> None:
        """For this long of simulation time."""
        end = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if end is None:
                if self.now() == 0.0:
                    continue
                end = self.now() + seconds
            if each:
                each()
            if self.now() >= end:
                return


def summary(reports) -> list[str]:
    """One line per (way, topic, source, kind): how many, and the middle distance and height."""
    groups = collections.defaultdict(list)
    for m in reports:
        way = "behind" if m.behind else "ahead "
        if isinstance(m, GroundReport):
            kind = KINDS[m.ground] if m.trust > 0 else "unknown"
            groups[(way, "ground  ", SOURCES[m.source], kind)].append(
                (m.distance_m, m.step_height_m)
            )
        else:
            groups[(way, "obstacle", SOURCES[m.source], m.label or "-")].append(
                (m.distance_m, math.nan)
            )

    def middle(values) -> str:
        values = [v for v in values if math.isfinite(v)]
        return f"{statistics.median(values):.2f}" if values else "-"

    return [
        f"  {' | '.join(key)}: {len(v)} reports, distance {middle(d for d, _ in v)} m"
        f", height {middle(h for _, h in v)} m"
        for key, v in sorted(groups.items())
    ]


def move(node: Check, x: float, y: float, z: float) -> None:
    request = f'name: "sahara", position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{w: 1.0}}'
    subprocess.run(
        ["gz", "service", "-s", "/world/sahara_sensors/set_pose", "--reqtype", "gz.msgs.Pose"]
        + ["--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", request],
        check=True,
        capture_output=True,
        timeout=30,
    )


def look(node: Check, seconds: float) -> int:
    for name, x, y, z in LOOKS:
        move(node, x, y, z)
        node.spin(3.0)  # settle, and the readers' memory of the last place runs out
        node.seen.clear()
        node.spin(seconds)
        print(f"{name} (base_link at x={node.x():.2f} y={y} z={node.z():.2f})", flush=True)
        print("\n".join(summary(node.seen)) or "  no reports", flush=True)
    fix = node.fix
    print("gps/fix: none" if fix is None else f"gps/fix: {fix.latitude:.6f} {fix.longitude:.6f}")
    return 0


def climb(node: Check, seconds: float, speed: float, cameras: bool) -> int:
    state = {"stand_in": -math.inf, "line": -math.inf, "done_since": None, "top": False}

    def each() -> None:
        if node.odom is None:
            return
        now = node.now()
        state["top"] = state["top"] or (
            node.z() > LANDING_Z - 0.3 and node.x() < TOP_NOSING_X - 0.45
        )
        if cameras and now - state["stand_in"] >= 0.1:
            state["stand_in"] = now
            for behind in (False, True):
                stairs = behind and not state["top"] and node.x() < 0.6
                m = GroundReport(
                    trust=0.9,
                    source=GroundReport.CAMERA,
                    ground=GroundReport.STAIRS_UP if stairs else GroundReport.FLAT,
                    distance_m=math.nan,
                    step_height_m=math.nan,
                )
                m.header.stamp = node.get_clock().now().to_msg()
                (node.rear_ground if behind else node.ground).publish(m)
        r = node.request
        v = 0.0
        # the test's own cap: MANA's limit, only from a request decided for reversing
        if r is not None and r.behind and not r.stop:
            v = -min(speed, r.speed_limit * 1.0)
        landed = state["top"] and node.status == "DRIVE" and r is not None and not r.mode
        node.wish.publish(back(0.0 if landed else -speed))
        node.cmd.publish(back(0.0 if landed else v))
        if landed and state["done_since"] is None:
            state["done_since"] = now
        if now - state["line"] >= 1.0:
            state["line"] = now
            rear = [m for m in node.seen if m.behind and m.source == 1]
            node.seen.clear()
            node.say(
                f"[{node.status}] cmd={v:+.2f} body={math.degrees(node.body):+.1f} "
                f"slope={math.degrees(node.slope):+.1f} deg | rear 3D: " + brief(rear)
            )

    def done_spin() -> None:
        each()
        if state["done_since"] is not None and node.now() - state["done_since"] > 3.0:
            raise StopIteration

    try:
        node.spin(seconds, done_spin)
    except StopIteration:
        pass
    ok = state["done_since"] is not None
    node.say(
        f"{'CLIMBED' if ok else 'DID NOT FINISH'}: top reached={state['top']}, "
        f"body pitch {math.degrees(node.body):+.1f} deg, mode {node.status}"
    )
    return 0 if ok else 1


def route_camera(camera_x: float, on_top: bool) -> Ground:
    """What the stand-in for the rear camera's classifier names, looking along +x."""
    stairs = () if on_top else (Stretch(RISER_1_X, TOP_RISER_X + 5.0, Ground.STAIRS_UP),)
    stretches = tuple(Stretch(*s) for s in ROUTE)
    return camera_ground(Route(46.0, stretches + stairs), camera_x)


def route(node: Check, seconds: float, cameras: bool) -> int:
    state = {"stand_in": -math.inf, "line": -math.inf, "top": False, "asked": None, "end": ""}
    cmd = [0.0]
    node.create_subscription(Twist, "sahara/cmd_vel", lambda m: cmd.__setitem__(0, m.linear.x), 10)

    def each() -> None:
        if node.odom is None:
            return
        now, x, z = node.now(), node.x(), node.z()
        p, q = node.odom.pose.pose.position, node.odom.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        state.setdefault("start", (now, time.monotonic()))
        state["top"] = state["top"] or (z > TOP_Z - 0.1 and x > TOP_RISER_X + 0.45)
        if cameras and now - state["stand_in"] >= 0.1:
            state["stand_in"] = now
            behind = route_camera(x - REAR_CAMERA_M * math.cos(yaw), state["top"])
            for pub, ground in ((node.ground, Ground.FLAT), (node.rear_ground, behind)):
                m = GroundReport(
                    trust=0.9,
                    source=GroundReport.CAMERA,
                    ground=int(ground),
                    distance_m=math.nan,
                    step_height_m=math.nan,
                )
                m.header.stamp = node.get_clock().now().to_msg()
                pub.publish(m)
        r = node.request
        asking = r is not None and r.stop and r.reason.startswith(ASK_DOWN.split(" ahead")[0])
        if not (asking and state["top"] and node.status == "DRIVE"):
            state["asked"] = None
        elif state["asked"] is None:
            state["asked"] = now
        elif now - state["asked"] >= 8.0:
            state["end"] = "ok"
        if abs(p.y) > 1.35:
            state["end"] = f"left the route (y={p.y:+.2f})"
        elif z < -0.3:
            state["end"] = "fell off the route"
        elif node.status == "DRIVE" and not state["top"] and x > RISER_1_X - REAR_M + 0.3:
            state["end"] = "on the stairs on wheels"
        elif state["top"] and x > 26.0 - REAR_M:
            state["end"] = "reached the stairs down"
        if now - state["line"] >= 2.0:
            state["line"] = now
            rear = [m for m in node.seen if m.behind and m.source == 1]
            node.seen.clear()
            node.say(
                f"[{node.status}] y={p.y:+.2f} yaw={math.degrees(yaw):+.0f} cmd={cmd[0]:+.2f} "
                f"slope={math.degrees(node.slope):+.1f} deg | rear 3D: " + brief(rear)
            )
        if state["end"]:
            raise StopIteration

    try:
        node.spin(seconds, each)
    except StopIteration:
        pass
    sim0, wall0 = state.get("start", (0.0, time.monotonic()))
    sim, wall = node.now() - sim0, time.monotonic() - wall0
    ok = state["end"] == "ok"
    node.say(
        f"{'DROVE THE ROUTE' if ok else 'DID NOT FINISH'}: {state['end'] or 'time ran out'}; "
        f"top reached={state['top']}, mode {node.status}, "
        f"{sim:.0f} s of simulation in {wall:.0f} s ({sim / max(wall, 1e-9):.2f} of real time)"
    )
    return 0 if ok else 1


def brief(reports) -> str:
    if not reports:
        return "-"
    m = reports[-1]
    if isinstance(m, ObstacleReport):
        grounds = [r for r in reports if isinstance(r, GroundReport)]
        text = brief(grounds) if grounds else ""
        return f"{text} obstacle {m.label!r} {m.distance_m:.2f} m"
    kind = KINDS[m.ground] if m.trust > 0 else "unknown"
    others = [r for r in reports if isinstance(r, ObstacleReport)]
    text = f"{kind} d={m.distance_m:.2f} h={m.step_height_m:.2f} (n={len(reports) - len(others)})"
    if others:
        text += f" obstacle {others[-1].label!r} {others[-1].distance_m:.2f} m"
    return text


def back(speed_mps: float) -> Twist:
    return Twist(linear=Vector3(x=float(speed_mps)))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("look", "climb", "route"))
    p.add_argument("--seconds", type=float, help="simulation seconds (look: per place)")
    p.add_argument("--speed", type=float, default=0.15, help="climb: the speed asked, backwards")
    p.add_argument(
        "--no-cameras", action="store_true", help="climb, route: no stand-in, the 3D cameras alone"
    )
    a = p.parse_args()
    rclpy.init()
    node = Check()
    try:
        if a.what == "look":
            return look(node, a.seconds or 5.0)
        if a.what == "route":
            return route(node, a.seconds or 300.0, not a.no_cameras)
        return climb(node, a.seconds or 150.0, a.speed, not a.no_cameras)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
