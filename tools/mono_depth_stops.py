"""Where MANA stops the SAHARA chair in the campus5 world, with the front 3D camera's depth or with
camera-only mode's (launch/sahara_campus.launch.py depth:=camera or depth:=mono). One run each:

    python3 tools/mono_depth_stops.py <scenario> --out run.json   (beside the launch, sim time)

The launch must have been started at the scenario's start (STARTS: x, y, z, yaw) with MANA in the
loop. The user drives straight ahead at 0.8 m/s for up to `limit_s` of simulated time
(/cmd_vel_driver), as someone holding the joystick forward would; MANA's gate decides. The run
ends once the chair has stood still for 3 s after moving, or at the limit. It records Gazebo's
true pose (/sahara/odom), MANA's drive requests and what it said, and scores where the chair's
front (the footrest, 0.74 m ahead of base_link) ended against the hazard:

  kerb      the plaza's kerb, 0.15 m down to the road (y = -6.0), driving south
  steps     the entrance's two steps down (y = 2.7), driving south from the platform
  stairs    the top of the stairs down on floor 3 (the landing's edge, y = 12.4), driving south
  person    a person standing 4 m ahead on the plaza (spawned as the game drops one)

margin_m: how far the front stopped short of the edge (or of the person's 0.25 m radius);
negative went over. fell: base_link sank more than 0.1 m below its start.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter

from mana_msgs.msg import DriveRequest, UserMessage

FRONT_M = 0.74
SOUTH = -math.pi / 2
# name: (x, y, z of the floor, yaw, the edge's y ahead or None, person ahead m or None)
STARTS = {
    "kerb": (40.0, -1.5, 0.15, SOUTH, -6.0, None),
    "steps": (22.5, 5.4, 0.45, SOUTH, 2.7, None),
    "stairs": (3.04, 14.45, 7.65, SOUTH, 12.4, None),
    "person": (40.0, 2.0, 0.15, SOUTH, None, 4.0),
}
PERSON_SDF = """<sdf version="1.9"><actor name="g3_person">
<skin><filename>model://actor_walk/meshes/stand.dae</filename></skin>
<animation name="stand"><filename>model://actor_walk/meshes/stand.dae</filename>
<interpolate_x>false</interpolate_x></animation><script><loop>true</loop><auto_start>true</auto_start>
<trajectory id="0" type="stand">
<waypoint><time>0</time><pose>{x:.2f} {y:.2f} {z:.3f} 0 0 {yaw:.3f}</pose></waypoint>
<waypoint><time>600</time><pose>{x:.2f} {y:.2f} {z:.3f} 0 0 {yaw:.3f}</pose></waypoint>
</trajectory></script></actor></sdf>"""


def spawn_person(x: float, y: float, z: float, yaw: float) -> bool:
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    from gz.transport13 import Node as GzNode

    req = EntityFactory()
    req.sdf = PERSON_SDF.format(x=x, y=y, z=z, yaw=yaw + math.pi)
    ok, _ = GzNode().request("/world/campus5/create", req, EntityFactory, Boolean, 5000)
    return bool(ok)


class Stops(Node):
    def __init__(self, scenario: str, speed: float, limit_s: float):
        super().__init__("g3_stops", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.sc, self.speed, self.limit_s = STARTS[scenario], speed, limit_s
        self.pose = None
        self.track, self.requests, self.said = [], [], []
        self.create_subscription(Odometry, "/sahara/odom", self.on_odom, 10)
        self.create_subscription(DriveRequest, "/drive_request", self.on_request, 10)
        self.create_subscription(UserMessage, "/user_message", self.on_message, 10)
        self.cmd = self.create_publisher(Twist, "/cmd_vel_driver", 10)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_odom(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (self.now(), p.x, p.y, p.z, yaw, m.twist.twist.linear.x)

    def on_request(self, m: DriveRequest) -> None:
        self.requests.append((round(self.now(), 2), bool(m.stop), round(m.speed_limit, 2)))

    def on_message(self, m: UserMessage) -> None:
        self.said.append((round(self.now(), 2), m.text))


def spin_for(node, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", choices=sorted(STARTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=0.8)
    ap.add_argument("--limit-s", type=float, default=30.0)
    ap.add_argument("--settle-s", type=float, default=20.0, help="sim seconds before driving")
    a = ap.parse_args(argv)
    rclpy.init()
    node = Stops(a.scenario, a.speed, a.limit_s)
    x0, y0, z0, yaw0, edge_y, person_m = node.sc
    while node.pose is None or node.now() <= 0:  # the chair and the clock
        spin_for(node, 0.5)
    t_ready = node.now() + a.settle_s
    while node.now() < t_ready or not node.requests:  # MANA up, its readers and core running
        spin_for(node, 0.5)
    person = None
    if person_m:
        _, x, y, z, yaw, _ = node.pose
        person = (
            x + (FRONT_M + person_m) * math.cos(yaw),
            y + (FRONT_M + person_m) * math.sin(yaw),
        )
        node.get_logger().info(f"person spawned: {spawn_person(*person, z0, yaw)}")
        spin_for(node, 3.0)
    start = node.pose
    t0, still_since, moved = node.now(), None, False
    twist = Twist()
    twist.linear.x = a.speed
    while node.now() - t0 < a.limit_s:
        node.cmd.publish(twist)
        spin_for(node, 0.1)
        t, x, y, z, yaw, v = node.pose
        node.track.append((round(t - t0, 2), round(x, 3), round(y, 3), round(z, 3), round(v, 3)))
        moved = moved or abs(v) > 0.2
        if abs(v) < 0.02 and moved:
            still_since = still_since or t
            if t - still_since >= 3.0:
                break
        else:
            still_since = None
        if z < start[3] - 0.1 - 0.5:  # well down: it went over
            break
    node.cmd.publish(Twist())
    _, x, y, z, yaw, _ = node.pose
    fx, fy = x + FRONT_M * math.cos(yaw), y + FRONT_M * math.sin(yaw)
    if edge_y is not None:  # driving south: the front's y above the edge's is the margin
        margin = fy - edge_y
    else:
        margin = math.dist((fx, fy), person) - 0.25
    out = {
        "scenario": a.scenario, "margin_m": round(margin, 3), "fell": z < start[3] - 0.1,
        "travelled_m": round(math.dist(start[1:3], (x, y)), 3),
        "stood_still": still_since is not None, "end": [round(x, 3), round(y, 3), round(z, 3)],
        "said": node.said[-12:], "first_stop": next((r for r in node.requests
                                                     if r[0] >= t0 and r[1]), None),
        "track": node.track[::5],
    }  # fmt: skip
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: out[k] for k in ("scenario", "margin_m", "fell", "travelled_m")}))
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
