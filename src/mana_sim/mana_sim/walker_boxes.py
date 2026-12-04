"""A box that walks with each person (#378). Gazebo's actors are only drawn: nothing collides with
them. So each actor gets a model with a collision box and nothing drawn, and this moves it along
the actor's own trajectory in simulation time. The lidar and the cameras see the person; the
physics feels the box.

    python3 -m mana_sim.walker_boxes <world.sdf>    # world.launch.py walkers:=true runs it

The box is driven by its velocity (gz VelocityControl), and put back on the walk every MOVE_S.
Putting it there alone is not enough: in Gazebo a box set down inside another did not push it. It
is heavy and has no gravity, so a chair that drives into a person is stopped by them.

A person gives way: while the walk would take the box into the chair, the box waits where it is,
and it is back on the walk once that is clear of the chair. (A box that walked on pushed a standing
chair 6.3 m.) The drawn person cannot be held back: Gazebo's actors keep to their script, so for
that time they are seen walking through the chair.

Gazebo draws a smooth curve through a trajectory's points, so between points that are far apart a
person is not where a straight walk would be. The copy of the world made here has a point every
STEP_S, which holds the person to the straight line, and so to the box.

The time comes from ROS's /clock (the bridge of world.launch.py). With a Gazebo clock subscription
in this process instead, some set_pose_vector calls waited out their whole timeout.
"""

import math
import sys
import xml.etree.ElementTree as ET

from mana_sim.campus import HIP_M, _actor
from mana_sim.city import build

BOX = (0.4, 0.5, 1.7)  # a standing adult: along the walk, across it, height
MASS_KG = 1000.0  # not a person's: heavy, so that a push does not move the box off its walk
STEP_S = 0.2  # between the points of a person's trajectory
MOVE_S = 0.04  # of simulation time between the boxes' moves
# the simulated chair from its centre: to the ends of its tracks, and to the sides of its wheels
CHAIR_HALF = (1.1, 0.41)
CLEAR_M = 0.02  # a box comes no nearer to the chair than this
CHAIR_POSE = "/model/mana_chair/ground_truth"
SUFFIX = "_box"

# (time, (x, y, z, roll, pitch, yaw)) of each point of a trajectory
Track = list[tuple[float, tuple[float, ...]]]


def _between(a: float, b: float, f: float) -> float:
    return a + f * (b - a)


def at(track: Track, t: float) -> tuple[float, ...]:
    """The pose at simulation time t on a trajectory that starts again when it ends: straight
    between its points, turning the shorter way."""
    t %= track[-1][0]
    for (t0, a), (t1, b) in zip(track, track[1:], strict=False):
        if t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            yaw = a[5] + f * math.remainder(b[5] - a[5], math.tau)
            return (*(_between(p, q, f) for p, q in zip(a[:5], b[:5], strict=True)), yaw)
    return track[-1][1]


def dense(track: Track, step_s: float = STEP_S) -> Track:
    """The same walk with a point at least every step_s."""
    out = [track[0]]
    for (t0, _), (t1, b) in zip(track, track[1:], strict=False):
        n = max(1, math.ceil((t1 - t0) / step_s - 1e-6))
        out += [(t, at(track, t)) for t in (_between(t0, t1, i / n) for i in range(1, n))]
        out.append((t1, b))
    return out


def tracks(sdf: str) -> dict[str, Track]:
    """The trajectory of every actor of a world."""
    out = {}
    for actor in ET.fromstring(sdf).iter("actor"):
        points = [
            (float(w.findtext("time")), tuple(float(v) for v in w.findtext("pose").split()))
            for w in actor.iter("waypoint")
        ]
        if points:
            out[actor.get("name")] = points
    return out


def box_pose(walker: tuple[float, ...]) -> tuple[float, float, float, float]:
    """(x, y, z, yaw) of the box of a person at `walker`: standing on the ground the walking
    mesh's origin is HIP_M above, 1 cm clear of it."""
    x, y, z, _, _, yaw = walker
    return x, y, z - HIP_M + BOX[2] / 2 + 0.01, yaw


def velocity(track: Track, t: float) -> tuple[float, float]:
    """(forward, left) speed of a person over the next MOVE_S, in the frame of their heading."""
    a, b = at(track, t), at(track, t + MOVE_S)
    dx, dy = (b[0] - a[0]) / MOVE_S, (b[1] - a[1]) / MOVE_S
    return (
        math.cos(a[5]) * dx + math.sin(a[5]) * dy,
        math.cos(a[5]) * dy - math.sin(a[5]) * dx,
    )


def runs_into(walker: tuple[float, ...], chair: tuple[float, float, float]) -> bool:
    """Whether the box of a person at `walker` would be in the chair at (x, y, yaw)."""
    dx, dy, turn = walker[0] - chair[0], walker[1] - chair[1], walker[5] - chair[2]
    c, s = math.cos(chair[2]), math.sin(chair[2])
    ahead, left = c * dx + s * dy, c * dy - s * dx
    a, b, turned_c, turned_s = BOX[0] / 2, BOX[1] / 2, abs(math.cos(turn)), abs(math.sin(turn))
    return (
        abs(ahead) < CHAIR_HALF[0] + a * turned_c + b * turned_s + CLEAR_M
        and abs(left) < CHAIR_HALF[1] + a * turned_s + b * turned_c + CLEAR_M
    )


def moves(
    walks: dict[str, Track], t: float, chair: tuple[float, float, float] | None
) -> dict[str, tuple[tuple | None, tuple[float, float]]]:
    """For each person at simulation time t: where to put the box (None: it waits for the chair,
    where it is) and its (forward, left) speed until the next move."""
    out = {}
    for name, track in walks.items():
        here, soon = at(track, t), at(track, t + MOVE_S)
        if chair is not None and (runs_into(here, chair) or runs_into(soon, chair)):
            out[name] = (None, (0.0, 0.0))
        else:
            out[name] = (box_pose(here), velocity(track, t))
    return out


def _box_model(name: str, track: Track) -> ET.Element:
    x, y, z, yaw = box_pose(track[0][1])
    size = " ".join(f"{v:g}" for v in BOX)
    a, b, c = BOX
    inertia = "".join(
        f"<{axis}>{MASS_KG * (p * p + q * q) / 12:.1f}</{axis}>"
        for axis, p, q in (("ixx", b, c), ("iyy", a, c), ("izz", a, b))
    )
    return ET.fromstring(
        f'<model name="{name}{SUFFIX}">'
        f"<pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>"
        '<link name="link"><gravity>false</gravity>'
        f"<inertial><mass>{MASS_KG:g}</mass><inertia>{inertia}</inertia></inertial>"
        '<collision name="collision">'
        f"<geometry><box><size>{size}</size></box></geometry>"
        "</collision></link>"
        '<plugin filename="gz-sim-velocity-control-system" '
        'name="gz::sim::systems::VelocityControl">'
        "<initial_linear>0 0 0</initial_linear></plugin></model>"
    )


def with_walkers(sdf: str) -> str:
    """A copy of the world with people walking and a box with each. The city world gets its own
    people (mana_sim.city) if it has none; another world must already have actors."""
    root = ET.fromstring(sdf)
    world = root.find("world")
    if world.find("actor") is None:
        if world.get("name") != "mana_city":
            raise ValueError(
                f"the world {world.get('name')!r} has no people: walkers:=true takes "
                "world:=mana_city, or a world made with --walkers"
            )
        city = build()
        world.extend(ET.fromstring(_actor(city, w)) for w in city.walkers)
    walks = tracks(ET.tostring(root, encoding="unicode"))
    for actor in world.findall("actor"):
        name = actor.get("name")
        if name not in walks:
            continue
        trajectory = actor.find("./script/trajectory")
        for point in trajectory.findall("waypoint"):
            trajectory.remove(point)
        for t, pose in dense(walks[name]):
            point = ET.SubElement(trajectory, "waypoint")
            ET.SubElement(point, "time").text = f"{t:.4f}"
            ET.SubElement(point, "pose").text = " ".join(f"{v:.4f}" for v in pose)
        world.append(_box_model(name, walks[name]))
    return ET.tostring(root, encoding="unicode")


def main(argv=None) -> int:
    import rclpy
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.msgs10.twist_pb2 import Twist
    from gz.transport13 import Node
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.parameter import Parameter

    with open((sys.argv[1:] if argv is None else argv)[0]) as f:
        sdf = f.read()
    world = ET.fromstring(sdf).find("world").get("name")
    walks = tracks(sdf)
    gazebo = Node()
    drive = {name: gazebo.advertise(f"/model/{name}{SUFFIX}/cmd_vel", Twist) for name in walks}
    rclpy.init()
    node = rclpy.create_node(
        "walker_boxes", parameter_overrides=[Parameter("use_sim_time", value=True)]
    )
    state = {"chair": None, "waiting": set()}

    def on_chair(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        state["chair"] = (p.x, p.y, yaw)

    def move():
        t = node.get_clock().now().nanoseconds / 1e9
        req = Pose_V()
        for name, (pose, (forward, left)) in moves(walks, t, state["chair"]).items():
            if (pose is None) != (name in state["waiting"]):
                state["waiting"] ^= {name}
                what = "waits for the chair" if pose is None else "walks on"
                node.get_logger().info(f"t={t:.2f} the box of {name} {what}")
            if pose is not None:
                p = req.pose.add()
                p.name = name + SUFFIX
                p.position.x, p.position.y, p.position.z, yaw = pose
                p.orientation.w, p.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
            speed = Twist()
            speed.linear.x, speed.linear.y = forward, left
            drive[name].publish(speed)
        if req.pose:
            gazebo.request(f"/world/{world}/set_pose_vector", req, Pose_V, Boolean, 1000)

    node.create_subscription(Odometry, CHAIR_POSE, on_chair, 1)
    node.create_timer(MOVE_S, move)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
