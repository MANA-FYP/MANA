"""Going round a chair in the path, in Gazebo: the scenarios, their world and their pass marks.
Pure Python, no ROS.

The user's ask: "if a chair is ahead it should say move left or right a little until that hazard
is clear and then go ahead". Each run puts chair-sized boxes (0.6 x 0.6 m, 0.9 m high) on flat
ground 20 x 10 m (no ramp, no edge near: only the boxes), the chair facing them 7.7 m off (so the
start-up lines are said before they are near), and is played twice:
- manual: a scripted person drives (the supervisor's channel, cmd_vel/supervisor) at 0.6 m/s and
  does what they hear: "move left a little" turns left a little (at most 0.3 rad) and moves one
  corridor left, "Way clear, go ahead." goes on, "Way ahead blocked, ..." stops
  (steer_drive.Sidestep). The core is in
  manual mode, as for a person who drives.
- auto: nobody drives; the host follows the core's speed and its steer side (world.launch.py
  steer:=true).
- nav2: the Nav2 autopilot (autopilot.launch.py) drives to a goal 1 m past the end, through MANA
  as on the campus (cmd_vel/autopilot, capped by the core), with nav2_params(): no saved map.

steer_runner.py records a run, steer_run.py plays and scores it.
"""

import math
from dataclasses import dataclass

import yaml
from mana_core.steer import GO_AHEAD, LEFT, MOVE, RIGHT

from mana_sim.gazebo_scenarios import Box, _box_sdf

CHAIR = (0.6, 0.6, 0.9)  # a chair, as a box
HALF_LENGTH_M, HALF_WIDTH_M = 1.1, 0.4  # the chair's footprint (config/nav2.yaml): the tracks
BLOCKED = "Way ahead blocked"


PERSON = (0.5, 0.5, 1.7)  # a person, as a box


@dataclass(frozen=True)
class Walker:
    """A person as a box that walks at vx, vy m/s (the world's x along the route, y to the left)
    for distance_m, from when the chair's centre has passed at_x, or, with at_x None, from when
    the first side is heard (something that steps into the side told). Moved by Gazebo's velocity
    control; where it is comes from its own odometry (steer_runner.py)."""

    box: Box
    vx: float
    vy: float
    distance_m: float
    at_x: float | None = None

    def moved(self, walked_m: float) -> Box:
        """Its box once it has walked this far."""
        k = min(max(walked_m, 0.0), self.distance_m) / math.hypot(self.vx, self.vy)
        b = self.box
        return Box(b.name, b.x + self.vx * k, b.size, y=b.y + self.vy * k, color=b.color)


@dataclass(frozen=True)
class FloorItem:
    """A low thing on the floor, as in the floor hazard world (worlds/mana_floor_hazards.sdf): its
    shape and pose, and the patch of floor it covers (along, across) for the contact mark."""

    name: str
    x: float
    y: float
    z: float
    rpy: tuple[float, float, float]
    geometry: str
    covers: tuple[float, float]

    @property
    def box(self) -> Box:
        return Box(self.name, self.x, (*self.covers, 2 * self.z), y=self.y)


@dataclass(frozen=True)
class SteerRun:
    name: str
    boxes: tuple[Box, ...]
    sides: tuple[int, ...]  # the sides that are right to tell; none: no way through, stop
    note: str
    start_x: float = 0.0  # the chair's centre
    end_x: float = 11.0  # and where the run ends, past the boxes
    duration_s: float = 60.0
    walkers: tuple[Walker, ...] = ()
    floor: tuple[FloorItem, ...] = ()
    changes: int = 0  # changes of side allowed (something stepping into the side told: one)
    must_tell: bool = True  # a side must be told (not when a person may cross before it is)
    passes_on: int = 0  # the side the chair must pass on, 0: either
    # a stop before them, told the way is blocked, meets the marks too (the other side may be out
    # of the 3D camera's view once the chair has turned towards the first)
    stop_ok: bool = False

    @property
    def obstacles(self) -> tuple[Box, ...]:
        """Everything that stands still, for the contact and stop marks."""
        return self.boxes + tuple(f.box for f in self.floor)


def _chair(y: float, name: str = "chair", x: float = 8.0) -> Box:
    return Box(name, x, CHAIR, y=y, color=(0.55, 0.35, 0.2))


def _cable(name: str, y: float, length: float, x: float = 8.0, r: float = 0.01) -> FloorItem:
    """A cable lying across the path (along y), centred at y."""
    shape = f"<cylinder><radius>{r:g}</radius><length>{length:g}</length></cylinder>"
    return FloorItem(name, x, y, r, (1.5708, 0.0, 0.0), shape, (2 * r, length))


def _person(name: str, x: float, y: float) -> Box:
    return Box(name, x, PERSON, y=y, color=(0.2, 0.3, 0.7))


# the floor hazard world's bottle and litter (lanes 10 and 11), their near edge 8.0 m ahead here
BOTTLE = FloorItem(
    "bottle",
    8.035,
    0.0,
    0.035,
    (1.5708, 0.0, 0.0),
    "<cylinder><radius>0.035</radius><length>0.25</length></cylinder>",
    (0.07, 0.25),
)
_CAN = "<cylinder><radius>0.033</radius><length>0.12</length></cylinder>"
LITTER = (  # name, x, y, z, roll pitch yaw, shape, the floor it covers
    FloorItem("wrapper", 8.075, 0.25, 0.0025, (0, 0, 0.4), "<box><size>0.15 0.1 0.005</size></box>",
              (0.17, 0.15)),
    FloorItem("paper", 8.3, -0.1, 0.02, (0, 0, 0), "<sphere><radius>0.02</radius></sphere>",
              (0.04, 0.04)),
    FloorItem("cup", 8.45, 0.15, 0.01, (0, 0, 0.3), "<box><size>0.09 0.07 0.02</size></box>",
              (0.1, 0.09)),
    FloorItem("can", 8.7, -0.05, 0.033, (0, 1.5708, 0.5), _CAN, (0.12, 0.1)),
)  # fmt: skip


RUNS = {
    r.name: r
    for r in (
        SteerRun(
            "steer_centre", (_chair(0.0),), (LEFT, RIGHT), "a chair in the middle of the path"
        ),
        SteerRun(
            "steer_left", (_chair(0.35),), (RIGHT,), "a chair 0.35 m left of the middle: go right"
        ),
        SteerRun(
            "steer_right", (_chair(-0.35),), (LEFT,), "a chair 0.35 m right of the middle: go left"
        ),
        SteerRun(
            "steer_gap",
            (_chair(-0.35), _chair(1.9, "chair2")),
            (LEFT,),
            "two chairs with a 1.65 m gap between them, left of the middle: go through it. A 1.45 m"
            " gap whose far chair stood 0.1 m outside the left corridor was not passed (1 Dec): any"
            " turn towards it brought that chair into the corridors",
        ),
        SteerRun(
            "steer_narrow",
            (_chair(0.0), _chair(1.15, "chair2"), _chair(-1.15, "chair3")),
            (),
            "three chairs with gaps of 0.55 m, narrower than the 0.8 m chair: stop before them",
        ),
        SteerRun(
            "steer_gap_part",
            (_chair(-0.35), _chair(1.6, "chair2")),
            (LEFT,),
            "two chairs with a 1.35 m gap, its far side 0.05 m inside the left corridor: the left"
            " corridor is blocked, but a move of less than a corridor gets through",
        ),
        SteerRun(
            "steer_gap_tight",
            (_chair(-0.35), _chair(1.45, "chair2")),
            (LEFT,),
            "two chairs with a 1.2 m gap, 0.3 m wider than the corridor, its far side 0.2 m inside"
            " the left corridor",
        ),
        SteerRun(
            "walk_toward",
            (),
            (LEFT, RIGHT),
            "a person walks towards the chair along its path (0.5 m/s for 3 m), then stands",
            end_x=14.0,
            walkers=(Walker(_person("walker", 14.0, 0.0), -0.5, 0.0, 3.0, at_x=1.0),),
        ),
        SteerRun(
            "walk_across",
            (),
            (LEFT, RIGHT),
            "a person crosses the path from right to left 8 m ahead (0.8 m/s), as the chair comes",
            walkers=(Walker(_person("walker", 8.0, -2.5), 0.0, 0.8, 5.0, at_x=3.0),),
            changes=1,
            must_tell=False,
        ),
        SteerRun(
            "side_blocked",
            (_chair(0.0),),
            (LEFT, RIGHT),
            "a chair in the middle; once the side is told, a group of people 2 m wide steps into"
            " the right side, beside the chair (1 m/s)",
            walkers=(Walker(Box("people", 8.6, (0.5, 2.0, 1.7), y=-3.6), 0.0, 1.0, 1.95),),
            changes=1,
            passes_on=LEFT,
            stop_ok=True,
        ),
        SteerRun(
            "floor_bottle", (), (LEFT, RIGHT), "a bottle lying across the middle", floor=(BOTTLE,)
        ),
        SteerRun(
            "floor_litter", (), (LEFT, RIGHT), "litter in the middle of the path", floor=LITTER
        ),
        SteerRun(
            "floor_cable_part",
            (),
            (LEFT,),
            "a 2 cm cable from the middle to 0.65 m right of it: go left",
            floor=(_cable("cable", -0.3, 0.7),),
        ),
        SteerRun(
            "floor_cable_across",
            (),
            (),
            "a 2 cm cable across the whole path: no way round, stop before it",
            floor=(_cable("cable", 0.0, 8.0),),
        ),
    )
}
ORIGINAL = ("steer_centre", "steer_left", "steer_right", "steer_gap", "steer_narrow")  # of #359


# ---- the world


def world_for(sdf: str, run: SteerRun) -> str:
    """The route's world file with its terrain replaced by flat ground 20 x 10 m, the chair at the
    start and the boxes of the run. The world keeps its name, plugins and sensors."""
    start, end = sdf.index('<link name="terrain">'), sdf.index("</link>")
    ground = (
        '<link name="terrain">\n'
        '        <collision name="ground"><pose>6 0 -0.05 0 0 0</pose>\n'
        "          <geometry><box><size>20 10 0.1</size></box></geometry></collision>\n"
        '        <visual name="ground"><pose>6 0 -0.05 0 0 0</pose>\n'
        "          <geometry><box><size>20 10 0.1</size></box></geometry>\n"
        "          <material><ambient>0.55 0.6 0.55 1</ambient>"
        "<diffuse>0.6 0.7 0.6 1</diffuse></material></visual>\n      "
    )
    out = sdf[:start] + ground + sdf[end:]
    marker = "<pose>1 0 0.38 0 0 0</pose>"
    if out.count(marker) != 1:
        raise ValueError("expected one chair pose in the world file")
    out = out.replace(marker, f"<pose>{run.start_x:g} 0 0.38 0 0 0</pose>")
    extra = "".join(_box_sdf(b) for b in run.boxes)
    extra += "".join(_item_sdf(f) for f in run.floor) + "".join(_walker_sdf(w) for w in run.walkers)
    return out.replace("  </world>", extra + "  </world>")


def _item_sdf(f: FloorItem) -> str:
    shape = f"<geometry>{f.geometry}</geometry>"
    dark = "<material><ambient>0.05 0.05 0.05 1</ambient><diffuse>0.05 0.05 0.05 1</diffuse>"
    dark += "</material>"
    pose = f"{f.x:g} {f.y:g} {f.z:g} {' '.join(f'{a:g}' for a in f.rpy)}"
    return (
        f'    <model name="{f.name}"><static>true</static>\n'
        f'      <pose>{pose}</pose>\n      <link name="link">\n'
        f'        <collision name="c">{shape}</collision>\n'
        f'        <visual name="v">{shape}{dark}</visual>\n      </link></model>\n'
    )


def _walker_sdf(w: Walker) -> str:
    """A person as a box, moved by Gazebo's velocity control (/model/<name>/cmd_vel, in its own
    frame, which faces along x) and telling where it is (/model/<name>/odometry)."""
    b = w.box
    size = " ".join(f"{v:g}" for v in b.size)
    shape = f"<geometry><box><size>{size}</size></box></geometry>"
    color = " ".join(str(v) for v in b.color)
    return (
        f'    <model name="{b.name}">\n'
        f"      <pose>{b.x:g} {b.y:g} {b.z + 0.01:g} 0 0 0</pose>\n"
        f'      <link name="link">\n'
        "        <inertial><mass>70</mass><inertia><ixx>17</ixx><iyy>17</iyy><izz>3</izz>"
        "</inertia></inertial>\n"
        f'        <collision name="c">{shape}<surface><friction><ode><mu>0</mu><mu2>0</mu2>'
        "</ode></friction></surface></collision>\n"
        f'        <visual name="v">{shape}<material><ambient>{color} 1</ambient>'
        f"<diffuse>{color} 1</diffuse></material></visual>\n"
        "      </link>\n"
        '      <plugin filename="gz-sim-velocity-control-system"'
        ' name="gz::sim::systems::VelocityControl"/>\n'
        '      <plugin filename="gz-sim-odometry-publisher-system"'
        ' name="gz::sim::systems::OdometryPublisher">\n'
        f"        <odom_frame>world</odom_frame><robot_base_frame>{b.name}</robot_base_frame>\n"
        f"        <odom_topic>/model/{b.name}/odometry</odom_topic>\n"
        "        <odom_publish_frequency>20</odom_publish_frequency>"
        "<dimensions>3</dimensions>\n"
        "      </plugin>\n    </model>\n"
    )


def nav2_params(text: str) -> str:
    """config/nav2.yaml for the flat ground of these runs: no saved map, so the global costmap is
    the ground itself (20 x 10 m, as world_for lays it) with what the sensors mark, and off it is
    out of bounds, so no path leaves the ground. The map frame is odom (the ground truth)."""
    p = yaml.safe_load(text)
    g = p["global_costmap"]["global_costmap"]["ros__parameters"]
    g["plugins"] = [x for x in g["plugins"] if x != "static_layer"]
    g.pop("static_layer", None)
    g.update(rolling_window=False, track_unknown_space=False, width=20, height=10)
    g.update(origin_x=-4.0, origin_y=-5.0)
    return yaml.safe_dump(p, sort_keys=False)


def walker_topics(run: SteerRun) -> list[str]:
    """The bridge's topics for the run's walkers (ros_gz_bridge parameter_bridge arguments)."""
    out = []
    for w in run.walkers:
        n = w.box.name
        out += [
            f"/model/{n}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            f"/model/{n}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ]
    return out


# ---- the chair against the boxes, from the ground truth


def footprint(x: float, y: float, yaw: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + a * c - b * s, y + a * s + b * c)
        for a, b in (
            (HALF_LENGTH_M, HALF_WIDTH_M),
            (-HALF_LENGTH_M, HALF_WIDTH_M),
            (-HALF_LENGTH_M, -HALF_WIDTH_M),
            (HALF_LENGTH_M, -HALF_WIDTH_M),
        )
    ]


def box_corners(b: Box) -> list[tuple[float, float]]:
    hx, hy = b.size[0] / 2, b.size[1] / 2
    return [(b.x + hx, b.y + hy), (b.x - hx, b.y + hy), (b.x - hx, b.y - hy), (b.x + hx, b.y - hy)]


def _overlap(p, q) -> bool:
    """Two convex polygons overlap: no edge of either separates them."""
    for poly in (p, q):
        for i in range(len(poly)):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = y2 - y1, x1 - x2
            a = [nx * x + ny * y for x, y in p]
            b = [nx * x + ny * y for x, y in q]
            if max(a) < min(b) or max(b) < min(a):
                return False
    return True


def _to_segment(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def clearance_m(x: float, y: float, yaw: float, box: Box) -> float:
    """The gap between the chair's footprint and the box, 0 when they touch."""
    p, q = footprint(x, y, yaw), box_corners(box)
    if _overlap(p, q):
        return 0.0
    return min(
        _to_segment(v, poly[i], poly[(i + 1) % 4])
        for v, poly in [(v, q) for v in p] + [(v, p) for v in q]
        for i in range(4)
    )


# ---- the marks


def side_of(text: str) -> int:
    """The side a line tells, 0 for none."""
    for side, tail in MOVE.items():
        if text.endswith(tail):
            return side
    return 0


def side_changes(heard: list) -> int:
    """How often the side told went from one to the other."""
    sides = [s for s in (side_of(text) for _, text in heard) if s]
    return sum(a != b for a, b in zip(sides, sides[1:], strict=False))


def nav2_score(run: SteerRun, trace: dict) -> list[tuple[str, bool, str]]:
    """The marks of a run Nav2 drove: no contact, and the end reached when there is a way round in
    the camera's corridors. With none (the runs with no side), stopping before them and a way
    round further out on the open ground both meet the marks, as long as nothing is touched."""
    clear = trace["min_clear_m"]
    last_x = trace["samples"][-1][1] if trace["samples"] else run.start_x
    marks = [(f"no contact: {clear:.2f} m at the nearest", clear > 0.0, trace["end"])]
    if run.sides:
        marks.append(("reaches the end", last_x >= run.end_x, f"{last_x:.2f} of {run.end_x:.1f} m"))
    return marks


def score(run: SteerRun, trace: dict) -> list[tuple[str, bool, str]]:
    """Each mark of the run: (what, met, what happened)."""
    heard = trace["heard"]
    samples = trace["samples"]  # t, x, y, yaw, stop, speed, steer, reason
    told = [side_of(text) for _, text in heard if side_of(text)]
    names = {LEFT: "left", RIGHT: "right"}
    went = ", ".join(names[s] for s in told) or "no side"
    clear = trace["min_clear_m"]
    last_x = samples[-1][1] if samples else run.start_x
    max_x = max((s[1] for s in samples), default=run.start_x)
    go = sum(text == GO_AHEAD for _, text in heard)
    flips = side_changes(heard)
    contact = (f"no contact: {clear:.2f} m at the nearest", clear > 0.0, f"{clear:.2f} m")
    face = min(b.face_x for b in run.obstacles) if run.obstacles else math.inf
    blocked_said = any(text.startswith(BLOCKED) for _, text in heard)
    if run.stop_ok and blocked_said and max_x + HALF_LENGTH_M < face:
        return [  # stopped before them, told the way is blocked
            ("stops before them, told the way is blocked", True, f"told {went}"),
            contact,
            (f"changes side at most {run.changes} time(s)", flips <= run.changes, f"{flips}"),
        ]
    if not run.sides:
        blocked = [t for t, text in heard if text.startswith(BLOCKED) or "across the path" in text]
        return [
            ("tells no side to move to", not told, f"told {went}"),
            ("says the way is blocked", bool(blocked), f"{len(blocked)} time(s)"),
            contact,
            (
                "stops before them",
                max_x + HALF_LENGTH_M < face,
                f"front at most {max_x + HALF_LENGTH_M - face:+.2f} m from them",
            ),
        ]
    ends = list(run.obstacles) + [w.moved(w.distance_m) for w in run.walkers]
    far = max(b.x + b.size[0] / 2 for b in ends)
    want = "/".join(names[s] for s in run.sides)
    first = bool(told) and told[0] in run.sides
    marks = [
        (
            "tells the open side first" + ("" if run.must_tell else " (if any)"),
            first or (not run.must_tell and not told),
            f"{went} ({want})",
        ),
        contact,
        (
            "passes it",
            max_x - HALF_LENGTH_M > far,
            f"back {max_x - HALF_LENGTH_M - far:+.2f} m past it",
        ),
        (
            "says 'Way clear, go ahead.' once" + ("" if run.must_tell else " (if a side)"),
            go == (1 if told else 0) if not run.must_tell else go == 1,
            f"{go} time(s)",
        ),
        (
            f"changes side at most {run.changes} time(s)",
            flips <= run.changes,
            f"{flips} change(s)",
        ),
        ("reaches the end", last_x >= run.end_x, f"{last_x:.2f} of {run.end_x:.1f} m"),
    ]
    if run.passes_on and samples and run.boxes:
        at = min(samples, key=lambda s: abs(s[1] + run.start_x - run.boxes[0].x))
        side = LEFT if at[2] > run.boxes[0].y else RIGHT
        marks.append(
            (f"passes on the {names[run.passes_on]}", side == run.passes_on, f"y {at[2]:+.2f} m")
        )
    return marks
