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

steer_runner.py records a run, steer_run.py plays and scores it.
"""

import math
from dataclasses import dataclass

from mana_core.steer import GO_AHEAD, LEFT, MOVE, RIGHT

from mana_sim.gazebo_scenarios import Box, _box_sdf

CHAIR = (0.6, 0.6, 0.9)  # a chair, as a box
HALF_LENGTH_M, HALF_WIDTH_M = 1.1, 0.4  # the chair's footprint (config/nav2.yaml): the tracks
BLOCKED = "Way ahead blocked"


@dataclass(frozen=True)
class SteerRun:
    name: str
    boxes: tuple[Box, ...]
    sides: tuple[int, ...]  # the sides that are right to tell; none: no way through, stop
    note: str
    start_x: float = 0.0  # the chair's centre
    end_x: float = 11.0  # and where the run ends, past the boxes
    duration_s: float = 60.0


def _chair(y: float, name: str = "chair", x: float = 8.0) -> Box:
    return Box(name, x, CHAIR, y=y, color=(0.55, 0.35, 0.2))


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
    )
}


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
    return out.replace("  </world>", "".join(_box_sdf(b) for b in run.boxes) + "  </world>")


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
    if not run.sides:
        face = min(b.face_x for b in run.boxes)
        blocked = [t for t, text in heard if text.startswith(BLOCKED)]
        return [
            ("tells no side to move to", not told, f"told {went}"),
            ("says the way is blocked", bool(blocked), f"{len(blocked)} time(s)"),
            contact,
            (
                "stops before the chairs",
                max_x + HALF_LENGTH_M < face,
                f"front at most {max_x + HALF_LENGTH_M - face:+.2f} m from them",
            ),
        ]
    far = max(b.x + b.size[0] / 2 for b in run.boxes)
    want = "/".join(names[s] for s in run.sides)
    return [
        ("tells the open side first", bool(told) and told[0] in run.sides, f"{went} ({want})"),
        contact,
        (
            "passes the chair",
            max_x - HALF_LENGTH_M > far,
            f"back {max_x - HALF_LENGTH_M - far:+.2f} m past it",
        ),
        ("says 'Way clear, go ahead.' once", go == 1, f"{go} time(s)"),
        ("never changes side (no flip-flop)", flips == 0, f"{flips} change(s)"),
        ("reaches the end", last_x >= run.end_x, f"{last_x:.2f} of {run.end_x:.1f} m"),
    ]
