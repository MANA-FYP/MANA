"""True distances from the chair to the hazards of a Gazebo world, for the truth probe (no ROS).

The probe (truth_probe.py) logs each ground and obstacle report beside the true distance, so that
tools/calibrate.py can calibrate the sensors against truth. This module is the maths and the one
table of hazards:

- A ground hazard is an edge (a segment on the plan) and the side it is seen from: the foot of a
  ramp, the first riser of a flight, the edge of a drop, a curb. The true distance is how far the
  chair's front has to go, along its heading, to reach the edge.
- An obstacle is a box (a wall, the glass wall, a table, a bench). The true distance is along the
  heading plus the report's bearing to the first box it meets.
- A report is matched to the nearest compatible hazard (the one whose true distance is nearest
  the reported one). If none is within the gate it is a false report and has no true distance.

world_hazards gives each world's hazards, and TODO lists what is not defined. The campus's are
read from mana_sim.campus.build (the same numbers that write its SDF), so they follow the seed.
The route's are the SDF's own numbers (a test checks them against worlds/mana_route.sdf).
"""

import math
from dataclasses import dataclass

from mana_sim import campus as cp

# A report this far from every true hazard of its kind is a false report. The gate is wide on
# purpose: a narrow one (it was 2 m) drops the worst over-reads as "false" and leaves them out of
# the error distribution, so the conformal margins come out too small (selection bias). A report
# with a compatible real hazard inside the gate is that hazard's report, however large its error.
GATE_M = 6.0
LARGE_ERROR_M = 2.0  # an error beyond this is counted and printed (Tally), the old gate
MAX_RANGE_M = 10.0  # hazards further than this along the heading are not candidates

# Reports are distances from the SENSOR (the core subtracts Mount.ahead_of_sensor), so the truth is
# measured from the sensor's origin too: the chair's centre plus these, metres ahead
# (config/core.yaml camera_m, depth_camera_m and lidar_m; a test checks them). The classifier and
# the detector run on the camera's image.
SENSOR_M = {
    "CAMERA": 0.35,
    "CLASSIFIER": 0.35,
    "DETECTOR": 0.35,
    "DEPTH_CAMERA": 0.35,
    "LIDAR": 0.4,
}
FACING_DEG = 60.0  # the edge's near side must be within this of facing the chair's heading
SETTLED_M = 0.335  # the chair's centre above the ground it stands on, settled (route_check)

# the hazard kinds a report of this kind can be about: a drop is also the top of stairs down
COMPATIBLE = {
    "STAIRS_UP": ("STAIRS_UP",),
    "STAIRS_DOWN": ("STAIRS_DOWN", "DROP"),
    "DROP": ("DROP", "STAIRS_DOWN"),
    "CURB": ("CURB",),
    "RAMP": ("RAMP",),
}

# what the chair can run into on the campus (the steps and floors are ground, not obstacles)
# the steps are in the lidar's way once their top is above its scan plane
LIDAR_STEP_PREFIXES = ("upper_stairs_", "steps_up_", "stairs_down_", "slope_deck")
OBSTACLE_PREFIXES = (
    "wall",
    "glass",
    "table",
    "chair",
    "bench",
    "planter",
    "upper_wall",
    "upper_stairs_wall",
    "edge_",
    "dark_room",
)
# Only the lidar looks through glass in Gazebo: the depth camera has the same visibility_mask but
# Gazebo's depth camera does not apply it, so it reads the glass (mana_sim/README.md, Glass). The
# truth follows what the simulation does, or every depth report of the glass is a 2.9 m error.
SEES_THROUGH_GLASS = ("LIDAR",)
LIDAR_UP_M = 0.25  # the lidar's scan plane above the chair's centre (models/mana_chair/model.sdf)
# a ground report this close to zero says "the chair is on it, or its edge is in the blind zone"
# (mana_perception.depth: a ledge or a climb reads 0.0), not that the edge is at zero metres
ON_EDGE_M = 0.05
BLIND_M = 0.6  # an edge this far ahead may still read 0: it is in the camera's blind zone
BEHIND_M = {"STAIRS_UP": 4.0, "STAIRS_DOWN": 4.0, "RAMP": 4.0, "CURB": 1.0, "DROP": 1.0}

# what is not defined yet, per world: logged here and in the PR, not guessed
TODO = {
    "campus": (
        "people (the walkers move: positions follow the simulation clock; leg not run with them)",
        "the slope's sides (its foot, crest, the top of the way down and its far foot are in)",
        "SLOPE_*: the slope is only in the table once feat/sim-route-check (#283) is merged",
    ),
    "route": (
        "obstacles (boxes and a person ahead): not in the table, ground hazards only",
    ),  # fmt: skip
    "indoor": (
        "everything: no ground hazards; its walls, cabinets and pillar are only in "
        "worlds/mana_indoor.sdf, not in a table",
    ),
}


@dataclass(frozen=True)
class Hazard:
    name: str
    kind: str  # STAIRS_UP, STAIRS_DOWN, CURB, DROP or RAMP
    a: tuple[float, float]  # the edge's ends on the plan
    b: tuple[float, float]
    normal: tuple[float, float]  # unit vector from the edge to the side the chair stands on


@dataclass(frozen=True)
class Rect:
    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float


# ---- pure geometry


def ray_segment(px, py, dx, dy, a, b, behind_m: float = 0.0) -> float | None:
    """Distance along the ray from (px, py) in the unit direction (dx, dy) to the segment a-b, which
    may lie up to behind_m behind the start (a negative distance)."""
    ex, ey = b[0] - a[0], b[1] - a[1]
    den = dx * ey - dy * ex
    if abs(den) < 1e-9:
        return None  # parallel
    qx, qy = a[0] - px, a[1] - py
    t = (qx * ey - qy * ex) / den
    u = (qx * dy - qy * dx) / den
    return t if t >= -behind_m and -1e-9 <= u <= 1.0 + 1e-9 else None


def ray_rect(px, py, dx, dy, r: Rect) -> float | None:
    """Distance along the ray to where it enters the box (None: misses, or starts inside)."""
    lo, hi = 0.0, math.inf
    for p, d, a, b in ((px, dx, r.x0, r.x1), (py, dy, r.y0, r.y1)):
        if abs(d) < 1e-12:
            if not a <= p <= b:
                return None
            continue
        t0, t1 = sorted(((a - p) / d, (b - p) / d))
        lo, hi = max(lo, t0), min(hi, t1)
        if lo > hi:
            return None
    return lo if lo > 0.0 else None


def front_xy(x: float, y: float, yaw: float, front_m: float) -> tuple[float, float]:
    """Where the chair's front is, for its centre at (x, y) facing yaw."""
    return x + front_m * math.cos(yaw), y + front_m * math.sin(yaw)


def sensor_xy(x: float, y: float, yaw: float, sensor: str) -> tuple[float, float]:
    """Where this sensor is, for the chair's centre at (x, y) facing yaw: the point a report from
    it measures its distance from."""
    return front_xy(x, y, yaw, SENSOR_M[sensor])


class Tally:
    """How each sensor's reports of each kind were matched: to a hazard, to one with an error over
    LARGE_ERROR_M (still logged, as an error), or to none within the gate (false)."""

    def __init__(self, large_m: float = LARGE_ERROR_M):
        self.large_m = large_m
        self.n: dict[tuple[str, str], list[int]] = {}

    def add(self, sensor: str, kind: str, reported_m: float, true_m: float | None) -> None:
        row = self.n.setdefault((sensor, kind), [0, 0, 0])
        if true_m is None:
            row[2] += 1
        else:
            row[0] += 1
            row[1] += abs(reported_m - true_m) > self.large_m

    def lines(self) -> list[str]:
        large = f"> {self.large_m} m"
        out = [f"{'sensor':14}{'kind':13}{'matched':>8}{large:>8}{'false':>7}"]
        for (sensor, kind), (ok, large, false) in sorted(self.n.items()):
            out.append(f"{sensor:14}{kind:13}{ok:8}{large:8}{false:7}")
        return out


def distance_to_hazard(px, py, yaw, h: Hazard, behind_m: float = 0.0) -> float | None:
    """How far along the heading from (px, py) to the hazard's edge; None when the edge is behind
    (by more than behind_m: within it the distance is negative), off to the side of the heading,
    or seen from its far side."""
    dx, dy = math.cos(yaw), math.sin(yaw)
    if -(dx * h.normal[0] + dy * h.normal[1]) < math.cos(math.radians(FACING_DEG)):
        return None
    d = ray_segment(px, py, dx, dy, h.a, h.b, behind_m)
    return d if d is not None and d <= MAX_RANGE_M else None


def match_ground(hazards, px, py, yaw, kind: str, reported_m: float, gate_m: float = GATE_M):
    """The (hazard, true distance) a ground report is about: of the hazards of a compatible kind
    ahead, the nearest one (a report is about the first change ahead, so an over-read of the first
    step is an error against it, not a hit on a later step), if the reported distance is within
    the gate of it. None for a false report.

    A report at 0 (within ON_EDGE_M) means the chair is on the hazard or its edge is in the blind
    zone: it matches a hazard of its kind from BEHIND_M behind the sensor to BLIND_M ahead, and
    its true distance is 0 when the edge is behind, else how far ahead it is."""
    if reported_m <= ON_EDGE_M:
        on = None
        for h in hazards:
            if h.kind not in COMPATIBLE.get(kind, ()):
                continue
            d = distance_to_hazard(px, py, yaw, h, BEHIND_M[h.kind])
            if d is not None and d <= BLIND_M and (on is None or abs(d) < abs(on[1])):
                on = (h, d)
        return None if on is None else (on[0], max(on[1], 0.0))
    best = None
    for h in hazards:
        if h.kind not in COMPATIBLE.get(kind, ()):
            continue
        d = distance_to_hazard(px, py, yaw, h)
        if d is not None and (best is None or d < best[1]):
            best = (h, d)
    return best if best is not None and abs(best[1] - reported_m) <= gate_m else None


def obstacle_rects(c: cp.Campus, ground_z: float, sensor: str = "") -> list[Rect]:
    """The boxes of the campus that stand in the way of a chair on ground at ground_z: more than a
    step above it, and not so high that it passes under. Glass is left out for the sensors that
    see through it. The lidar sees only what reaches its scan plane (LIDAR_UP_M above the chair's
    centre), but it sees the steps and the slope's deck there too, and the slope's surface from
    where it rises through that plane."""
    out = []
    lidar = sensor == "LIDAR"
    plane = ground_z + SETTLED_M + LIDAR_UP_M
    low = plane if lidar else ground_z + 0.25
    prefixes = OBSTACLE_PREFIXES + (LIDAR_STEP_PREFIXES if lidar else ())
    for b in c.boxes:
        if not b.collide or not b.name.startswith(prefixes):
            continue
        if b.glass and sensor in SEES_THROUGH_GLASS:
            continue
        if b.z1 > low and b.z0 < ground_z + 1.5:
            out.append(Rect(b.name, b.x0, b.x1, b.y0, b.y1, b.z0, b.z1))
    if lidar:
        for r in c.ramps:
            if r.z_high <= plane:
                continue
            axis = "x" if "x" in r.rises else "y"
            lo, hi = (r.x0, r.x1) if axis == "x" else (r.y0, r.y1)
            at = max(0.0, (plane - r.z_low) / (r.z_high - r.z_low)) * (hi - lo)  # run to the plane
            a, b = (lo + at, hi) if r.rises[0] == "+" else (lo, hi - at)
            if axis == "x":
                out.append(Rect(r.name, a, b, r.y0, r.y1, plane, r.z_high))
            else:
                out.append(Rect(r.name, r.x0, r.x1, a, b, plane, r.z_high))
    return out


def has_obstacle_truth(world: str) -> bool:
    """Only the campus has an obstacle table; on the route and indoor worlds an obstacle report has
    no truth, so it is not logged (an empty true_m would count it as a wrong report)."""
    return world == "campus"


def match_obstacle(rects, px, py, yaw, bearing_rad, reported_m, gate_m: float = GATE_M):
    """The (box, true distance) of the first box along the heading turned by the bearing, if that
    is within the gate of the reported distance; None for a false report."""
    a = yaw + bearing_rad
    dx, dy = math.cos(a), math.sin(a)
    best = None
    for r in rects:
        d = ray_rect(px, py, dx, dy, r)
        if d is not None and d <= MAX_RANGE_M and (best is None or d < best[1]):
            best = (r, d)
    return best if best is not None and abs(best[1] - reported_m) <= gate_m else None


# ---- the hazards of each world


def _box(c: cp.Campus, name: str) -> cp.Box:
    return next(b for b in c.boxes if b.name == name)


def _ramp(c: cp.Campus, name: str) -> cp.Ramp | None:
    return next((r for r in c.ramps if r.name == name), None)


def campus_hazards(c: cp.Campus) -> list[Hazard]:
    """The edges of the campus (mana_sim.campus.build), from its own boxes and ramps."""
    out: list[Hazard] = []

    def add(name, kind, a, b, normal):
        out.append(Hazard(name, kind, a, b, normal))

    south, north, west, east = (0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0)
    # the building's south door: steps up (first riser), the entrance ramp's foot
    s1 = _box(c, "steps_up_1")
    add("steps_up", "STAIRS_UP", (s1.x0, s1.y0), (s1.x1, s1.y0), south)
    er = _ramp(c, "entrance_ramp")
    add("entrance_ramp", "RAMP", (er.x0, er.y0), (er.x1, er.y0), south)
    # its north door: the top of the stairs down (from the hall), the foot of the flight up
    # (from the plaza behind)
    fl = _box(c, "building_floor")
    d1, d2 = _box(c, "stairs_down_1"), _box(c, "stairs_down_2")
    add("stairs_down", "STAIRS_DOWN", (d1.x0, fl.y1), (d1.x1, fl.y1), south)
    add("stairs_up_north", "STAIRS_UP", (d2.x0, d2.y1), (d2.x1, d2.y1), north)
    # the street's curb, either side of the curb cut, and the cut's foot
    pl = _box(c, "plaza")
    cc = _ramp(c, "curb_cut")
    add("curb_west", "CURB", (pl.x0, pl.y0), (cc.x0, pl.y0), south)
    add("curb_east", "CURB", (cc.x1, pl.y0), (pl.x1, pl.y0), south)
    add("curb_cut", "RAMP", (cc.x0, cc.y0), (cc.x1, cc.y0), south)
    # the terrace: a drop on the west, north and east, the south edge beside its ramp
    te, tr = _box(c, "terrace"), _ramp(c, "terrace_ramp")
    add("terrace_west", "DROP", (te.x0, te.y0), (te.x0, te.y1), west)
    add("terrace_north", "DROP", (te.x0, te.y1), (te.x1, te.y1), south)
    add("terrace_east", "DROP", (te.x1, te.y0), (te.x1, te.y1), east)
    add("terrace_south_w", "DROP", (te.x0, te.y0), (tr.x0, te.y0), north)
    add("terrace_south_e", "DROP", (tr.x1, te.y0), (te.x1, te.y0), north)
    add("terrace_ramp", "RAMP", (tr.x0, tr.y0), (tr.x1, tr.y0), south)
    # the upper floor's flight: its first riser from the south, its top from the floor
    u1, uf = _box(c, "upper_stairs_1"), _box(c, "upper_floor")
    add("upper_stairs_up", "STAIRS_UP", (u1.x0, u1.y0), (u1.x1, u1.y0), south)
    add("upper_stairs_down", "STAIRS_DOWN", (u1.x0, uf.y0), (u1.x1, uf.y0), north)
    # every step of a flight is an edge too: a riser from below, a drop from above
    for b in c.boxes:
        stem, _, n = b.name.rpartition("_")
        if n.isdigit() and stem in ("upper_stairs", "steps_up"):
            add(b.name + "_riser", "STAIRS_UP", (b.x0, b.y0), (b.x1, b.y0), south)
            add(b.name + "_drop", "STAIRS_DOWN", (b.x0, b.y0), (b.x1, b.y0), north)
        elif n.isdigit() and stem == "stairs_down":  # the flight north from the hall
            add(b.name + "_edge", "STAIRS_DOWN", (b.x0, b.y0), (b.x1, b.y0), south)
            add(b.name + "_foot", "STAIRS_UP", (b.x0, b.y1), (b.x1, b.y1), north)
    # the 15 degree slope (feat/sim-route-check): the foot and the crest of the way up
    sl = _ramp(c, "slope_up")
    if sl is not None:
        add("slope_foot", "RAMP", (sl.x0, sl.y0), (sl.x1, sl.y0), south)
        add("slope_crest", "RAMP", (sl.x0, sl.y1), (sl.x1, sl.y1), south)
        sd = _ramp(c, "slope_down")  # seen from the deck: where it starts down, and its foot
        if sd is not None:
            add("slope_down_top", "RAMP", (sd.x0, sd.y0), (sd.x1, sd.y0), south)
            add("slope_down_foot", "RAMP", (sd.x0, sd.y1), (sd.x1, sd.y1), south)
    return out


# worlds/mana_route.sdf: a 3 m wide strip along x, hazards seen driving east (+x)
ROUTE_HALF_WIDTH_M = 1.5
ROUTE_EDGES = (  # name, kind, x of the edge
    ("ramp_up", "RAMP", 8.0),  # the foot of ramp_up (centre 10.006, 4.031 long, 7.1 degrees)
    ("stairs_up", "STAIRS_UP", 22.0),  # step_up_1 (centre 24, 4 m long): its near end
    ("stairs_down", "STAIRS_DOWN", 26.0),  # the far end of step_up_3: the top of the flight
    ("curb", "CURB", 31.0),  # curb (centre 32.5, 3 m long)
    ("drop", "DROP", 38.0),  # gazebo_scenarios.DROP_X: the edge stripe
)


def route_hazards() -> list[Hazard]:
    w = ROUTE_HALF_WIDTH_M
    return [Hazard(n, k, (x, -w), (x, w), (-1.0, 0.0)) for n, k, x in ROUTE_EDGES]


def world_hazards(world: str, c: cp.Campus | None = None) -> list[Hazard]:
    if world == "campus":
        return campus_hazards(c or cp.build())
    if world == "route":
        return route_hazards()
    return []  # indoor: see TODO
