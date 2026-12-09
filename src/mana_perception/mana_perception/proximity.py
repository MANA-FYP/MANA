"""Close-range sensors that need no light: a cliff sensor line and an ultrasonic ring. Pure Python.

Cliff sensor (as a robot vacuum's): a line of time-of-flight beams at the device's end, tilted
down at the floor just ahead. Each beam has a range at which it meets level floor; a longer one is
floor that is lower (a step down, a kerb, the top of a flight), no echo at all is a drop deeper
than the sensor reaches. It reports the ground going down only, as a drop with its depth: a
shorter range is something on the floor or a step up, which it cannot tell apart, so it says
nothing of those (the 3D camera does). Its distance is where its beams meet the floor, from the
sensor: the edge is no further.

A step down is a drop, not a curb: the core takes a curb two sensors see for a step up to climb
(Limits.climb_reverse asks to turn the chair round for one), and a wheelchair's front wheels go
over a kerb's edge as over any drop. At the top of a flight, after the yes, the core takes a drop
no deeper than down_drop_m that another sensor sees as stairs down for those stairs (decision
_grounds), so the cliff line's first riser goes along with the 3D camera's flight.

Ultrasonic ring: transducers round the device's end, each giving the nearest echo in its cone (a
range, not a bearing). Sound echoes off glass, which the 3D camera and the lidar see through. Its
report is the nearest echo in a cone that reaches the device's path. An echo that the lidar also
has, in that cone and at that range, is the lidar's obstacle already: with explain_m set, such
echoes are left to the lidar, whose reports the core's close approach to walls knows (a wall
reported again by the ring would be stopped for at the full margin).

mana_perception.proximity_node turns LaserScans (Gazebo's gpu_lidar standing in for each sensor)
into these readings and publishes them as GroundReport.CLIFF and ObstacleReport.ULTRASONIC.
"""

import math
from dataclasses import dataclass

# GroundReport codes (as mana_msgs)
FLAT, DROP = 0, 5


@dataclass(frozen=True)
class CliffSettings:
    height_m: float  # the sensor above the floor, with the device on level ground
    pitch_rad: float  # its scan plane tilted down from level (positive looks down)
    # a floor lower than expected by less than this is level: the tilt of a 1:12 ramp's start
    # seen 0.45 m ahead is 0.04 m, and range noise of 0.01 m is under 0.01 m of depth
    drop_min_m: float = 0.06
    # beams this near level meet the floor too far off to be told from no echo: not used
    min_dip: float = 0.05


@dataclass(frozen=True)
class CliffReading:
    ground: int  # FLAT or DROP
    distance_m: float  # where the beams meet level floor, ahead of the sensor
    step_height_m: float  # how much lower the floor is; NaN when no echo came back
    beams: int  # beams that were read


def floor_ahead_m(s: CliffSettings) -> float:
    """How far ahead of the sensor its beams meet level floor: the same for every beam of a line
    tilted down as a whole, h / tan(pitch)."""
    return s.height_m / math.tan(s.pitch_rad)


def cliff_read(
    ranges: list[float],
    angle_min: float,
    angle_step: float,
    range_max: float,
    s: CliffSettings,
    layers: int = 1,
) -> CliffReading | None:
    """The ground ahead from one scan of the line (ranges in the scan's order, layers stacked as
    Gazebo's gpu_lidar bridges them). None when no beam could be read."""
    n = len(ranges) // max(1, layers)
    deepest, read = None, 0
    for i in range(n):
        a = angle_min + i * angle_step
        dip = math.cos(a) * math.sin(s.pitch_rad)  # how steeply the beam goes down
        if dip < s.min_dip:
            continue
        for k in range(max(1, layers)):
            r = ranges[k * n + i]
            if math.isnan(r):
                continue
            read += 1
            if r == -math.inf:  # REP 117: closer than range_min, something right at the line
                depth = -math.inf  # it says nothing of a drop, as a short range does not
            elif r == math.inf or r >= range_max:  # no echo: lower than the sensor reaches
                depth = math.inf
            else:
                depth = r * dip - s.height_m
            if deepest is None or depth > deepest:
                deepest = depth
    if deepest is None:
        return None
    ahead = floor_ahead_m(s)
    if deepest < s.drop_min_m:
        return CliffReading(FLAT, math.nan, math.nan, read)
    return CliffReading(DROP, ahead, deepest if math.isfinite(deepest) else math.nan, read)


@dataclass(frozen=True)
class Cone:
    centre_rad: float  # from the device's way (straight ahead of its end), positive to the left
    half_rad: float


@dataclass(frozen=True)
class RingSettings:
    cones: tuple[Cone, ...]
    half_width_m: float  # half the device's width: an echo that may be within it is in the path
    report_m: float = 2.5  # echoes further than this are not reported
    # nor nearer than this: ahead, under the lidar's minimum range from the ring, where the core's
    # close approach to a wall hands over to the 3D camera (Mount.lidar_min_m), an echo of the wall
    # the chair is closing on would stop it short of where that approach stops it
    min_m: float = 0.0
    # an echo with the lidar's nearest return in the same cone no further than this past it is
    # the lidar's obstacle (0: every echo is reported, as behind a device with no lidar there)
    explain_m: float = 0.0


@dataclass(frozen=True)
class RingReading:
    distance_m: float  # the nearest echo in the path, from the sensor; inf when none
    bearing_rad: float  # its cone's centre
    cone: int  # which cone, -1 when none


def in_path(r: float, c: Cone, half_width_m: float) -> bool:
    """Whether an echo at range r in cone c may be within the device's path: its nearest bearing
    to straight ahead is the cone's edge on that side, as the echo may come from anywhere in it."""
    near = max(0.0, abs(c.centre_rad) - c.half_rad)
    return near < math.pi / 2 and r * math.sin(near) <= half_width_m


def explained(r: float, c: Cone, lidar: list[tuple[float, float]], explain_m: float) -> bool:
    """Whether the lidar's nearest return in cone c (returns as range and bearing from the ring)
    is no further than explain_m past range r: the same thing, or a nearer one the lidar reports
    itself. A glass door has the lidar's nearest return far beyond it."""
    near = min((rr for rr, b in lidar if abs(_wrap(b - c.centre_rad)) <= c.half_rad), default=None)
    return explain_m > 0 and near is not None and near <= r + explain_m


def ring_read(
    echoes: list[float], s: RingSettings, lidar: list[tuple[float, float]] | None = None
) -> RingReading:
    """The nearest echo in the path that the lidar does not explain. echoes: each cone's nearest
    range (inf for none); lidar: its returns as (range, bearing) from the ring, or None when it
    is not there (then every echo is reported)."""
    best = RingReading(math.inf, 0.0, -1)
    for i, (r, c) in enumerate(zip(echoes, s.cones, strict=True)):
        if not (math.isfinite(r) and s.min_m <= r <= s.report_m and in_path(r, c, s.half_width_m)):
            continue
        if lidar is not None and explained(r, c, lidar, s.explain_m):
            continue
        if r < best.distance_m:
            best = RingReading(r, c.centre_rad, i)
    return best


# ring_face: the side cones' echoes may say the face's angle to the ring two ways no more apart
# than this, and the face is taken only this near square to the ring (a chair backing square
# onto a wall). Range noise of 0.01 m moves each about 0.03 rad at 1.3 m, and Gazebo's fan
# samples every 0.05 rad, so a cone's nearest sample may miss its inner edge by one step: in
# Gazebo the campus5 east wall 1.31 m behind read 1.36 and 1.39 m in the side cones, 0.1 rad
# apart, and at 0.1 the ring lost the face every other scan (9 Dec)
FACE_TOL_RAD = 0.2
FACE_SQUARE_RAD = 0.2


@dataclass(frozen=True)
class RingFace:
    distance_m: float  # the face from the sensor, square to it (the middle cone's echo)
    width_m: float  # how wide it is at least: between the side cones' nearest echo points


def ring_face(echoes: list[float], cones: tuple[Cone, ...]) -> RingFace | None:
    """A straight face across the ring's three cones (left, middle, right, the middle one straight
    behind), or None. A flat face d off, at angle phi to square, echoes first at d in the middle
    cone and at d / cos(edge -+ phi) in each side cone, edge its inner edge's bearing: both side
    echoes must give the same phi, within FACE_TOL_RAD, no more than FACE_SQUARE_RAD. Its width is
    at least the span between the two side echoes' nearest points, (r_left + r_right) sin(edge):
    ranges and no bearings, so a person centred within 1.2 m (0.6 m wide) fills the side cones
    too, and only from afar does the width tell a wall from them (CloseApproach, D21)."""
    if len(cones) != 3 or len(echoes) != 3 or not all(math.isfinite(r) for r in echoes):
        return None
    left, mid, right = sorted(zip(cones, echoes, strict=True), key=lambda ce: -ce[0].centre_rad)
    d = mid[1]
    phis, span = [], 0.0
    for (c, r), sign in ((left, 1.0), (right, -1.0)):
        edge = abs(c.centre_rad) - c.half_rad
        if not (edge > 0 and r >= d):
            return None
        off = math.acos(min(1.0, d / r))  # how far from square the echo's bearing is
        phis.append(sign * (edge - off))
        span += r * math.sin(edge)
    if abs(phis[0] - phis[1]) > FACE_TOL_RAD or max(abs(x) for x in phis) > FACE_SQUARE_RAD:
        return None
    return RingFace(d, span)


def with_face(
    path: RingReading, face: RingFace | None, face_m: float, agree_m: float = 0.1
) -> tuple[float, float, float]:
    """The ring's report as (distance, bearing, surface_m) when its face is read too (behind,
    D21): the path's echo with the face's width when the face is that echo (the middle cone, as
    near within agree_m), 0 when not; past the path's reach, a face no further than face_m alone,
    square behind (bearing 0), so the core's close approach can see it wide from afar; else the
    path's echo as it is, or inf."""
    if math.isfinite(path.distance_m):
        same = face is not None and abs(face.distance_m - path.distance_m) <= agree_m
        return path.distance_m, path.bearing_rad, face.width_m if same else 0.0
    if face is not None and face.distance_m <= face_m:
        return face.distance_m, 0.0, face.width_m
    return math.inf, path.bearing_rad, 0.0


def cone_echoes(
    ranges: list[float],
    angle_min: float,
    angle_step: float,
    range_min: float,
    cones: tuple[Cone, ...],
    layers: int = 1,
) -> list[float]:
    """Each cone's nearest echo from a scan that stands in for the transducers (a gpu_lidar fan
    over all of them): what each transducer would give, a range and no bearing."""
    n = len(ranges) // max(1, layers)
    out = [math.inf] * len(cones)
    for i in range(n):
        a = angle_min + i * angle_step
        for j, c in enumerate(cones):
            if abs(_wrap(a - c.centre_rad)) > c.half_rad:
                continue
            for k in range(max(1, layers)):
                r = ranges[k * n + i]
                if math.isfinite(r) and r >= range_min and r < out[j]:
                    out[j] = r
    return out


def lidar_from(
    ranges: list[float],
    angle_min: float,
    angle_step: float,
    range_min: float,
    range_max: float,
    offset_xy: tuple[float, float],
    yaw_rad: float = 0.0,
) -> list[tuple[float, float]]:
    """A planar lidar's returns as (range, bearing) from another sensor: offset_xy is the lidar's
    place in that sensor's frame and yaw_rad its heading there."""
    out = []
    for i, r in enumerate(ranges):
        if not (math.isfinite(r) and range_min <= r < range_max):
            continue
        a = yaw_rad + angle_min + i * angle_step
        x, y = offset_xy[0] + r * math.cos(a), offset_xy[1] + r * math.sin(a)
        out.append((math.hypot(x, y), math.atan2(y, x)))
    return out


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))
