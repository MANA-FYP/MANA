"""Close-range sensors that need no light: a cliff sensor line and an ultrasonic ring. Pure Python.

Cliff sensor (as a robot vacuum's): a line of time-of-flight beams at the device's end, tilted
down at the floor just ahead. Each beam has a range at which it meets level floor; a longer one is
floor that is lower (a step down, a kerb, the top of a flight), no echo at all is a drop deeper
than the sensor reaches. It reports the ground going down only, as a drop with its depth: a
shorter range is something on the floor or a step up, which it cannot tell apart, so it says
nothing of those (the 3D camera does). Its distance is where its beams meet the floor, from the
sensor: the edge is no further.

Going onto a ramp down (a curb cut) the beams meet its slope, lower than level by more and more
as the device comes on, while it still stands level: 0.07 m on SAHARA at a 1:12 curb cut (Gazebo,
9 Dec), past drop_min_m. A drop's edge is met all at once instead: the floor read falls by the
drop's depth while the beams' spot moves a centimetre or two. With the device's odometry
(RampWatch) a fall in the floor that only ever grew as fast as a ramp's slope, from level, and is
no deeper than a ramp seen from level ground gives, is that ramp (RAMP); a fall that came at once,
or is deeper, stays a drop until the floor read is level again.

A step down is a drop, not a curb: the core takes a curb two sensors see for a step up to climb
(Limits.climb_reverse asks to turn the chair round for one), and a wheelchair's front wheels go
over a kerb's edge as over any drop. At the top of a flight, after the yes, the core takes a drop
no deeper than down_drop_m that another sensor sees as stairs down for those stairs (decision
_grounds), so the cliff line's first riser goes along with the 3D camera's flight.

Ultrasonic ring: transducers round the device's end, each giving the nearest echo in its cone (a
range, not a bearing). Sound echoes off glass, which the 3D camera and the lidar see through. Its
report is the nearest echo in a cone that reaches the device's path. An echo that the lidar also
has (explained) is the lidar's obstacle already: with explain_m set, such echoes are left to the
lidar, whose reports the core's close approach to walls knows (a wall reported again by the ring
would be stopped for at the full margin). Nearer than the lidar's blind range only an echo the
lidar had on the way in is left to the close approach (Ring); one that appears there is reported.

Limits: the cliff line reads the floor against the device's own level, so a step down is read
true only with the chair and the floor under it on one plane: nose down at the top of a 1:8
ramp a real 0.10 m step reads level, nose up at the top of a 1:6 ramp level floor reads as a
0.085 m drop (the campus has 1:12 ramps only). A drop the cliff line latches holds the core's
stop until the line, quiet off the drive phase (manual tracks too), reads clear again: the safe
side. An echo at the same range as a lidar return in its cone is taken for that return, even when
the return is off the path and the echo (glass) is in it.

mana_perception.proximity_node turns LaserScans (Gazebo's gpu_lidar standing in for each sensor)
into these readings and publishes them as GroundReport.CLIFF and ObstacleReport.ULTRASONIC.
"""

import math
from dataclasses import dataclass

# GroundReport codes (as mana_msgs)
FLAT, RAMP, DROP = 0, 1, 5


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
    ground: int  # FLAT or DROP (RAMP: from RampWatch)
    distance_m: float  # where the beams meet level floor, ahead of the sensor
    step_height_m: float  # how much lower the floor is; NaN when no echo came back
    beams: int  # beams that were read
    depth_m: float = math.nan  # how much lower the deepest beam found the floor (inf: no echo)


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
        return CliffReading(FLAT, math.nan, math.nan, read, deepest)
    return CliffReading(DROP, ahead, deepest if math.isfinite(deepest) else math.nan, read, deepest)


@dataclass(frozen=True)
class RampSettings:
    # the steepest ramp taken for one, rise per metre the beams' spot moves along it (1:8: steeper
    # than a 1:12 curb cut, and the spot meets a slope ahead of the device a little further out)
    grade: float = 0.125
    noise_m: float = 0.01  # the floor read may change this much between two readings on its own
    # no ramp reads deeper than this from level ground (SAHARA at 1:12: 0.07 m at most, its beams
    # 0.85 m past its front wheels, which tilt it once on the slope); deeper is a drop however it
    # came (a kerb is 0.15 m, a riser 0.18 m)
    max_m: float = 0.10
    # the spot moved further than this between two readings (a jump of the odometry, a start
    # put somewhere else, or readings too far apart): what was read before says too little about
    # the floor now. The line reads at 20 Hz, 2.5 cm apart at Nav2's 0.5 m/s; at 0.3 m the
    # allowance (grade x 0.3 + noise, 0.0475 m) let a 5 cm step at a ramp's crest, read 1 cm
    # short, pass for the ramp (issue #463); at 0.1 m it is 0.0225 m
    gap_m: float = 0.1
    # a fall read for this far with no level reading since is no ramp's (the last level reading,
    # the anchor, has gone stale: review of #415, R2b). Coming onto a cut the read stays below
    # level until the front wheels tip the chair (the spot 0.385 m ahead of the footrest, 0.85 m
    # ahead of the front wheels): on the chair's model for about 1.1-1.25 m (1:20 to 1:10), but
    # past drop_min_m for 0.9 m at most (1:12), and a tail read FLAT is never made a stop
    run_m: float = 1.2


class RampWatch:
    """Tells a ramp down from a drop for one cliff line, from how its floor read changed as the
    beams' spot moved (the odometry): see the module's notes. Without the spot (no odometry) a
    reading is passed on as it is.

    A fall is a ramp's only if, from the last level reading (the anchor), it is no steeper than
    `grade` over the whole way since, with the read's noise allowed once; and from one reading to
    the next it fell no faster either (a step on a ramp). Review of #415: measured only step by
    step, each step had its own 1 cm of noise, so a 45 degree fall read RAMP at 1 cm a reading
    (0.2 m/s) and anything at 2-5 mm; slowing for the "ramp" made that worse."""

    def __init__(self, s: RampSettings | None = None):
        self.s = s or RampSettings()
        # (depth_m, spot) the next reading is measured against: the last one taken where the spot
        # had moved STEP_M or more, so that the noise allowance does not add up while it stands
        self.last: tuple | None = None
        self.prev = None  # the spot of the reading before, which the gap is measured from
        self.anchor: tuple | None = None  # (depth_m, spot) of the last level reading
        self.sloping = False  # the floor read has been level, or a ramp's, since it was level

    # the step check's reference moves only every STEP_M of the spot: 5 cm, so that a lip after a
    # gentle fall cannot spend 1 cm of noise each centimetre (review of #415, R2a)
    STEP_M = 0.05

    def read(self, r: CliffReading, spot: tuple[float, float] | None) -> CliffReading:
        last, prev, self.prev = self.last, self.prev, spot
        if (
            last is None
            or spot is None
            or last[1] is None
            or math.dist(spot, last[1]) >= self.STEP_M
        ):
            self.last = (r.depth_m, spot)
        if r.ground == FLAT:
            # level is a reading within noise_m of level floor. A fall too small for a drop
            # keeps a ramp going only if it came as gently: a 5 cm step at a ramp's crest reads
            # FLAT here, and the level floor past it, read from the chair pitched up the ramp,
            # fell gently from there and was taken for the ramp (issue #463)
            if spot is not None and r.depth_m <= self.s.noise_m:
                self.sloping, self.anchor = True, (r.depth_m, spot)
            else:
                self.sloping = self.sloping and self._gentle(r, spot, last, prev)
            return r
        if r.ground != DROP or not self.sloping:
            self.sloping = False
            return r
        if self._gentle(r, spot, last, prev) and r.depth_m <= self.s.max_m:
            return CliffReading(RAMP, r.distance_m, r.step_height_m, r.beams, r.depth_m)
        self.sloping = False  # a drop, until the floor reads level again
        return r

    def _gentle(self, r: CliffReading, spot, last, prev) -> bool:
        """The floor read fell no faster than a ramp's slope: since the anchor, the noise allowed
        once; and since the step check's reference. The spot no further than gap_m from the
        reading before (inf, nan: never), and so no further than gap_m + STEP_M from the
        reference. Review of #522: with the gap from the reference, which lags the spot by up to
        STEP_M, uneven spacings (20 Hz scans, 50 Hz odometry: 4 and 6 cm at 1 m/s) or one missed
        scan read a 1:12 cut as a drop."""
        if spot is None or last is None or last[1] is None or self.anchor is None:
            return False
        moved = math.dist(spot, last[1])
        step = r.depth_m - last[0] <= self.s.grade * moved + self.s.noise_m
        a_depth, a_spot = self.anchor
        whole = r.depth_m - a_depth <= self.s.grade * math.dist(spot, a_spot) + self.s.noise_m
        run = math.dist(spot, a_spot) <= self.s.run_m
        gap = math.inf if prev is None else math.dist(spot, prev)
        near = gap <= self.s.gap_m and moved <= self.s.gap_m + self.STEP_M
        return near and step and whole and run


@dataclass(frozen=True)
class Cone:
    centre_rad: float  # from the device's way (straight ahead of its end), positive to the left
    half_rad: float


@dataclass(frozen=True)
class RingSettings:
    cones: tuple[Cone, ...]
    half_width_m: float  # half the device's width: an echo that may be within it is in the path
    report_m: float = 2.5  # echoes further than this are not reported
    # nearer than this (ahead: the lidar's minimum range from the ring, where the core's close
    # approach to a wall hands over to the 3D camera, Mount.lidar_min_m) an echo the lidar had
    # on the way in is left to that approach (Ring); any other is reported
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


# a lidar return this much nearer than the echo is another thing, not the one the ring heard
SAME_M = 0.1


def explained(
    r: float, c: Cone, lidar: list[tuple[float, float]], explain_m: float, half_width_m: float
) -> bool:
    """Whether the lidar has the echo at range r in cone c (its returns as range and bearing from
    the ring): a return in the cone from SAME_M nearer than r to explain_m past it, the same thing
    wherever in the cone it is (a wall beside the path, which the lidar knows as one); or a nearer
    return in the cone that is itself in the path, which the lidar reports and the device stops
    for first. A nearer return off the path (a low planter beside it) explains nothing: the
    lidar's report is the nearest in the path only, so a glass pane behind it would be lost
    (review of #409). A glass door has the lidar's returns far beyond it."""
    if explain_m <= 0:
        return False
    for rr, b in lidar:
        if abs(_wrap(b - c.centre_rad)) > c.half_rad:
            continue
        if r - SAME_M <= rr <= r + explain_m:  # the same thing (the lidar a little off the ring)
            return True
        if rr < r and abs(b) < math.pi / 2 and rr * math.sin(abs(b)) <= half_width_m:
            return True
    return False


@dataclass
class ConeTrack:
    """A cone's last echo, and when the lidar last had it from beyond min_m: the time and the
    device's heading then (Ring)."""

    range_m: float = math.inf
    own: bool = False
    explained_at: float = -math.inf
    yaw_at: float = 0.0


def sees_beyond(r: float, c: Cone, lidar: list[tuple[float, float]], s: RingSettings) -> bool:
    """The lidar has a return in cone c, in the path, beyond the echo at r: it sees through what
    the ring hears there (glass between the device and what is behind)."""
    return any(
        rr > r + s.explain_m
        and abs(_wrap(b - c.centre_rad)) <= c.half_rad
        and abs(b) < math.pi / 2
        and rr * math.sin(abs(b)) <= s.half_width_m
        for rr, b in lidar
    )


class Ring:
    """The ring's reading over time. An echo nearer than min_m (the lidar's blind range) is left
    to the close approach only while it is the lidar's echo come in as the device came on:
    - its cone's echo was the lidar's from beyond min_m no longer than track_s ago (timed from
      that scan, not from the last one),
    - it has come no nearer between scans than the device travelled (odometry) and noise_m,
    - the device has not turned more than the cone's half width since,
    - and the fresh lidar has nothing in the path beyond it in that cone (it would see through).
    Any other near echo is reported: a glass door shut in front of a standing device (behind a
    person walking away, whom the lidar still sees through it), a glass wall met while turning,
    and every near echo while the lidar is not there (reviews of #409 and #460)."""

    def __init__(self, s: RingSettings, track_s: float = 1.0, noise_m: float = 0.03):
        self.s, self.track_s, self.noise_m = s, track_s, noise_m
        self.tracks = [ConeTrack() for _ in s.cones]

    def read(
        self,
        echoes: list[float],
        stamp: float,
        lidar: list[tuple[float, float]] | None,
        travel_m: float = 0.0,
        yaw: float = 0.0,
    ) -> RingReading:
        """travel_m: how far the device went since the last scan; yaw: its heading (odometry;
        0 and 0 without it, which reports more, never less)."""
        s, best = self.s, RingReading(math.inf, 0.0, -1)
        for i, (r, c) in enumerate(zip(echoes, s.cones, strict=True)):
            t = self.tracks[i]
            if not math.isfinite(r):
                self.tracks[i] = ConeTrack()
                continue
            if r < s.min_m:
                own = (
                    lidar is not None
                    and t.own
                    and 0.0 <= stamp - t.explained_at <= self.track_s
                    and r >= t.range_m - travel_m - self.noise_m
                    and abs(_wrap(yaw - t.yaw_at)) <= c.half_rad
                    and not sees_beyond(r, c, lidar, s)
                )
                self.tracks[i] = ConeTrack(r, own, t.explained_at, t.yaw_at)
            else:
                own = lidar is not None and explained(r, c, lidar, s.explain_m, s.half_width_m)
                self.tracks[i] = ConeTrack(r, own, stamp if own else -math.inf, yaw)
            if own or r > s.report_m or not in_path(r, c, s.half_width_m):
                continue
            if r < best.distance_m:
                best = RingReading(r, c.centre_rad, i)
        return best


def ring_read(
    echoes: list[float], s: RingSettings, lidar: list[tuple[float, float]] | None = None
) -> RingReading:
    """One scan's reading with no history (Ring.read): every echo nearer than min_m is reported
    then, as none has been seen to come in as the lidar's."""
    return Ring(s).read(echoes, 0.0, lidar)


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
    too, and only from afar (1.17 m for a wall) does the width tell a wall from them (CloseApproach,
    D21)."""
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


def broken_by(
    echoes: list[float], cones: tuple[Cone, ...], half_width_m: float, tol_m: float = 0.05
) -> tuple[float, float] | None:
    """Something nearer at the side of a face behind (D21): the middle cone echoes at d, and a
    side cone echoes nearer than d by more than tol_m (a flat face never echoes nearer at its
    side than straight on) at a range that may be within the chair's width (in_path). The
    nearest such echo as (range, its cone's bearing), or None. A low thing stepping into a side
    cone, under the 3D camera's view, broke the face only this way (review of #480)."""
    if len(cones) != 3 or len(echoes) != 3:
        return None
    by_bearing = sorted(zip(cones, echoes, strict=True), key=lambda ce: ce[0].centre_rad)
    d = by_bearing[1][1]
    if not math.isfinite(d):
        return None
    near = [
        (r, c.centre_rad)
        for c, r in (by_bearing[0], by_bearing[2])
        if math.isfinite(r) and r < d - tol_m and in_path(r, c, half_width_m)
    ]
    return min(near, default=None)


def with_face(
    path: RingReading,
    face: RingFace | None,
    face_m: float,
    agree_m: float = 0.1,
    broken: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """The ring's report as (distance, bearing, surface_m) when its face is read too (behind,
    D21): something nearer at the face's side (broken_by) first, as an obstacle (surface 0); the
    path's echo with the face's width when the face is that echo (the middle cone, as near
    within agree_m), 0 when not; past the path's reach, a face no further than face_m alone,
    square behind (bearing 0), so the core's close approach can see it wide from afar; else the
    path's echo as it is, or inf."""
    if broken is not None and not broken[0] >= path.distance_m:
        return broken[0], broken[1], 0.0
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
                if r == -math.inf:  # REP 117: closer than range_min, the nearest echo there is,
                    r = range_min  # not none: a person right behind the chair must stop it (#484)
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
