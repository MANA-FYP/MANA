"""All round a robot's footprint: its side 3D cameras and its lidar as one set of points, what the
core is told about them, and what the gate holds back. Pure Python and numpy, no ROS.

A front camera pitched down sees the floor and what stands on it ahead, but not beside the robot:
in Gazebo (AWS warehouse, 4 Dec) the megabot steered round people on MANA's advice and touched
three of them with its side or a front corner, each out of the front camera's view by then.
Cameras on the sides, the front corners, the back and low at the front fill that in:

- points(): a depth image as points in the robot's base frame (x ahead, y left, z up from the
  ground), from the camera's mount on the robot;
- report(): what the core is told (source SURROUND, distances from the front): the nearest thing
  in the path as wide as the footprint and a margin each side; else something alongside, within
  beside_m of a side (BESIDE: slow, never stop); else something just outside the path ahead
  (NARROW_PASSAGE: slow);
- hold(): the gate's check of the driver's command before it is sent: the footprint, carried along
  the commanded arc for horizon_s, must not come within margin_m of a point it is not already that
  near. A turn that swings a corner into a person is held, the forward speed kept; a forward
  speed into something, the turn kept; else both.
"""

import math
from dataclasses import dataclass, field

import numpy as np

BESIDE = "close beside"  # mana_core.decision.CLOSE_BESIDE, kept here so the module needs no ROS
NARROW_PASSAGE = "narrow passage"


@dataclass(frozen=True)
class Footprint:
    front_m: float = 0.35  # the body's front, ahead of the base frame's origin
    rear_m: float = 0.53  # the back of the rear wheels, behind it
    half_m: float = 0.37  # half the width over the wheels


@dataclass(frozen=True)
class Mount:
    """Where a sensor sits on the robot: position in the base frame, turned yaw_rad to the left
    and pitched pitch_rad nose down (REP 103: positive pitch looks down)."""

    x: float
    y: float
    z: float
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0


@dataclass(frozen=True)
class Settings:
    side_m: float = 0.06  # the path is the footprint's width and this much each side: the 1.0 m
    # doorway of the course leaves the megabot 0.13 m each side
    beside_m: float = 0.3  # nearer than this to a side: slow down
    # a free-standing thing no wider than a person (a lidar cluster, Tracker.clusters: a person,
    # a post, a bin) nearer than this to a side slows the robot too: the lidar cannot tell a
    # person standing still from a post, and a person needs more room than a wall. On the campus
    # plaza the SAHARA chair passed a standing person at 0.60 m/s with 0.29 m between its side
    # and them, under "Way clear, go ahead." (Gazebo, game take a_r2, 5 Dec)
    person_beside_m: float = 0.5
    ahead_max_m: float = 2.0  # the front camera reports further on
    passage_ahead_m: float = 1.0  # just outside the path, this far ahead of the front: slow
    # above the ground under the robot: lower is floor. Litter 4 cm high beside the front corner,
    # out of the front camera's view, was below the first 0.08 m and the robot turned onto it
    # (Gazebo, mws2, 5 Dec)
    min_height_m: float = 0.03
    climb_per_m: float = 0.12  # ahead of the front the floor may rise this much per metre (a
    # ramp's rise is not an obstacle: the course's ramps rise 0.07 to 0.08 per metre)
    top_m: float = 1.2  # higher than this passes over the robot
    # inside the footprint is the robot itself; so are its parts that stick out of it, given as
    # boxes (x0, x1, y0, y1, z0, z1) in the base frame (the megabot's footrest). Not a margin round
    # the footprint: a thin face 2 cm in front left no point and read as a clear path (komail0's
    # review of #371)
    self_boxes: tuple = ()
    min_points: int = 3  # fewer points than this is noise
    margin_m: float = 0.05  # hold(): how near the footprint may come to something
    horizon_s: float = 0.6  # hold(): how far ahead the command is followed
    step_s: float = 0.1
    # hold(): the point the robot turns about, this far ahead of its base origin. The SAHARA chair
    # turns on its wheels about a point 0.19 m ahead (sahara_flight.FlightSettings park_m)
    pivot_m: float = 0.0


DEFAULTS = Settings()


@dataclass(frozen=True)
class Report:
    """For the core (ObstacleReport, source SURROUND): distance from the front (0 alongside, inf
    with nothing near), bearing (left positive) and label ("" in the path, BESIDE, or
    NARROW_PASSAGE)."""

    distance_m: float
    bearing_rad: float
    label: str


NOTHING = Report(math.inf, 0.0, "")


def _rotation(mount: Mount) -> np.ndarray:
    cy, sy = math.cos(mount.yaw_rad), math.sin(mount.yaw_rad)
    cp, sp = math.cos(mount.pitch_rad), math.sin(mount.pitch_rad)
    yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return yaw @ pitch


def points(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    mount: Mount,
    stride: int = 2,
    max_m: float = 4.0,
) -> np.ndarray:
    """A depth image (metres along the optical axis; 0, NaN or inf: no reading) as (N, 3) points
    in the base frame. stride: every stride-th row and column."""
    d = np.asarray(depth, dtype=np.float64)[::stride, ::stride]
    rows, cols = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
    ok = np.isfinite(d) & (d > 0.0) & (d < max_m)
    z, u, v = d[ok], cols[ok], rows[ok]
    # optical (right, down, forward) to the camera's own frame (forward, left, up)
    cam = np.stack([z, -(u - cx) / fx * z, -(v - cy) / fy * z], axis=1)
    return cam @ _rotation(mount).T + np.array([mount.x, mount.y, mount.z])


def scan_points(
    ranges, angle_min: float, angle_increment: float, mount: Mount, min_m: float, max_m: float
) -> np.ndarray:
    """A planar lidar scan as (N, 3) points in the base frame (the beams scan_beams keeps)."""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_increment * np.arange(r.size) + mount.yaw_rad
    ok = scan_beams(r, min_m, max_m)
    r, a = r[ok], a[ok]
    return np.stack([mount.x + r * np.cos(a), mount.y + r * np.sin(a), np.full(r.size, mount.z)], 1)


def scan_beams(ranges, min_m: float, max_m: float) -> np.ndarray:
    """The index of each beam scan_points keeps (a return within min_m to max_m), in order."""
    r = np.asarray(ranges, dtype=np.float64)
    return np.flatnonzero(np.isfinite(r) & (r >= min_m) & (r <= max_m))


def gap(xy: np.ndarray, fp: Footprint) -> np.ndarray:
    """Each point's distance to the footprint rectangle (0 inside it)."""
    dx = np.maximum(np.maximum(xy[:, 0] - fp.front_m, -fp.rear_m - xy[:, 0]), 0.0)
    dy = np.maximum(np.abs(xy[:, 1]) - fp.half_m, 0.0)
    return np.hypot(dx, dy)


def solid(pts: np.ndarray, fp: Footprint, st: Settings = DEFAULTS) -> np.ndarray:
    """The (N, 2) ground-plane points of things that stand up: higher than the floor may rise there
    (min_height_m, and climb_per_m more for each metre ahead of the front), lower than top_m, and
    not the robot itself."""
    if not len(pts):
        return np.zeros((0, 2))
    x, z = pts[:, 0], pts[:, 2]
    floor = st.min_height_m + st.climb_per_m * np.maximum(x - fp.front_m, 0.0)
    keep = (z > floor) & (z < st.top_m)
    for x0, x1, y0, y1, z0, z1 in st.self_boxes:
        y = pts[:, 1]
        keep &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1))
    xy = pts[keep, :2]
    return xy[gap(xy, fp) > 0.0]


def report(xy: np.ndarray, fp: Footprint, st: Settings = DEFAULTS) -> Report:
    """What the core is told about the solid points (solid())."""
    x, y = xy[:, 0], xy[:, 1]
    ahead = x - fp.front_m
    side = np.abs(y) - fp.half_m  # outside the side line (negative: within the width)

    def nearest(sel: np.ndarray, label: str, along: bool = False) -> Report | None:
        if np.count_nonzero(sel) < st.min_points:
            return None
        i = np.flatnonzero(sel)
        if along:
            k = i[np.argmin(side[i])]
            return Report(0.0, math.copysign(math.pi / 2, y[k]), label)
        k = i[np.argmin(ahead[i])]
        return Report(max(0.0, float(ahead[k])), math.atan2(y[k], x[k]), label)

    in_path = (ahead >= 0.0) & (ahead <= st.ahead_max_m) & (side <= st.side_m)
    along = (ahead < 0.0) & (x >= -fp.rear_m) & (side <= st.beside_m)
    passing = (ahead >= 0.0) & (ahead <= st.passage_ahead_m) & (side <= st.beside_m)
    return (
        nearest(in_path, "")
        or nearest(along, BESIDE, along=True)
        or nearest(passing & ~in_path, NARROW_PASSAGE)
        or NOTHING
    )


def beside_narrow(clusters, fp: Footprint, st: Settings = DEFAULTS) -> Report:
    """The nearest free-standing thing no wider than a person (clusters: (x, y, radius) in the
    base frame) within person_beside_m of a side, along the robot (BESIDE, at 0) or just
    ahead of its front (NARROW_PASSAGE, out to passage_ahead_m); NOTHING without one. Only ever a
    slow-down: one in the path is the path's report (report())."""
    best = NOTHING
    for x, y, r in clusters:
        side = abs(y) - r - fp.half_m
        if not 0.0 < side <= st.person_beside_m:
            continue  # in the path (report() has it) or far enough to the side
        ahead = x - r - fp.front_m
        if x + r < -fp.rear_m or ahead > st.passage_ahead_m:
            continue
        if ahead < 0.0:
            found = Report(0.0, math.copysign(math.pi / 2, y), BESIDE)
        else:
            found = Report(ahead, math.atan2(y, x), NARROW_PASSAGE)
        if found.distance_m < best.distance_m:
            best = found
    return best


def comes_near(
    xy: np.ndarray, fp: Footprint, forward: float, turn: float, st: Settings = DEFAULTS
) -> bool:
    """Whether the footprint, carried along this command's arc for horizon_s, comes within
    margin_m of a point it is not already that near."""
    if not len(xy) or (forward == 0.0 and turn == 0.0):
        return False
    now = gap(xy, fp)
    steps = max(1, round(st.horizon_s / st.step_s))
    for k in range(1, steps + 1):
        t = k * st.step_s
        th = turn * t
        if abs(turn) < 1e-9:
            px, py = forward * t, 0.0
        else:
            px, py = forward / turn * math.sin(th), forward / turn * (1.0 - math.cos(th))
        c, s = math.cos(th), math.sin(th)
        # the pivot follows the arc; the base origin swings round it
        px, py = px + st.pivot_m * (1.0 - c), py - st.pivot_m * s
        dx, dy = xy[:, 0] - px, xy[:, 1] - py
        moved = np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)  # in the robot's frame then
        then = gap(moved, fp)
        if np.any((then < st.margin_m) & (then < now - 1e-3)):
            return True
    return False


HELD_TURN = "turn held: a corner would touch something"
HELD_FORWARD = "held: the robot would touch something"


def hold(
    xy: np.ndarray, fp: Footprint, forward: float, turn: float, st: Settings = DEFAULTS
) -> tuple[float, float, str]:
    """The command with what would touch something taken out: (forward, turn, why; "" when
    nothing is held). The turn goes first, then the forward speed, then both."""
    if not comes_near(xy, fp, forward, turn, st):
        return forward, turn, ""
    if turn and not comes_near(xy, fp, forward, 0.0, st):
        return forward, 0.0, HELD_TURN
    if forward and not comes_near(xy, fp, 0.0, turn, st):
        return 0.0, turn, HELD_FORWARD
    return 0.0, 0.0, HELD_TURN if turn else HELD_FORWARD


def hold_either(
    views: list[np.ndarray], fp: Footprint, forward: float, turn: float, st: Settings = DEFAULTS
) -> tuple[float, float, str]:
    """hold on the points of every view at once: what any of them would touch is held. The gate
    passes the view as the cameras saw it and as moved by odometry to where the robot is now; with
    the moved points only, an odometry error could carry a point out of the way of a move that
    touches it (komail0's review of #371)."""
    views = [v for v in views if len(v)]
    xy = np.concatenate(views) if views else np.zeros((0, 2))
    return hold(xy, fp, forward, turn, st)


@dataclass
class Track:
    """A cluster of lidar returns followed from scan to scan, in a fixed frame (odometry)."""

    x: float
    y: float
    radius: float
    at: float
    vx: float = 0.0
    vy: float = 0.0
    seen: int = 1  # scans it was matched in
    x0: float = math.nan  # where it was first seen
    y0: float = math.nan
    path: list = field(default_factory=list)  # (t, x, y) over the last window_s


@dataclass(frozen=True)
class TrackSettings:
    gap_m: float = 0.2  # neighbouring returns further apart than this are two things
    max_width_m: float = 0.9  # wider than this is a wall or a shelf: not a walker
    match_m: float = 0.4  # from where a track was going to be, a cluster this near is it
    keep_s: float = 0.5  # a track not seen for this long is dropped
    smooth: float = 0.5  # weight of the newest velocity
    min_seen: int = 3  # scans before a velocity counts
    min_mps: float = 0.4  # slower than this is standing: a door jamb beside the robot, its visible
    # part shifting as it passed, drifted at 0.21 m/s, a wall's end at 0.32 m/s (Gazebo, campus5,
    # 5 Dec); people walk 0.5 m/s and faster
    counted_s: float = 0.8  # a walker counts once its line fit spans this long (a wall's end
    # "walked" for 0.5 s)
    window_s: float = 1.0  # the velocity is the line through the last this many seconds of places
    min_walked_m: float = 0.15  # and it must have gone this far from where it was first seen: the
    # centroid of a still thing at the edge of the scan wanders, its "speed" pointed at the chair,
    # and the chair stood stopped for a walker that was not there (Gazebo, campus5, 5 Dec)
    max_mps: float = 3.0  # faster is a bad match, not a person
    short_s: float = 0.4  # the line through the last this long, for one who starts walking (update)
    horizon_s: float = 4.0  # how far ahead a walker's way is followed (2 m at 0.5 m/s)
    step_s: float = 0.1


class Tracker:
    """Things that move near the robot, from its lidar: each scan's returns (in the fixed frame,
    in scan order) are split into clusters where neighbours are more than gap_m apart; a cluster
    no wider than max_width_m is matched to the nearest track's predicted place, and its velocity
    smoothed. In Gazebo (mws2, 4 Dec) a person walked towards the robot's path for 3.4 s inside
    the lidar's view while MANA said "Level ground", and stepped in 0.1 m ahead of the moving
    robot: what moves is followed, so that the robot slows and stops before they come in."""

    def __init__(self, settings: TrackSettings | None = None):
        self.st = settings or TrackSettings()
        self.tracks: list[Track] = []

    def clusters(
        self, xy: np.ndarray, ranges: np.ndarray | None = None, beams: np.ndarray | None = None
    ) -> list[tuple[float, float, float]]:
        """(x, y, radius) of each cluster no wider than max_width_m, from points in scan order.
        ranges (each point's range from the lidar, the same order): a cluster with a nearer return
        on the very next beam past either end lies in the shadow of that nearer thing and is left
        out. A short piece of wall showing between a person's legs or beside them moves with their
        shadow: in the campus corridor such pieces "walked" at 1.3 to 1.7 m/s along the wall and
        the chair was stopped for them (Gazebo, 5 Dec). beams (each point's beam index, from
        scan_beams): only a return on the neighbouring beam counts. Without it the point before a
        person could be one many beams off, past beams with no return: a thin post 1 m from the
        lidar on the other side hid a person walking to the path in every scan (komail0's review
        of #371). With ranges and no beams, the points are taken as neighbouring beams."""
        if not len(xy):
            return []
        cuts = np.flatnonzero(np.hypot(*np.diff(xy, axis=0).T) > self.st.gap_m) + 1
        out = []
        starts = np.concatenate([[0], cuts])

        def next_to(i: int, j: int) -> bool:  # points i and j come from neighbouring beams
            return beams is None or abs(int(beams[i]) - int(beams[j])) == 1

        for i0, part in zip(starts, np.split(xy, cuts), strict=True):
            i1 = i0 + len(part)  # one past its last point
            if ranges is not None and (
                (i0 > 0 and next_to(i0 - 1, i0) and ranges[i0 - 1] < ranges[i0] - self.st.gap_m)
                or (
                    i1 < len(ranges)
                    and next_to(i1, i1 - 1)
                    and ranges[i1] < ranges[i1 - 1] - self.st.gap_m
                )
            ):
                continue
            width = float(np.hypot(*(part[-1] - part[0]))) if len(part) > 1 else 0.0
            if width <= self.st.max_width_m:
                c = part.mean(axis=0)
                out.append((float(c[0]), float(c[1]), max(0.15, width / 2.0)))
        return out

    def update(
        self,
        now: float,
        xy: np.ndarray,
        ranges: np.ndarray | None = None,
        beams: np.ndarray | None = None,
    ) -> list[Track]:
        st = self.st
        self.tracks = [t for t in self.tracks if 0.0 <= now - t.at <= st.keep_s]
        free = list(self.tracks)
        for x, y, r in self.clusters(xy, ranges, beams):
            best, d_best = None, st.match_m
            for t in free:
                dt = now - t.at
                d = math.hypot(x - (t.x + t.vx * dt), y - (t.y + t.vy * dt))
                if d < d_best:
                    best, d_best = t, d
            if best is None:
                self.tracks.append(Track(x, y, r, now, x0=x, y0=y, path=[(now, x, y)]))
                continue
            free.remove(best)
            dt = now - best.at
            if dt > 0.0:
                vx, vy = (x - best.x) / dt, (y - best.y) / dt
                if math.hypot(vx, vy) > st.max_mps:  # a jump: start afresh
                    best.vx = best.vy = 0.0
                    best.seen = 0
                    best.x0, best.y0 = x, y
                    best.path = []
                else:
                    a = st.smooth if best.seen > 1 else 1.0
                    best.vx, best.vy = a * vx + (1 - a) * best.vx, a * vy + (1 - a) * best.vy
            best.x, best.y, best.radius, best.at = x, y, r, now
            best.seen += 1
            best.path = [p for p in best.path if now - p[0] <= st.window_s] + [(now, x, y)]
            if best.path[-1][0] - best.path[0][0] >= st.window_s / 2:
                # the line through the window's places: a walker's legs swing the lidar's centroid
                # from side to side scan by scan, and the speed from one scan to the next pointed a
                # person walking straight along the corridor 23 degrees towards the chair, into it
                # (Gazebo, campus5, 5 Dec)
                ts, xs, ys = (np.array(c) for c in zip(*best.path, strict=True))
                best.vx, best.vy = np.polyfit(ts, xs, 1)[0], np.polyfit(ts, ys, 1)[0]
                # one who stood and starts walking: the window's line still holds the standing
                # places, and a person setting off to the path at 0.6 m/s was told 0.7 s after
                # (komail0's review of #371). The last short_s's line counts when it is faster
                # and they have gone min_walked_m from where they were first seen (moving())
                short = ts >= now - st.short_s - 1e-9
                if short.sum() >= 4 and math.hypot(best.x - best.x0, best.y - best.y0) >= (
                    st.min_walked_m
                ):
                    svx, svy = (
                        np.polyfit(ts[short], xs[short], 1)[0],
                        np.polyfit(ts[short], ys[short], 1)[0],
                    )
                    if math.hypot(svx, svy) > math.hypot(best.vx, best.vy):
                        best.vx, best.vy = svx, svy
        return self.tracks

    def moving(self) -> list[Track]:
        return [
            t
            for t in self.tracks
            if t.seen >= self.st.min_seen
            # the velocity of the line fit only (update): from scan to scan a doorway's edge,
            # its parallax changing as the robot passed, "came" at 0.44 m/s towards the path
            # (Gazebo, campus5, 5 Dec)
            and len(t.path) > 1
            and t.path[-1][0] - t.path[0][0] >= self.st.counted_s
            and math.hypot(t.vx, t.vy) >= self.st.min_mps
            and not math.hypot(t.x - t.x0, t.y - t.y0) < self.st.min_walked_m
        ]


def meeting(
    walkers: list[Track],
    pose: tuple[float, float, float],
    fp: Footprint,
    forward: float,
    turn: float,
    st: Settings = DEFAULTS,
    ts: TrackSettings | None = None,
) -> float:
    """How far the robot goes (its front, m) before a walker, keeping their velocity, comes into
    its path (the footprint and side_m each side, their radius around them), with the robot going
    on at this forward speed and turn from pose (x, y, yaw in the walkers' frame); inf when none
    does within horizon_s. 0 for one coming into a standing robot.

    One already that near is not coming into the path: what is there now is the all-round view's
    report (in the path, or close beside). A piece of wall 0.25 m beside the chair, its visible
    part sliding along with it, was a "walker" whose radius reached into the path, and the chair
    was stopped for it again and again (Gazebo, campus5, 5 Dec)."""
    ts = ts or TrackSettings()
    if not walkers:
        return math.inf
    x0, y0, yaw0 = pose
    c, s = math.cos(yaw0), math.sin(yaw0)

    def near(w: Track, px: float, py: float) -> bool:
        body = np.array([[c * px + s * py, -s * px + c * py]])
        return bool(gap(body, fp)[0] <= w.radius + st.side_m)

    walkers = [w for w in walkers if not near(w, w.x - x0, w.y - y0)]
    steps = max(1, round(ts.horizon_s / ts.step_s))
    for k in range(steps + 1):
        t = k * ts.step_s
        th = turn * t
        if abs(turn) < 1e-9:
            dx, dy = forward * t, 0.0
        else:
            dx, dy = forward / turn * math.sin(th), forward / turn * (1.0 - math.cos(th))
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        rx, ry, ryaw = x0 + c0 * dx - s0 * dy, y0 + s0 * dx + c0 * dy, yaw0 + th
        c, s = math.cos(ryaw), math.sin(ryaw)
        for w in walkers:
            px, py = w.x + w.vx * t - rx, w.y + w.vy * t - ry
            body = np.array([[c * px + s * py, -s * px + c * py]])
            if gap(body, fp)[0] <= w.radius + st.side_m:
                return max(0.0, forward * t)
    return math.inf


def walker_check(asked: tuple[float, float]) -> tuple[float, float] | None:
    """The motion walkers are checked against (meeting): the one the driver asks for, not the one
    last sent; None when the driver asks the robot to stand. Checked against the last command
    sent, a standing robot was stopped over and over for people walking by on a corridor's other
    side (the SAHARA chair, Gazebo, campus, 5 Dec): a stop changes nothing for a robot that is not
    asked to move, and one asked to move is checked for that move."""
    fwd, turn = asked
    if abs(fwd) < 1e-3 and abs(turn) < 1e-3:
        return None
    return fwd, turn


def turn_meets_walker(
    walkers: list, pose: tuple[float, float, float], fp: Footprint, turn: float, st: Settings
) -> bool:
    """Whether turning on the spot (the turn asked) swings the robot into a walker's way. A stop
    holds the forward speed, not the turn: in Gazebo (the SAHARA chair, campus corridor, 5 Dec) a
    stopped chair turned its front corner into the walkers' lane and a person walking along it
    met the corner. Such a turn is held (robot_gate_node)."""
    return bool(turn) and meeting(walkers, pose, fp, 0.0, turn, st) == 0.0
