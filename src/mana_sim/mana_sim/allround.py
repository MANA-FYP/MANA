"""All round the simulated chair (mana_chair), from its two lidars, and what the core is told about
it. Pure Python and numpy, no ROS: sensors_node.py moves the messages.

The chair's one lidar looked at the half in front of it, and only a return in its path counted. In
Gazebo (the city world with people walking, review of #390) a person crossing the chair's way was
first reported 0.18 m ahead of the tracks' ends, as they stepped in from the side: the chair
stopped with its tracks' ends in the person's way. Later it drove across their line as they came
back, they walked into its side, and the core did not slow or stop.

Now a lidar at each end of the chair (model.sdf), 270 degrees each, sees all round it:

- points(): a scan's returns in the chair's frame (x ahead, y left, from its centre);
- Tracker: what moves near the chair, a person walking, followed from scan to scan in the
  odometry frame (as surround.Tracker of #371: clusters, a person's shadow left out, the velocity
  as the line through the last second of places; a cluster cut by an end of the scan or by the
  chair itself is not followed);
- meetings(): when each walker, keeping their velocity, comes within margin_m of the chair's
  footprint, the chair going on as it is asked to; and where on the chair (ahead, beside, behind);
- swept(): whether the footprint, carried along a turn or a reverse that is asked for, comes
  nearer than still_margin_m to a return (inside it counts as below 0) than that return is now;
- report(): what the core is told for a scan, two reports: what is ahead (the core keeps one per
  source), and apart from it what is beside or behind (decision.obstacle_key).

A meeting is told as an obstacle as far off as the chair's front goes before it, so the core's own
stop distance decides, as for anything ahead; standing, that is 0. Beside or behind the chair, or in
the way of a turn or a reverse, it carries decision.BESIDE or BEHIND: the core then holds the turn
and the reverse too (DriveRequest.still). Kept apart, a thing close ahead never hides it.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from mana_core.decision import BEHIND, BESIDE, NARROW_PASSAGE

from mana_sim.frames import SENSORS

FRONT_M = 1.1  # the tracks' front ends from the chair's centre (config/core.yaml front_tracks_m)
REAR_M = 1.1  # and their rear ends
HALF_M = 0.41  # half the width over the wheels (walker_boxes.CHAIR_HALF)
# the core measures a lidar obstacle from the chair's furthest front: it takes this off
LIDAR_TO_FRONT_M = FRONT_M - SENSORS["lidar_link"][0]
# over the seat, between the two lidars: a return there is the chair or its rider, not an obstacle
SEAT = (SENSORS["lidar_rear_link"][0], SENSORS["lidar_link"][0], 0.2)  # x from, x to, half width
# the wheels, lifted 0.35 m on tracks, reach 0.03 m over the lidars' plane: their returns are the
# chair. In Gazebo (the route's stairs) they stopped it for good as "Obstacle beside" once it was on
# tracks. Centre (x, |y|) of each and half its length and width, with a margin
WHEELS = (0.32, 0.35, 0.12, 0.05)


@dataclass(frozen=True)
class Returns:
    """A scan's usable returns in the chair's frame, in scan order: xy, their ranges, and whether
    each is next to an end of the scan or to a ray left out as the chair's own (a cut)."""

    xy: np.ndarray
    ranges: np.ndarray
    cut: np.ndarray


@dataclass(frozen=True)
class Settings:
    margin_m: float = 0.15  # a walker nearer than this to the footprint is meeting it
    # a turn or a reverse that brings the footprint nearer than this to a still return is held:
    # the forward band's clearance (0.45 m less the half width). With 0.15 m a straight reverse
    # along a wall 0.14 m from the wheels was held (review of #395)
    still_margin_m: float = 0.04
    # a walker's near side is about this much nearer than the middle of what the lidars see of
    # them (a 0.4 m round person, seen from one side: 0.07 m; from both ends, merged: up to 0.16)
    near_side_m: float = 0.1
    horizon_s: float = 2.0  # how far ahead a walker's way is followed
    sweep_s: float = 1.5  # and a turn or a reverse that is asked for
    step_s: float = 0.1
    # a cluster of returns
    gap_m: float = 0.2  # neighbours further apart than this are two things
    # fewer returns than this are not a person: a wall seen at a slant gives returns more than
    # gap_m apart, each its own "cluster", and as the chair turned they slid along the wall at 0.3
    # to 0.6 m/s (review of #395, finding 7). A 0.4 m person 6 m off is 4 returns at 1 degree
    min_points: int = 3
    max_width_m: float = 0.9  # wider is a wall, not a person
    match_m: float = 0.4  # this near to where a track was going to be, it is that track
    keep_s: float = 0.5  # a track not seen for this long is dropped
    window_s: float = 1.0  # its velocity: the line through its places over this long
    max_mps: float = 3.0  # faster is a bad match, not a person
    # a walker: seen this many scans, at least this fast (the core's approach_mps), and this far
    # from where it was first seen (the middle of what a lidar sees of a still thing wanders)
    min_seen: int = 3
    min_mps: float = 0.3
    min_walked_m: float = 0.3


DEFAULTS = Settings()


def points(
    ranges,
    angle_min: float,
    increment: float,
    range_min: float,
    range_max: float,
    frame: str,
    wheels_up: bool = False,
) -> Returns:
    """A scan's usable returns, from the lidar on `frame` (frames.SENSORS). Not finite, out of
    range or over the seat: left out; on a lifted wheel too, while wheels_up (on tracks, and for
    the slides' switch time after). On wheels nothing of the chair is there: a leg is kept."""
    x0, y0, _z, _r, _p, yaw = SENSORS[frame]
    r = np.asarray(ranges, dtype=float)
    a = angle_min + increment * np.arange(len(r)) + yaw
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    rr = np.where(ok, r, 0.0)
    xy = np.stack([x0 + rr * np.cos(a), y0 + rr * np.sin(a)], axis=1)
    own = (xy[:, 0] > SEAT[0]) & (xy[:, 0] < SEAT[1]) & (np.abs(xy[:, 1]) < SEAT[2])
    if wheels_up:
        wx, wy, hx, hy = WHEELS
        own |= (np.abs(np.abs(xy[:, 0]) - wx) <= hx) & (np.abs(np.abs(xy[:, 1]) - wy) <= hy)
    own &= ok
    gone = np.concatenate([[True], own, [True]])  # the ends of the scan count as cuts
    cut = gone[:-2] | gone[2:]
    keep = ok & ~own
    return Returns(xy[keep], r[keep], cut[keep])


def gap(xy: np.ndarray) -> np.ndarray:
    """How far each point is from the chair's footprint (0 inside it)."""
    dx = np.maximum(0.0, np.abs(xy[:, 0]) - FRONT_M)
    dy = np.maximum(0.0, np.abs(xy[:, 1]) - HALF_M)
    return np.hypot(dx, dy)


def signed_gap(xy: np.ndarray) -> np.ndarray:
    """gap(), and inside the footprint minus how deep in a point is."""
    inside = np.minimum(FRONT_M - np.abs(xy[:, 0]), HALF_M - np.abs(xy[:, 1]))
    return np.where(inside > 0.0, -inside, gap(xy))


def _moved(t: float, forward: float, turn: float) -> tuple[float, float, float]:
    """(x, y, yaw) of the chair after t s at this forward speed and turn, from (0, 0, 0)."""
    th = turn * t
    if abs(turn) < 1e-9:
        return forward * t, 0.0, 0.0
    return forward / turn * math.sin(th), forward / turn * (1.0 - math.cos(th)), th


def _into(xy: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Points of the chair's frame now, in its frame at (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy[:, 0] - x, xy[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)


def swept(
    xy: np.ndarray, forward: float, turn: float, st: Settings = DEFAULTS, for_s: float | None = None
) -> bool:
    """Whether the footprint, carried along this turn or reverse for sweep_s, comes nearer than
    still_margin_m to a return, and nearer than it is now: a wall the chair is reversing along,
    0.05 m or more off, does not hold it; a turn that takes a corner further into a leg already
    inside the footprint does (signed_gap). Driving on, what the front meets ahead of it is left
    to the band and the core's step rules: only the sides and the back count (a wall 0.65 m past
    the tracks, a doorway and the risers of a flight were "beside" once, review of #395). for_s:
    no further than this, when the band has something ahead that the core stops the chair at."""
    if not len(xy) or (forward == 0.0 and turn == 0.0):
        return False
    now = signed_gap(xy)
    horizon = st.sweep_s if for_s is None else min(st.sweep_s, for_s)
    straight = np.zeros(len(xy), dtype=bool)  # what driving straight on would meet: the band's
    for k in range(1, max(1, math.floor(horizon / st.step_s + 1e-9)) + 1):
        t = k * st.step_s
        then = signed_gap(_into(xy, *_moved(t, forward, turn)))
        met = (then < st.still_margin_m) & (then < now - 1e-3)
        if forward > 0.0:
            on = signed_gap(_into(xy, forward * t, 0.0, 0.0))
            straight |= (on < st.still_margin_m) & (on < now - 1e-3)
            met &= ~straight
        if np.any(met):
            return True
    return False


@dataclass
class Track:
    """A cluster of returns followed from scan to scan, in the odometry frame."""

    x: float
    y: float
    radius: float
    at: float
    vx: float = 0.0
    vy: float = 0.0
    seen: int = 1
    x0: float = math.nan  # where it was first seen
    y0: float = math.nan
    path: list = field(default_factory=list)  # (t, x, y) over the last window_s


class Tracker:
    def __init__(self, settings: Settings = DEFAULTS):
        self.st = settings
        self.tracks: list[Track] = []

    def clusters(self, seen: Returns) -> list[tuple[float, float, float]]:
        """(x, y, radius) of each cluster no wider than max_width_m, from one scan's points in
        scan order. One with a nearer return just past either end is in that thing's shadow and
        is left out: a piece of wall between a person's legs moves with them (#371). So is one
        cut by an end of the scan or by the chair itself: turning, the end of the scan swept over
        still walls, the piece in view grew, its middle moved, and it met the chair as a walker
        (review of #395). And one of fewer than min_points returns."""
        st, out = self.st, []
        xy, ranges = seen.xy, seen.ranges
        if not len(xy):
            return out
        cuts = np.flatnonzero(np.hypot(*np.diff(xy, axis=0).T) > st.gap_m) + 1
        for i0, part in zip(np.concatenate([[0], cuts]), np.split(xy, cuts), strict=True):
            i1 = i0 + len(part)
            if (i0 > 0 and ranges[i0 - 1] < ranges[i0] - st.gap_m) or (
                i1 < len(ranges) and ranges[i1] < ranges[i1 - 1] - st.gap_m
            ):
                continue
            if seen.cut[i0] or seen.cut[i1 - 1]:
                continue
            if len(part) < st.min_points:
                continue
            width = float(np.hypot(*(part[-1] - part[0]))) if len(part) > 1 else 0.0
            if width <= st.max_width_m:
                c = part.mean(axis=0)
                out.append((float(c[0]), float(c[1]), max(0.15, width / 2.0)))
        return out

    def update(self, now: float, found: list[tuple[float, float, float]]) -> None:
        """found: this scan's clusters, (x, y, radius) in the odometry frame. Clusters nearer each
        other than match_m are one thing seen by both lidars, each its own side of it: followed
        apart, the two middles gave a person walking past alongside a speed of 0.38 m/s towards
        the chair (replayed in the tests)."""
        st = self.st
        one: list[list[float]] = []
        for x, y, r in found:
            near = next((c for c in one if math.hypot(x - c[0], y - c[1]) < st.match_m), None)
            if near is None:
                one.append([x, y, r, 1])
            else:  # the mean of the middles, the larger radius
                n = near[3]
                near[:] = [
                    (near[0] * n + x) / (n + 1),
                    (near[1] * n + y) / (n + 1),
                    max(near[2], r),
                    n + 1,
                ]
        found = [(x, y, r) for x, y, r, _ in one]
        self.tracks = [t for t in self.tracks if 0.0 <= now - t.at <= st.keep_s]
        free = list(self.tracks)
        for x, y, r in found:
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
            if dt > 0.0 and math.hypot(x - best.x, y - best.y) / dt > st.max_mps:
                best.x0, best.y0, best.seen, best.path = x, y, 0, []  # a jump: afresh
                best.vx = best.vy = 0.0
            best.x, best.y, best.radius, best.at = x, y, r, now
            best.seen += 1
            best.path = [p for p in best.path if now - p[0] <= st.window_s] + [(now, x, y)]
            if len(best.path) > 2:
                ts, xs, ys = (np.array(c) for c in zip(*best.path, strict=True))
                best.vx, best.vy = np.polyfit(ts, xs, 1)[0], np.polyfit(ts, ys, 1)[0]

    def walkers(self) -> list[Track]:
        st = self.st
        return [
            t
            for t in self.tracks
            if t.seen >= st.min_seen
            and t.path[-1][0] - t.path[0][0] >= st.window_s / 2
            and math.hypot(t.vx, t.vy) >= st.min_mps
            and math.hypot(t.x - t.x0, t.y - t.y0) >= st.min_walked_m
        ]


def _where(x: float) -> str:
    """The label of a meeting this far ahead of the chair's centre, in its frame."""
    if x > FRONT_M:
        return ""
    return BEHIND if x < -REAR_M else BESIDE


def meetings(
    walkers: list[Track],
    pose: tuple[float, float, float],
    forward: float,
    turn: float,
    st: Settings = DEFAULTS,
) -> list[tuple[float, str]]:
    """(when, label) of each walker who comes within margin_m of the footprint, walkers keeping
    their velocity and the chair going on at this forward speed and turn from pose (x, y, yaw in
    the walkers' frame), within horizon_s. Only one coming nearer at min_mps or more counts: a
    person walking along beside the chair is not meeting it. Every walker: with one ahead and one
    at the side, the first alone hid the second (review of #395)."""
    x0, y0, yaw0 = pose
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    met = []
    steps = max(1, round(st.horizon_s / st.step_s))
    for w in walkers:
        gaps, where = [], []
        for k in range(steps + 1):
            t = k * st.step_s
            dx, dy, th = _moved(t, forward, turn)
            hx, hy = x0 + c0 * dx - s0 * dy, y0 + s0 * dx + c0 * dy
            at = np.array([[w.x + w.vx * t - hx, w.y + w.vy * t - hy]])
            rel = _into(at, 0.0, 0.0, yaw0 + th)
            gaps.append(float(gap(rel)[0]) - st.near_side_m)
            where.append(float(rel[0, 0]))
        for k, g in enumerate(gaps):
            # coming nearer at a walking pace, not the drift of the middle of what the lidar sees
            # of someone passing alongside (0.08 m/s towards the chair, replayed in the tests)
            closing = (gaps[0] - gaps[1] if k == 0 else gaps[k - 1] - g) / st.step_s
            if g < st.margin_m and closing >= st.min_mps:
                met.append((k * st.step_s, _where(where[k])))
                break
    return met


def report(
    band: tuple[float, float, bool] | None,
    xy: np.ndarray,
    walkers: list[Track],
    pose: tuple[float, float, float],
    forward: float,
    turn: float,
    driven: bool,
    rear_seen: bool = True,
    st: Settings = DEFAULTS,
) -> tuple[tuple[float, float, str] | None, tuple[float, str] | None]:
    """(ahead, still) for this scan, each None when there is nothing.

    ahead, (distance from the front lidar, bearing, label "" or a narrow passage): the band's
    return in the path (converters.nearest_in_path), a walker meeting the front, or a return
    inside the footprint between the front tracks, unlabelled so that the core's step rules still
    read the first risers of a flight the tracks' ends reach under.

    still, (distance from the front lidar, BESIDE or BEHIND): a walker meeting the side or the
    back; a return inside the footprint beside the seat, or behind it unless the chair is asked
    straight on (driving away from it); with a driver, what a turn or a reverse asked for would
    meet along the arc asked for (swept(), what the front meets ahead left to the band; forward
    is to be 0 while the chair is stopped, as the host then drives no forward), and a reverse or a
    turn asked while the rear lidar is silent (rear_seen false).

    xy: both lidars' points; forward, turn: the motion asked of the chair; driven: by a driver
    (without one the host only drives straight on)."""
    ahead, still = [], []  # (from the front, bearing) and (from the front, label)
    if band is not None and not band[2]:
        ahead.append((max(0.0, band[0] - LIDAR_TO_FRONT_M), band[1]))
    for t, label in meetings(walkers, pose, forward, turn, st):
        d = max(0.0, forward) * t
        if label == "":
            ahead.append((d, 0.0))
        else:
            still.append((d, label))
    inside = gap(xy) <= 0.0 if len(xy) else np.zeros(0, dtype=bool)
    x = xy[:, 0] if len(xy) else np.zeros(0)
    if np.any(inside & (x >= SEAT[0]) & (x <= SEAT[1])):  # someone against the chair's side
        still.append((0.0, BESIDE))
    if np.any(inside & (x > SEAT[1])):  # between the front tracks
        ahead.append((0.0, 0.0))
    if np.any(inside & (x < SEAT[0])) and not (forward > 0.0 and turn == 0.0):
        still.append((0.0, BEHIND))  # between the rear tracks, the chair not driving away
    if driven and (forward < 0.0 or turn != 0.0):
        # driving on, the arc ends where the front meets what the band has in the path: the core
        # stops the chair there (risers from 1.2 m, a slight turn: "beside" past them, otherwise)
        free = math.inf
        if band is not None and not band[2]:  # until the front is a margin short of it
            free = band[0] - LIDAR_TO_FRONT_M - st.still_margin_m
        for_s = max(0.0, free) / forward if forward > 0.0 else None
        if swept(xy, forward, turn, st, for_s):
            still.append((0.0, BEHIND if forward < 0.0 and abs(turn) < 0.2 else BESIDE))
        if not rear_seen:  # nothing tells what the reverse or the corners would meet
            still.append((0.0, BEHIND))
    out_ahead = None
    if ahead:
        d, bearing = min(ahead)
        out_ahead = (d + LIDAR_TO_FRONT_M, bearing, "")
    elif band is not None:
        out_ahead = (band[0], band[1], NARROW_PASSAGE)
    out_still = None
    if still:
        d, label = min(still, key=lambda f: (f[0], f[1] == BESIDE))
        out_still = (d + LIDAR_TO_FRONT_M, label)
    return out_ahead, out_still
