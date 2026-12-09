"""The SAHARA chair's all-round view in the frame MANA reads it in. Pure Python and numpy, no ROS.

- posture(): the chair's points in the ground's frame. In stair mode the chassis leans back about
  46 degrees on level ground (its tracks lie flat), so a point's height above the chassis is not
  its height above the ground;
- flip(): turned half round, for the travel frame while the chair goes backwards (up a flight);
- solid(): surround.solid() with a step up that the 3D camera has read ahead (stairs or a curb)
  taken as ground from where it begins: from there on the floor may rise as a flight does. Before
  it, the floor is the floor. In Gazebo (stairs.sdf, 5 Dec) the first riser, 0.175 m high, was
  "something in the path" to the all-round view, and the core stopped the chair 0.76 m before the
  flight that the 3D camera read as stairs up: it never asked for tracks. The core does the same
  for its lidar at a step the 3D camera sees (mana_core.decision, _lidar_on_steps).
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from mana_core.decision import PASSING
from mana_core.two_way import way

from mana_sim import surround as sr

STEP_UP = (2, 4)  # GroundReport STAIRS_UP, CURB
RISER_MAX_M = 0.25  # a step higher than this is not one the tracks take
BEFORE_M = 0.15  # the step's own edge, as the 3D camera places it, may be this much nearer


@dataclass(frozen=True)
class Fronts:
    """Where the chair meets things, ahead of its base origin in the travel frame on the ground:
    (going forwards, going backwards), on the wheels and with the tracks down, from the
    collision shapes. Ground: the front wheels, the rear wheels; the tracks' ends. Body: the
    lidar on the footrest, the low rear camera; in stair mode the lidar and the backrest's top."""

    ground_wheels: tuple = (0.408, 0.399)
    ground_tracks: tuple = (0.24, 0.92)
    body_wheels: tuple = (0.79, 0.50)
    body_tracks: tuple = (0.40, 1.34)

    def at(self, arm: float, reversed_: bool, body: bool) -> float:
        """The front for this much of stair mode (0 to 1), this way."""
        w, t = (
            (self.body_wheels, self.body_tracks)
            if body
            else (self.ground_wheels, self.ground_tracks)
        )
        i = 1 if reversed_ else 0
        return w[i] + max(0.0, min(1.0, arm)) * (t[i] - w[i])


def posture(points: np.ndarray, phi: float, h0: float) -> np.ndarray:
    """Base-frame points (N, 3) in the ground's frame: the chassis pitched phi (REP 103, nose down
    positive) to the ground under its wheels or tracks, and its origin h0 above that ground."""
    c, s = math.cos(phi), math.sin(phi)
    x, z = points[:, 0], points[:, 2]
    return np.stack([x * c + z * s, points[:, 1], -x * s + z * c + h0], axis=1)


def flip(points: np.ndarray) -> np.ndarray:
    """Points turned half round about the vertical (x and y negated; z, if there, kept)."""
    out = np.array(points, dtype=float, copy=True)
    out[:, :2] *= -1.0
    return out


def step_ahead(ground: int, distance_m: float, step_m: float, camera_x: float) -> float | None:
    """Where (x in the travel frame) a step up read by the 3D camera begins, or None: a 3D camera
    reading of stairs up or a curb no higher than RISER_MAX_M, distance_m ahead of the camera,
    the camera camera_x ahead of the base origin."""
    if int(ground) not in STEP_UP or not math.isfinite(distance_m) or not step_m <= RISER_MAX_M:
        return None
    return camera_x + distance_m


def solid(
    pts: np.ndarray,
    fp: sr.Footprint,
    st: sr.Settings,
    on_steps: sr.Settings,
    step_x: float | None,
) -> np.ndarray:
    """surround.solid() of ground-frame points, with a flight's rise from a step up at step_x on
    (None: no step read ahead): there the floor may be on_steps.min_height_m higher, and
    on_steps.climb_per_m more for each metre past the step (the steps' nosings rise at the
    flight's slope from its first riser, not from the chair's front)."""
    # the floor's own straight rise taken off first, with a step read ahead too: at the zebra's
    # curb cut foot the 3D camera read the cut's sides as a curb, and before the step the rising
    # road still stood up (Gazebo, 9 Dec); a riser is no straight rise, so stairs are not levelled
    pts = level_front(pts, fp, st)
    if step_x is None or not len(pts):
        return sr.solid(pts, fp, st)
    near = pts[:, 0] < step_x - BEFORE_M
    far = pts[~near]
    x, z = far[:, 0], far[:, 2]
    floor = on_steps.min_height_m + on_steps.climb_per_m * np.maximum(x - step_x, 0.0)
    keep = (z > floor) & (z < on_steps.top_m)
    y = far[:, 1]
    for x0, x1, y0, y1, z0, z1 in on_steps.self_boxes:  # the robot's own parts, as sr.solid()
        keep &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1))
    xy = far[keep, :2]
    xy = xy[sr.gap(xy, fp) > 0.0]
    return np.concatenate([sr.solid(pts[near], fp, st), xy])


WHEELS_M = 0.40  # the wheels' contact ahead of the base origin, either way (Fronts.ground_wheels)
FLOOR_BIN_M = 0.1  # level_front(): the floor across the path, bin by bin out from the wheels
FLOOR_SHARE = 20.0  # the percentile of a bin's heights that is its floor
FLOOR_MIN_POINTS = 6
RAMP_PAST_M = 0.6  # a rise is taken for floor only if it goes on this far past the front
RAMP_MIN_SLOPE = 0.04  # and rises at least this much a metre (less is level floor, as before)
RAMP_FIT_M = 0.02  # with no bin's floor further than this from one straight slope (1 cm noise)
RAMP_MIN_BINS = 6  # of bins seen


def level_front(pts: np.ndarray, fp: sr.Footprint, st: sr.Settings) -> np.ndarray:
    """Ground-frame points with the floor's own rise ahead of the wheels taken off where it is a
    slope's, not a thing's: surround.solid() lets the floor rise only past the body's front, and
    from the chassis's own ground there. On the wheels only.

    The floor across the path rising along one straight slope from about the wheels is what the
    chassis sees at a ramp up's foot (the entrance ramp: 0.03 m up at the front, "something in the
    path" 0.2 m on) and at a slope down's foot, still pitched on it, the level floor ahead (the
    zebra's curb cut: 0.07 m at the footrest, "something in the path" at 0 m; Gazebo, 9 Dec, both
    held the chair for good). The floor in each bin (a low percentile across the path) is taken
    for a slope only where every bin's lies within RAMP_FIT_M of one straight rise of
    RAMP_MIN_SLOPE to climb_per_m, level before a hinge between the wheels and the front, on to
    RAMP_PAST_M past the front; then each bin is lowered by its own floor,
    none past the bins read. A board across the path, or a board and a box behind it, does not
    rise on along one slope, and is left as it was (review of #415)."""
    if not len(pts) or fp.front_m - WHEELS_M > 0.6:  # stair mode's footprint: as it was
        return pts
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    band = np.abs(y) <= fp.half_m + st.side_m
    bins = []  # (lo, the floor there)
    lo = WHEELS_M
    while lo < fp.front_m + RAMP_PAST_M - 1e-9:
        sel = band & (x >= lo) & (x < lo + FLOOR_BIN_M)
        if np.count_nonzero(sel) >= FLOOR_MIN_POINTS:
            bins.append((lo, float(np.percentile(z[sel], FLOOR_SHARE))))
        lo += FLOOR_BIN_M
    past = [b for b in bins if b[0] >= fp.front_m]
    if len(bins) < RAMP_MIN_BINS or len(past) < 3 or past[-1][0] < fp.front_m + RAMP_PAST_M - 0.2:
        return pts
    xs = np.array([b + FLOOR_BIN_M / 2 for b, _f in bins])
    fs = np.array([f for _b, f in bins])
    if np.any(np.diff(fs) < -0.01):  # a floor that falls back is no slope up
        return pts
    # one straight rise from a hinge x0 between the wheels and the front (level before it): the
    # chassis at a slope's foot, or a ramp up that begins at or a little past the wheels
    best = None
    for x0 in np.arange(WHEELS_M - 0.3, fp.front_m + 0.051, 0.05):
        d = np.maximum(xs - x0, 0.0)
        if np.dot(d, d) < 1e-9:
            continue
        slope = float(np.dot(d, fs) / np.dot(d, d))
        miss = float(np.max(np.abs(fs - slope * d)))
        if best is None or miss < best[0]:
            best = (miss, slope, x0)
    if best is None or best[0] > RAMP_FIT_M or not RAMP_MIN_SLOPE <= best[1] <= st.climb_per_m:
        return pts
    _miss, slope, x0 = best
    xs = np.maximum(xs - x0, 0.0)
    out = np.array(pts, dtype=float, copy=True)
    for (b, f), d in zip(bins, xs, strict=True):
        here = (x >= b) & (x < b + FLOOR_BIN_M)
        out[here, 2] -= max(0.0, min(f, slope * d))
    return out


DROP_M = 0.12  # the floor this much lower than the chair's own ground (and the slope below): a drop
DROP_SLOPE = 0.12  # per metre out from the wheels: a 1:12 ramp down is not a drop
DROP_REACH_M = 1.5  # drops further out than this from the wheels are left to the core


def contact(arm: float, reversed_: bool, half_m: float = 0.371) -> sr.Footprint:
    """Where the chair stands on the ground (wheels, or the tracks in stair mode), in the travel
    frame: the footprint a drop must stay clear of."""
    f = Fronts()
    front = f.at(arm, reversed_, body=False)
    back = f.at(arm, not reversed_, body=False)
    half = half_m if arm < 0.5 else 0.2  # the tracks run 0.18 m each side of the middle
    return sr.Footprint(front, back, half)


def drops(pts: np.ndarray, fp: sr.Footprint) -> np.ndarray:
    """The (N, 2) ground-plane points where the floor near the chair falls away: lower than the
    chair's own ground by DROP_M and the slope, within DROP_REACH_M of where it stands. In
    Gazebo (stairs.sdf, 5 Dec) the chair, turning round on the 1.4 m wide landing, drifted 0.4 m
    sideways and towards the top step on its skid-steered wheels and fell off the landing: the
    gate held a turn only for things that stand up, not for an edge."""
    if not len(pts):
        return np.zeros((0, 2))
    xy = pts[:, :2]
    out = sr.gap(xy, fp)
    low = pts[:, 2] < -(DROP_M + DROP_SLOPE * out)
    return xy[low & (out <= DROP_REACH_M)]


SLIT_M = 0.04  # a hole open no further than this along the way, level floor both sides: crossable
SLIT_FLOOR_M = 0.01  # level floor: within this of the chair's own ground
SLIT_FLOOR_NEAR_M = 0.08  # the level floor before and after the hole, within this of its point
SLIT_AROUND_M = 0.15  # how far round a hole's point the rest of the hole is looked for
SLIT_BAND_M = 0.05  # across the way, how far beside a hole's point the floor may be
CELL_M = 0.01


FLOOR_KEEP_M = 1.5  # level floor seen lately is kept this near the chair, for slit()


def kept_floor(kept: np.ndarray, then: tuple | None, now: tuple | None, pts: np.ndarray):
    """The level floor seen lately, in the chair's ground frame now, one point per CELL_M cell
    within FLOOR_KEEP_M: the floor kept at odometry pose then (x, y, yaw), moved to the pose now,
    with the level floor in pts. Just before a slit straight ahead no camera sees the floor once
    the front low camera is over it (0.72 to 0.74 m ahead of the middle): it was seen on the
    way there. Without both poses, only the floor seen now."""
    xy = pts[np.abs(pts[:, 2]) <= SLIT_FLOOR_M, :2]
    if then is not None and now is not None and len(kept):
        (x0, y0, a0), (x1, y1, a1) = then, now
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        wx, wy = x0 + c0 * kept[:, 0] - s0 * kept[:, 1], y0 + s0 * kept[:, 0] + c0 * kept[:, 1]
        dx, dy = wx - x1, wy - y1
        xy = np.concatenate([xy, np.stack([c1 * dx + s1 * dy, -s1 * dx + c1 * dy], axis=1)])
    xy = xy[np.hypot(xy[:, 0], xy[:, 1]) <= FLOOR_KEEP_M]
    k = np.unique((np.floor(xy / CELL_M).astype(np.int64) + 1000) @ np.array([4096, 1]))
    return (np.stack([k // 4096, k % 4096], axis=1) - 1000 + 0.5) * CELL_M


def slit(pts: np.ndarray, origins: np.ndarray, floor: np.ndarray | None = None) -> np.ndarray:
    """Which ground-frame points (a mask) look down a hole the wheels cross, such as a lift's
    2 cm running clearance between the landing and the cabin. In Gazebo (9 Dec, g7) the all-round
    view read that clearance as a drop and the gate held the chair in the lift's doorway.

    Each point lower than DROP_M has its ray from its own camera (origins, one per point) cast
    back to the floor plane: the ray crosses it where the hole is open. The hole is crossable
    there when every low point's crossing within SLIT_AROUND_M lies within SLIT_M of it along the
    way (x), and level floor (SLIT_FLOOR_M) lies both before and after it along the way, within
    SLIT_FLOOR_NEAR_M, and within SLIT_BAND_M across. A hole longer along the way has points
    further apart than SLIT_M, so its ends stay drops: a 10 cm gap, a kerb, a stair edge, or a
    slot along the way. floor: level floor seen before (kept_floor), with the level floor in pts."""
    keep = np.zeros(len(pts), dtype=bool)
    low = (pts[:, 2] < -DROP_M) & (origins[:, 2] > 0.0) if len(pts) else keep
    low &= np.isfinite(pts).all(axis=1) if len(pts) else keep  # a NaN or inf point: no slit
    if not low.any():
        return keep
    p, c = pts[low], origins[low]
    q = c[:, :2] + (c[:, 2] / (c[:, 2] - p[:, 2]))[:, None] * (p[:, :2] - c[:, :2])
    level = pts[np.abs(pts[:, 2]) <= SLIT_FLOOR_M, :2]
    floor = level if floor is None else np.concatenate([level, floor])
    lo = q.min(axis=0) - SLIT_AROUND_M - 2 * CELL_M
    shape = np.ceil((q.max(axis=0) + SLIT_AROUND_M + 2 * CELL_M - lo) / CELL_M).astype(int)

    def table(xy: np.ndarray) -> np.ndarray:  # summed-area table of the points per cell
        ij = np.floor((xy - lo) / CELL_M).astype(int)
        ij = ij[np.all((ij >= 0) & (ij < shape), axis=1)]
        g = np.zeros(shape + 1, dtype=int)
        np.add.at(g, (ij[:, 0] + 1, ij[:, 1] + 1), 1)
        return g.cumsum(axis=0).cumsum(axis=1)

    def count(t, i0, i1, j0, j1):  # points in cells i0..i1, j0..j1 (inclusive)
        i0, i1 = np.clip(i0, 0, shape[0] - 1), np.clip(i1, 0, shape[0] - 1)
        j0, j1 = np.clip(j0, 0, shape[1] - 1), np.clip(j1, 0, shape[1] - 1)
        return t[i1 + 1, j1 + 1] - t[i0, j1 + 1] - t[i1 + 1, j0] + t[i0, j0]

    holes, ground = table(q), table(floor)
    i, j = np.floor((q - lo) / CELL_M).astype(int).T
    n, b, r = (round(v / CELL_M) for v in (SLIT_M, SLIT_BAND_M, SLIT_AROUND_M))
    before, after = np.full(len(q), n + 1), np.full(len(q), n + 1)
    for d in range(n, 0, -1):  # the nearest level floor each side along the way, in cells
        before = np.where(count(ground, i - d, i - d, j - b, j + b) > 0, d, before)
        after = np.where(count(ground, i + d, i + d, j - b, j + b) > 0, d, after)
    opening = before + after <= n
    inside = count(holes, i - before, i + after, j - r, j + r)
    around = count(holes, i - r, i + r, j - r, j + r)
    keep[np.flatnonzero(low)] = opening & (around == inside)
    return keep


TURN_HYST_M = 0.03  # a move held goes again only with this much more room than margin_m


def still_held(held: float, speed: float, views: list, turning: bool) -> bool:
    """Whether a move stays held: held is the way (+1, -1, 0 none) the gate held it last, speed
    the move asked now (a turn, or a forward speed, in the views' frame). That way stays held
    until every view (points or None when not fresh, footprint, settings) is fresh and the
    move's arc keeps margin_m plus TURN_HYST_M from what is in it. Gazebo, campus5, 9 Dec (g9):
    at flight A's top the gate held the turn round on one tick and let it through on the next,
    with no fresh view to hold it; the chair crept round to 5 cm off the stairwell's wall."""
    if not speed or math.copysign(1.0, speed) != held:
        return False
    fwd, turn = (0.0, speed) if turning else (speed, 0.0)
    for xy, fp, st in views:
        wider = replace(st, margin_m=st.margin_m + TURN_HYST_M)
        if xy is None or sr.comes_near(xy, fp, fwd, turn, wider):
            return True
    return False


def gate_hold(fwd: float, turn: float, views: list, edge_forward: bool, held: tuple, way: float):
    """The SAHARA gate's hold of the flight's plan (fwd, turn, in the travel frame): (fwd, turn,
    why, held). views: [(solid points, footprint, settings), (edges, the wheels' or tracks'
    footprint, settings)], points None when not fresh, in the travel frame. edge_forward: an
    edge holds the forward speed too (sahara_flight.Flight.edge_holds_forward). held: (forward
    way in the chair's frame, turn way) held last; way: -1 while the travel frame is turned round.

    What would touch something or go over an edge is taken out (surround.hold), and a move held
    one way stays held that way while a view is stale (still_held): the turn, and the forward
    speed, which a back-off held at a wall otherwise took through the stale ticks (review of
    #521)."""
    plan_fwd, plan_turn = fwd, turn
    why = ""
    (xy, fp, st), (low, contact, sst) = views
    if xy is not None:
        fwd, turn, why = sr.hold(xy, fp, fwd, turn, st)
    if low is not None:
        # an edge beside or behind: no move that brings the wheels or the tracks nearer it
        f2, t2, why2 = sr.hold(low, contact, fwd, turn, sst)
        if not edge_forward:
            f2 = fwd
        if (f2, t2) != (fwd, turn):
            fwd, turn, why = f2, t2, why or why2.replace("touch something", "go over an edge")
    held_fwd, held_turn = held
    ahead = views if edge_forward else views[:1]  # going down a flight: over its edge on purpose
    if still_held(held_fwd * way, fwd, ahead, turning=False):
        fwd, why = 0.0, why or sr.HELD_FORWARD
    elif fwd and math.copysign(1.0, fwd) * way == held_fwd:
        held_fwd = 0.0
    if still_held(held_turn, turn, views, turning=True):
        turn, why = 0.0, why or sr.HELD_TURN
    elif turn and math.copysign(1.0, turn) == held_turn:
        held_turn = 0.0
    if plan_fwd and not fwd and why:
        held_fwd = math.copysign(1.0, plan_fwd) * way
    if plan_turn and not turn and why.startswith("turn held"):
        held_turn = math.copysign(1.0, plan_turn)
    return fwd, turn, why, (held_fwd, held_turn)


def turn_clears(views: list) -> tuple[bool, bool]:
    """(left, right): whether turning half round that way on the spot keeps the footprint
    margin_m from what each view (points, footprint, settings) has; False without a view."""
    out = []
    for side in (1.0, -1.0):
        ok = True
        for xy, fp, st in views:
            half = replace(st, horizon_s=math.pi, step_s=0.05)
            ok &= xy is not None and not sr.comes_near(xy, fp, 0.0, side, half)
        out.append(ok)
    return out[0], out[1]


TURN_SPARE_M = 0.3  # room kept for a skid-steered turn on the spot drifting sideways


def turn_way(views: list) -> tuple[bool, bool]:
    """turn_clears, and when both ways clear, the way that still clears with TURN_SPARE_M more
    margin, if only one does. A skid-steered turn drifts (0.4 m in Gazebo, 5 Dec): at campus5's
    flight B foot the gate kept turning the way of its last turn, drifted to the stairwell's
    east wall and was held there for minutes, while the other way cleared (10 Dec)."""
    clears = turn_clears(views)
    if clears == (True, True):
        roomy = turn_clears(
            [(xy, fp, replace(st, margin_m=st.margin_m + TURN_SPARE_M)) for xy, fp, st in views]
        )
        if roomy[0] != roomy[1]:
            return roomy
    return clears


CONFIRM_M = 1.0  # a 3D report this near the detector's distance is the same thing


def detector_confirmed(label: str, distance_m: float, seen: list[tuple[float, str]]) -> bool:
    """Whether a report of the RGB object detector goes on to the core: glass always (the 3D
    cameras and the lidar see through it); anything else only where a 3D sensor (the 3D camera
    the chair travels towards, the all-round view) reports something in the path within CONFIRM_M
    of it. seen: their fresh (distance, label) reports. In Gazebo (campus5, 5 Dec) the detector
    took the corridor's plain floor for a bed 0.7 m ahead, and the chair stopped 8 times in 25 s
    with nothing in its lane; what the detector finds, a person, the 3D sensors find too: it names
    it."""
    if label == "glass":
        return True
    if not math.isfinite(distance_m):
        return False
    return any(
        math.isfinite(d)
        and abs(d - distance_m) <= CONFIRM_M
        and lab not in (sr.BESIDE, sr.NARROW_PASSAGE)
        for d, lab in seen
    )


DETECTOR_SEEN_S = 0.5  # a 3D report this recent bears a detector report out
ARM_TILTED = 0.05  # this far into stair mode the front camera leans back off the wheels' posture


def detector_passes(
    reversed_: bool, now: float, label: str, distance_m: float, seen: dict, arm: float = 0.0
) -> bool:
    """Whether the gate passes an object detector report on to the core: only while the chair
    goes forwards (the detector is on the front camera), on its wheels (arm, 0 to 1, how far into
    stair mode: leaning back, the camera looks at the walls and ceiling, and the detector's
    distances, from the wheels' posture, are wrong; at the top of campus5's flight B it saw
    "glass" 1.3 m ahead and the core stopped the descent, Gazebo, 9 Dec), and then as
    detector_confirmed() with the 3D reports (seen: name -> (time, distance, label)) of the last
    DETECTOR_SEEN_S."""
    if reversed_ or arm > ARM_TILTED:
        return False
    fresh = [(d, lab) for at, d, lab in seen.values() if 0.0 <= now - at <= DETECTOR_SEEN_S]
    return detector_confirmed(label, distance_m, fresh)


def surround_way(
    pts: np.ndarray, fp: sr.Footprint, asked_x: float, behind: bool
) -> tuple[bool, np.ndarray, sr.Footprint]:
    """(behind, points, footprint) of the all-round (SURROUND) report: for the way the core looks,
    which is the way the chair is asked to go (two_way.way on /sahara/asked's forward speed
    asked_x, in the chair's frame; behind kept while it stands), with the chair's-frame points and
    footprint turned half round when that way is behind. Sent always as ahead, the report went to
    the core's memory of the way ahead while the chair reversed: a stop taken there never let go,
    and what only the all-round view saw behind did not stop it (review of #392)."""
    behind = way(asked_x, behind)
    if behind:
        return True, flip(pts), sr.Footprint(fp.rear_m, fp.front_m, fp.half_m)
    return False, pts, fp


def stair_rear_pick(seen: dict, now: float, max_age_s: float):
    """The Stair-mode rear sensors' report for the core: the nearest of their fresh ones (seen:
    name -> (time, report)) that is in the path, else the nearest passing one, so that one sensor
    does not take the other's place; None when none is fresh. The core only slows for a passing
    label (PASSING: a narrow passage, something close beside) and stops for any other, so the
    lidar's narrow passage at 0.30 m, taken as the nearer, hid the camera's obstacle in the path
    at 0.35 m, and the core slowed for it instead of stopping (#465)."""
    fresh = [r for at, r in seen.values() if 0.0 <= now - at <= max_age_s]
    in_path = [r for r in fresh if r.label not in PASSING]
    return min(in_path or fresh, key=lambda r: r.distance_m) if fresh else None


def walker_check(asked: tuple[float, float]) -> tuple[float, float] | None:
    """The motion the walkers are checked against (surround.meeting): the motion the driver asks
    for, not the one last sent; None when the driver asks the chair to stand. Checked against
    the last command sent, a standing chair was stopped over and over while it stood, for people
    walking by on the corridor's other side (Gazebo, campus5, 5 Dec): a stop changes nothing for
    a chair that is not asked to move, and one asked to move is checked for that move."""
    fwd, turn = asked
    if abs(fwd) < 1e-3 and abs(turn) < 1e-3:
        return None
    return fwd, turn


def turn_meets_walker(
    walkers: list, pose: tuple[float, float, float], fp: sr.Footprint, turn: float, st: sr.Settings
) -> bool:
    """Whether turning on the spot (the turn asked) swings the chair into a walker's way. The
    core's stop holds the chair's forward speed, not its turn: in Gazebo (campus5, floor 2
    corridor, 5 Dec) the chair, stopped, turned its front corner into the walkers' lane and a
    person walking along it met the corner. Such a turn is held, for a walker that comes into the
    swept footprint within TURN_HORIZON_S only: followed 4 s on, a turn on the spot met some
    walker or other most of the time (b14n, campus5, 5 Dec: "turn held: a person coming" twice
    with nobody near), and a turn of 1 s swings a corner no more than 0.3 m."""
    ts = sr.TrackSettings(horizon_s=TURN_HORIZON_S)
    return bool(turn) and sr.meeting(walkers, pose, fp, 0.0, turn, st, ts) == 0.0


TURN_HORIZON_S = 1.0


def nearest_m(edges: np.ndarray) -> float:
    """How far the nearest edge point (drops(), in the chair's frame) is from the chair's middle;
    inf when there is none within DROP_REACH_M of the wheels."""
    return float(np.hypot(edges[:, 0], edges[:, 1]).min()) if len(edges) else math.inf


def room(edges: np.ndarray, fp: sr.Footprint) -> tuple[float, float]:
    """(ahead, behind): how far the nearest edge point (drops()) is from the wheels or tracks
    (fp, contact()), straight ahead and straight behind within their width; DROP_REACH_M when
    there is none that way."""
    ahead = behind = DROP_REACH_M
    if len(edges):
        x, y = edges[:, 0], edges[:, 1]
        inline = np.abs(y) <= fp.half_m
        front = x[inline & (x > fp.front_m)] - fp.front_m
        back = -x[inline & (x < -fp.rear_m)] - fp.rear_m
        ahead = min(ahead, float(front.min())) if len(front) else ahead
        behind = min(behind, float(back.min())) if len(back) else behind
    return ahead, behind


def stair_rear_gap(
    distance_m: float,
    sensor_xz: tuple[float, float],
    lean_rad: float,
    origin_m: float,
    body_rear_m: float,
) -> float:
    """A distance a Stair-mode rear sensor (mounted at sensor_xz on the chassis) measured behind
    the chair, as the gap from the chair's end: what the core takes from Source.STAIR_REAR. In
    Stair mode on level ground (the chassis back lean_rad, its origin origin_m above the ground)
    the sensor is -x of posture() behind base_link and the chair's body reaches body_rear_m."""
    x, z = sensor_xz
    behind = -float(posture(np.array([[x, 0.0, z]]), -lean_rad, origin_m)[0, 0])
    return max(0.0, distance_m - (body_rear_m - behind))
