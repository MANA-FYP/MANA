"""What blocks the path, from the 3D camera: walls, objects, overhangs and narrow openings.

depth.py reads the ground along the middle of the path. A rise taller than a stair riser it leaves
to the obstacle sensors, and the 3D camera did not report those, so a wall or a low box seen only by
the depth camera never stopped the device. This module reads that from the same depth image. Pure
numpy.

How it works:
1. Every valid pixel becomes a point in a level frame: how far ahead, how far to the left, and how
   high above the ground under the device.
2. Only the corridor the device sweeps counts: its width plus a margin each side, from the floor up
   to the clearance height (2.03 m by default: the ADA headroom over a walkway).
3. The points are put in bins by distance ahead and in cells across the corridor. The floor in
   each bin is a low percentile of its heights, so it follows ramps and steps. It may rise at most
   a riser above the floor nearer in, so something hanging above the floor (a table top, a shelf)
   never becomes the floor.
4. A cell is occupied when enough of its points stand above that floor by more than the depth
   noise there. Stereo depth error grows with the square of the distance, so that height does too:
   about 3 cm out to 1.7 m, 4 cm at 2 m and 9 cm at 3 m.
5. A bin raised by no more than a riser across the path, from one side of the corridor to the
   other (most of its cells, and the outermost ones on both sides), is a step: depth.py reads it as
   a curb or stairs, and it is not an obstacle. Any other occupied cell blocks the path, so a low
   box in the middle of the path is an obstacle however wide it is.

The nearest blocked bin is the obstacle, labelled:
- "wall": every cell across the corridor is blocked
- "narrow opening": blocked on both sides with a gap between narrower than the corridor (a door or
  a gap the device does not fit through)
- "overhang": nothing blocked below 0.685 m, the lowest edge a long cane may not find (ADA); a
  table top or a shelf, under which the floor looks clear
- "obstacle": anything else

What it cannot see: glass, which depth mostly sees through (see docs/coverage.md); a cable thinner
than the depth noise; and anything above the camera's field of view. The planned mount (1.0 m up,
tilted 0.6 rad down) sees nothing higher than itself, so a head-height overhang needs a camera
tilted less or a sensor looking up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from mana_perception.depth import Camera, tilted

NAN = math.nan


@dataclass(frozen=True)
class Settings:
    device_width_m: float = 0.7  # a manual wheelchair is about 0.65 m; ADA doors give 0.815 m
    margin_m: float = 0.05  # clearance each side of the device
    # the clearance each side of a corridor a move to the side must free (lanes' shifts), when
    # more than margin_m: going round a person on that advice, the megabot passed them with 2 cm
    # to spare (Gazebo, AWS warehouse, 4 Dec)
    pass_margin_m: float = 0.0
    clearance_m: float = 2.03  # headroom: nothing higher than this above the floor counts (ADA)
    min_range_m: float = 0.3
    max_range_m: float = 3.0
    body_m: float = 0.0  # the device's own front, ahead of the camera: nearer is the device itself
    # (footrests, the tracks, the user's feet); on the simulated chair the tracks reach 0.75 m
    max_climb: float = 1.0  # steepest ground the floor may follow, rise per metre (45 degrees)
    bin_m: float = 0.1  # along the path
    cell_m: float = 0.1  # across the corridor
    min_points: int = 4  # a cell with fewer points is not seen
    occupied_share: float = 0.15  # of a cell's points above the floor, to block it
    min_height_m: float = 0.03  # the lowest object reported, near
    noise_per_m2: float = 0.01  # and the noise floor growing with distance squared
    floor_share: float = 0.2  # the floor is this percentile of a bin's heights
    riser_max_m: float = 0.25  # as depth.py: a rise up to this across the path is a step
    step_share: float = 0.75  # of the cells seen, blocked by no more than a riser: a step (noise
    # far off leaves a few cells of a riser unblocked)
    edge_check_m: float = 2.0  # nearer than this, a step must raise both edges of the corridor
    spill_m: float = 0.06  # a riser's depth noise reaches this far into the bin before it
    angled_bins: int = 2  # a riser met at an angle may take this many more bins to cross the
    # path: 0.9 m wide at 12 degrees off the stairs' axis
    overhang_min_m: float = 0.685  # an object whose lowest edge is above this is an overhang
    drop_m: float = 0.15  # way(): floor this far below the device's own is a drop beside it
    # pitched nose down this much, the chair is on a flight down: steeper than any ramp it drives
    # (the ramp limit is 0.29 rad), so a low object on a slope is still an obstacle
    flight_pitch_rad: float = 0.35


DEFAULTS = Settings()


@dataclass(frozen=True)
class Obstacle:
    distance_m: float  # ahead, to the nearest blocked bin
    label: str
    height_m: float  # top of what blocks the path, above the floor
    bearing_rad: float = 0.0  # angle from straight ahead to its middle, positive to the left
    opening_m: float = NAN  # free width of a narrow opening


def median3(depth: np.ndarray) -> np.ndarray:
    """Each pixel's depth as the median of its 3 x 3 neighbours that have a reading (NaN with
    none). Single noisy pixels would otherwise stand above the floor; an edge survives, as more
    than half of a pixel's neighbours are on its own side of it."""
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    pad = np.pad(z, 1, constant_values=np.nan)
    rows, cols = z.shape
    # np.nanmedian over the 9 neighbours, to the last bit, about 5 times faster: sorted, the NaNs
    # last, the mean of the two middle readings (the same one twice for an odd count)
    stack = np.sort(
        np.stack([pad[i : i + rows, j : j + cols] for i in range(3) for j in range(3)]), 0
    )
    k = 9 - np.isnan(stack).sum(axis=0)
    lo = np.take_along_axis(stack, ((k - 1) // 2)[None], 0)[0]
    hi = np.take_along_axis(stack, (k // 2)[None], 0)[0]
    return np.where(k > 0, (lo + hi) / 2.0, np.nan)


def points(
    depth: np.ndarray,
    cam: Camera,
    mount: Camera | None = None,
    roll_rad: float = 0.0,
    smooth: bool = True,
):
    """Ahead, left and height above the ground of every valid pixel (REP 103: left is positive),
    and how far ahead each is along the device itself, with the camera as mounted: when the device
    pitches nose up, its own parts below the camera swing forward in the level frame. roll_rad is
    the device's own roll (REP 103: left side up is positive): on the stairs the tracks sit a
    little unevenly, and 2 degrees made the level floor at the top rise 4 cm across the path, an
    obstacle. smooth=False skips the 3 x 3 median, which wipes out a cable one or two pixels
    thick (floor_hazard.py)."""
    z = median3(depth) if smooth else np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    rows, cols = z.shape
    yn = (np.arange(rows)[:, None] - cam.cy) / cam.fy
    xn = (np.arange(cols)[None, :] - cam.cx) / cam.fx
    ok = np.isfinite(z) & (z > 0)
    pitch = (mount or cam).pitch_rad
    if roll_rad:  # the device rolls under the camera's mounting tilt, then pitches (Z-Y-X)
        c, s = math.cos(pitch), math.sin(pitch)
        ahead, left, up = z * (c - yn * s), -z * xn, -z * (yn * c + s)
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        left, up = left * cr - up * sr, left * sr + up * cr
        tilt = cam.pitch_rad - pitch  # the device's own pitch
        ct, st_ = math.cos(tilt), math.sin(tilt)
        ahead, up = ahead * ct + up * st_, up * ct - ahead * st_
        height = cam.height_m + up
    else:
        c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
        ahead = z * (c - yn * s)
        left = np.broadcast_to(-z * xn, z.shape)
        height = cam.height_m - z * (yn * c + s)
    own = z * (math.cos(pitch) - yn * math.sin(pitch))
    return ahead[ok], np.broadcast_to(left, z.shape)[ok], height[ok], own[ok]


def way_points(
    depth: np.ndarray, cam: Camera, chair_pitch_rad=0.0, chair_roll_rad=0.0, smooth=True
):
    """points() for find and way, with the device's own pitch and roll."""
    seen_by = tilted(cam, chair_pitch_rad) if chair_pitch_rad else cam
    return points(depth, seen_by, cam, chair_roll_rad, smooth)


def way(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    chair_roll_rad: float = 0.0,
    open_m: float = 2.5,
) -> tuple[float, float, float]:
    """How far the way is free to the left, ahead and to the right: three corridors as wide as the
    device, side by side. Each is the distance to the nearest thing blocking it, inf when nothing
    does out to open_m from the device's front (body_m ahead of the camera, as messages.WAY_OPEN_M
    counts it), or NaN when nothing blocks it but less than half of its floor patches out there have
    a reading, or less than half of those in its far half (beside the device, near, is out of the
    camera's view, and a lower floor that gives no return looks the same as no floor: a side not
    seen is not called open, #254 review). A corridor whose floor drops drop_m or more below the
    device's (a platform edge, a stairwell beside the path) is blocked where the lower floor is
    seen: never called open. Where an edge hides the ground something blocking a corridor stands on
    (a wall on a lower floor just past a drop), the corridor ends where ground was last seen."""
    w = lanes(depth, cam, settings, chair_pitch_rad, chair_roll_rad, open_m, shifts=False)
    return w.left_m, w.ahead_m, w.right_m


@dataclass(frozen=True)
class Way:
    """way(), and how far to move to each side to pass what is in the way ahead (0: no move up to
    one corridor over frees it; also 0 when the way ahead is clear)."""

    left_m: float
    ahead_m: float
    right_m: float
    left_shift_m: float = 0.0
    right_shift_m: float = 0.0
    # a move looked at, on either side, went into a corridor whose floor was not seen: with no move
    # found, a way round may still be there (floor_hazard.label)
    round_unseen: bool = False


SHIFT_STEP_M = 0.1  # the moves looked at
# up to one and a half corridors over: from a side told and moved towards, the other side can then
# still be found when something steps into the first (Gazebo, 2 Dec)
SHIFT_MAX = 1.5
# lanes: no ground seen for this long just before what blocks a corridor is ground hidden by an
# edge (as depth.Settings.hole_m). Level floor is seen up to the foot of anything standing on it,
# its rows about 0.11 m apart 3 m out (the synthetic camera's 120 rows): 0.25 m cut a wall 3 m out
# short
GAP_M = 0.3


class RouteHeading:
    """The heading the device had when it was first told a side to go round something
    (DriveRequest.steer). While it goes round, the way is read along that heading (lanes yaw_rad):
    read along the device's own heading, turning towards a gap swung the corridors onto the gap's
    far side, and the advice changed side or the way read blocked (Gazebo, 2 Dec). Let go once no
    side is told and the device faces within settle_rad of that heading again, or after max_s of
    going round. Time held by a stop does not count: stopped in front of a 1.2 m gap, turned
    towards it, the route was let go 15 s after the side was told, the corridors read along the
    turned heading put the gap's far side ahead, and a stopped device was told the other side
    (Gazebo, 2 Dec, every stopped gap run)."""

    def __init__(self, settle_rad: float = 0.1, max_s: float = 15.0):
        self.settle_rad, self.max_s = settle_rad, max_s
        self.route: float | None = None
        self.since = self.at = 0.0  # when the route was taken (less the time stopped); last call

    def turned(self, steering: bool, yaw: float | None, now: float, stopped: bool = False) -> float:
        """How far the device has turned from the route now (left positive), 0 with none. stopped:
        a stop holds the device (DriveRequest.stop), since the last call."""
        if yaw is None:
            self.route = None
            return 0.0
        if self.route is None:
            if not steering:
                return 0.0
            self.route, self.since = yaw, now
        elif stopped:
            self.since += now - self.at
        self.at = now
        d = math.atan2(math.sin(yaw - self.route), math.cos(yaw - self.route))
        if (not steering and abs(d) < self.settle_rad) or now - self.since > self.max_s:
            self.route = None
            return 0.0
        return d


def side_reach_m(settings: Settings = DEFAULTS) -> float:
    """How far to the side the furthest corridor lanes() looks at reaches, with the wider of the
    corridor's margin and the pass margin (komail0's review of #371: with the megabot's 0.25 m
    pass margin the points were cut at 1.78 m while its widest corridor reached 1.88 m)."""
    margin = max(settings.margin_m, settings.pass_margin_m)
    return (SHIFT_MAX + 0.5) * (settings.device_width_m + 2.0 * margin)


def lanes(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    chair_roll_rad: float = 0.0,
    open_m: float = 2.5,
    low: tuple[np.ndarray, np.ndarray] | None = None,
    shifts: bool = True,
    yaw_rad: float = 0.0,
    pts: tuple | None = None,
) -> Way:
    """way(), and, when something stands in the corridor ahead within open_m, the move to each side
    that gets round it (shifts). A move counts when the corridor that far over, as wide as the
    device and its margins, is free and its floor seen out to open_m from the front, as an open
    side corridor is: a gap narrower than a corridor never counts, and SHIFT_MAX corridors over is
    the most it looks at. The move is the middle of the free moves, in steps of
    SHIFT_STEP_M, from the least on (the middle of the gap, not a scrape past one side). low: the
    ahead and left of low things on the floor (floor_hazard.hits), which block a corridor too.
    yaw_rad: how far the device has turned (left positive) from the way it is going round
    something (RouteHeading): the corridors are read along that way, from where the device is.
    pts: way_points() of this image with this pitch and roll, when already worked out (find()
    takes the same)."""
    reach = settings.body_m + open_m  # from the camera
    st = replace(settings, max_range_m=max(settings.max_range_m, reach))
    width = st.device_width_m + 2.0 * st.margin_m
    if pts is None:
        pts = way_points(depth, cam, chair_pitch_rad, chair_roll_rad)
    if yaw_rad:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        a, y, h, own = pts
        body = (own < st.body_m) & (np.abs(y) <= st.device_width_m / 2.0 + st.margin_m)
        a, y, h, own = a[~body], y[~body], h[~body], own[~body]  # the device itself, before turning
        pts = (a * c - y * s, a * s + y * c, h, own)
        if low is not None:
            la, ly = low
            low = (la * c - ly * s, la * s + ly * c)
    near_way = np.abs(pts[1]) <= side_reach_m(st) + st.cell_m  # all the corridors hold
    near_way &= (pts[0] >= st.min_range_m) & (pts[0] < st.max_range_m)  # and find() reads
    pts = tuple(p[near_way] for p in pts)
    # in the order of the bins find() reads them in: its stable sort then has nothing to move for
    # each of the up to 29 corridors (the same points in the same order, so the same answer)
    order = np.argsort(np.floor((pts[0] - st.min_range_m) / st.bin_m).astype(int), kind="stable")
    pts = tuple(p[order] for p in pts)
    ahead, left, height = pts[0], pts[1], pts[2]

    def lane(offset: float, s: Settings = st) -> float:
        width = s.device_width_m + 2.0 * s.margin_m
        cells = max(1, math.ceil(width / s.cell_m - 1e-9))
        near = max(s.min_range_m, s.body_m) if offset == 0.0 else s.min_range_m
        bins = max(1, math.ceil((reach - near) / s.bin_m))
        found = find(depth, cam, s, chair_pitch_rad, chair_roll_rad, offset, pts)
        d = math.inf if found is None else found.distance_m
        if low is not None:
            a, y = low
            on = (np.abs(y - offset) <= width / 2.0) & (a >= near) & (a < reach)
            d = min(d, float(a[on].min())) if on.any() else d
        lane = (np.abs(left - offset) <= width / 2.0) & (ahead >= near) & (ahead < reach)
        # the floor drops away in this corridor nearer than anything standing in it: a stairwell
        # or platform edge with a wall or post beyond it is the drop, not the wall (review of
        # #359: the side was kept open towards the drop while something stood further on)
        below = lane & (height < -st.drop_m) & (ahead < d)
        drop = float(np.percentile(ahead[below], 5)) if below.sum() >= st.min_points * cells else d
        if drop < d:
            # the edge hides the lower floor just past it, so that floor is first seen further on
            # (2.43 m for an edge at 1.2 m, nothing past it): where the level floor seen before it
            # ends two bins or more short of it, that is the edge. Not a drop running beside the
            # path, whose level floor goes on beside the lower one, nor with too little level
            # floor seen to tell
            level = lane & (np.abs(height) <= st.drop_m) & (ahead < drop)
            if np.count_nonzero(level) >= st.min_points * cells:
                edge = _pct(ahead[level], 99)  # as the ground last seen before a wall, below
                drop = edge if drop - edge >= 2.0 * st.bin_m else drop
        if d < math.inf:  # blocked: what stands there hides the floor behind it
            # unless an edge nearer in hides the ground it stands on: no ground seen for GAP_M
            # before it, or its foot lower than the ground seen just before it. The corridor then
            # ends where ground was last seen (#441: a drop 1.6 m out with a wall 0.3 m past it
            # read 1.9 m). Ground runs on up to anything standing on it
            seen = lane & (ahead < d - st.bin_m)
            just = seen & (ahead >= d - GAP_M)
            n, m = np.count_nonzero(seen), np.count_nonzero(just)
            hidden = m < 0.01 * n  # its 99th percentile more than GAP_M before it
            if m and not hidden:
                # its face, from a little nearer than d (its 5th percentile, with noise)
                foot = np.abs(left - offset) <= width / 2.0
                foot &= (ahead >= d - st.bin_m / 2.0) & (ahead < d + st.bin_m)
                foot &= height < _pct(height[just], 50) - min_height(d, st)
                hidden = np.count_nonzero(foot) >= st.min_points * cells
            if hidden:
                d = _pct(ahead[seen], 99)
            return min(drop, d)
        if drop < math.inf:
            return drop
        lane &= np.abs(height) <= st.riser_max_m  # floor at about the device's own level
        row = np.minimum(np.floor((ahead[lane] - near) / st.bin_m).astype(int), bins - 1)
        col = np.clip(np.floor((left[lane] - offset + width / 2.0) / st.cell_m), 0, cells - 1)
        patches = np.unique(row * cells + col.astype(int))  # floor patches with a reading
        far = (patches // cells >= bins // 2).sum()  # in the far half of the corridor
        seen = patches.size >= bins * cells / 2.0 and far >= (bins - bins // 2) * cells / 2.0
        return math.inf if seen else NAN

    left_m, ahead_m, right_m = lane(width), lane(0.0), lane(-width)
    if not (shifts and ahead_m < reach):  # NaN too: the way ahead not seen, no move worked out
        return Way(left_m, ahead_m, right_m)
    steps = max(1, round(width / SHIFT_STEP_M))
    step = width / steps

    unseen = []  # moves whose corridor was not seen (NaN): neither free nor blocked

    def moves_with(s: Settings, wide: bool) -> list[float]:
        moves = []
        for side, full in ((1.0, left_m), (-1.0, right_m)):
            free = []
            for m in [i * step for i in range(1, math.floor(SHIFT_MAX * steps + 1e-9) + 1)]:
                d = full if abs(m - width) < 1e-9 and not wide else lane(side * m, s)
                if d == math.inf:
                    free.append(m)
                elif math.isnan(d):
                    unseen.append(side * m)
            least = most = free[0] if free else 0.0
            for m in free[1:]:  # the free moves from the least on, while free one after another
                if m - most > width / steps + 1e-9:
                    break
                most = m
            # the middle of the gap, but no further than one corridor over (or a step past the
            # least move, when that is further): a chair in the middle needs no more
            moves.append(min((least + most) / 2.0, max(width, least + step)) if free else 0.0)
        return moves

    # a move that leaves pass_margin_m each side first; only when neither side has one, a move with
    # the corridor's own margin (a doorway the device fits but not with the pass margin: lined up
    # off its middle, the robot is told the small move into it)
    moves = [0.0, 0.0]
    if st.pass_margin_m > st.margin_m:
        moves = moves_with(replace(st, margin_m=st.pass_margin_m), True)
    if not any(moves):
        moves = moves_with(st, False)
    return Way(left_m, ahead_m, right_m, moves[0], moves[1], bool(unseen))


def _pct(a: np.ndarray, q: float) -> float:
    """np.percentile(a, q) of a 1-D array with no NaN, to the last bit (its linear method), without
    its overhead: find() takes one for each bin, and lanes() runs find() for up to 29 corridors a
    frame, which took the depth node to about 90 ms a frame (Gazebo, lab, 2 Dec)."""
    n = a.size
    v = (n - 1) * (q / 100)
    i = math.floor(v)
    if i >= n - 1:
        return float(a.max())
    lo, hi = np.partition(a, (i, i + 1))[i : i + 2]
    t = v - i
    d = hi - lo
    return float(hi - d * (1 - t) if t >= 0.5 else lo + d * t)


def min_height(distance_m: float, settings: Settings = DEFAULTS) -> float:
    """The lowest object reported at this distance: above the depth noise there."""
    return max(settings.min_height_m, settings.noise_per_m2 * distance_m**2)


# face_m: how far past the corridor on each side it follows a face, how far past the near face a
# point still counts towards it, how close to one straight line the face's strips lie, and how high
# above the ground under the device a point must stand (a ramp rises less over FACE_DEPTH_M)
FACE_SIDE_M, FACE_DEPTH_M, FACE_TOL_M, FACE_MIN_HEIGHT_M = 1.0, 0.5, 0.05, 0.15
# and how high a strip's face must reach: well above a person lying down (0.35 m), a bed (0.6 m)
# or a cabinet or counter (about 1.0 m). A camera that cannot see that high there (SAHARA's, 1.2 m
# up and tilted 0.6 rad down, sees a wall up to 1.2 - 0.127 x at x metres) needs the face to reach
# the top of its view instead: a cabinet 1.0 m high then counts only from 1.2 m off, and keeps
# the full margin nearer
FACE_TOP_M = 1.2


def view_top_m(cam: Camera, distance_m: float) -> float:
    """How high above the ground the top of the camera's view is, distance_m ahead of it."""
    return cam.height_m - distance_m * math.tan(cam.pitch_rad - math.atan(cam.cy / cam.fy))


def face_m(
    pts: tuple, distance_m: float, settings: Settings = DEFAULTS, cam: Camera | None = None
) -> float:
    """How long the straight face is that the near face at distance_m (find's) lies on, across the
    way: a wall, or the wall beside a door frame, rather than a person, a pole or a box. Each cell_m
    strip across, out to FACE_SIDE_M past the corridor on each side, gives its nearest point within
    FACE_DEPTH_M past distance_m, and counts if its face reaches FACE_TOP_M, or with cam the top of
    the camera's view there (view_top_m, within FACE_TOL_M) when that is lower; from the corridor's
    nearest strip, the strips next to one another that one straight line fits within FACE_TOL_M.
    Its width across, in metres, 0 when none. A person's front is curved and under 0.6 m wide; two
    people side by side leave a gap between; a person lying down, a bed or a cabinet is too low."""
    st = settings
    if not math.isfinite(distance_m):
        return 0.0
    ahead, left, height = pts[0], pts[1], pts[2]
    half = st.device_width_m / 2.0 + st.margin_m
    side = half + FACE_SIDE_M
    sel = (np.abs(left) <= side) & (ahead >= distance_m - st.bin_m)
    sel &= (ahead <= distance_m + FACE_DEPTH_M) & (height >= FACE_MIN_HEIGHT_M)
    sel &= height <= st.clearance_m
    a, y, h = ahead[sel], left[sel], height[sel]
    top = FACE_TOP_M if cam is None else min(FACE_TOP_M, view_top_m(cam, distance_m) - FACE_TOL_M)
    strip = ((y + side) / st.cell_m).astype(int)
    n = math.ceil(2 * side / st.cell_m)
    near = np.full(n, NAN)
    for c in np.unique(strip[(strip >= 0) & (strip < n)]):
        here = strip == c
        if np.count_nonzero(here) < st.min_points:
            continue
        d = _pct(a[here], 5)
        on = here & (a <= d + FACE_TOL_M)  # the face: its points near the strip's nearest
        if float(np.max(h[on])) >= top:
            near[c] = d
    centre = -side + (np.arange(n) + 0.5) * st.cell_m
    inside = np.isfinite(near) & (np.abs(centre) <= half + st.cell_m / 2.0)
    if not inside.any():
        return 0.0
    lo = hi = int(np.flatnonzero(inside)[np.argmin(near[inside])])

    def straight(i: int, j: int) -> bool:
        if j - i < 2:
            return True
        y, d = centre[i : j + 1], near[i : j + 1]
        k, b = np.polyfit(y, d, 1)
        return float(np.max(np.abs(d - (k * y + b)))) <= FACE_TOL_M

    grown = True
    while grown:
        grown = False
        if lo > 0 and math.isfinite(near[lo - 1]) and straight(lo - 1, hi):
            lo, grown = lo - 1, True
        if hi < n - 1 and math.isfinite(near[hi + 1]) and straight(lo, hi + 1):
            hi, grown = hi + 1, True
    # across, from the first to the last point of the face (the strips are only cell_m wide)
    on = (strip >= lo) & (strip <= hi)
    on &= a <= near[np.clip(strip, 0, n - 1)] + FACE_TOL_M
    return float(np.max(y[on]) - np.min(y[on])) if on.any() else 0.0


# clear_m: the planes across the way it looks at, this far apart, the strips across the device's
# width each must be seen through at every plane, and how far past the device's front it looks:
# the core lets a held face go with the width seen clear 0.5 m past it (decision.BLIND_CLEAR_M),
# and holds a face up to obstacle_stop_m and release_m off (0.9 m on SAHARA). At 1.0 m, a face
# lost 0.65 to 0.9 m off held the chair until it backed off (review of #398)
CLEAR_STEP_M, CLEAR_STRIP_M, CLEAR_REACH_M = 0.05, 0.05, 1.5
CLEAR_RAYS = 8000  # the most rays it follows: every so many when there are more


def clear_m(pts: tuple, settings: Settings = DEFAULTS) -> float:
    """How far ahead of the camera the device's whole swept width (device_width_m, no margins) is
    seen clear, from its front (body_m) out to CLEAR_REACH_M past it. At each plane across the way,
    CLEAR_STEP_M apart, every CLEAR_STRIP_M strip of the width needs min_points rays that cross the
    plane in it and go on past it, and nothing may stand in the width (above min_height, below
    clearance_m) up to there. A strip no ray goes through (out of view, hidden behind something, or
    no reading: a door leaf too close to read) is not clear. The distance to the first plane that
    is not, from the camera: body_m when the first is not. Unlike depth.Reading.seen_to_m, the
    median of a strip down the middle, ground seen through a gap narrower than the device does not
    count (review of #398: a lift door open 0.5 to 0.7 m read as level ground to 3 m)."""
    st = settings
    ahead, left, height = pts[0], pts[1], pts[2]
    half, front = st.device_width_m / 2.0, st.body_m
    if front <= 0.0:
        return 0.0  # the planes would start at the camera: nothing can be seen through there
    noise = np.maximum(st.min_height_m, st.noise_per_m2 * ahead**2)
    stand = (np.abs(left) <= half) & (ahead >= front) & (height > noise)
    stand &= height <= st.clearance_m
    block = float(ahead[stand].min()) if stand.any() else math.inf
    rays = (ahead > front) & (np.abs(left) * front <= half * ahead)  # may cross the width
    stride = max(1, int(np.count_nonzero(rays)) // CLEAR_RAYS)  # every so many, for the time
    ahead, slope = ahead[rays][::stride], (left[rays] / ahead[rays])[::stride]
    n = math.ceil(2.0 * half / CLEAR_STRIP_M - 1e-9)
    planes = front + CLEAR_STEP_M * np.arange(math.ceil(CLEAR_REACH_M / CLEAR_STEP_M - 1e-9))
    planes = planes[planes < block]
    y = planes[:, None] * slope[None, :]  # where each ray crosses each plane
    on = (ahead[None, :] > planes[:, None] + CLEAR_STEP_M) & (np.abs(y) <= half)  # and goes on
    strip = np.minimum(np.floor((y + half) / CLEAR_STRIP_M).astype(int), n - 1)
    cell = (np.arange(planes.size)[:, None] * n + strip)[on]
    seen = np.bincount(cell, minlength=planes.size * n).reshape(planes.size, n).min(axis=1)
    short = np.flatnonzero(seen < st.min_points)
    if short.size:
        return float(planes[short[0]])
    return min(block, front + CLEAR_REACH_M)


def find(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    chair_roll_rad: float = 0.0,
    offset_m: float = 0.0,
    pts: tuple | None = None,
) -> Obstacle | None:
    """The nearest thing blocking the device's corridor in one depth image, or None. cam is the
    camera as mounted; chair_pitch_rad and chair_roll_rad the device's own pitch and roll (REP 103:
    nose down, left side up are positive), as depth.read_ground takes the pitch. offset_m moves the
    corridor to the left (positive) or right, as wide as the device: a way it could turn to. pts:
    the image's points already worked out (points()), to read several corridors from one image."""
    st = settings
    half = st.device_width_m / 2.0 + st.margin_m
    if pts is None:
        pts = way_points(depth, cam, chair_pitch_rad, chair_roll_rad)
    ahead, left, height, own = pts
    left = left - offset_m
    keep = (np.abs(left) <= half) & (ahead >= st.min_range_m) & (ahead < st.max_range_m)
    # the device's own front (its tracks) is only in its own corridor: beside it, someone near is
    # still seen (review of #254), and a corridor moved part of the way over still holds it
    keep &= (own >= st.body_m) | (np.abs(left + offset_m) > half)
    ahead, left, height = ahead[keep], left[keep], height[keep]
    cells = max(1, math.ceil(2 * half / st.cell_m - 1e-9))
    bins = np.floor((ahead - st.min_range_m) / st.bin_m).astype(int)
    across = np.clip(np.floor((left + half) / st.cell_m).astype(int), 0, cells - 1)
    order = np.argsort(bins, kind="stable")
    bins, across = bins[order], across[order]
    ahead, left, height = ahead[order], left[order], height[order]
    starts = np.searchsorted(bins, np.arange(bins.max() + 1 if bins.size else 0))
    ends = np.searchsorted(bins, np.arange(len(starts)), side="right")
    lows: dict[int, float] = {}

    def low(i: int) -> float:
        """The floor in bin i: a low percentile of its heights (worked out only for the bins read:
        the nearest blocked bin ends the search)."""
        if i not in lows:
            a, b = starts[i], ends[i]
            lows[i] = _pct(height[a:b], 100 * st.floor_share) if b - a >= st.min_points else NAN
        return lows[i]

    floor, floor_at = 0.0, 0.0  # the ground under the device, as the camera's mount gives it
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        if b - a < st.min_points:
            continue
        h, cell, y = height[a:b], across[a:b], left[a:b]
        # the floor climbs at most a riser, and stairs as steep as any the device climbs over the
        # ground not seen since (the blind zone in front of the device, or while climbing)
        at = st.min_range_m + i * st.bin_m
        floor = min(low(i), floor + st.riser_max_m + st.max_climb * max(0.0, at - floor_at))
        floor_at = at + st.bin_m
        rise = h - floor
        up = rise > min_height(st.min_range_m + (i + 0.5) * st.bin_m, st)
        up &= rise <= st.clearance_m
        count = np.bincount(cell, minlength=cells)
        raised = np.bincount(cell, weights=up, minlength=cells)
        seen = count >= st.min_points
        blocked = seen & (raised >= st.min_points) & (raised >= st.occupied_share * count)
        if not blocked.any():
            continue
        hit = up & blocked[cell]
        top = _pct(rise[hit], 95)
        if top <= st.riser_max_m:
            if chair_pitch_rad >= st.flight_pitch_rad:
                # going down a flight the risers face away, so a rise of up to a riser is the next
                # nosing, not a wall. Met at an angle it crosses a bin diagonally and one side of
                # the path is a riser above the other, which is not a step across the path (a wall
                # 0.4 to 0.9 m ahead, in Gazebo). A box taller than a riser is still an obstacle
                continue
            # a riser far off has few points in some cells, but it raises them all; and a riser
            # whose face noise spills into the bin before it raises the floor itself just after
            touched = seen & (raised > 0)
            edge = st.min_range_m + (i + 1) * st.bin_m  # where this bin ends
            sides = np.flatnonzero(seen)
            # met at an angle, a riser crosses the path diagonally: it starts at one edge of the
            # path in this bin, and the cells it has not reached yet rise in the next bins, to
            # about a riser above this one's floor (5 degrees off the stairs' axis stopped the
            # chair halfway up the flight). A bag before a step raises neither edge here
            if touched[sides[0]] or touched[sides[-1]]:
                for j in range(i + 1, min(i + 1 + st.angled_bins, len(starts))):
                    a2, b2 = starts[j], ends[j]
                    rise2 = height[a2:b2] - floor
                    up2 = (rise2 > min_height(at + (j - i + 0.5) * st.bin_m, st)) & (
                        rise2 <= st.riser_max_m
                    )
                    count2 = np.bincount(across[a2:b2], minlength=cells)
                    raised2 = np.bincount(across[a2:b2], weights=up2, minlength=cells)
                    rose = (raised2 >= st.min_points) & (raised2 >= st.occupied_share * count2)
                    touched |= seen & rose
            # a step runs across the whole path, so it raises the corridor's outermost seen cells
            # on both sides; a low box in the middle leaves one of them flat. Checked out to
            # edge_check_m: further off, stereo noise can leave a real riser's edge cell flat, and
            # the bin is checked again on every frame as the device comes nearer
            across_path = edge > st.edge_check_m or bool(touched[sides[0]] and touched[sides[-1]])
            nxt = (low(j) for j in range(i + 1, min(i + 3, len(starts))))
            after = max((x for x in nxt if x == x), default=NAN)
            spill = _pct(ahead[a:b][hit], 5) >= edge - st.spill_m
            rises = after - floor >= min_height(edge + st.bin_m, st)
            if across_path and (touched.sum() >= st.step_share * seen.sum() or (spill and rises)):
                continue  # a step across the path: depth.py's to read
        distance = _pct(ahead[a:b][hit], 5)  # its near face
        bearing = math.atan2(float(np.median(y[hit])), distance)
        if _pct(rise[hit], 5) > st.overhang_min_m:
            return Obstacle(distance, "overhang", top, bearing)
        if blocked[seen].all():
            return Obstacle(distance, "wall", top, bearing)
        lefts, rights = hit & (y > 0), hit & (y < 0)
        free = np.flatnonzero(seen & ~blocked)
        if lefts.any() and rights.any() and free.size:
            low_side = np.flatnonzero(blocked & (np.arange(cells) < free[0]))
            high_side = np.flatnonzero(blocked & (np.arange(cells) > free[-1]))
            if low_side.size and high_side.size:
                opening = _pct(y[lefts], 5) - _pct(y[rights], 95)
                return Obstacle(distance, "narrow opening", top, bearing, max(0.0, opening))
        return Obstacle(distance, "obstacle", top, bearing)
    return None
