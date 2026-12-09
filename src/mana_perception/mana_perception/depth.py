"""Ground ahead from the 3D camera (M1 Vision): flat, ramp, curb, stairs or a drop. Pure numpy.

The 3D camera is the second ground source the decision core needs: a step is confirmed only when
two different sensors see it, and the camera image is one. This module turns one depth image into
one ground reading, with the distance to where the ground changes and the height of the step.

How it works:
1. Every valid pixel in a strip down the middle of the image is turned into a point, then rotated
   by the camera's downward tilt into a level frame: how far ahead it is, and how high above the
   ground under the chair.
2. The points are put in bins by distance ahead, and the median height of each bin gives a
   profile of the ground along the path.
3. The profile is read from near to far. A short, fast change in height is a step (a riser seen
   from the front, or a lower level seen past an edge); a rise taller than any riser is a wall or
   an object, which the obstacle sensors handle. A stretch of ground the camera should see but
   does not, with nothing after it or a wall or post standing past it, is a drop. A steady slope
   with no step is a ramp.

Depth follows REP 118: metres along the optical axis, with NaN, inf or 0 where there is no reading.
The camera cannot see the ground right in front of the chair (its blind zone, about 0.5 m with the
default mount). If the nearest ground it does see is lower or higher than the ground the chair
stands on, the edge is somewhere in that zone, and it is reported at 0 m, the worst case. That
comparison uses the mounting height, so it must be right to within about 5 cm, and the tilt to
within about 2 degrees (2 degrees of error also looks like a slope of 3.5 %).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

# Codes match the constants in mana_msgs/GroundReport (checked in tests/test_depth_ground.py).
DEPTH_CAMERA = 1
FLAT = 0
RAMP = 1
STAIRS_UP = 2
STAIRS_DOWN = 3
CURB = 4
DROP = 5
UNKNOWN = 255

NAN = math.nan
MAX_PITCH_RAD = math.radians(45)  # steeper than any stairs a chair climbs (Gazebo's: 39 degrees)
LEVEL_RAD = 0.05  # a chair tilted less than this is level, as the core counts it (Limits.level_rad)


@dataclass(frozen=True)
class Camera:
    """A pinhole depth camera and where it is mounted."""

    fx: float  # focal lengths and principal point, in pixels
    fy: float
    cx: float
    cy: float
    height_m: float  # optical centre above the ground
    pitch_rad: float  # tilt below level, positive looking down

    @classmethod
    def from_fov(cls, width, height, hfov_rad, height_m, pitch_rad) -> Camera:
        """A camera from its horizontal field of view, with square pixels (as Gazebo makes it)."""
        f = (width / 2.0) / math.tan(hfov_rad / 2.0)
        return cls(f, f, (width - 1) / 2.0, (height - 1) / 2.0, height_m, pitch_rad)


@dataclass(frozen=True)
class Settings:
    min_range_m: float = 0.3  # closer than this the sensor gives no reading
    max_range_m: float = 3.0  # farther than this the depth is too noisy to read steps
    bin_m: float = 0.05  # profile resolution along the path
    strip: float = 0.3  # share of the image width, in the middle, that is the path
    min_points: int = 8  # fewer points than this and a bin has no height
    near_m: float = 0.1  # the nearest stretch of ground seen sets height zero; short, so it ends
    # before an edge just past the blind zone
    near_max_m: float = 1.2  # level ground seen only beyond this is missing data: UNKNOWN
    blind_m: float = 0.06  # nearest ground this far off the chair's level: an edge out of view
    step_m: float = 0.04  # a height change this big between bins can be a step
    steep: float = 1.0  # a riser climbs at least half this per metre, a run of bins a quarter
    riser_bins: int = 4  # a step's height change spans at most this many bins
    curb_max_m: float = 0.2  # a single step up to this height is a curb
    riser_max_m: float = 0.25  # a rise taller than this is a wall or an object, not a step
    hole_m: float = 0.3  # this much missing ground the camera should see is a drop
    ramp_slope: float = 0.05  # a slope above this (about 3 degrees) is a ramp
    ramp_max: float = 0.29  # steepest ramp, 16 degrees: the specified 15 and a margin
    ramp_fit_m: float = 0.015  # how closely the ground must follow the ramp's line
    ramp_bins: int = 6  # a ramp must be seen over at least this many bins
    ramp_join_m: float = 0.03  # a slope from the blind zone meets the chair's level within this
    # (the mount's height is known to about 2 cm)
    ramp_reach_m: float = 0.25  # a slope's change may lie this far behind the camera's foot
    ramp_rise_m: float = 0.02  # and climb or fall at least this much where it is seen
    stairs_m: float = 1.0  # look this far past the first step for more steps
    # a flight read from its top edge (see _flight_from_the_top): the camera may be this far past
    # the top step, as far as the chair's centre is behind it (0.35 m) and a little more, for the
    # chair to tip nose down; the risers that hide from the camera are whole ones, to within this
    top_past_m: float = 0.5
    top_riser_tol_m: float = 0.04
    tilt_slope: float = 0.2  # with no pitch known, ground falling away this steadily (about 11
    # degrees), over tilt_span_m, from the nearest ground in view, is the camera pitched nose up
    tilt_span_m: float = 1.0
    tilt_fit_m: float = 0.03  # how closely that ground follows its line: stairs are off it by 5 cm
    # the chair's pitch changing faster than this (rad/s, PitchRate) is the chair tipping over an
    # edge, not standing on a slope that goes on ahead: a drop at 0 m then is UNKNOWN (read_ground).
    # Gazebo tracks: 0.22 rad/s onto the curb, 0.5 to 1.0 tipping level; wheels entering a 7 degree
    # ramp at 0.8 m/s (axles 0.6 m apart): about 0.16
    fast_pitch_rad_s: float = 0.15


DEFAULTS = Settings()


@dataclass(frozen=True)
class Reading:
    ground: int
    distance_m: float = NAN  # to where the ground changes; NaN when it does not change
    step_height_m: float = NAN  # of the step or drop; NaN when not measured
    next_down_m: float = NAN  # of a drop: the next step down seen past it, NaN when none
    seen_to_m: float = NAN  # how far ground runs on unbroken, from the camera; NaN when none
    up: bool | None = None  # of a curb: the edge rises; None when the reading is not a curb


@dataclass(frozen=True)
class Profile:
    distance_m: np.ndarray  # bin centres
    height_m: np.ndarray  # median height in each bin, NaN when the bin has too few points
    visible_until_m: float  # how far ahead the camera can see the ground at all
    nearest_m: float = 0.0  # the nearest flat ground in view: closer is the camera's blind zone
    far_points: int = 0  # valid points beyond max_range_m: the image is not empty
    top_tan: float = NAN  # slope below level of the image's top row's ray
    cam_height_m: float = NAN  # the camera's height above the ground under it
    # the lowest height in each bin: far under its median, the bin is a face, not ground (#441)
    low_m: np.ndarray | None = None


def tilted(cam: Camera, chair_pitch_rad: float) -> Camera:
    """The camera as the chair's own pitch tilts it: on a ramp, or on tracks on the stairs, the
    mounting tilt alone would make level ground ahead look like a slope or a step. REP 103: a
    chair pitched nose down (positive) tilts the camera further down. On a slope the camera is
    also height_m / cos(pitch) above the ground straight under it, not height_m."""
    return replace(
        cam,
        pitch_rad=cam.pitch_rad + chair_pitch_rad,
        height_m=cam.height_m / math.cos(chair_pitch_rad),
    )


def ground_points(depth: np.ndarray, cam: Camera, strip: float = 0.3, row_share: float = 0.25):
    """Distance ahead and height above the ground of every valid pixel in the middle strip.

    Each row's depth is first replaced by its median across the strip. An edge across the path
    (a riser, a curb, a drop) runs along an image row, so the median keeps it, while the noise of
    single pixels drops by about the square root of the strip's width (a median is a quarter
    noisier than a mean: about 8 times over 96 pixels). Without this, noise biases
    the edges of what the camera sees: just in front of the nearest ground in view only pixels
    whose noise made them shorter land, and those sit higher, which looks like a raised edge. A
    row needs row_share of its strip to have a reading, or it is left out.
    """
    depth = np.asarray(depth, dtype=np.float64)
    rows, cols = depth.shape
    half = max(1, int(round(cols * strip / 2.0)))
    mid = cols // 2
    z = depth[:, max(0, mid - half) : mid + half]
    v = np.arange(rows, dtype=np.float64)[:, None]
    yn = (v - cam.cy) / cam.fy  # image rows go down
    ok = np.isfinite(z) & (z > 0)
    enough = ok.sum(axis=1) >= max(1, row_share * z.shape[1])
    ok &= enough[:, None]
    row_median = np.zeros(rows)
    for r in np.flatnonzero(enough):
        row_median[r] = np.median(z[r, ok[r]])
    z = np.broadcast_to(row_median[:, None], ok.shape)
    z, yn = z[ok], np.broadcast_to(yn, ok.shape)[ok]
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    ahead = z * (c - yn * s)
    below = z * (yn * c + s)
    return ahead, cam.height_m - below


def beyond_range(depth: np.ndarray, cam: Camera, settings: Settings = DEFAULTS) -> int:
    """Pixels of the middle strip with no return (+inf, REP 118's "too far") on rays that point
    below the horizon: the ground there is further than the camera reaches. A drop deeper than the
    far clip in front of the chair gives only these, and was read UNKNOWN (no reading) while a
    shallower one read DROP. Sky and anything above the horizon are not counted."""
    depth = np.asarray(depth, dtype=np.float64)
    rows, cols = depth.shape
    half = max(1, int(round(cols * settings.strip / 2.0)))
    mid = cols // 2
    z = depth[:, max(0, mid - half) : mid + half]
    yn = (np.arange(rows, dtype=np.float64) - cam.cy) / cam.fy
    down = yn * math.cos(cam.pitch_rad) + math.sin(cam.pitch_rad) > 0
    return int(np.count_nonzero(np.isposinf(z) & down[:, None]))


def visible_until(cam: Camera, rows: int, max_range_m: float) -> float:
    """How far ahead the top row of the image still meets flat ground."""
    top = math.atan((0 - cam.cy) / cam.fy)  # negative: above the optical axis
    down = cam.pitch_rad + top  # angle below level of the top row
    if down <= 0:
        return max_range_m
    return min(max_range_m, cam.height_m / math.tan(down))


def nearest_ground(cam: Camera, rows: int) -> float:
    """How far ahead the bottom row of the image meets flat ground: closer is not seen at all."""
    down = cam.pitch_rad + math.atan((rows - 1 - cam.cy) / cam.fy)
    return cam.height_m / math.tan(down) if down > 0 else math.inf


def profile(depth: np.ndarray, cam: Camera, settings: Settings = DEFAULTS) -> Profile:
    """The median ground height along the path, in bins of settings.bin_m."""
    ahead, height = ground_points(depth, cam, settings.strip)
    edges = np.arange(settings.min_range_m, settings.max_range_m + 1e-9, settings.bin_m)
    centres = (edges[:-1] + edges[1:]) / 2.0
    heights = np.full(centres.shape, np.nan)
    lows = np.full(centres.shape, np.nan)
    index = np.digitize(ahead, edges) - 1
    keep = (index >= 0) & (index < len(centres))
    index, height = index[keep], height[keep]
    order = np.argsort(index, kind="stable")
    index, height = index[order], height[order]
    starts = np.searchsorted(index, np.arange(len(centres)))
    ends = np.searchsorted(index, np.arange(len(centres)), side="right")
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        if b - a >= settings.min_points:
            heights[i] = np.median(height[a:b])
            lows[i] = np.min(height[a:b])
    rows = depth.shape[0]
    return Profile(
        centres,
        heights,
        visible_until(cam, rows, settings.max_range_m),
        nearest_ground(cam, rows),
        int(np.count_nonzero(ahead >= settings.max_range_m)) + beyond_range(depth, cam, settings),
        math.tan(max(cam.pitch_rad + math.atan(-cam.cy / cam.fy), 1e-6)),
        cam.height_m,
        lows,
    )


def _lean(d, h, settings):
    """The slope of the ground just before each bin: the line through the ramp_bins bins ending
    there when they are seen without a gap, follow it as closely as a ramp does and are no steeper
    than one; else 0. On a ramp the ground across a stretch the camera could not see changes by
    this slope as well, which is no step."""
    lean = np.zeros(len(d))
    n = settings.ramp_bins
    for i in range(n - 1, len(d)):
        x, y = d[i - n + 1 : i + 1], h[i - n + 1 : i + 1]
        if x[-1] - x[0] > (n - 0.5) * settings.bin_m:
            continue
        slope, at_zero = np.polyfit(x, y, 1)
        fit = np.sqrt(np.mean((slope * x + at_zero - y) ** 2))
        if fit <= settings.ramp_fit_m and settings.ramp_slope <= abs(slope) <= settings.ramp_max:
            lean[i] = slope
    return lean


def _steps(d, h, settings):
    """Sharp height changes along the profile: (edge distance, change) pairs, nearest first.

    Two kinds of change are steps:
    - A short run of bins where the height climbs or falls fast in one direction. Depth noise
      blurs a riser over a few bins, so the run is judged by its average slope; a ramp, even a
      steep one, climbs more slowly and for longer.
    - A lower level seen past a stretch the camera could not see: the ground hidden behind the
      edge of a drop or of a stair tread. Or a higher one: a patch of floor with no reading (dark,
      glossy) just before a curb hid the curb, where the same patch before a step down did not.
      Either way the edge is put at the start of the stretch, the nearer it can be.

    On a ramp, both are measured from the ramp's line carried on (_lean), not from level: going
    up, the ground past a step down is higher by the slope times the stretch between them, which
    made an 8 cm step read as nothing and a 15 cm one as 9 cm. Each side's own line is carried to
    the edge: where the ramp ends at the step, the far side is level and has no slope to take off
    (from the near side's line alone a 6 cm lip at the top or foot of a 10 degree ramp read as
    nothing, review of #459).
    """
    dh, dd = np.diff(h), np.diff(d)
    lean = _lean(d, h, settings)  # of the ground before each bin
    ahead = -_lean(-d[::-1], h[::-1], settings)[::-1]  # and of the ground from each bin on
    hidden = dd > 1.5 * settings.bin_m  # ground the camera could not see between two bins
    # a fall: the far side's line carried back to the near edge, as the stretch hidden behind a
    # step down is on the far side, which may go on up the ramp or be level ground. A rise is
    # taken as seen: past a patch of unread floor the first bin may be partway up the riser, and
    # a line from there would tilt and take the curb away. And it is one riser at most: taller,
    # the stretch hid a riser and its tread (stairs), or a wall's foot, and the steps seen past it
    # are read as before
    edge = hidden & (
        (dh - ahead[1:] * dd <= -settings.step_m)
        | ((dh >= settings.step_m) & (dh <= settings.riser_max_m))
    )
    fast = ~hidden & (np.abs(dh) >= settings.step_m / 4) & (np.abs(dh) / dd >= settings.steep / 4)
    found = []
    i = 0
    while i < len(dh):
        if edge[i]:
            a = b = i  # and the riser seen just past the stretch, going the same way, is its own,
            # as far as one riser goes: past that it is the next step of a flight
            while (
                b + 1 < len(dh)
                and fast[b + 1]
                and dh[b + 1] * dh[i] > 0
                and abs(h[b + 2] - h[a]) <= settings.riser_max_m
            ):
                b += 1
        elif fast[i]:
            a = b = i  # grow the run while the height keeps changing fast the same way
            while b + 1 < len(dh) and fast[b + 1] and dh[b + 1] * dh[i] > 0:
                b += 1
            span = d[b + 1] - d[a]
            if b - a >= settings.riser_bins or abs(h[b + 1] - h[a]) / span < settings.steep / 2:
                i = b + 1
                continue
        else:
            i += 1
            continue
        # the height between the level ground on either side, not the sum of noisy jumps
        reach = 3 * settings.bin_m
        before = (d <= d[a]) & (d >= d[a] - reach)
        after = (d >= d[b + 1]) & (d <= d[b + 1] + reach)
        # each side's own line carried to the edge: a step at a ramp's end lands on level ground
        at = d[a] if edge[a] else (d[a] + d[b + 1]) / 2.0
        near = float(np.median(h[before])) + lean[a] * (at - float(np.median(d[before])))
        far = float(np.median(h[after])) - ahead[b + 1] * (float(np.median(d[after])) - at)
        total = far - near
        if abs(total) >= settings.step_m:
            found.append((d[a] + settings.bin_m / 2.0, total))
        i = b + 1
    return found


def _ramp(d, h, settings):
    """Where a slope starts and its gradient, from the best flat-then-sloped fit, or None."""
    if len(d) < settings.ramp_bins + 2:
        return None
    best = None
    for k in range(2, len(d) - settings.ramp_bins + 1):
        b = d[k]
        rest = np.clip(d - b, 0.0, None)
        x = np.column_stack([np.ones_like(d), rest])
        coef, *_ = np.linalg.lstsq(x, h, rcond=None)
        err = float(np.sqrt(np.mean((x @ coef - h) ** 2)))
        if best is None or err < best[0]:
            best = (err, b, float(coef[1]))
    err, start, slope = best
    if err > settings.ramp_fit_m or abs(slope) < settings.ramp_slope:
        return None
    if abs(slope) * (d[-1] - start) < settings.ramp_rise_m:
        return None
    return start, slope


def _slope_from_blind_zone(d, h, changes, settings, tan_pitch=0.0):
    """Where a slope that starts in the blind zone starts, or None. h is measured from the plane
    the chair stands on, carried on ahead.

    At the foot of a ramp, or at its crest, the chair is still on one slope while the nearest
    ground in view is already on the next, more than blind_m off the chair's plane. That is no edge
    if the near ground seen is one straight slope, no steeper than a steep ramp, that meets the
    chair's plane in the blind zone: at the camera's foot it is no more than ramp_join_m on the far
    side of that plane, and at the nearest ground seen it is on the far side. A curb with a ramp up
    behind it, or a step down with a ramp down behind it, is off the plane on the near side at the
    camera's foot; with the ramp the other way behind it, it meets the plane only past the ground
    seen. Either way it is still an edge."""
    smooth = len(d) if not changes.size else changes[0] + 1  # the bins before the first step
    if smooth < settings.ramp_bins:
        return None
    near = min(smooth, 2 * settings.ramp_bins)  # only the near ground: farther, the slope may end
    x, y = d[:near], h[:near]
    slope, at_zero = np.polyfit(x, y, 1)
    if np.sqrt(np.mean((slope * x + at_zero - y) ** 2)) > settings.ramp_fit_m:
        return None
    if not settings.ramp_slope <= abs(slope) <= settings.ramp_max:
        return None
    # a chair nose down (tan_pitch > 0, REP 103) on a slope that may end under it sees the ground
    # ahead rise from the plane carried on: slope and plane then meet up to ramp_reach_m behind
    # the camera's foot, tan_pitch * that off the plane. Not nose up: a lower plateau past a crest
    # would look like a down slope from there, and a drop or a curb down would read as a ramp.
    reach = abs(tan_pitch) * settings.ramp_reach_m if slope > 0 and tan_pitch > 0 else 0.0
    if at_zero * np.sign(slope) > settings.ramp_join_m + reach:
        return None
    if (slope * x[0] + at_zero) * slope <= 0:  # it meets that level only past the ground seen
        return None
    return float(np.clip(-at_zero / slope, 0.0, d[0]))  # where the line meets the chair's level


def _face_past(d, h, low, i, settings) -> tuple[bool, bool]:
    """Whether the bins just past bin i (with a gap after it) hold a face, not ground: a bin
    reaching well below its median, a wall or a post. And whether that face reaches below bin i's
    ground. Depth noise spreads a face over the first two or three bins past the gap, its foot in
    the last."""
    past = (d > d[i]) & (d <= d[i + 1] + 2 * settings.bin_m)
    face = bool(np.any(h[past] - low[past] >= settings.step_m))
    return face, face and float(low[past].min()) <= h[i] - settings.step_m


def _steady_fall(d, h, settings) -> bool:
    """The ground in view is one straight line falling away from the nearest bin: what level ground
    ahead looks like when the camera is pitched nose up more than the pitch it is read with. A
    flight of stairs down is no straight line: its treads are flat, off it by about 5 cm."""
    if d.size < 2 or d[-1] - d[0] < settings.tilt_span_m:
        return False
    slope, at_zero = np.polyfit(d, h, 1)
    rms = np.sqrt(np.mean((slope * d + at_zero - h) ** 2))
    return slope <= -settings.tilt_slope and rms <= settings.tilt_fit_m


def classify(
    prof: Profile,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    after_climb: bool = False,
) -> Reading:
    """One ground reading from a profile: the nearest change in the ground ahead.

    chair_pitch_rad is the chair's own pitch, already in the profile's camera (tilted()). Heights
    are then measured from a level plane, while the chair may stand on a slope that goes on ahead:
    on the route's 7 degree ramp the nearest ground in view is about 7 cm off that plane. So the
    blind-zone check compares the nearest ground with the plane the chair stands on, carried on
    ahead, and allows for a slope that starts in the blind zone, at the foot or the crest of a
    ramp, before the chair has tilted (_slope_from_blind_zone).

    after_climb is True when the IMU is lost, the last pitch found was a climbing (nose-up) one,
    and its hold has run out with no pitch found since (PitchHold.after_climb). Read with pitch 0
    then, a camera still pitched nose up sees level ground ahead fall away in a line, and its steps
    read as stairs down: that is UNKNOWN, not stairs down. Only then: a level chair at the top of a
    flight down, where the floor plane is not found either, still reads stairs down (#314). A drop
    is not touched, nor stairs down seen over level ground.
    """
    have = ~np.isnan(prof.height_m)
    d, h = prof.distance_m[have], prof.height_m[have]
    low = h if prof.low_m is None else prof.low_m[have]
    if not d.size:
        if prof.far_points >= settings.min_points:
            return Reading(DROP, 0.0)  # the camera sees only far below or beyond: a ledge
        return Reading(UNKNOWN)  # no reading at all: nothing to judge
    # the nearest ground seen, up to where its height starts to change, so that an edge just past
    # the blind zone is not averaged into it (each bin is already a median of many points)
    near = d < d[0] + settings.near_m
    changes = np.flatnonzero(np.abs(np.diff(h)) >= settings.step_m / 2)
    if changes.size:
        near[changes[0] + 1 :] = False
    fall = (d, h)  # the profile as seen, for _steady_fall
    level = float(np.median(h[near]))  # height of the nearest ground seen, against the chair's
    # the plane the chair stands on, carried on ahead: higher ahead going up (nose up). Only on a
    # ramp does that plane go on. Nose up steeper than a steep ramp, the chair can only be climbing
    # stairs or a curb, whose plane (the line of the nosings) ends at the landing or the kerb top:
    # carried on, it rises above the landing, which then reads as a drop at 0 m (#117). So there the
    # ground ahead is measured from level. Not nose down: going down the stairs the landing below
    # is still under the nosings' line, and measured from level the next tread reads as a drop.
    tan_pitch = math.tan(chair_pitch_rad)
    climbing = -tan_pitch > settings.ramp_max
    under = np.zeros_like(d) if climbing else -d * tan_pitch
    slope_m = float(np.median(under[near]))
    if level - slope_m > settings.riser_max_m:
        # taller than a riser: stairs if more risers climb behind it, else a wall or an object
        climbs = [dh for _, dh in _steps(d, h - level, settings) if dh > 0]
        return Reading(STAIRS_UP, 0.0) if climbs else Reading(UNKNOWN)

    # The camera cannot see the ground just in front of the chair. If the nearest ground it does
    # see is clearly lower or higher than the plane the chair stands on, the edge is in that
    # blind zone. Where in it is unknown, so it is reported at 0 m: the worst case.
    blind = []
    ramp_from = None
    if abs(level - slope_m) > settings.blind_m:  # off the plane the chair stands on
        ramp_from = _slope_from_blind_zone(d, h - under, changes, settings, tan_pitch)
        if ramp_from is None:
            blind = [(0.0, level - slope_m)]
    elif d[0] > settings.near_max_m:
        return Reading(UNKNOWN)  # level ground only far away: the near ground is missing data
    h, low = h - level, low - level  # heights from the nearest ground seen
    visible = prof.visible_until_m
    # ground not seen, then a face reaching below the ground before it: a wall or a post standing
    # on a lower floor past an edge, which hides that floor. The ground not seen is a drop however
    # short, of a depth not known (#441: a drop 1.6 m out with a wall 0.3 m past it read as flat).
    # Looked for before a face taller than a riser cuts the profile: its foot may be past the cut
    hidden = np.flatnonzero(np.diff(d) > 1.5 * settings.bin_m)
    sunk = [i for i in hidden if _face_past(d, h, low, i, settings)[1]]
    sunk = d[sunk[0]] if sunk else math.inf  # the last ground seen before it

    # a rise taller than any stair riser is a wall or an object: the ground ends there for us
    for edge, dh in _steps(d, h, settings):
        if dh > settings.riser_max_m:
            keep = d < edge
            d, h, low, visible = d[keep], h[keep], low[keep], edge
            break

    # ground the camera should see but does not. visible_until is for level ground; where the last
    # bins climb in a straight line (a ramp), the top row meets it sooner, so it ends sooner.
    if d.size >= settings.ramp_bins and not math.isnan(prof.top_tan):
        n = settings.ramp_bins
        slope, at_zero = np.polyfit(d[-n:], h[-n:], 1)
        fit = np.sqrt(np.mean((slope * d[-n:] + at_zero - h[-n:]) ** 2))
        if fit <= settings.ramp_fit_m and settings.ramp_slope <= slope <= settings.ramp_max:
            ends = (prof.cam_height_m - level - at_zero) / (prof.top_tan + slope)
            visible = min(visible, ends)
    hole = None  # (edge, the last bin before it, ground seen past it)
    seen_to = d[-1]
    gaps = np.diff(d)
    for i, gap in enumerate(gaps):
        if gap - settings.bin_m >= settings.hole_m:
            # a face past it is not the ground coming back: the ground not seen is a drop
            hole = (d[i] + settings.bin_m / 2.0, i, not _face_past(d, h, low, i, settings)[0])
            break
    if hole is None and visible - seen_to >= settings.hole_m:
        hole = (seen_to + settings.bin_m / 2.0, len(d) - 1, True)
    if sunk <= seen_to and (hole is None or sunk + settings.bin_m / 2.0 < hole[0]):
        hole = (sunk + settings.bin_m / 2.0, 0, False)

    steps = _steps(d, h, settings)
    if blind:  # the edge in the blind zone comes first; a hole past it is not the nearest change
        steps, hole = blind + steps, None
    if hole is not None and not any(edge < hole[0] for edge, _ in steps):
        edge, i, ground_past = hole
        after = h[i + 1 :] if ground_past else h[:0]
        if after.size == 0:  # nothing seen past the edge: the floor is out of sight
            return Reading(DROP, edge)
        lower = float(np.median(after[: max(1, settings.min_points // 4)]))
        if lower <= -settings.step_m:  # otherwise the ground comes back level: just missing data
            later = [s for s in steps if s[0] > edge + 1e-9]  # the jump across the hole is this one
            steps = [(edge, lower - float(h[i]))] + later
    if steps:
        r = _read_steps(steps, settings)
        if r.ground == STAIRS_DOWN and after_climb and _steady_fall(*fall, settings):
            return Reading(UNKNOWN)
        return r
    if ramp_from is not None:
        return Reading(RAMP, ramp_from)
    ramp = _ramp(d, h, settings)
    if ramp is not None:
        return Reading(RAMP, ramp[0])
    return Reading(FLAT)


def _read_steps(steps, settings) -> Reading:
    first_edge, first = steps[0]
    near = [dh for edge, dh in steps if edge - first_edge <= settings.stairs_m]
    same_way = [dh for dh in near if dh * first > 0]
    height = abs(first)
    if first > 0:
        if len(same_way) == 1 and height <= settings.curb_max_m:
            return Reading(CURB, first_edge, height, up=True)
        return Reading(STAIRS_UP, first_edge, height)
    # a flight starts with a riser: a first step down taller than that is a drop (a ledge), whatever
    # regular steps come after it
    if len(same_way) >= 2 and height <= settings.riser_max_m:
        return Reading(STAIRS_DOWN, first_edge, height)
    if height <= settings.curb_max_m:
        return Reading(CURB, first_edge, height, up=False)
    # the next step down seen past the drop: _flight_from_the_top must not vouch for a ledge
    later = [-dh for _, dh in steps[1:] if dh < 0]
    return Reading(DROP, first_edge, height, later[0] if later else NAN)


def to_metres(encoding: str, rows: int, cols: int, step: int, data, big_endian=False):
    """A depth image's bytes as metres: 32FC1 is already metres, 16UC1 is millimetres.

    None for any other encoding. Readings of 0 in 16UC1 mean no reading and become NaN.
    """
    kinds = {"32FC1": "f4", "16UC1": "u2"}
    if encoding not in kinds:
        return None
    dtype = np.dtype(kinds[encoding]).newbyteorder(">" if big_endian else "<")
    raw = np.frombuffer(bytes(data), dtype=dtype, count=rows * step // dtype.itemsize)
    image = raw.reshape(rows, step // dtype.itemsize)[:, :cols].astype(np.float64)
    if encoding == "16UC1":
        image[image == 0] = np.nan
        image /= 1000.0
    return image


def read_ground(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    after_climb: bool = False,
    flight_ahead: bool = False,
    pitch_rate_rad_s: float = 0.0,
) -> Reading:
    """The ground ahead in one depth image, with the camera as mounted and the chair's own pitch
    (REP 103: nose down is positive; 0 when unknown). after_climb: see classify. flight_ahead:
    stairs down were read ahead just before (FlightMemory); only then may a drop at 0 m be the
    top of a flight.

    pitch_rate_rad_s is how fast that pitch changes (PitchRate; 0 when unknown). Faster than
    settings.fast_pitch_rad_s, a drop at 0 m is UNKNOWN: classify measures the ground from the
    plane the chair stands on (carried on ahead as on a ramp, or, climbing, under the camera at
    its mounting height), but a chair pivoting on an edge stands on no such plane. Gazebo stairs
    and curb on tracks, 1 Dec: tipping level over the top step (pitch -0.20 to -0.28 rad, 0.6 to
    1.0 rad/s) the level landing ahead read as a drop at 0 m of 0.33 to 0.43 m; once climbing
    onto the curb (-0.29 rad, steepening at 0.22 rad/s), 0.31 m. The pitch was the IMU's at the
    frame's own stamp, and the landing read level to 3 mm over 1.5 m: the pitch was right, the
    plane was not. A real drop at 0 m read in such a frame is UNKNOWN too (the core slows), and
    DROP again in the next frame with the pitch steady; a drop seen ahead (past 0 m) is not
    touched."""
    seen_by = tilted(cam, chair_pitch_rad) if chair_pitch_rad else cam
    prof = profile(depth, seen_by, settings)
    r = classify(prof, settings, chair_pitch_rad, after_climb)
    # how far the ground runs on from the nearest bin seen, up to the first hole (as classify)
    have = prof.distance_m[~np.isnan(prof.height_m)]
    holes = np.flatnonzero(np.diff(have) - settings.bin_m >= settings.hole_m)
    r = replace(r, seen_to_m=float(have[holes[0] if holes.size else -1]) if have.size else NAN)
    if (
        flight_ahead
        and r.ground == DROP
        and r.distance_m == 0.0
        and abs(chair_pitch_rad) < LEVEL_RAD
    ):
        r = _flight_from_the_top(r, depth, cam, settings, chair_pitch_rad)
    if (
        r.ground == DROP
        and r.distance_m == 0.0
        and abs(pitch_rate_rad_s) > settings.fast_pitch_rad_s
    ):
        return Reading(UNKNOWN, seen_to_m=r.seen_to_m)
    return r


# a ground change this near an obstacle's face, or past it, is the obstacle's own foot or far side
OBSTACLE_SPILL_M = 0.2


def ground_before(r: Reading, obstacle_m: float, settings: Settings = DEFAULTS) -> Reading:
    """The reading with the ground at and past something standing in the path left out
    (obstacle_m: its near face, from the camera, as structure.find gives it; inf with none).

    The ground is only read up to what stands in the way: past it the camera sees the thing
    itself. In Gazebo (4 Dec) a person lying just in front of the robot read as stairs up at 0 m,
    then stairs down and a drop past them; and a person standing close as a step and a ramp on a
    flat warehouse floor. A drop latched so held the robot with the reason "Drop ahead" long after.
    So a step up or a ramp from OBSTACLE_SPILL_M before the face on is the obstacle, and the
    ground is level up to there; and one at 0 m (an edge in the blind zone, read from the nearest
    ground seen) with the obstacle nearer than near_max_m is the obstacle's top taken for the
    nearest ground: not known. A drop, stairs down and a curb are never changed: they stop the
    device, and a curb may be a small step down (_read_steps keeps its height, not its way).
    depth_node does this only with ground_before_obstacle (the megabot's params)."""
    if r.ground in (DROP, STAIRS_DOWN, CURB):
        # never taken away: a ledge in front with a post on the floor below read as a drop, and
        # left out it was no stop at all; a small step down reads as a curb, and left out the
        # device crept on over it (komail0's reviews of #371). A drop or a curb read past a person
        # in front stops the device as the person does
        return r
    if not math.isfinite(obstacle_m) or r.ground in (FLAT, UNKNOWN):
        if r.ground == FLAT and math.isfinite(obstacle_m):
            return replace(r, seen_to_m=min(r.seen_to_m, obstacle_m))  # NaN stays NaN
        return r
    if r.distance_m == 0.0 and obstacle_m < settings.near_max_m:
        return Reading(UNKNOWN)
    if r.distance_m >= obstacle_m - OBSTACLE_SPILL_M:
        return Reading(FLAT, seen_to_m=min(r.distance_m, obstacle_m - OBSTACLE_SPILL_M))
    return r


@dataclass
class FlightMemory:
    """read_ground with the memory the top of a flight needs; depth_node owns one.

    On the way to a real flight the camera reads stairs down 1.5 to 0.6 m ahead, and then the
    edge goes into its blind zone and the hidden risers read as one drop at 0 m. A sheer ledge
    with a landing at its foot and a flight past that reads a drop all the way in, and once the
    ledge is in the blind zone it can pass for the top of that flight (review of #309). So a drop
    at 0 m is read as the top of a flight only within max_age_s and max_frames of stairs down,
    with a riser for a first step: read ahead, or a drop at 0 m read so in turn, as the chair
    goes on over the top. A ledge approached from a drop stays a drop.

    A kerb ramp needs the same memory the other way up (#382): watched in it reads RAMP, but
    once its foot goes under the camera the rise still in view meets the chair's level inside
    the blind zone and reads as an edge, CURB at 0 m, and the chair would stop on the ramp it
    was asked to climb. So after a RAMP read with its foot within ramp_near_m, a RISING curb
    at 0 m is read as that ramp, at 0 m, its measured height kept. A step DOWN is never taken:
    the chair never climbs onto a step down, so an edge the other way is a real hazard however
    fresh the ramp. The memory is a chain: it holds through RAMP reads and converted frames,
    and any other reading (FLAT, a curb ahead, UNKNOWN) closes it at once, with ramp_age_s and
    ramp_frames_max a backstop should the readings never change. A real curb reads CURB from
    every distance and a slope too steep for a ramp reads an edge from afar, so neither ever
    opens it; and read_ground calls nothing taller than curb_max_m a curb, so what the memory
    can take for a ramp is bounded by that."""

    max_age_s: float = 1.0
    max_frames: int = 10
    down_at_s: float = -math.inf  # when stairs down were last read
    frames: int = 0  # frames read since
    ramp_near_m: float = 1.2  # a ramp whose foot was this near opens the ramp memory
    ramp_age_s: float = 6.0  # and it lasts this long: the foot crosses the blind zone at a crawl
    ramp_frames_max: int = 24
    ramp_at_s: float = -math.inf  # when such a ramp was last read
    ramp_frames: int = 0

    def read(
        self,
        depth,
        cam: Camera,
        settings: Settings = DEFAULTS,
        chair_pitch_rad=0.0,
        now_s=0.0,
        after_climb: bool = False,
        pitch_rate_rad_s: float = 0.0,
    ) -> Reading:
        recent = 0.0 <= now_s - self.down_at_s <= self.max_age_s and self.frames < self.max_frames
        r = read_ground(
            depth, cam, settings, chair_pitch_rad, after_climb, recent, pitch_rate_rad_s
        )
        ramp_recent = (
            0.0 <= now_s - self.ramp_at_s <= self.ramp_age_s
            and self.ramp_frames < self.ramp_frames_max
        )
        self.frames += 1
        self.ramp_frames += 1
        if r.ground == STAIRS_DOWN and r.step_height_m <= settings.riser_max_m:
            self.down_at_s, self.frames = now_s, 0
        if r.ground == RAMP:
            if r.distance_m <= self.ramp_near_m:
                self.ramp_at_s, self.ramp_frames = now_s, 0
        elif ramp_recent and r.ground == CURB and r.distance_m == 0.0 and r.up:
            r = replace(r, ground=RAMP)
        else:  # any other reading: the chair is no longer looking at that ramp
            self.ramp_at_s = -math.inf
        return r


def _flight_from_the_top(r: Reading, depth, cam, settings, chair_pitch_rad) -> Reading:
    """The drop at 0 m, read as the flight it is when the camera is over the top of one.

    Past the top step the camera sees only the steps farther down: the nearest ground in view is
    some risers below the chair, which is a drop, and the first riser it sees may be over a metre
    ahead (the campus's 12-riser flight, level at the top: 0.68 m for four risers, Gazebo). That
    is a flight, not a drop, only when the flight itself says so, in the same frame:
    - stairs_geometry finds a flight going down: two risers or more, regular, with the treads
      and the slope of stairs. A bare ledge, a platform edge or a deep drop has none.
    - the drop is whole risers of that flight, so many hidden ones that the flight's top, put
      where those risers and treads place it, is no farther behind the camera than top_past_m: a
      level chair has its centre about 0.35 m behind the camera and cannot be farther over the
      top. A ledge with stairs far below it puts the top far behind, and stays a drop. Nor
      farther ahead than the camera's blind zone (nearest_ground): a top in view is seen, and
      is no drop at 0 m. A long landing at the foot of a ledge puts it there (review of #309).
    The drop is then read as stairs down at 0 m, as the step down at the edge always was."""
    from mana_perception.stairs_geometry import stair_geometry  # it imports this module

    g = stair_geometry(depth, cam, settings, chair_pitch_rad)
    if g is None or g.up or not math.isfinite(r.step_height_m):
        return r
    if r.next_down_m > settings.riser_max_m:  # a ledge below the chair, then more: not a flight
        return r
    hidden = round(
        r.step_height_m / g.riser_height_m
    )  # risers between the chair and the ground seen
    if hidden < 1 or abs(r.step_height_m - hidden * g.riser_height_m) > settings.top_riser_tol_m:
        return r
    top = g.distance_m - hidden * g.tread_depth_m  # ahead of the camera
    blind = nearest_ground(tilted(cam, chair_pitch_rad), depth.shape[0])
    if not -settings.top_past_m <= top <= blind:
        return r
    return Reading(STAIRS_DOWN, r.distance_m, g.riser_height_m)


def floor_pitch(
    depth: np.ndarray,
    cam: Camera,
    rows_share: float = 0.15,
    strip: float = 0.3,
    residual: float = 0.01,
    height_tol_m: float = 0.25,
) -> float | None:
    """The chair's own pitch from the floor in the bottom rows of a 3D camera's image, for when
    the IMU is lost (#156): on a plane, 1/depth is a straight line in the image row,
    1/z = (cos(t) * yn + sin(t)) / h, which gives the camera's tilt t and height h above that
    plane. The chair's pitch is t less the mounting tilt (REP 103: nose down is positive).

    None unless the bottom rows are one plane (within `residual`) at about the camera's mounting
    height (within `height_tol_m`): a step down already under the bottom rows would otherwise be
    taken for the floor, and the drop beyond it missed. None too for a pitch steeper than
    MAX_PITCH_RAD: on Gazebo's stairs the face of a riser fitted as a plane gave 67 degrees nose
    down, climbing at 17 nose up (tests/test_gazebo_depth_frames.py). For true depth only: a
    monocular model's depth bends the plane (on real phone frames its tilt was up to 17 degrees
    off)."""
    rows, cols = depth.shape
    v = np.arange(rows - max(3, int(rows * rows_share)), rows)
    u = slice(int(cols * (0.5 - strip / 2)), int(cols * (0.5 + strip / 2)))
    z = np.nanmedian(np.where(np.isfinite(depth[v, u]), depth[v, u], np.nan), axis=1)
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 3:
        return None
    yn, inv = (v[ok] - cam.cy) / cam.fy, 1.0 / z[ok]
    a, b = np.polyfit(yn, inv, 1)
    if np.sqrt(np.mean((inv - (a * yn + b)) ** 2)) / np.mean(inv) > residual:
        return None
    if abs(1.0 / math.hypot(a, b) - cam.height_m) > height_tol_m:
        return None
    pitch = math.atan2(b, a) - cam.pitch_rad
    return pitch if abs(pitch) <= MAX_PITCH_RAD else None


class PitchHold:
    """The last pitch found while climbing, kept for a short time (#171). At 39 degrees nose up
    the bottom rows of a Gazebo stairs frame are not one plane, `floor_pitch` gives none, and
    reading with pitch 0 made a drop at 0 m that stopped the chair mid-flight. The pitch from a
    frame or two before is within a few degrees, so it is used for up to `hold_s` (0.45 s: two
    frames 0.2 s apart), then dropped. It is short because the held pitch is wrong once the chair
    levels out: a real drop on level floor, read with a held nose-up pitch, reads as stairs up at
    0 m. A 1 s hold did that for 1 s; at 0.45 s a drop is read right from half a second after the
    last climbing pitch, but within the hold it can still be misread.

    Only a climbing pitch (more than `min_rad` either way) is kept. On level ground nothing is
    held, so a drop is still read with pitch 0 and still reads DROP: holding there could hide
    one. A level pitch found clears what was held, so the top of the stairs is read level at
    once. Not a guess: nothing is held that was not measured (IMU or floor plane). The held pitch
    is not removed when the chair levels out and `floor_pitch` finds no plane (the IMU is lost):
    only a pitch found, or `hold_s`, ends it.

    `after_climb` says the hold has run out on a nose-up (climbing) pitch and no pitch has been
    found since: the chair may still be pitched nose up, so read with pitch 0 its view is not to
    be trusted (classify). It is not set when nothing was held: a level chair whose floor plane
    is not found (the top edge of a flight down in the bottom rows) is read as before."""

    def __init__(self, hold_s: float = 0.45, min_rad: float = math.radians(6)):
        self.hold_s, self.min_rad = hold_s, min_rad
        self.last: tuple[float, float] | None = None  # (pitch, seconds when found)
        self.after_climb = False  # the hold ran out on a nose-up pitch, none found since

    def pitch(self, now_s: float, found: float | None) -> float:
        """`found` (IMU or floor plane) if any, else the held pitch if recent, else 0."""
        if found is not None:
            self.last = (found, now_s) if abs(found) > self.min_rad else None
            self.after_climb = False
            return found
        if self.last is not None and 0 <= now_s - self.last[1] <= self.hold_s:
            return self.last[0]
        if self.last is not None and self.last[0] < 0:  # REP 103: nose up is negative
            self.after_climb = True
        self.last = None
        return 0.0


class PitchRate:
    """How fast the chair's pitch changes (rad/s), from the motion reports of the last window_s:
    from the oldest of them to the newest. 0 with fewer than two, or none apart in time: unknown
    is read as steady, so a drop is still read as one (read_ground)."""

    def __init__(self, window_s: float = 0.2):
        self.window_s = window_s
        self.seen: deque[tuple[float, float]] = deque()  # (seconds, pitch), oldest first

    def add(self, t_s: float, pitch: float) -> None:
        if self.seen and t_s < self.seen[-1][0]:  # out of order: start again
            self.seen.clear()
        self.seen.append((t_s, pitch))
        while t_s - self.seen[0][0] > self.window_s:
            self.seen.popleft()

    def rad_s(self) -> float:
        if len(self.seen) < 2 or self.seen[-1][0] <= self.seen[0][0]:
            return 0.0
        (t0, p0), (t1, p1) = self.seen[0], self.seen[-1]
        return (p1 - p0) / (t1 - t0)
