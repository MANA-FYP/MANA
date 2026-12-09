"""Low things lying on the floor in the path, from the 3D camera: a cable, a bottle, litter.

structure.py reports what stands at least 3 cm above the floor (more further off), in 10 cm cells
of a depth image smoothed by a 3 x 3 median. A cable one or two pixels thick does not survive that
median, and a bottle lying down fills too little of a cell. This module looks for them with a
threshold set by the depth noise instead. Pure numpy.

How it works:
1. Every valid pixel, unsmoothed, becomes a point in the level frame (structure.points): ahead,
   left and height. Only the device's corridor counts, with far_m more on each side to compare
   with, out to max_range_m.
2. The points go in a grid of cell_m squares. Each cell keeps its highest point.
3. A point is a bump when it stands above the floor on both sides of it, along the path (the
   cells near_m to far_m before and after it) or across it (the same, left and right). The floor
   on a side is the mean of those cells' highest points. A ramp, a step, a curb or stairs rise in
   one direction only, so their points are never above both sides: none is a bump. A thing wider
   than 2 x near_m both ways is not a bump either; structure.py reports those from 3 cm.
4. A bump counts when it is higher than min_height_m and than k_sigma depth noise sigmas at its
   distance from the camera. The noise is the larger of noise_per_m2 (the sensor's, sigma per
   square metre of range: a stereo camera of the D435 class is about 0.0035, so 3 sigma is 1.4 cm
   at 1.15 m and 4.2 cm at 2 m) and the spread measured in the frame itself (how far points stray
   from the floor on their sides), so a noisier sensor or floor raises the threshold by itself.
5. A 10 cm cell of the corridor with min_points bumps or more is hit; cells beside anything taller
   than max_height_m above the floor of the path (a wall's foot, a person's feet) are
   structure.py's, not this module's. That floor follows a ramp (_floor_line), so on a ramp up
   a low thing is not taken for a tall one because the floor under it is higher. The
   nearest hit is the hazard, with its bearing so the guidance can pick a side.
6. Persist: a hazard is reported once seen in need of the last frames frames, each within gap_m
   of the one before, so a single noisy frame never stops the device.

Gazebo's depth camera has no noise, so the simulated runs show what the geometry allows with the
sensor noise of noise_per_m2, not a real sensor's behaviour.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from mana_perception.depth import Camera
from mana_perception.structure import way_points

LABEL = "something on the floor"
ACROSS = "something low across the path"  # spans the corridor, with no way round (depth_node)


@dataclass(frozen=True)
class Settings:
    device_width_m: float = 0.7  # as structure.Settings
    margin_m: float = 0.05
    min_range_m: float = 0.3
    max_range_m: float = 2.5  # further off, the noise hides anything this low
    body_m: float = 0.0  # the device's own front, ahead of the camera (structure.Settings)
    cell_m: float = 0.02
    near_m: float = 0.08  # the floor either side is compared from this far from the point
    far_m: float = 0.25  # to this far
    min_side: int = 3  # cells with points on a side, or that side is not known
    # the lowest bump reported, however clean the depth: just above the 6.4 mm change in level a
    # floor may have with no ramp or bevel (ADA 303.2), so a floor that meets the code is clear
    min_height_m: float = 0.007
    noise_per_m2: float = 0.0035  # the sensor's depth noise: sigma = this x range squared
    k_sigma: float = 3.0
    max_height_m: float = 0.15  # taller things are structure.py's: a step, a platform, a wall
    # the steepest the floor ahead is taken to rise from the floor under the camera, when telling
    # what is too tall: 1:6, steeper than any ramp a wheelchair route has (ADA 405.2 allows 1:12)
    floor_rise: float = 1 / 6
    straight_m: float = 0.005  # the floor line this near a straight line over far_m is a ramp
    block_m: float = 0.1  # the cells counted for a hit
    min_points: int = 3


DEFAULTS = Settings()


@dataclass(frozen=True)
class Hazard:
    distance_m: float  # ahead of the camera, to its near side
    bearing_rad: float  # positive to the left (REP 103)
    height_m: float  # its top above the floor beside it


def _box_sum(table: np.ndarray, r0, r1, c0, c1) -> np.ndarray:
    """Sum over the window rows i+r0..i+r1, columns j+c0..j+c1 of every cell, from a summed-area
    table padded with a leading row and column of zeros; the window is cut at the grid's edge."""
    rows, cols = table.shape[0] - 1, table.shape[1] - 1
    i = np.arange(rows)[:, None]
    j = np.arange(cols)[None, :]
    a0, a1 = np.clip(i + r0, 0, rows), np.clip(i + r1 + 1, 0, rows)
    b0, b1 = np.clip(j + c0, 0, cols), np.clip(j + c1 + 1, 0, cols)
    return table[a1, b1] - table[a0, b1] - table[a1, b0] + table[a0, b0]


def _sides(top: np.ndarray, st: Settings, along: bool) -> np.ndarray:
    """The floor beside each cell, the higher of its two sides (NaN where either is not known).
    A side is the mean of a line of cells, in the cell's own line or the one either side of it,
    whichever is highest: a riser's face lies in one line of cells and its top in the next, so a
    point on the face is never above its own top."""
    seen = np.isfinite(top)
    sums = np.pad(np.where(seen, top, 0.0).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    counts = np.pad(seen.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n1, n2 = round(st.near_m / st.cell_m), round(st.far_m / st.cell_m)
    out = []
    for lo, hi in ((-n2, -n1), (n1, n2)):
        side = np.full(top.shape, np.nan)
        for k in (-1, 0, 1):
            w = (lo, hi, k, k) if along else (k, k, lo, hi)
            n = _box_sum(counts, *w)
            with np.errstate(invalid="ignore", divide="ignore"):
                side = np.fmax(side, np.where(n >= st.min_side, _box_sum(sums, *w) / n, np.nan))
        out.append(side)
    return np.maximum(out[0], out[1])  # NaN when either side is NaN


def _ramp_slope(line: np.ndarray, st: Settings) -> np.ndarray:
    """The floor's slope at each row where the floor line is straight (a ramp): each row from
    far_m / 2 before it to far_m / 2 after it lies within straight_m of halfway between the rows
    far_m either side of it, and of halfway between those far_m / 2 either side. Else 0 (a step,
    a curb, stairs, or not seen). At most floor_rise either way."""
    n = round(st.far_m / st.cell_m)
    g = np.zeros(line.size)
    if line.size <= 2 * n:
        return g
    before, here, after = line[: -2 * n], line[n:-n], line[2 * n :]
    h = n // 2
    near_before, near_after = line[n - h : -n - h], line[n + h : len(line) - n + h]
    with np.errstate(invalid="ignore"):
        straight = (np.abs(here - (before + after) / 2.0) <= st.straight_m) & (
            np.abs(here - (near_before + near_after) / 2.0) <= st.straight_m
        )
    # and so are the rows far_m / 2 either side: a step's own row is halfway between its ends,
    # and a row of stairs may line up by chance, while a ramp's rows all are
    run = np.convolve(straight.astype(float), np.ones(2 * h + 1), mode="same")
    straight = run >= 2 * h + 1
    with np.errstate(invalid="ignore"):
        g[n:-n] = np.where(straight, (after - before) / (2 * n * st.cell_m), 0.0)
    return np.clip(np.nan_to_num(g), -st.floor_rise, st.floor_rise)


def _floor_line(i, j, height, rows: int, cols: int, st: Settings):
    """The floor's height at each row of cells along the path, to tell what is too tall to be a
    low thing: in each row the low quarter of its cells' highest points, the median of that over
    far_m before and after the row, then the lowest of the medians over far_m before it, at most
    a floor_rise ramp from the floor under the camera. A ramp keeps its shape in a median; a cable
    or a bottle lying across the path fills a few rows of the window only, so it is not taken for
    the floor. 0 where no row near is seen. Also the medians themselves (NaN where not seen)."""
    top = np.full((rows, cols), -np.inf)
    np.maximum.at(top, (i, j), height)
    top[np.isinf(top)] = np.nan
    seen = np.isfinite(top).sum(1) >= st.min_side
    row = np.full(rows, np.nan)
    if seen.any():
        row[seen] = np.nanpercentile(top[seen], 25, axis=1)
    n = round(st.far_m / st.cell_m)
    line = np.full(rows, np.nan)
    for r in range(rows):
        w = row[max(0, r - n) : r + n + 1]
        if np.isfinite(w).any():
            line[r] = np.nanmedian(w)
    # the lowest of it over far_m before the row: a riser stands above the tread before it, so
    # stairs stay tall, while a ramp's floor is under-read by its slope over far_m only
    out = np.zeros(rows)
    for r in range(rows):
        w = line[max(0, r - n) : r + 1]
        if np.isfinite(w).any():
            out[r] = np.nanmin(w)
    # and never above a floor_rise ramp from the floor under the camera: rows filled by a riser
    # or a wall from the first row on have no floor before them to fall back to
    ahead = st.min_range_m + (np.arange(rows) + 0.5) * st.cell_m
    return np.minimum(out, st.floor_rise * ahead), line


def find(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    chair_roll_rad: float = 0.0,
) -> Hazard | None:
    """The nearest low thing on the floor in the device's corridor in one depth image, or None.
    cam, chair_pitch_rad and chair_roll_rad as for structure.find."""
    return nearest(*hits(depth, cam, settings, chair_pitch_rad, chair_roll_rad), settings)


def nearest(a, y, b, settings: Settings = DEFAULTS, across_m: float | None = None):
    """The nearest of the hits (hits()) within across_m either side of straight ahead (default:
    the device's corridor), or None."""
    half = settings.device_width_m / 2.0 + settings.margin_m if across_m is None else across_m
    on = np.abs(y) <= half
    if not on.any():
        return None
    a, y, b = a[on], y[on], b[on]
    row = np.floor((a - settings.min_range_m) / settings.block_m)
    sel = row == row.min()  # the nearest row of blocks with a hit
    distance = float(np.percentile(a[sel], 5))
    return Hazard(distance, math.atan2(float(np.median(y[sel])), distance), float(b[sel].max()))


def cloud(a, y, b, camera_height_m: float, x_m: float = 0.0, z_m: float = 0.0) -> np.ndarray:
    """The hits (hits()) as points for a planner's costmap (Nav2's obstacle layer), in a frame on
    the device with the camera x_m ahead of its origin and z_m above it (depth_link on base_link):
    x ahead, y left, z up, one float32 row per point, each at its height above the floor beside
    it. The level frame's points: the device's own pitch and roll are left out, as in hits()."""
    return np.column_stack((a + x_m, y, z_m - camera_height_m + b)).astype(np.float32)


def spans(y, settings: Settings = DEFAULTS) -> bool:
    """The hits reach across the device's whole corridor, from one edge to the other (within a
    block) with no gap of two blocks: a cable or a hose across the path, not things to go round."""
    half = settings.device_width_m / 2.0 + settings.margin_m
    y = np.sort(y[np.abs(y) <= half])
    edge = half - settings.block_m
    return bool(
        y.size
        and y[0] <= -edge
        and y[-1] >= edge
        and np.diff(y, prepend=y[0]).max() < 2 * settings.block_m
    )


def label(spanning: bool, way) -> str:
    """ACROSS ("no way round") for a low thing across the whole corridor only when no move gets
    round it and every move looked at went into a corridor seen blocked; else LABEL. A 1.6 m cable
    1.1 m ahead on an open plaza filled the SAHARA chair's view, the moves past its ends went into
    floor the standing chair could not see, and the chair said "no way round" with paving clear for
    metres either side (Gazebo, campus5 game, 5 Dec). way: structure.lanes() of the same frame."""
    no_move = not (way.left_shift_m or way.right_shift_m)
    return ACROSS if spanning and no_move and not way.round_unseen else LABEL


def hits(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
    chair_roll_rad: float = 0.0,
    across_m: float | None = None,
):
    """The ahead, left and height of every point of a low thing on the floor in one depth image
    (steps 1 to 5 above), out to across_m either side of straight ahead (default: the device's
    corridor), as numpy arrays."""
    st = settings
    half = st.device_width_m / 2.0 + st.margin_m
    across = half if across_m is None else across_m
    none = (np.empty(0), np.empty(0), np.empty(0))
    ahead, left, height, own = way_points(depth, cam, chair_pitch_rad, chair_roll_rad, False)
    wide = across + st.far_m
    keep = (np.abs(left) < wide) & (ahead >= st.min_range_m) & (ahead < st.max_range_m)
    # the device's own front is only in its own corridor (structure.find)
    keep &= (own >= st.body_m) | (np.abs(left) > half)
    ahead, left, height = ahead[keep], left[keep], height[keep]
    if ahead.size == 0:
        return none
    rows = math.ceil((st.max_range_m - st.min_range_m) / st.cell_m)
    cols = math.ceil(2 * wide / st.cell_m)
    i = np.clip(((ahead - st.min_range_m) / st.cell_m).astype(int), 0, rows - 1)
    j = np.clip(((left + wide) / st.cell_m).astype(int), 0, cols - 1)
    # tall is measured from the floor of the path, not from the level of the floor under the
    # camera: on a ramp up the floor ahead is higher, and a low thing there would read tall
    floor, line = _floor_line(i, j, height, rows, cols, st)
    above = height - floor[i]
    slope = _ramp_slope(line, st)
    tall = np.zeros((rows, cols), bool)
    tall[i[above > st.max_height_m], j[above > st.max_height_m]] = True
    low = above <= st.max_height_m
    i, j, ahead, left, height = i[low], j[low], ahead[low], left[low], height[low]
    if height.size == 0:
        return none
    top = np.full((rows, cols), -np.inf)
    np.maximum.at(top, (i, j), height)
    top[np.isinf(top)] = np.nan
    # the higher side along the path is the uphill one on a ramp, higher than the floor under the
    # point by the slope over the distance to that side: take it off, or every bump on a ramp
    # reads low (1.3 to 1.5 cm on 1:12) and a cable there is lost
    floor_along = _sides(top, st, along=True)[i, j]
    floor_along = floor_along - np.abs(slope[i]) * (st.near_m + st.far_m) / 2.0
    floor_across = _sides(top, st, along=False)[i, j]
    bump = np.fmax(height - floor_along, height - floor_across)  # NaN only when neither is known
    rng2 = ahead**2 + (cam.height_m - height) ** 2  # range from the camera, squared
    known = np.isfinite(bump)
    sigma = st.noise_per_m2
    if known.sum() >= 50:  # the noise in this frame, from how far points stray from their floor
        r = bump[known] / rng2[known]
        sigma = max(sigma, 1.4826 * float(np.median(np.abs(r - np.median(r)))))
    need = np.maximum(st.min_height_m, st.k_sigma * sigma * rng2)
    up = known & (bump > need)
    # a bump next to something tall is the foot of a wall, a post or a person: structure.py's
    pad = round(st.near_m / st.cell_m)
    table = np.pad(tall.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    near_tall = _box_sum(table, -pad, pad, -pad, pad) > 0
    up &= ~near_tall[i, j] & (np.abs(left) <= across)
    if not up.any():
        return none
    a, y, b = ahead[up], left[up], bump[up]
    bi = np.floor((a - st.min_range_m) / st.block_m).astype(int)
    bj = np.floor((y + half) / st.block_m).astype(int) + 500  # blocks lined up on the corridor's
    key = bi * 1000 + bj
    keys, counts = np.unique(key, return_counts=True)
    sel = np.isin(key, keys[counts >= st.min_points])
    return a[sel], y[sel], b[sel]


class Persist:
    """A hazard once it was seen in `need` of the last `frames` frames, each within gap_m (ahead
    and across) of the one seen before it; else None."""

    def __init__(self, need: int = 3, frames: int = 5, gap_m: float = 0.3):
        self.need, self.gap_m = need, gap_m
        self.seen: deque[Hazard | None] = deque(maxlen=frames)

    def see(self, h: Hazard | None) -> Hazard | None:
        self.seen.append(h)
        if h is None:
            return None
        run, last = 1, h
        for prev in reversed(list(self.seen)[:-1]):
            if prev is None:
                continue
            if (
                abs(prev.distance_m - last.distance_m) <= self.gap_m
                and abs(side(prev) - side(last)) <= self.gap_m
            ):
                run, last = run + 1, prev
        return h if run >= self.need else None


class PersistHits:
    """The hits (hits()) seen where low things were seen in `need` of the last `frames` frames:
    a hit is kept when its block (block_m square, ahead and across), or one within gap_m of it
    for each frame back (as Persist: gap_m from one frame to the next), held hits in that many
    frames, this one included. Persist holds back the nearest hazard alone; a planner's costmap
    that never clears what the camera marks needs each point held back, or a thing seen in one
    frame stays in it for good (review of #369)."""

    def __init__(self, need: int = 3, frames: int = 5, gap_m: float = 0.3, block_m: float = 0.1):
        self.need, self.block_m = need, block_m
        self.reach = round(gap_m / block_m)
        self.seen: deque[np.ndarray] = deque(maxlen=frames)

    def see(self, a: np.ndarray, y: np.ndarray, b: np.ndarray):
        cells = np.column_stack((np.floor(a / self.block_m), np.floor(y / self.block_m))).astype(
            int
        )
        self.seen.append(cells)
        if not a.size:
            return a, y, b
        every = np.concatenate(self.seen)
        lo = every.min(0)
        count = np.zeros(len(cells), int)
        for back, frame in enumerate(reversed(self.seen)):
            # a thing 0.1 m nearer a frame (1 m/s at 10 Hz) was 0.4 m further four frames back:
            # one reach for every frame back, or a thin cable the chair drives at went unheld
            grid = np.zeros(every.max(0) - lo + 1)
            grid[tuple((frame - lo).T)] = 1.0
            table = np.pad(grid.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            r = self.reach * max(back, 1)
            count += _box_sum(table, -r, r, -r, r)[tuple((cells - lo).T)] > 0
        held = count >= self.need
        return a[held], y[held], b[held]


def side(h: Hazard) -> float:
    """How far to the left of the line straight ahead a hazard is (negative: to the right)."""
    return h.distance_m * math.sin(h.bearing_rad)
