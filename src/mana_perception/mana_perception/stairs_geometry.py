"""The shape of a flight of stairs from one 3D camera frame: riser height, tread depth, steps seen.

depth.py says there are stairs and how high the first step is. This module measures the flight
(phase V of the plan: recognise stairs and estimate their geometry). Pure numpy.

How it works:
1. Every valid pixel in the strip down the middle of the image becomes a point: how far ahead, and
   how high above the ground under the chair (depth.ground_points, with the chair's pitch in the
   camera). Each image row gives one sample, as its depth is the median across the strip.
2. Walking out from the chair, samples at the same height make a plateau (the floor, a tread). A
   plateau needs two samples that are a little apart along the path: the face of a wall has many
   samples at one distance and is no plateau.
3. A riser is the jump between two plateaus. Going up, the camera sees the riser's face, and its
   distance is where the samples on the face lie. Going down it sees the tread up to its nosing
   and then the one below, so the nosing is just past the last sample of the plateau.
4. The flight is the longest run of risers that climb (or fall) the same way, are each a plausible
   riser and are each a plausible tread apart. It needs at least two risers. Riser height is
   the median jump, tread depth is the distance from the first riser to the last over the number
   of treads between them, and the slope is rise over run.

Limits: the camera sees one row per few centimetres out past 2 m, so treads far away have too few
samples and the flight is cut there; the count is the steps seen, not all the flight has. Stairs
that start in the blind zone (nearer than about 0.4 m with the default mount) have their first
riser unseen, and the first one measured is the first in view. A stair with a carpet nose, a
curved flight or a spiral is not read: a bad fit gives None, not a wrong number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mana_perception.depth import DEFAULTS, Camera, Settings, ground_points, tilted

# Plausible stairs. Building codes: the International Building Code allows risers of 4 to 7 inches
# (0.10 to 0.18 m for public stairs, up to 7.75 inches = 0.197 m for private ones), and the ADA
# stair rules give treads of at least 11 inches (0.28 m); older and outdoor stairs run to about
# 0.22 m risers and 0.22 to 0.40 m treads. So the flight must have these as its medians.
RISER_RANGE_M = (0.10, 0.22)
TREAD_RANGE_M = (0.22, 0.40)
# Each single riser and tread is read with depth noise, so a flight is cut only past these.
RISER_SLOP_M = (0.07, 0.25)
TREAD_SLOP_M = (0.15, 0.50)
LEVEL_TOL_M = 0.025  # samples this close to a plateau's median are on it
MIN_SPAN_M = 0.05  # a plateau runs at least this far along the path
MIN_RISERS = 2
RISER_SPREAD_M = 0.05  # the risers of one flight differ by less than this (tallest less shortest)
FACE_SPREAD_M = 0.08  # samples on a riser's face are no farther apart than this along the path


@dataclass(frozen=True)
class StairGeometry:
    riser_height_m: float  # median rise of a step
    tread_depth_m: float  # going: run of a step, nosing to nosing
    steps: int  # risers seen in the flight (not all it has: far ones are out of sight)
    slope: float  # rise over run
    up: bool  # True going up, False going down
    distance_m: float  # ahead, to the first riser seen
    confidence: float  # 0 to 1: more risers and more even ones. A score, not a probability


def _plateaus(x, h):
    """Runs of consecutive samples at one height, as index lists, at least two samples long and
    MIN_SPAN_M of path. A lone sample off the plateau, with the next one back on it, is noise."""
    runs, cur = [], [0]
    for i in range(1, len(x)):
        level = np.median(h[cur])
        if abs(h[i] - level) <= LEVEL_TOL_M:
            cur.append(i)
        elif len(cur) >= 2 and i + 1 < len(x) and abs(h[i + 1] - level) <= LEVEL_TOL_M:
            continue
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    return [r for r in runs if len(r) >= 2 and x[r[-1]] - x[r[0]] >= MIN_SPAN_M]


def _risers(x, h):
    """(distance, height change) between each pair of neighbouring plateaus, nearest first."""
    runs = _plateaus(x, h)
    found = []
    for a, b in zip(runs[:-1], runs[1:], strict=True):
        dh = float(np.median(h[b]) - np.median(h[a]))
        between = np.arange(a[-1] + 1, b[0])
        face = x[between]
        if dh > 0 and face.size and face.max() - face.min() <= FACE_SPREAD_M:
            at = float(np.median(face))  # the riser's face seen from the front
        elif dh > 0:
            at = float((x[a[-1]] + x[b[0]]) / 2.0)
        else:  # the nosing is within a row's spacing past the last sample on the tread
            gap = np.diff(x[a[-4:]])
            at = float(x[a[-1]] + (np.median(gap) / 2.0 if gap.size else 0.0))
        found.append((at, dh))
    return found


def _flight(risers):
    """The longest run of risers that go the same way, each plausible with a plausible tread
    from the last, or []."""
    best, run = [], []
    for at, dh in risers:
        ok = RISER_SLOP_M[0] <= abs(dh) <= RISER_SLOP_M[1]
        if run and ok:
            same = dh * run[-1][1] > 0
            ok = same and TREAD_SLOP_M[0] <= at - run[-1][0] <= TREAD_SLOP_M[1]
        if not ok:
            run = [(at, dh)] if RISER_SLOP_M[0] <= abs(dh) <= RISER_SLOP_M[1] else []
        else:
            run = run + [(at, dh)]
        if len(run) > len(best):
            best = run
    return best


def stair_geometry(
    depth: np.ndarray,
    cam: Camera,
    settings: Settings = DEFAULTS,
    chair_pitch_rad: float = 0.0,
) -> StairGeometry | None:
    """The stairs ahead in one depth image, or None when there is no flight of at least two
    plausible risers. cam is the camera as mounted; chair_pitch_rad the chair's own pitch (REP 103:
    nose down is positive), as depth.read_ground takes it."""
    seen_by = tilted(cam, chair_pitch_rad) if chair_pitch_rad else cam
    ahead, height = ground_points(depth, seen_by, settings.strip)
    keep = (ahead >= settings.min_range_m) & (ahead < settings.max_range_m)
    samples = np.unique(np.column_stack([ahead[keep], height[keep]]), axis=0)  # one per row
    if len(samples) < 4:
        return None
    x, h = samples[:, 0], samples[:, 1]
    flight = _flight(_risers(x, h))
    if len(flight) < MIN_RISERS:
        return None
    at = np.array([a for a, _ in flight])
    rises = np.array([d for _, d in flight])
    riser = float(np.median(np.abs(rises)))
    tread = float((at[-1] - at[0]) / (len(at) - 1))
    spread = float(np.ptp(np.abs(rises)))
    if not (RISER_RANGE_M[0] <= riser <= RISER_RANGE_M[1]):
        return None
    if not (TREAD_RANGE_M[0] <= tread <= TREAD_RANGE_M[1]) or spread > RISER_SPREAD_M:
        return None
    confidence = min(1.0, len(flight) / 4.0) * (1.0 - spread / RISER_SPREAD_M)
    return StairGeometry(
        riser, tread, len(flight), riser / tread, bool(rises[0] > 0), float(at[0]), confidence
    )
