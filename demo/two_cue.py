"""A second cue before a drop from the phone's depth stops the walker from afar (pure numpy).

The depth model alone calls a glossy floor's mirrored lights and holes a drop. A real drop shows
in more than one way, so the depth's drop is `confirmed` when at least one other cue agrees:

- plane: the floor plane fitted by RANSAC on the lower rows of the picture breaks, either farther
  up the picture (the floor there is measured below the plane, across most of the path's width,
  in several rows) or at the person's feet (the whole near floor is lower than where it stands);
- steady: the depth in the drop's region agrees with itself over the last frames (the temporal
  check, demo.temporal_depth.DropConfirmer): glare flickers, a drop stays;
- stairs: the stairs detector sees a stairs-down box in the same second.

What the core does with an unconfirmed drop is in mana_core.decision (it stops inside the device's
own stopping distance and slows, "Uncertain ground ahead", beyond). Nothing here makes a drop into
"go": a drop that is not confirmed is reported as a drop, only marked.

    check = DropCheck()
    confirmed = check.update(seen, stairs_down_seen)   # once per depth image, in order
"""

from __future__ import annotations

import math

import numpy as np

from demo import depth as dz  # noqa: F401  (puts mana_perception on the path)
from demo import temporal_depth as td
from mana_perception import depth as dp  # noqa: E402

LOWER = 0.25  # the plane is fitted on this share of the picture's rows, at the bottom
BAND = (0.2, 0.8)  # and across these shares of its width
STEP_M = 0.15  # the floor farther up is measured at least this far below the plane: a break
NEAR_BREAK_M = 0.25  # the whole near floor is this much lower than where the person stands
WIDE = 0.6  # share of the band that must be below the plane in a row (glare blobs are narrower)
ROWS_BELOW = 3  # rows that must be broken, so one noisy row does not break the plane
INLIER_M = 0.04  # a pixel this near the plane is on the floor
INLIER_SHARE = 0.6  # the lower rows must be a coherent plane for it to be compared with
FAR_M = 15.0  # depth beyond this is the model's "far", not a surface it measured
# floor the plane puts nearer than this is always measured; no value there, or the model's far, is
# a hole as deep as a drop (as the reader, which reads the ground to 3 m: dp.Settings.max_range_m)
HOLE_M = 4.0
TILT_MAX_RAD = math.radians(25)  # the fitted floor may lean this far from the gravity direction
TRIES = 100


def _points(depth: np.ndarray, cam: dp.Camera, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Camera-frame points (x right, y down, z forward) of the pixels at rows v and columns u."""
    z = depth[np.ix_(v, u)]
    x = (u[None, :] - cam.cx) / cam.fx * z
    y = (v[:, None] - cam.cy) / cam.fy * z
    return np.stack([x, y, z], axis=-1).reshape(-1, 3)


def fit_floor(depth: np.ndarray, cam: dp.Camera, seed: int = 0):
    """The floor plane from the lower rows, by RANSAC: (unit normal pointing down, the camera's
    height above the plane, the share of the sampled pixels within INLIER_M of it); None when too
    few pixels have a depth. The normal is held within TILT_MAX_RAD of gravity, which the tilt of
    the phone gives."""
    rows, cols = depth.shape
    v = np.arange(int(rows * (1 - LOWER)), rows, 3)
    u = np.arange(int(cols * BAND[0]), int(cols * BAND[1]), 3)
    pts = _points(depth, cam, v, u)
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0) & (pts[:, 2] < FAR_M)]
    if len(pts) < 30:
        return None
    gravity = np.array([0.0, math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)])
    rng = np.random.default_rng(seed)
    pick = pts[rng.integers(0, len(pts), (TRIES, 3))]
    n = np.cross(pick[:, 1] - pick[:, 0], pick[:, 2] - pick[:, 0])
    norm = np.linalg.norm(n, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / np.where(norm > 1e-9, norm, np.nan)[:, None]
    n = np.where((n @ gravity < 0)[:, None], -n, n)  # pointing down
    d = np.einsum("ij,ij->i", n, pick[:, 0])
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(n).all(axis=1) & (n @ gravity >= math.cos(TILT_MAX_RAD)) & (d > 0)
    if not ok.any():
        return None
    near = np.abs(pts @ np.nan_to_num(n).T - d[None, :]) < INLIER_M  # (points, tries)
    count = np.where(ok, near.sum(axis=0), -1)
    inside = pts[near[:, int(np.argmax(count))]]
    if len(inside) < 10:
        return None
    centre = inside.mean(axis=0)
    normal = np.linalg.svd(inside - centre)[2][-1]  # the smallest direction of the inliers
    if normal @ gravity < 0:
        normal = -normal
    height = float(normal @ centre)
    if height <= 0 or normal @ gravity < math.cos(TILT_MAX_RAD):
        return None
    return normal, height, float(np.mean(np.abs(pts @ normal - height) < INLIER_M))


def plane_break(depth: np.ndarray, cam: dp.Camera) -> bool:
    """The floor plane of the lower rows breaks: the floor farther up is measured below it (or not
    measured at all where the plane says it would be) across most of the band in at least
    ROWS_BELOW rows, or the near floor is itself lower than the person's (an edge at the feet).
    False when the lower rows are not a coherent plane."""
    plane = fit_floor(depth, cam)
    if plane is None:
        return False
    normal, height, share = plane
    if share < INLIER_SHARE:
        return False
    if height > cam.height_m + NEAR_BREAK_M:
        return True
    rows, cols = depth.shape
    v = np.arange(0, int(rows * (1 - LOWER)))
    u = np.arange(int(cols * BAND[0]), int(cols * BAND[1]))
    pts = _points(depth, cam, v, u).reshape(len(v), len(u), 3)
    z = pts[..., 2]
    # where each pixel's ray meets the plane (its depth there): a pixel with no value or the
    # model's far, where the floor would be within HOLE_M, is a hole as deep as a drop (#306)
    xn, yn = (u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy
    down = normal[0] * xn[None, :] + normal[1] * yn[:, None] + normal[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        measured = np.isfinite(pts).all(axis=-1) & (z > 0) & (z < FAR_M)
        floor_z = np.where(down > 0, height / down, np.inf)
        below = measured & ((height - pts @ normal) < -STEP_M)
        below |= ~measured & (floor_z < HOLE_M)
    return int(np.sum(below.mean(axis=1) >= WIDE)) >= ROWS_BELOW


def edge_rows(cam: dp.Camera, rows: int, distance_m: float) -> tuple[float, float] | None:
    """The shares of the picture's rows, from the top, that show what lies past an edge at
    distance_m: from 0.1 m past it to 1.5 m past it (the lower floor, or the hole where the depth
    saw none); None when the distance is not known."""
    if not math.isfinite(distance_m):
        return None
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)

    def row(ahead):
        yn = (cam.height_m * c - ahead * s) / (ahead * c + cam.height_m * s)
        return min(max((cam.cy + yn * cam.fy) / rows, 0.0), 1.0)

    top, bottom = row(distance_m + 1.5), row(max(distance_m + 0.1, 0.05))
    return (top, bottom) if bottom - top > 0.05 else None


def confirm_drop(plane: bool, steady: bool, stairs: bool, need: int = 1) -> bool:
    """A drop the depth reads is confirmed when `need` other cues agree with it."""
    return plane + steady + stairs >= need


class DropCheck:
    """Runs the cues once per depth image, in order; keeps the last verdict for the dashboard."""

    def __init__(self, need_frames: int = 3, need: int = 1):
        self.temporal = td.DropConfirmer(need=need_frames)
        self.need = need
        self.cues: dict[str, bool] = {}

    def update(self, seen, stairs_down: bool = False) -> bool:
        """False only for a drop that fewer than `need` other cues confirm; True for anything else
        (nothing to confirm)."""
        r = seen.reading
        drop = r is not None and r.ground == dp.DROP
        region = None
        if drop and seen.cam is not None:
            band = edge_rows(seen.cam, seen.depth.shape[0], r.distance_m)
            region = None if band is None else (*band, td.PATH_REGION[2], td.PATH_REGION[3])
        steady = self.temporal.update(seen.depth, drop, region)
        if not drop:
            self.cues = {}
            return True
        plane = seen.cam is not None and plane_break(seen.depth, seen.cam)
        self.cues = {"plane": bool(plane), "steady": bool(steady), "stairs": bool(stairs_down)}
        return confirm_drop(plane, steady, stairs_down, self.need)
