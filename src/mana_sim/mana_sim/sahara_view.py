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

import numpy as np

from mana_sim import surround as sr

STEP_UP = (2, 4)  # GroundReport STAIRS_UP, CURB
RISER_MAX_M = 0.25  # a step higher than this is not one the tracks take
BEFORE_M = 0.15  # the step's own edge, as the 3D camera places it, may be this much nearer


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
    """surround.solid() of ground-frame points, with on_steps' floor (a flight's rise) from a step
    up at step_x on (None: no step read ahead)."""
    if step_x is None or not len(pts):
        return sr.solid(pts, fp, st)
    near = pts[:, 0] < step_x - BEFORE_M
    return np.concatenate([sr.solid(pts[near], fp, st), sr.solid(pts[~near], fp, on_steps)])
