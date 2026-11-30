"""The 3D camera's structure reader on a flight of stairs going down (Gazebo, 30 Nov).

The simulated chair on tracks stopped briefly part way down the 12-riser campus flight with
"Obstacle ahead": pitched nose down at the flight's slope, a nosing met a few degrees off the
flight's axis crosses a bin diagonally, so one side of the path is a riser above the other, and
that was read as a wall 0.4 to 0.9 m ahead. Pure numpy, no torch or cv2.

The frames are rendered here: a ray marched through the flight's height field, the camera
riding the nosing line at the chair's pitch.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for package in ("mana_perception", "mana_sim"):
    sys.path.insert(0, str(ROOT / "src" / package))

from mana_sim.frames import depth_mount  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_perception import structure as st  # noqa: E402

RISER, TREAD, RISERS = 0.17, 0.33, 12  # the campus flight (mana_sim.campus)
COLS, ROWS = 160, 120
HEIGHT, TILT = depth_mount()
CAM = dp.Camera.from_fov(COLS, ROWS, math.radians(87.0), HEIGHT, TILT)
CHAIR = st.Settings(body_m=0.75, device_width_m=0.8)  # as world.launch.py sets the node
STOP_M = 0.8  # decision.Limits.obstacle_stop_m


def steps(x):
    """Height of the flight ahead of its top edge (x from the edge, along the flight)."""
    return np.where(x > 0, -RISER * np.clip(np.ceil(x / TREAD - 1e-9), 0, RISERS), 0.0)


def render(pitch, past, yaw_deg=0.0, boxes=()):
    """Depth of the flight seen from `past` m beyond its top edge, the chair pitched `pitch`
    nose down, riding the nosing line, turned yaw_deg off the flight's axis. A box is (ahead from
    the camera, half width, height above the step under it)."""
    cz = -RISER / TREAD * max(past, 0.0) + HEIGHT / math.cos(pitch)
    c, s = math.cos(CAM.pitch_rad + pitch), math.sin(CAM.pitch_rad + pitch)
    yn = (np.arange(ROWS)[:, None] - CAM.cy) / CAM.fy
    xn = (np.arange(COLS)[None, :] - CAM.cx) / CAM.fx
    shape = (ROWS, COLS)
    ahead, left, down = (np.broadcast_to(q, shape) for q in (c - yn * s, -xn, yn * c + s))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    ahead, left = ahead * cy - left * sy, ahead * sy + left * cy
    z = np.arange(0.05, 5.0, 0.008)[:, None]
    image = np.full((ROWS, COLS), np.inf)
    for r in range(ROWS):
        x, y = past + z * ahead[r], z * left[r]
        top = steps(x)
        top = np.where(np.abs(y) > 1.5, 9.0, top)  # the stairwell's walls
        for at, half, tall in boxes:
            x0 = past + at
            inside = (x >= x0) & (x <= x0 + 0.3) & (np.abs(y) <= half)
            top = np.where(inside, np.maximum(top, steps(x0) + tall), top)
        hit = cz - z * down[r] <= top
        image[r] = np.where(hit.any(0), z[hit.argmax(0), 0], np.inf)
    return image


# (pitch, metres past the top edge, degrees off the flight's axis): the Gazebo poses
POSES = [(0.48, 1.1, 6.0), (0.45, 0.5, 4.0), (0.6, 2.7, 4.0)]


@pytest.mark.parametrize(("pitch", "past", "yaw"), POSES)
def test_the_risers_ahead_of_a_chair_pitched_down_a_flight_are_not_a_wall(pitch, past, yaw):
    found = st.find(render(pitch, past, yaw), CAM, CHAIR, pitch)
    assert found is None or found.distance_m > STOP_M + CHAIR.body_m, found


@pytest.mark.parametrize(("pitch", "past"), [(0.48, 1.1), (0.48, 2.7)])
def test_a_tall_box_standing_on_the_flight_is_still_an_obstacle(pitch, past):
    found = st.find(render(pitch, past, 0.0, [(1.0, 0.25, 1.7)]), CAM, CHAIR, pitch)
    assert found is not None and found.distance_m == pytest.approx(1.0, abs=0.15), found


def test_level_ground_ahead_of_a_level_chair_has_no_obstacle():
    assert st.find(render(0.0, -3.0), CAM, CHAIR, 0.0) is None


def test_below_flight_pitch_a_low_object_is_still_an_obstacle():
    """Pitched like a chair on a steep ramp (0.26 rad, under flight_pitch_rad), a riser-high box
    ahead is still reported: the nosing skip is for flights only, not slopes."""
    pitch = 0.26
    assert pitch < st.Settings().flight_pitch_rad
    found = st.find(render(0.0, -3.0, 0.0, [(1.0, 0.25, 0.2)]), CAM, CHAIR, pitch)
    assert found is not None
