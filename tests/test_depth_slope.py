"""The 3D camera reader on slopes up to 15 degrees, the supervisor's specification, and on what
must still not read as a ramp: curbs, stairs, drops.

Frames are rendered with the simulation chair's own camera (as tests/test_sim_route_depth.py does)
on wheels: a 0.8 m rise up a slope, a level deck, and down again, the chair pitched by its two
axles at every 25 cm. No ROS, no Gazebo.
"""

import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for package in ("mana_perception", "mana_sim"):
    sys.path.insert(0, str(ROOT / "src" / package))

from mana_sim.frames import SENSORS, SETTLED_CHASSIS_M, depth_mount  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

MODEL = (ROOT / "src" / "mana_sim" / "models" / "mana_chair" / "model.sdf").read_text()
AXLE_M = 0.3  # the axles ahead of and behind the chassis, as tests/test_sim_route_depth.py
RISE_M, DECK_M, STEP = 0.8, 3.0, 0.005


def sim_camera() -> dp.Camera:
    block = re.search(r'<sensor name="depth_camera".*?</sensor>', MODEL, re.S).group(0)
    hfov = float(re.search(r"<horizontal_fov>([\d.]+)", block).group(1))
    cols = int(re.search(r"<width>(\d+)", block).group(1))
    rows = int(re.search(r"<height>(\d+)", block).group(1))
    height, pitch = depth_mount()
    return dp.Camera.from_fov(cols, rows, hfov, height, pitch)


CAM = sim_camera()
ROWS, COLS = round(2 * CAM.cy + 1), round(2 * CAM.cx + 1)


def slope_ground(deg):
    """The height along a path that starts level at 0, climbs RISE_M at deg, has a level deck and
    comes down again, as a function of the distance along it."""
    run = RISE_M / math.tan(math.radians(deg))
    ys = np.arange(0.0, 40.0, STEP)
    up = np.clip((ys - 12.0) / run, 0, 1) * RISE_M
    down = np.clip((ys - (12.0 + run + DECK_M)) / run, 0, 1) * RISE_M
    table = up - down
    return run, lambda y: table[np.clip(np.round(np.asarray(y) / STEP).astype(int), 0, len(ys) - 1)]


def read_over_the_slope(deg, every=0.25):
    """(y, reading) at every 25 cm from 4 m before the slope to 2 m past it, wheels, the chair
    pitched by its two axles, the camera as the mount puts it, depth_node told that pitch."""
    run, height = slope_ground(deg)
    mx, _y, mz, *_ = SENSORS["depth_link"]
    out = []
    for y in np.arange(8.0, 12.0 + 2 * run + DECK_M + 2.0, every):
        rear, front = height(np.array([y - AXLE_M, y + AXLE_M]))
        pitch = -math.atan2(front - rear, 2 * AXLE_M)  # REP 103: nose up is negative
        cy = y + mx * math.cos(pitch) + mz * math.sin(pitch)
        cz = (rear + front) / 2 + SETTLED_CHASSIS_M["wheels"] - mx * math.sin(pitch)
        cz += mz * math.cos(pitch)
        floor = height(np.array([cy]))[0]
        seen = replace(CAM, height_m=cz - floor, pitch_rad=CAM.pitch_rad + pitch)
        image = syn.render(lambda a, cy=cy, floor=floor: height(cy + a) - floor, seen, ROWS, COLS)
        out.append((round(float(y), 2), dp.read_ground(image, CAM, chair_pitch_rad=pitch)))
    return out


@pytest.mark.parametrize("deg", [5, 10, 12, 14, 15, 16])
def test_a_slope_up_to_16_degrees_is_a_ramp_or_flat_never_a_hazard(deg):
    # up to 15 degrees is the specification; 16 is the margin. At most one stray frame, at the far
    # foot (a known limit, src/mana_perception/README.md), and none may read a hazard at 0 m.
    bad = [(y, r) for y, r in read_over_the_slope(deg) if r.ground not in (dp.FLAT, dp.RAMP)]
    assert len(bad) <= 1, bad
    assert not [b for b in bad if b[1].distance_m == 0.0], bad


# ---- what must still be a hazard, seen from the same camera, on level ground and on the slope


def read(ground, pitch=0.0):
    cam = dp.tilted(CAM, pitch) if pitch else CAM
    return dp.read_ground(syn.render(ground, cam, ROWS, COLS), CAM, chair_pitch_rad=pitch)


@pytest.mark.parametrize("height", [0.10, 0.15, 0.19])
def test_curbs_are_still_curbs(height):
    r = read(syn.step(1.0, height))
    assert r.ground == dp.CURB and r.step_height_m == pytest.approx(height, abs=0.03)


@pytest.mark.parametrize("count", [3, 12])
def test_stairs_are_still_stairs_up(count):
    r = read(syn.stairs(1.0, 0.17, run=0.28, count=count))
    assert r.ground == dp.STAIRS_UP


@pytest.mark.parametrize("height", [-0.3, -0.5])
def test_a_drop_is_still_a_drop(height):
    assert read(syn.step(1.0, height)).ground == dp.DROP


def test_a_platform_edge_is_a_drop():
    assert read(syn.step(1.5, -1.0)).ground == dp.DROP


def test_stairs_down_are_still_stairs_down_or_a_drop():
    r = read(syn.stairs(1.0, -0.17, run=0.28, count=4))
    assert r.ground in (dp.STAIRS_DOWN, dp.DROP)
