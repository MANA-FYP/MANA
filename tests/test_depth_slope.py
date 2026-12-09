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


def read_over_the_slope(deg, every=0.25, ground=None, ys=None):
    """(y, reading) at every 25 cm from 4 m before the slope to 2 m past it, wheels, the chair
    pitched by its two axles, the camera as the mount puts it, depth_node told that pitch.
    ground is (run, height) when it is not the slope with its deck, ys the chair's places."""
    run, height = ground or slope_ground(deg)
    mx, _y, mz, *_ = SENSORS["depth_link"]
    out = []
    if ys is None:
        ys = np.arange(8.0, 12.0 + 2 * run + DECK_M + 2.0, every)
    for y in ys:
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


def test_no_hazard_at_zero_on_the_15_degree_slope_every_5_cm():
    # the truth drive in Gazebo (slope leg, chair centre y 8 to 21 on the campus slope, foot at
    # y = 12): main read a curb at 0 m on the down slope, 2.3 to 3.0 m past the deck, which is
    # where the chair stood still for 35 s (y = 20.4), and stairs up at 0 m on the up slope. Every
    # 5 cm over the whole slope, deck and foot, nothing may read a hazard at 0 m.
    run, height = slope_ground(15)
    ys = np.arange(11.0, 12.0 + 2 * run + DECK_M + 1.5, 0.05)
    bad = [
        (y, r.ground)
        for y, r in read_over_the_slope(15, ground=(run, height), ys=ys)
        if r.ground not in (dp.FLAT, dp.RAMP) and r.distance_m == 0.0
    ]
    assert not bad, bad


def test_standing_on_the_down_slope_reads_a_ramp_or_flat():
    # the pose where the truth drive stood still: 2.4 m down the slope, 0.57 m from its foot
    run, height = slope_ground(15)
    y = 12.0 + run + DECK_M + 2.4
    ((_, r),) = read_over_the_slope(15, ground=(run, height), ys=[y])
    assert r.ground in (dp.FLAT, dp.RAMP), r


def crest_ground(deg, drop_m):
    """A slope that climbs RISE_M at deg from y = 12 and ends in a drop of drop_m at its crest,
    level beyond: (the crest's y, (run, height))."""
    run = RISE_M / math.tan(math.radians(deg))
    crest = 12.0 + run
    ys = np.arange(0.0, 40.0, STEP)
    table = np.where(ys < crest, np.clip((ys - 12.0) / run, 0, 1) * RISE_M, RISE_M - drop_m)
    return crest, (
        run,
        lambda y: table[np.clip(np.round(np.asarray(y) / STEP).astype(int), 0, len(ys) - 1)],
    )


def read_up_to_the_crest(deg, drop_m, nearest=0.35):
    """(metres from the chair's centre to the crest, reading) every 5 cm, from 4 m out to nearest:
    the front axle, 0.3 m ahead of the centre, is still on the slope."""
    crest, ground = crest_ground(deg, drop_m)
    ys = np.arange(crest - 4.0, crest - nearest + 1e-9, 0.05)
    return [
        (round(float(crest - y), 2), r) for y, r in read_over_the_slope(deg, ground=ground, ys=ys)
    ]


# The nearest crest-to-chair distance (m) at which the reader on main read the drop or curb at the
# crest as no hazard, so far as the frame is within 2 m (inf: every frame read a hazard). Main
# reads the 15 degree ramp itself as stairs, which is why its misses there reach so far.
MAIN_NEAREST_MISS = {
    (12, 0.15): 0.7,
    (12, 0.3): math.inf,
    (14, 0.15): 0.6,
    (14, 0.3): math.inf,
    (15, 0.15): 0.45,
    (15, 0.3): 0.95,
}


@pytest.mark.parametrize("deg,drop_m", list(MAIN_NEAREST_MISS))
def test_a_drop_or_curb_right_after_the_crest_is_read_as_far_as_before(deg, drop_m):
    # the chair pitched nose up on the slope, the ground past the crest lower by drop_m: the plane
    # carried on from the chair makes that lower ground look like a slope down, and it must not be
    # taken for a ramp. Frames every 5 cm until the front axle is at the edge.
    hazards = (dp.DROP, dp.CURB, dp.STAIRS_DOWN)
    misses = [
        e for e, r in read_up_to_the_crest(deg, drop_m) if e < 2.0 and r.ground not in hazards
    ]
    assert min(misses, default=math.inf) >= MAIN_NEAREST_MISS[(deg, drop_m)], misses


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


@pytest.mark.parametrize("deg", [5, 7, 10])
@pytest.mark.parametrize("going", [1, -1], ids=["up", "down"])
@pytest.mark.parametrize(
    "height, at", [(-0.08, 1.6), (-0.15, 1.6), (-0.10, 1.2), (0.10, 1.2), (0.15, 1.6)]
)
def test_a_step_on_a_ramp_is_as_tall_as_it_is(deg, going, height, at):
    """A step on a ramp the chair is on, up or down it: a curb of its own height, measured from the
    ramp's line, not from level. From level, going up, a step down was short by the slope times
    the ground hidden behind it (8 cm at 10 degrees read nothing), and going down, too tall (15 cm
    read a drop)."""
    rise = going * math.tan(math.radians(deg))
    r = read(lambda y: rise * y + height * (y >= at), -going * math.radians(deg))
    assert r.ground == dp.CURB and r.distance_m == pytest.approx(at, abs=0.05)
    assert r.step_height_m == pytest.approx(abs(height), abs=0.01)


@pytest.mark.parametrize("deg", [7, 10])
@pytest.mark.parametrize("going", [1, -1], ids=["up", "down"])
@pytest.mark.parametrize("height", [-0.06, 0.06, -0.10, 0.10])
def test_a_step_where_a_ramp_ends_on_level_ground_is_as_tall_as_it_is(deg, going, height):
    """A lip or a step where the ramp the chair is on ends, with level ground past it: measured
    from the ramp's line carried past the edge, a 6 cm one at 10 degrees read as nothing (review
    of #459). The far side's own line, level, is the one carried back to the edge."""
    rise = going * math.tan(math.radians(deg))
    r = read(lambda y: np.where(y < 1.6, rise * y, rise * 1.6 + height), -going * math.radians(deg))
    assert r.ground == dp.CURB and r.distance_m == pytest.approx(1.6, abs=0.05)
    assert r.step_height_m == pytest.approx(abs(height), abs=0.015)
