"""Tests for the stair geometry reader (mana_perception.stairs_geometry). Pure numpy, no ROS.

The depth frames are rendered by mana_perception.synthetic for the planned chair camera (1.0 m up,
tilted 0.6 rad down), with the repo's depth noise: 1 % of the depth, 10 % of pixels missing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception.synthetic import flat, ramp, render, render_boxes, stairs, step  # noqa: E402

from mana_perception import stairs_geometry as sg  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

CAM = syn.CAMERA
TOL_M = 0.02


def geometry(ground, seed=None):
    image = render(ground)
    if seed is not None:
        image = syn.noisy(image, np.random.default_rng(seed))
    return sg.stair_geometry(image, CAM)


@pytest.mark.parametrize("riser,tread", [(0.17, 0.28), (0.15, 0.32)])
@pytest.mark.parametrize("start", [0.8, 1.2, 1.6])
@pytest.mark.parametrize("seed", [None, 1, 2, 3])
def test_a_flight_up_is_measured_within_two_centimetres(riser, tread, start, seed):
    g = geometry(stairs(start, riser, tread), seed)
    assert g is not None and g.up
    assert g.riser_height_m == pytest.approx(riser, abs=TOL_M)
    assert g.tread_depth_m == pytest.approx(tread, abs=TOL_M)
    assert g.slope == pytest.approx(riser / tread, abs=0.1)
    assert g.distance_m == pytest.approx(start, abs=0.06)
    assert g.steps >= 2 and 0.0 < g.confidence <= 1.0


@pytest.mark.parametrize("riser,tread", [(0.17, 0.28), (0.15, 0.32)])
@pytest.mark.parametrize("start", [0.6, 0.8, 1.0])
@pytest.mark.parametrize("seed", [None, 1, 2, 3])
def test_a_flight_down_is_measured(riser, tread, start, seed):
    g = geometry(stairs(start, -riser, tread), seed)
    assert g is not None and not g.up
    assert g.riser_height_m == pytest.approx(riser, abs=TOL_M)
    assert g.tread_depth_m == pytest.approx(tread, abs=0.03)  # nosings are only seen to a row
    assert g.distance_m == pytest.approx(start, abs=0.08)


# docs/results.md: the worst of 8 seeds (0 to 7) over both flights (risers 0.17 and 0.15 m, treads
# 0.28 and 0.32 m): (first riser at, riser, tread, distance error in cm, steps seen from, to)
TABLE = [
    (0.8, 0.1, 0.2, 0.1, 4, 6),
    (1.2, 0.1, 0.2, 0.2, 4, 5),
    (1.6, 0.1, 0.2, 0.4, 3, 4),
    (2.0, 0.2, 0.3, 0.4, 3, 3),
    (-0.6, 0.1, 0.2, 0.7, 5, 7),
    (-1.0, 0.1, 0.3, 0.5, 2, 5),
]


@pytest.mark.parametrize("start, riser_cm, tread_cm, dist_cm, lo, hi", TABLE)
def test_the_results_table_over_eight_seeds(start, riser_cm, tread_cm, dist_cm, lo, hi):
    half = 0.05  # the table is rounded to 0.1 cm
    for riser, tread in [(0.17, 0.28), (0.15, 0.32)]:
        for seed in range(8):
            g = geometry(stairs(abs(start), riser if start > 0 else -riser, tread), seed)
            assert g is not None, (start, riser, seed)
            assert abs(g.riser_height_m - riser) * 100 <= riser_cm + half
            assert abs(g.tread_depth_m - tread) * 100 <= tread_cm + half
            assert abs(g.distance_m - abs(start)) * 100 <= dist_cm + half
            assert lo <= g.steps <= hi, (start, g.steps)


def test_a_flight_down_far_off_is_out_of_sight_not_misread():
    # from 1 m up the sight line runs along the stairs' slope (31 degrees) and the treads below
    # the first nosing are hidden: only the nosing and the foot of the flight are seen
    assert geometry(stairs(1.8, -0.17, 0.28)) is None


@pytest.mark.parametrize("ground", [flat, step(1.2, 0.17), step(1.2, -0.12), ramp(1.0, 0.1)])
@pytest.mark.parametrize("seed", [None, 1, 2])
def test_no_flight_on_a_level_floor_a_curb_or_a_ramp(ground, seed):
    assert geometry(ground, seed) is None


def test_two_curbs_far_apart_are_not_a_flight():
    two = lambda x: np.where(x >= 1.0, 0.15, 0.0) + np.where(x >= 2.5, 0.15, 0.0)  # noqa: E731
    assert geometry(two) is None


@pytest.mark.parametrize("seed", [None, 1, 2])
def test_a_wall_is_not_a_flight(seed):
    image = render_boxes([(1.5, 3.0, -3.0, 3.0, 0.0, 2.5)])
    if seed is not None:
        image = syn.noisy(image, np.random.default_rng(seed))
    assert sg.stair_geometry(image, CAM) is None


def test_stairs_too_steep_to_be_stairs_are_refused():
    assert geometry(stairs(1.0, 0.30, 0.28)) is None  # a riser taller than any code allows


def test_an_empty_image_gives_none():
    assert sg.stair_geometry(np.full((syn.ROWS, syn.COLS), np.nan), CAM) is None


def test_the_chairs_pitch_is_allowed_for():
    from mana_perception import depth as dp

    pitch = 0.1
    image = render(stairs(1.2, 0.17, 0.28), cam=dp.tilted(CAM, pitch))
    g = sg.stair_geometry(image, CAM, chair_pitch_rad=pitch)
    assert g is not None and g.riser_height_m == pytest.approx(0.17, abs=TOL_M)
