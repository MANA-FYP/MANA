"""depth.ground_before: the ground is read only up to what stands in the path. Pure Python."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_perception"))
from mana_perception import depth as dp  # noqa: E402

INF = math.inf


def test_a_change_at_or_past_an_obstacle_is_the_obstacle_not_the_ground():
    # Gazebo, mws2, 4 Dec: a person lying 0.4 m in front read as stairs down and a drop past them
    for kind in (dp.STAIRS_DOWN, dp.DROP, dp.STAIRS_UP, dp.CURB, dp.RAMP):
        r = dp.ground_before(dp.Reading(kind, 0.9, 0.25, seen_to_m=0.9), 0.6)
        assert r.ground == dp.FLAT and r.seen_to_m == pytest.approx(0.4)


def test_an_edge_in_the_blind_zone_with_an_obstacle_close_in_view_is_not_known():
    # the nearest "ground" seen was the top of the person lying there: stairs up at 0 m
    r = dp.ground_before(dp.Reading(dp.STAIRS_UP, 0.0, 0.25), 0.4)
    assert r.ground == dp.UNKNOWN


def test_a_change_well_before_the_obstacle_stands():
    r = dp.Reading(dp.DROP, 0.8, 0.4, seen_to_m=0.8)
    assert dp.ground_before(r, 2.0) == r


def test_with_no_obstacle_nothing_changes():
    for r in (dp.Reading(dp.DROP, 0.0, 0.4), dp.Reading(dp.FLAT, seen_to_m=2.5)):
        assert dp.ground_before(r, INF) == r


def test_level_ground_is_level_only_up_to_the_obstacle():
    r = dp.ground_before(dp.Reading(dp.FLAT, seen_to_m=2.5), 1.0)
    assert (r.ground, r.seen_to_m) == (dp.FLAT, 1.0)
