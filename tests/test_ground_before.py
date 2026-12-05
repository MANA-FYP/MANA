"""depth.ground_before: the ground is read only up to what stands in the path. Pure Python."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_perception"))
from mana_perception import depth as dp  # noqa: E402

INF = math.inf


def test_a_rise_at_or_past_an_obstacle_is_the_obstacle_not_the_ground():
    # Gazebo, mws2, 4 Dec: a person standing close in front read as a step and a ramp
    for kind in (dp.STAIRS_UP, dp.RAMP):
        r = dp.ground_before(dp.Reading(kind, 0.9, 0.25, seen_to_m=0.9), 0.6)
        assert r.ground == dp.FLAT and r.seen_to_m == pytest.approx(0.4)


def test_a_drop_or_stairs_down_is_never_taken_away():
    # komail0's review of #371: a ledge 0.2 m ahead, the floor 0.6 m lower and a post on it 0.9 to
    # 1.05 m ahead; with the drop left out the device did not stop at the edge
    for post in (0.9, 1.0, 1.05, 1.12):
        for r in (dp.Reading(dp.DROP, 0.0, 0.6), dp.Reading(dp.DROP, 0.2, 0.6, seen_to_m=0.2)):
            assert dp.ground_before(r, post) == r
        r = dp.Reading(dp.STAIRS_DOWN, 0.9, 0.17, seen_to_m=0.9)
        assert dp.ground_before(r, post) == r


def test_a_small_step_down_read_as_a_curb_before_an_obstacle_still_stops():
    """komail0's review of #371 (point 1): a step down no taller than a curb reads as CURB, with its
    height and not its way. With something standing just past it, the filter made it level ground,
    and the megabot creeping on stopped as read and moved on after the filter. Kept, it stops."""
    from mana_core.decision import DecisionCore, Ground, GroundReport, MotionReport, Mount, Source

    megabot = Mount(
        front_wheels_m=0.35, front_tracks_m=0.35, camera_m=0.26, depth_camera_m=0.26, lidar_m=0.26
    )

    def decided(r):
        core = DecisionCore(mount=megabot)
        ground = Ground.CURB if r.ground == dp.CURB else Ground.FLAT
        core.on_ground(
            GroundReport(100.0, 0.9, Source.DEPTH_CAMERA, ground, r.distance_m, 0.08, r.seen_to_m)
        )
        core.on_motion(MotionReport(100.0, 0.9))
        core.tick(100.0)
        return core.decision

    for edge in (0.2, 0.3, 0.4, 0.5):
        read = dp.Reading(dp.CURB, edge, 0.08, seen_to_m=edge)
        assert decided(read).stop, edge  # as read: a stop
        kept = dp.ground_before(read, edge + 0.1)  # a person standing just past the edge
        assert kept == read and decided(kept).stop, (edge, kept)


def test_an_edge_in_the_blind_zone_with_an_obstacle_close_in_view_is_not_known():
    # the nearest "ground" seen was the top of the person lying there: stairs up at 0 m
    r = dp.ground_before(dp.Reading(dp.STAIRS_UP, 0.0, 0.25), 0.4)
    assert r.ground == dp.UNKNOWN


def test_a_change_well_before_the_obstacle_stands():
    r = dp.Reading(dp.DROP, 0.8, 0.4, seen_to_m=0.8)
    assert dp.ground_before(r, 2.0) == r


def test_the_depth_node_reads_the_ground_as_before_unless_asked():
    """ground_before is the megabot's (ground_before_obstacle: true in its params), off for every
    other host (komail0's review of #371)."""
    import re

    root = Path(__file__).resolve().parents[1]
    node = (root / "src/mana_perception/mana_perception/depth_node.py").read_text()
    assert re.search(r'declare_parameter\("ground_before_obstacle", False\)', node)
    megabot = (root / "src/mana_sim/config/robot_gate_megabot.yaml").read_text()
    assert re.search(r"ground_before_obstacle: true", megabot)


def test_with_no_obstacle_nothing_changes():
    for r in (dp.Reading(dp.DROP, 0.0, 0.4), dp.Reading(dp.FLAT, seen_to_m=2.5)):
        assert dp.ground_before(r, INF) == r


def test_level_ground_is_level_only_up_to_the_obstacle():
    r = dp.ground_before(dp.Reading(dp.FLAT, seen_to_m=2.5), 1.0)
    assert (r.ground, r.seen_to_m) == (dp.FLAT, 1.0)
