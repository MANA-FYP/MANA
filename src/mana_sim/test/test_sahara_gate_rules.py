"""The SAHARA gate's own rules (mana_sim.sahara_gate_node), as the pure functions it calls: the way
of its all-round (SURROUND) report, the object detector's reports, and the Stair-mode rear sensors
(STAIR_REAR). Review of #392."""

import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mana_core.decision import Ground, GroundReport, MotionReport, ObstacleReport, Source
from mana_core.two_way import TwoWayCore

from mana_sim import sahara_flight as fl
from mana_sim import sahara_view as sv
from mana_sim import surround as sr

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
from test_two_way import AHEAD, BEHIND  # noqa: E402

FP = sr.Footprint(0.80, 0.50, 0.371)  # config/sahara_mana.yaml front_m, rear_m: the chair's frame
ST = sr.Settings(top_m=1.6)


def person(x: float) -> np.ndarray:
    """Ground-frame points (chair's frame) of a person standing at x on the chair's middle line."""
    return np.array([(x, y, z) for y in (-0.1, 0.0, 0.1) for z in np.linspace(0.3, 1.4, 6)])


NOBODY = np.zeros((0, 3))
REAR_03 = person(-(FP.rear_m + 0.3))  # 0.3 m behind the chair's end


def as_before(pts, fp, asked_x, behind):
    """The gate at 3a90554 while the chair reversed: the points turned round, sent as ahead."""
    return False, sv.flip(pts), sr.Footprint(fp.rear_m, fp.front_m, fp.half_m)


def reversing(way, seen, depth_m, seconds=4.0):
    """A two-way core with the all-round latch (sahara_mana.yaml surround: true), looking behind
    as core_node does when the chair is asked back, fed at 10 Hz the way core_node.take() feeds it:
    level ground both ways, the rear 3D camera's obstacle and the gate's SURROUND report, its way
    and points from way (the gate's rule). seen(t), depth_m(t): the points, the camera's report.
    Returns {t: (stop, reason)}."""
    core = TwoWayCore(None, replace(AHEAD, surround=True), replace(BEHIND, surround=True))
    core.look(True)
    behind, out = True, {}
    for k in range(1, round(seconds * 10) + 1):
        t = round(0.1 * k, 1)
        level = GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0)
        for back in (False, True):
            core.on_ground(level, back)
        core.on_motion(MotionReport(t, 0.9))
        core.on_obstacle(ObstacleReport(t, 0.9, Source.DEPTH_CAMERA, depth_m(t)), True)
        behind, pts, fp = way(seen(t), FP, -0.2, behind)
        found = sr.report(sr.solid(pts, fp, ST), fp, ST)
        core.on_obstacle(
            ObstacleReport(t, 0.9, Source.SURROUND, found.distance_m, found.label), behind
        )
        d = core.tick(t)
        out[t] = (d.stop, d.reason)
    return out


def test_a_stop_taken_while_reversing_is_let_go_once_the_way_behind_is_clear():
    """Review of #392, finding 1: a person 0.3 m behind for 0.5 s, then gone. The report the gate
    sends behind lets the stop go; sent as ahead (3a90554) the stop held for good."""

    def seen(t):
        return REAR_03 if t <= 0.5 else NOBODY

    def depth(t):
        return 0.3 if t <= 0.5 else math.inf

    run = reversing(sv.surround_way, seen, depth)
    assert run[0.3][0]
    assert not run[2.1][0] and not run[4.0][0]
    old = reversing(as_before, seen, depth)
    assert old[0.3][0] and old[2.1][0] and old[4.0][0]


def test_reversing_what_only_the_all_round_view_sees_behind_stops_the_chair():
    run = reversing(sv.surround_way, lambda t: REAR_03, lambda t: math.inf, 1.0)
    assert run[1.0][0]
    assert not reversing(as_before, lambda t: REAR_03, lambda t: math.inf, 1.0)[1.0][0]


def test_the_surround_report_is_for_the_way_the_core_looks():
    """The core looks the way the chair is asked to go (two_way.way on /sahara/asked), and keeps
    that way while it stands: so does the report, turned round behind."""
    behind, pts, fp = sv.surround_way(REAR_03, FP, -0.2, False)  # backing up on wheels in drive
    assert behind and fp == sr.Footprint(0.50, 0.80, 0.371)
    assert sr.report(sr.solid(pts, fp, ST), fp, ST).distance_m == pytest.approx(0.3)
    assert sv.surround_way(REAR_03, FP, 0.0, True)[0]  # standing: still behind
    behind, pts, fp = sv.surround_way(REAR_03, FP, 0.2, True)  # forwards again
    assert not behind and fp == FP and pts is REAR_03


def test_detector_reports_pass_going_forwards_when_a_fresh_3d_report_bears_them_out():
    seen = {"depth": (10.0, 2.0, ""), "surround": (9.0, 0.5, "")}
    assert sv.detector_passes(False, 10.3, "person", 2.4, seen)
    assert not sv.detector_passes(True, 10.3, "person", 2.4, seen)  # reversed: dropped
    assert not sv.detector_passes(False, 10.6, "person", 2.4, seen)  # the 3D report is old
    assert not sv.detector_passes(False, 10.3, "person", 0.5, {"surround": seen["surround"]})
    assert sv.detector_passes(False, 10.3, "glass", 1.0, {})
    assert not sv.detector_passes(True, 10.3, "glass", 1.0, {})
    # leaning back in stair mode (the descent's top, Gazebo 9 Dec: "glass" 1.3 m off): dropped
    assert not sv.detector_passes(False, 10.3, "glass", 1.3, {}, arm=1.0)
    assert sv.detector_passes(False, 10.3, "glass", 1.3, {}, arm=0.0)


def test_the_stair_rear_sensors_count_only_backing_up_a_flight_or_atop_it():
    on = fl.stair_rear_on
    assert on(fl.CLIMB, True, True, 1.0)
    assert on(fl.TOP, False, True, 0.96)
    assert not on(fl.CLIMB, False, True, 1.0)  # at the foot, not yet on the flight
    assert not on(fl.TOP, False, True, 0.9)  # the arms still moving
    assert not on(fl.TOP, False, False, 1.0)  # going forwards
    for phase in (fl.DRIVE, fl.BACK, fl.DEPLOY_UP, fl.FACE, fl.DESCEND, fl.MANUAL):
        assert not on(phase, True, True, 1.0)


def test_the_nearer_of_the_two_stair_rear_sensors_fresh_reports_is_sent():
    def r(d):
        return SimpleNamespace(distance_m=d, label="")

    seen = {"camera": (10.0, r(0.9)), "lidar": (10.1, r(0.4))}
    assert sv.stair_rear_pick(seen, 10.2, 0.5).distance_m == 0.4
    seen["lidar"] = (9.0, r(0.4))  # the lidar's is old: the camera's
    assert sv.stair_rear_pick(seen, 10.2, 0.5).distance_m == 0.9
    assert sv.stair_rear_pick(seen, 12.0, 0.5) is None


def test_a_nearer_narrow_passage_does_not_hide_an_obstacle_in_the_path_behind():
    """#465: the nearer of the two reports was sent whatever its label, so the lidar's narrow
    passage at 0.30 m (a rail beside the chair, slowed for only) took the place of the camera's
    obstacle in the path at 0.35 m, and the core did not stop for it."""
    from mana_core.decision import CLOSE_BESIDE, NARROW_PASSAGE, PASSING

    def r(d, label):
        return SimpleNamespace(distance_m=d, label=label)

    camera, lidar = r(0.35, ""), r(0.30, NARROW_PASSAGE)
    seen = {"camera": (10.0, camera), "lidar": (10.0, lidar)}
    pick = sv.stair_rear_pick(seen, 10.05, 0.5)
    assert pick is camera and pick.label not in PASSING
    seen["lidar"] = (10.0, r(0.30, CLOSE_BESIDE))
    assert sv.stair_rear_pick(seen, 10.05, 0.5) is camera
    seen["camera"] = (9.0, camera)  # the camera's is old: the passing one is all there is
    assert sv.stair_rear_pick(seen, 10.05, 0.5).label == CLOSE_BESIDE
    # two passing reports: the nearer, as before
    seen["camera"] = (10.0, r(0.2, NARROW_PASSAGE))
    assert sv.stair_rear_pick(seen, 10.05, 0.5).distance_m == 0.2


def test_a_backward_ask_between_two_reports_still_turns_the_report_round():
    """Re-review of #392, finding 7: core_node takes the way on each /sahara/asked (the gate's
    tick, 20 Hz), the report comes at 10 Hz. Asked back for one tick and then 0, the core looks
    behind; so does the report, the gate keeping the way at each tick (sv.way) as core_node does."""
    behind = False
    for asked_x in (-0.2, 0.0):  # two ticks of the gate
        behind = sv.way(asked_x, behind)
    assert sv.surround_way(REAR_03, FP, 0.0, behind)[0]
    assert not sv.surround_way(REAR_03, FP, 0.0, False)[0]  # the way kept at reports only
