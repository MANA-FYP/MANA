"""The core with an all-round view (Source.SURROUND: a host's side 3D cameras and lidar, fused by
its adapter, mana_sim robot_gate_node): its distances are from the front, something alongside
(CLOSE_BESIDE) slows and never stops, and with Mount.surround an obstacle stop holds until that view
reports the path clear. Pure Python."""

import math

from mana_core.decision import (
    CLOSE_BESIDE,
    DecisionCore,
    Ground,
    GroundReport,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.messages import direction
from mana_core.monitor import Monitor

NOW = 100.0
DEPTH, SURROUND = Source.DEPTH_CAMERA, Source.SURROUND
# the megabot (mana_sim config/robot_gate_megabot.yaml): front 0.35 m ahead of its centre, the
# 3D camera 0.26 m
MEGABOT = Mount(
    front_wheels_m=0.35, front_tracks_m=0.35, camera_m=0.26, depth_camera_m=0.26, lidar_m=0.26
)


def flat(at=NOW):
    return GroundReport(at, 0.9, DEPTH, Ground.FLAT, seen_to_m=3.0)


def seen(distance, source=SURROUND, label="", at=NOW):
    return ObstacleReport(at, 0.9, source, distance, label)


def fed(mount, *reports, at=NOW):
    c = DecisionCore(mount=mount)
    c.on_ground(flat(at))
    c.on_motion(MotionReport(at, 0.9))
    for r in reports:
        c.on_obstacle(r)
    c.tick(at)
    return c


def test_a_surround_distance_is_from_the_front_already():
    c = fed(MEGABOT, seen(0.6))
    assert c.obstacles[SURROUND].distance_m == 0.6  # nothing taken off for a sensor's place
    assert c.decision.stop and c.decision.reason == "Obstacle ahead, stopping"
    assert not fed(MEGABOT, seen(2.5)).decision.stop


def test_something_close_beside_slows_and_never_stops():
    for d in (0.0, 0.3):
        dec = fed(MEGABOT, seen(d, label=CLOSE_BESIDE)).decision
        assert (dec.stop, dec.reason) == (False, "Something close beside, slowing down")
        assert dec.speed_limit < 1.0


def test_something_close_beside_is_said_as_such():
    c = fed(MEGABOT, seen(0.0, label=CLOSE_BESIDE))
    assert direction(c, NOW).text == "Something close beside."


def test_the_monitor_stops_for_a_surround_obstacle_and_not_for_one_beside():
    for label, stops in (("", True), (CLOSE_BESIDE, False)):
        m = Monitor(mount=MEGABOT)
        m.on_ground(flat())
        m.on_obstacle(seen(0.3, label=label))
        assert m.check(NOW, False, 1.0).stop is stops


def _stopped_by_the_front_camera(mount):
    c = fed(mount, seen(0.5, source=DEPTH), seen(math.inf))
    assert c.decision.stop
    return c


def test_with_surround_the_stop_holds_while_the_surround_view_is_silent():
    # Gazebo, mws2, 4 Dec: the person the robot met lay under the front camera's view; its
    # report cleared, and the stop was let go with the person touching the robot
    c = _stopped_by_the_front_camera(MEGABOT_SURROUND)
    for k in range(1, 30):  # 3 s on: the front camera sees nothing; no fresh surround report
        t = NOW + 0.1 * k
        c.on_ground(flat(t))
        c.on_motion(MotionReport(t, 0.9))
        c.on_obstacle(seen(math.inf, source=DEPTH, at=t))
        assert c.tick(t).stop


def test_with_surround_the_stop_holds_while_it_still_sees_something_near():
    c = _stopped_by_the_front_camera(MEGABOT_SURROUND)
    t = NOW + 1.0
    c.on_ground(flat(t))
    c.on_motion(MotionReport(t, 0.9))
    c.on_obstacle(seen(math.inf, source=DEPTH, at=t))
    c.on_obstacle(seen(0.05, at=t))
    assert c.tick(t).stop


def test_with_surround_the_stop_is_let_go_once_it_reports_the_path_clear():
    c = _stopped_by_the_front_camera(MEGABOT_SURROUND)
    t = NOW + 1.0
    c.on_ground(flat(t))
    c.on_motion(MotionReport(t, 0.9))
    c.on_obstacle(seen(math.inf, source=DEPTH, at=t))
    c.on_obstacle(seen(math.inf, at=t))
    assert not c.tick(t).stop


def test_without_surround_the_stop_is_let_go_as_before():
    c = _stopped_by_the_front_camera(MEGABOT)
    t = NOW + 1.0
    c.on_ground(flat(t))
    c.on_motion(MotionReport(t, 0.9))
    c.on_obstacle(seen(math.inf, source=DEPTH, at=t))
    assert not c.tick(t).stop


MEGABOT_SURROUND = Mount(**{**MEGABOT.__dict__, "surround": True})
