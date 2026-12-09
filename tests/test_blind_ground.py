"""D20: with its 3D camera gone (the node died, out of GPU memory, blind), the chair goes on only
over the ground that camera last measured, less a drop's stop distance, and then stops. Before,
the core only slowed down, and in Gazebo SAHARA crept 0.24 m past a kerb's edge (g3, 9 Dec).

A small world: level ground that ends (a drop) EDGE m ahead of where the chair's front starts. The
3D camera measures it to the end while it reports; the camera's level ground carries on. The chair
is where the core counts it has gone (travelled_m: at the speeds allowed, braking after a stop)."""

import math
from dataclasses import replace

import pytest
from mana_core.decision import (
    BLIND_STOP,
    NO_DEPTH,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    Mode,
    MotionReport,
    Source,
)
from mana_core.mobility import Supervisor
from mana_core.two_way import TwoWayCore

from tests.test_decision import SIM

CAM, DEPTH = Source.CAMERA, Source.DEPTH_CAMERA
T0 = 100.0
DT = 0.1


def front(c):
    return c.travelled_m + SIM.front_wheels_m


def drive(c, edge, cut_s, seconds, kind=Ground.FLAT, sup=None):
    """Tick at 10 Hz for `seconds`. The 3D camera reports until cut_s: level ground measured to
    the edge (kind FLAT), or the edge itself (kind DROP). Returns the decisions."""
    out = []
    for i in range(round(seconds / DT)):
        t = T0 + i * DT
        c.on_ground(GroundReport(t, 0.9, CAM, Ground.FLAT))
        if i * DT < cut_s:
            ahead = edge - c._way_m(t) - SIM.depth_camera_m  # from the 3D camera, where it is at t
            dist = ahead if kind == Ground.DROP else math.nan
            c.on_ground(GroundReport(t, 0.9, DEPTH, kind, dist, 1.0, seen_to_m=ahead))
        c.on_motion(MotionReport(t, 0.9))
        out.append(c.tick(t))
        if sup is not None:
            sup.update(c)
    return out


def manual_at(speed_steps=3):
    """The user drives in manual mode at 0.25 of top speed (0.3 m/s), below the slow-down."""
    c = DecisionCore(mount=SIM)
    c.on_command(Command.MANUAL, 1.0)
    for _ in range(speed_steps):
        c.on_command(Command.SLOW_DOWN, 1.0)
    return c


def test_with_1_m_seen_clear_the_chair_goes_on_less_the_stop_distance_then_stops():
    c = manual_at()
    edge = SIM.front_wheels_m + 1.0  # the front starts 1.0 m from the end of the ground seen
    out = drive(c, edge, cut_s=DT, seconds=6.0)  # one frame, then the 3D camera is gone
    reasons = [d.reason for d in out]
    assert NO_DEPTH in reasons  # slowly on while there is room
    assert out[-1].stop and out[-1].reason == BLIND_STOP
    stood = edge - front(c)
    gone = c.travelled_m
    assert 0.2 < gone < 1.0 - c.limits.edge_m + 0.05  # it went on, about 1 m less the allowance
    assert stood >= c.limits.edge_m - 0.05  # and stands about edge_m short (ticks of 0.1 s)


def test_a_drop_last_seen_further_than_its_stop_distance_is_not_reached():
    """The drop 1.5 m ahead only slows the chair; then the 3D camera goes. Before D20 the chair
    went on at the slow speed and over the edge (the second half of this test)."""
    c = DecisionCore(mount=SIM)
    edge = SIM.front_wheels_m + 1.5
    out = drive(c, edge, cut_s=0.5, seconds=10.0, kind=Ground.DROP)
    assert out[2].reason == "Drop ahead, slowing down"
    assert out[-1].stop and out[-1].reason == BLIND_STOP
    assert edge - front(c) >= c.limits.edge_m - 0.05


def test_without_the_rule_the_chair_creeps_over_that_edge(monkeypatch):
    monkeypatch.setattr(DecisionCore, "_blind", lambda self: False)
    c = DecisionCore(mount=SIM)
    edge = SIM.front_wheels_m + 1.5
    out = drive(c, edge, cut_s=0.5, seconds=10.0, kind=Ground.DROP)
    assert not out[-1].stop and out[-1].reason == NO_DEPTH
    assert front(c) > edge  # the unsafe behaviour D20 removes


def test_ground_seen_to_end_0_6_m_ahead_stops_before_it():
    """0.6 m is inside the stop distance already: the stop comes as soon as the last frame is
    max_age_s old, after 0.15 m at this speed, and the braking takes 0.17 m more."""
    c = manual_at()
    edge = SIM.front_wheels_m + 0.6
    out = drive(c, edge, cut_s=DT, seconds=4.0)
    assert out[-1].stop and out[-1].reason == BLIND_STOP
    assert edge - front(c) > 0.2


def test_at_full_speed_with_the_ground_seen_2_5_m_on_it_stands_before_its_end():
    """The rule acts once the last report is max_age_s old: 0.6 m at full speed. The 3D camera
    measures level ground about 2.5 m on (the Gazebo chair), which leaves room for it."""
    c = DecisionCore(mount=SIM)
    edge = SIM.front_wheels_m + 2.5
    out = drive(c, edge, cut_s=0.5, seconds=10.0)
    assert out[2].speed_limit == 1.0
    assert out[-1].stop and out[-1].reason == BLIND_STOP
    assert front(c) < edge - 0.3


def test_the_3d_camera_back_the_chair_drives_on_and_the_states_stay_legal():
    c, sup = DecisionCore(mount=SIM), Supervisor()
    edge = SIM.front_wheels_m + 30.0  # the ground goes on; the 3D camera is out from 0.5 s to 8 s
    out = drive(c, edge - 28.5, cut_s=0.5, seconds=8.0, sup=sup)
    assert out[-1].stop and out[-1].reason == BLIND_STOP
    out = drive(c, edge, cut_s=math.inf, seconds=3.0, sup=sup)  # back, measuring far on
    assert not out[-1].stop and out[-1].reason == "Level ground" and out[-1].speed_limit == 1.0
    assert sup.illegal_count == 0
    assert [ch.after.value for ch in sup.changes][-3:] == [
        "emergency stop",
        "recovery",
        "floor navigation",
    ]


def test_blind_the_chair_may_still_turn_and_reverse():
    """A stop for ground not seen is a stop for what is ahead (D3): the host lets the driver turn
    on the spot and reverse slowly, as after a drop stop (still() is False)."""
    c = DecisionCore(mount=SIM)
    drive(c, SIM.front_wheels_m + 1.0, cut_s=DT, seconds=4.0)
    assert c.decision.stop and c.decision.reason == BLIND_STOP and not c.still()


def test_a_two_way_chair_backs_away_on_its_rear_3d_camera_and_is_still_stopped_ahead():
    rear = replace(SIM, front_wheels_m=0.47, depth_camera_m=0.35)
    c = TwoWayCore(mount=SIM, rear_mount=rear)
    drive(c, SIM.front_wheels_m + 1.0, cut_s=DT, seconds=4.0)
    assert c.decision.reason == BLIND_STOP
    t = T0 + 4.0
    for k in range(10):  # reversing: the core reads the rear 3D camera, which sees level ground
        at = t + k * DT
        c.look(True)
        c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.FLAT, seen_to_m=3.0), behind=True)
        c.on_ground(GroundReport(at, 0.9, CAM, Ground.FLAT), behind=True)
        c.on_motion(MotionReport(at, 0.9))
        d = c.tick(at)
    assert not d.stop
    c.look(False)  # forward again: the front 3D camera is still gone, and its ground used up
    c.on_ground(GroundReport(t + 1.0, 0.9, CAM, Ground.FLAT))
    assert c.tick(t + 1.0).reason == BLIND_STOP


def test_on_a_flight_it_does_not_stop_for_it():
    """Tilted on tracks (a flight), a stop is the worse (D16): it slows as before."""
    c = DecisionCore(mount=SIM)
    c.mode = Mode.TRACKS
    c.on_command(Command.MANUAL, 1.0)
    c.on_command(Command.TRACKS, 1.0)
    c.on_ground(GroundReport(T0, 0.9, CAM, Ground.FLAT))
    c.on_ground(GroundReport(T0 - 3.0, 0.9, DEPTH, Ground.FLAT, seen_to_m=1.0))
    c.on_motion(MotionReport(T0, 0.9, pitch_rad=0.3))
    d = c.tick(T0)
    assert not d.stop and d.speed_limit <= c.limits.slow


@pytest.mark.parametrize("top", [0.0, 1.2])
def test_with_nothing_measured_or_no_speed_known_it_stops_at_once(top):
    c = DecisionCore(mount=replace(SIM, top_mps=top))
    c.on_ground(GroundReport(T0 - 3.0, 0.9, DEPTH, Ground.FLAT, seen_to_m=3.0 if not top else 0))
    c.on_ground(GroundReport(T0, 0.9, CAM, Ground.FLAT))
    c.on_motion(MotionReport(T0, 0.9))
    assert c.tick(T0).reason == BLIND_STOP


def blind_with_odometry(c, speeds, seen=1.5):
    """The 3D camera reports once (level ground `seen` m past the front), then is gone; odometry
    gives (forward m/s, turn rad/s) per tick. Returns the decisions."""
    c.on_odometry(T0 - DT, 0.0)
    ahead = SIM.front_wheels_m - SIM.depth_camera_m + seen
    c.on_ground(GroundReport(T0, 0.9, DEPTH, Ground.FLAT, seen_to_m=ahead))
    out = []
    for i, (v, w) in enumerate(speeds):
        t = T0 + i * DT
        c.on_odometry(t, v, w)
        c.on_ground(GroundReport(t, 0.9, CAM, Ground.FLAT))
        c.on_motion(MotionReport(t, 0.9))
        out.append(c.tick(t))
    return out


def test_by_odometry_a_chair_standing_still_keeps_the_ground_it_saw():
    """The speeds allowed are not the way gone: SAHARA stood still in Gazebo while the core
    allowed the slow speed, and the allowed speeds alone would stop it 5 s on, unmoved."""
    c = DecisionCore(mount=SIM)
    out = blind_with_odometry(c, [(0.0, 0.0)] * 100)
    assert all(not d.stop for d in out) and out[-1].reason == NO_DEPTH
    c = DecisionCore(mount=SIM)  # it moves at 0.3 m/s: stopped about edge_m short of the end
    out = blind_with_odometry(c, [(0.0, 0.0)] * 10 + [(0.3, 0.0)] * 60)
    stop = next(i for i, d in enumerate(out) if d.stop)
    gone = 0.3 * (stop - 10) * DT
    assert out[stop].reason == BLIND_STOP
    assert 1.5 - gone - c.drop_stop_m() == pytest.approx(0.0, abs=0.05)
    assert all(d.stop for d in out[stop:])


def test_by_odometry_backing_away_frees_the_ground_again_past_release_m():
    stop = next(
        i
        for i, d in enumerate(blind_with_odometry(DecisionCore(mount=SIM), [(0.3, 0)] * 60))
        if d.stop
    )
    c = DecisionCore(mount=SIM)  # the same drive, standing still at the stop, then reversing
    out = blind_with_odometry(c, [(0.3, 0.0)] * stop + [(-0.1, 0.0)] * 30)
    assert out[stop].stop
    first_free = next(i for i in range(stop, stop + 30) if not out[i].stop)
    assert 0.1 * (first_free - stop) * DT >= c.limits.release_m  # hysteresis


def test_by_odometry_a_turn_leaves_the_ground_seen_behind():
    c = DecisionCore(mount=SIM)
    out = blind_with_odometry(c, [(0.0, 0.0)] * 5 + [(0.0, 0.5)] * 10)  # 0.5 rad on the spot
    assert not out[5].stop and out[-1].stop and out[-1].reason == BLIND_STOP


@pytest.mark.parametrize("turn", [0.05, 0.1, 0.25, 0.28])
def test_by_odometry_a_turn_then_a_drive_stops_inside_the_strip_measured(turn):
    """Review of #414: the 3D camera measures the ground of the middle 0.3 of its image only,
    0.2 rad either side, not its whole 1.2 rad view. Turned on the spot, then driven on, the
    chair is let drive only while its front stays inside that strip and short of its end (a
    0.3 rad allowance let it drive on after 0.28 rad until the front was 0.23 rad off it). The
    front's place is worked out here from the turn and the drive, not from the core's own
    geometry."""
    c = DecisionCore(mount=SIM)
    spin = round(turn / 0.5 / DT)  # on the spot at 0.5 rad/s, then forward at 0.3 m/s
    out = blind_with_odometry(c, [(0.0, 0.0)] * 5 + [(0.0, 0.5)] * spin + [(0.3, 0.0)] * 90, 2.5)
    assert out[-1].stop and out[-1].reason == BLIND_STOP
    allowed = sum(not d.stop for d in out[5 + spin :])  # ticks it was let drive after the turn
    front = SIM.front_wheels_m + 0.3 * allowed * DT  # from the chair's centre at the report
    ahead = front * math.cos(turn) - SIM.depth_camera_m  # from the 3D camera's place then
    if allowed:  # where it was last let drive from: inside the strip and short of its end
        assert front * math.sin(turn) <= ahead * math.tan(SIM.depth_strip_rad)
        assert ahead < 2.5 + SIM.front_wheels_m - SIM.depth_camera_m
    if turn >= 0.25:  # what is ahead now is mostly not what was measured: no drive at all
        assert allowed == 0


def test_by_odometry_a_slight_drift_keeps_most_of_the_ground_seen():
    c = DecisionCore(mount=SIM)
    out = blind_with_odometry(c, [(0.3, 0.02)] * 80, seen=2.5)  # 0.02 rad/s of drift
    stop = next(i for i, d in enumerate(out) if d.stop)
    assert 0.3 * stop * DT > 1.0  # it went over most of the 2.5 m less the stop distance
