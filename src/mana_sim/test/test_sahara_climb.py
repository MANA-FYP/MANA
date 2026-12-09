"""SAHARA's backward climb from the foot of a flight (mana_sim.sahara_flight, the gate's
STAIR_REAR): the backrest's sensors count once the tracks are all on the flight, not at its foot,
and what stands behind the chair on the flight still stops it.

The stall reproduced is g4's scenario stairs_up (Gazebo, campus5 flight A: 0.18 m risers, 0.28 m
treads, 9 Dec): the climb began at pitch -0.598 rad (34 degrees back, 12 off the level stair
posture) with the tracks' rear end up on the first step, the backrest lidar's nearest echo was
0.48 m straight behind on a face 0.87 m wide (the next risers), sent as STAIR_REAR 0.32 m from the
chair's end, and the core held "Obstacle behind, stopping" for 30 s."""

import math
import sys
from pathlib import Path

import pytest
from mana_core.decision import NARROW_PASSAGE, ObstacleReport, Source
from mana_core.two_way import TwoWayCore

from mana_sim import converters as conv
from mana_sim import sahara_flight as fl
from mana_sim import sahara_view as sv

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
from test_two_way import AHEAD, BEHIND  # noqa: E402

ST = fl.FlightSettings()
UP = (fl.TRACKS, False, fl.UP_REASONS[0])
FOOT_PITCH = -0.598  # logged at the climb's start and for the 30 s held there
FLIGHT_PITCH = ST.flat_pitch_rad + math.atan2(0.18, 0.28)  # leaning with flight A
FOOT_XY = (1.47, 13.073)  # logged; the chair backs towards -y up the flight
# the gate's lidar check (robot_gate_node defaults; the chair 0.74 m wide) and its mount
CONE, MAX_M, HALF, PASSAGE = 0.6, 4.0, 0.42, 0.25
LIDAR_XZ, LEAN, H0, REAR_M = (-0.42, 1.23), -ST.flat_pitch_rad, -0.206, 1.34
N = 180  # the backrest lidar's samples over half a turn


def sensed(t, pitch, xy, speed=-0.1):
    return fl.Sensed(
        now=t,
        driver=(0.3, 0.0),
        request=UP,
        status="STAIR",
        pitch=pitch,
        yaw=math.pi / 2,
        xy=xy,
        speed=speed,
        sent=0.3,
    )


def climbing(pitch=FOOT_PITCH, xy=FOOT_XY):
    """A flight whose tracks just came down at the foot: the next tick begins the climb."""
    f = fl.Flight()
    f.phase, f.since = fl.DEPLOY_UP, 0.0
    assert f.step(sensed(ST.deploy_s, pitch, xy, 0.0)).phase == fl.CLIMB
    return f


def scan(*things):
    """The backrest lidar's ranges with flat faces across its plane: (distance straight behind,
    half width). Leaning with the flight, its plane runs parallel to the line of the nosings
    0.35 m above them: the flight itself is not in it, only what stands on the steps."""
    inc = math.pi / (N - 1)
    out = []
    for i in range(N):
        b = -math.pi / 2 + i * inc
        hits = [d / math.cos(b) for d, w in things if math.cos(b) > 0 and abs(d * math.tan(b)) <= w]
        out.append(min(hits, default=math.inf))
    return out, -math.pi / 2, inc


def gate_report(on: bool, ranges, angle_min, inc):
    """The gate's STAIR_REAR from a scan (sahara_gate_node.on_stair_scan and stair_rear_report):
    None while the sensors do not count or nothing is in the path; else (the gap from the end,
    its label: a narrow passage for an echo only beside the path)."""
    if not on:
        return None
    found = conv.nearest_in_path(ranges, angle_min, inc, CONE, MAX_M, 0.1, HALF, PASSAGE)
    if found is None:
        return None
    gap = sv.stair_rear_gap(found[0], LIDAR_XZ, LEAN, H0, REAR_M)
    return gap, NARROW_PASSAGE if found[2] else ""


def core_stops(report) -> bool:
    """The core, reversing on the tracks, with the gate's STAIR_REAR (None: nothing sent)."""
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.look(True)
    core.on_obstacle(ObstacleReport(0.1, 0.9, Source.DEPTH_CAMERA, math.inf), True)
    if report is not None:
        core.on_obstacle(ObstacleReport(0.1, 0.9, Source.STAIR_REAR, *report), True)
    return core.tick(0.2).stop


def test_the_logged_stall_at_the_foot_of_the_flight():
    """At the foot the pitch is already more than flight_rad off the level: the rule on the pitch
    alone counted the backrest sensors, whose lidar sees the next risers (the logged echo), and
    the core stopped. The chair stood there 30 s; the tracks were never all on the flight."""
    f = climbing()
    foot = scan((0.48, 0.87 / 2))
    for k in range(300):  # the 30 s held at the foot, standing
        f.step(sensed(ST.deploy_s + 0.1 * (k + 1), FOOT_PITCH, FOOT_XY, 0.0))
    assert f.phase == fl.CLIMB
    by_pitch = abs(FOOT_PITCH - ST.flat_pitch_rad) > ST.flight_rad  # the old rule: on the flight
    old = gate_report(fl.stair_rear_on(f.phase, by_pitch, True, 1.0), *foot)
    assert old[0] == pytest.approx(0.32, abs=0.01) and core_stops(old)  # the stall, as logged
    new = gate_report(fl.stair_rear_on(f.phase, f.on_steps, True, 1.0), *foot)
    assert new is None and not core_stops(new)


def flight_a(u: float) -> float:
    """The chassis pitch backed u metres up flight A from the climb's start: the tracks go up
    the first nosings (the tilt grows), lie along the flight (ripple over the nosings), go over
    the top nosing onto the landing and lie flat there."""
    lean = FLIGHT_PITCH - ST.flat_pitch_rad
    if u < 0.6:
        a = 0.202 + (lean - 0.202) * u / 0.6
    elif u < 2.4:
        a = lean + 0.02 * math.sin(2 * math.pi * u / 0.28)
    elif u < 3.0:
        a = lean * (3.0 - u) / 0.6
    else:
        a = 0.0
    return ST.flat_pitch_rad + a


def test_the_whole_climb_the_rear_sensors_come_on_once_the_tracks_are_all_on_the_flight():
    f = climbing(flight_a(0.0))
    t, u, dt, v = ST.deploy_s, 0.0, 0.1, 0.1
    seen = []  # (u, counted, phase)
    while f.phase == fl.CLIMB and u < 6.0:
        t += dt
        u += v * dt
        p = f.step(sensed(t, flight_a(u), (FOOT_XY[0], FOOT_XY[1] - u)))
        seen.append((u, fl.stair_rear_on(p.phase, f.on_steps, p.reversed, 1.0), p.phase))
    assert f.phase == fl.TOP  # over the top onto the landing, park_m on: wheels again
    off = [c for x, c, _ in seen if x < ST.tracks_m - 1e-6]
    on = [c for x, c, _ in seen if x >= ST.tracks_m + 0.02]
    assert off and not any(off)  # the foot and the first nosings: the steps rise behind
    assert on and all(on)  # on the flight, over its top and on the landing
    # the old rule had them on from the very first tick of the climb
    assert abs(flight_a(0.0) - ST.flat_pitch_rad) > ST.flight_rad


@pytest.mark.parametrize(
    "thing",
    [
        (0.9, 0.25),  # a person on the steps 0.9 m behind the lidar
        (0.8, 0.3),  # a box on a tread, tall enough to reach the lidar's plane
        (0.6, 0.05),  # a stick or a leg, 0.6 m behind
    ],
)
def test_a_person_or_a_thing_behind_on_the_flight_still_stops_the_chair(thing):
    f = climbing(flight_a(0.0))
    t, u = ST.deploy_s, 0.0
    while not f.on_steps:
        t, u = t + 0.1, u + 0.01
        f.step(sensed(t, flight_a(u), (FOOT_XY[0], FOOT_XY[1] - u)))
        assert u < 2.0
    on = fl.stair_rear_on(f.phase, f.on_steps, True, 1.0)
    assert gate_report(on, *scan()) is None and not core_stops(None)  # the flight alone: climbs
    seen = gate_report(on, *scan(thing))
    assert seen is not None and seen[0] < 0.9 and core_stops(seen)  # within the core's 0.8 m margin


def test_standing_at_the_foot_odometry_still_the_sensors_stay_off_however_long():
    """A stop at the foot (the core's, for anything) is not progress up the flight."""
    f = climbing()
    for k in range(600):
        f.step(sensed(ST.deploy_s + 0.1 * (k + 1), FLIGHT_PITCH, FOOT_XY, 0.0))
    assert not f.on_steps


def wall_beside(lateral_m: float):
    """The backrest lidar's ranges with a wall along the flight lateral_m to the left."""
    inc = math.pi / (N - 1)
    out = []
    for i in range(N):
        b = -math.pi / 2 + i * inc
        out.append(lateral_m / math.sin(b) if b > 0.05 else math.inf)
    return out, -math.pi / 2, inc


def test_on_the_flight_the_lidar_counts_and_the_camera_waits_for_the_level():
    """The first fix in Gazebo (9 Dec, stairs_up): the chair went 0.8 m up flight A (pitch -0.229,
    on the flight), then the backrest camera's reader, which takes the ground for a level landing,
    sent the steps as an obstacle 0.6 to 0.8 m behind and the core stopped there. The lidar had
    only the spine wall beside the flight (1.02 m at +0.59 rad: a narrow passage, a slow)."""
    f = climbing(flight_a(0.0))
    t, u = ST.deploy_s, 0.0
    while not f.on_steps:
        t, u = t + 0.1, u + 0.01
        f.step(sensed(t, flight_a(u), (FOOT_XY[0], FOOT_XY[1] - u)))
    pitched = f.pitched(-0.229, True)
    assert pitched
    assert not fl.stair_camera_on(f.phase, f.on_steps, True, 1.0, pitched)
    assert not core_stops(None)  # the camera's 0.72 m is not sent
    lidar = fl.stair_rear_on(f.phase, f.on_steps, True, 1.0)
    seen = gate_report(lidar, *wall_beside(0.57))
    assert seen is not None and seen[1] == NARROW_PASSAGE and not core_stops(seen)
    # level on the landing, and at the top: the camera counts again
    assert fl.stair_camera_on(f.phase, f.on_steps, True, 1.0, False)
    assert fl.stair_camera_on(fl.TOP, False, True, 1.0, False)
    assert not fl.stair_camera_on(fl.CLIMB, False, True, 1.0, False)  # at the foot: not yet
