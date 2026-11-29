"""Battery and drive health in the decision core: a fault stops, a hot motor or a nearly flat
battery slows, a low battery only says so, and none of it outranks a hazard. Pure Python."""

import math

import pytest
from mana_core.decision import (
    ASK_DOWN,
    BATTERY_CRITICAL,
    BATTERY_LOW,
    DRIVE_FAULT,
    MOTOR_HOT,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    HealthReport,
    Limits,
    Mode,
    MotionReport,
    ObstacleReport,
    Priority,
    Source,
)

NOW = 100.0
LIM = Limits()
CAM, DEPTH, LIDAR = Source.CAMERA, Source.DEPTH_CAMERA, Source.LIDAR
FLAT = (GroundReport(NOW, 0.9, CAM, Ground.FLAT), GroundReport(NOW, 0.9, DEPTH, Ground.FLAT))


def health(age=0.0, trust=0.9, battery=1.0, **flags):
    return HealthReport(NOW - age, trust, battery, **flags)


def stairs_up(distance=1.5):
    return (
        GroundReport(NOW, 0.9, CAM, Ground.STAIRS_UP),
        GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_UP, distance),
    )


def stairs_down(at=NOW, distance=1.0):
    return (
        GroundReport(at, 0.9, CAM, Ground.STAIRS_DOWN),
        GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, distance),
    )


def decide(report=None, reports=FLAT, obstacle=None, commands=()):
    c = DecisionCore()
    for command in commands:
        c.on_command(command, 1.0)
    for r in reports:
        c.on_ground(r)
    if obstacle is not None:
        c.on_obstacle(ObstacleReport(NOW, 0.9, LIDAR, obstacle))
    if report is not None:
        c.on_health(report)
    c.on_motion(MotionReport(NOW, 0.9))
    c.tick(NOW)
    return c.decision


# ---- a fault in the drive stops


@pytest.mark.parametrize("flag", ["actuator_fault", "overcurrent"])
def test_a_drive_fault_or_overcurrent_stops_urgently(flag):
    d = decide(health(**{flag: True}))
    assert (d.stop, d.speed_limit, d.reason, d.priority) == (
        True,
        0.0,
        DRIVE_FAULT,
        Priority.URGENT,
    )


def test_a_fault_at_the_same_time_as_a_drop_says_the_drop():
    drop = (
        GroundReport(NOW, 0.9, CAM, Ground.FLAT),
        GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 0.3),
    )
    d = decide(health(actuator_fault=True), reports=drop)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_a_fault_at_the_same_time_as_an_obstacle_says_the_obstacle():
    d = decide(health(overcurrent=True), obstacle=0.5)
    assert (d.stop, d.reason) == (True, "Obstacle ahead, stopping")


def test_the_users_stop_is_said_before_a_fault():
    d = decide(health(actuator_fault=True), commands=(Command.STOP,))
    assert d.reason == "Stopped by you"


def test_a_fault_stops_in_manual_mode_too():
    d = decide(health(actuator_fault=True), commands=(Command.MANUAL,))
    assert (d.stop, d.reason) == (True, DRIVE_FAULT)


def test_a_fault_stops_going_down_the_stairs():
    # the drive cannot go on, so unlike the battery a fault stops even on the flight
    c = DecisionCore()
    for r in stairs_down():
        c.on_ground(r)
    c.on_motion(MotionReport(NOW, 0.9))
    c.tick(NOW)
    c.on_command(Command.YES, 0.9)
    for r in stairs_down(NOW + 0.1):
        c.on_ground(r)
    c.on_health(HealthReport(NOW + 0.1, 0.9, 1.0, actuator_fault=True))
    d = c.tick(NOW + 0.1)
    assert (d.stop, d.reason) == (True, DRIVE_FAULT)


# ---- a hot motor slows


def test_a_hot_motor_slows_down_and_says_so():
    d = decide(health(motor_hot=True))
    assert (d.mode, d.stop, d.speed_limit, d.reason, d.priority) == (
        Mode.WHEELS,
        False,
        LIM.slow,
        MOTOR_HOT,
        Priority.WARNING,
    )


def test_a_hot_motor_limits_the_user_in_manual_mode_too():
    d = decide(health(motor_hot=True), commands=(Command.MANUAL,))
    assert (d.stop, d.speed_limit, d.reason) == (False, LIM.slow, MOTOR_HOT)


def test_a_hot_motor_does_not_stop_at_a_hazard_it_does_not_hide_one():
    assert decide(health(motor_hot=True), obstacle=0.5).reason == "Obstacle ahead, stopping"


# ---- the battery: low only says so, critical slows, neither stops


def test_a_low_battery_tells_the_user_and_keeps_full_speed():
    d = decide(health(battery=LIM.battery_low - 0.01))
    assert (d.stop, d.speed_limit, d.reason, d.priority) == (
        False,
        1.0,
        BATTERY_LOW,
        Priority.WARNING,
    )


@pytest.mark.parametrize("battery", [LIM.battery_low + 0.01, 1.0, math.nan])
def test_a_battery_that_is_not_low_or_not_known_says_nothing(battery):
    assert decide(health(battery=battery)).reason == "Level ground"


def test_a_critical_battery_slows_down_and_says_so():
    d = decide(health(battery=LIM.battery_critical - 0.01))
    assert (d.stop, d.speed_limit, d.reason, d.priority) == (
        False,
        LIM.slow,
        BATTERY_CRITICAL,
        Priority.WARNING,
    )


@pytest.mark.parametrize("battery", [LIM.battery_low - 0.01, 0.0])
def test_a_low_or_critical_battery_never_masks_an_obstacle_stop(battery):
    d = decide(health(battery=battery), obstacle=0.5)
    assert (d.stop, d.reason) == (True, "Obstacle ahead, stopping")


def test_a_low_battery_never_hides_a_slow_down_for_a_hazard():
    d = decide(health(battery=0.15), obstacle=1.5)
    assert (d.speed_limit, d.reason) == (LIM.slow, "Obstacle ahead, slowing down")


def test_a_battery_on_the_way_down_never_stops_on_the_flight():
    # stairs down, after the yes: a stop mid-flight is worse than going on at the slow speed
    c = DecisionCore()
    for r in stairs_down():
        c.on_ground(r)
    c.on_health(health(battery=0.0))
    c.on_motion(MotionReport(NOW, 0.9))
    assert c.tick(NOW).reason == ASK_DOWN  # the question stops, not the battery
    c.on_command(Command.YES, 0.9)
    for r in stairs_down(NOW + 0.1):
        c.on_ground(r)
    c.on_health(HealthReport(NOW + 0.1, 0.9, 0.0))
    d = c.tick(NOW + 0.1)
    assert (d.mode, d.stop, d.speed_limit) == (Mode.TRACKS, False, LIM.slow)
    assert d.reason == "Going down the stairs on tracks"


def test_a_critical_battery_on_a_flight_up_does_not_stop_or_override_the_tracks():
    d = decide(health(battery=0.05), reports=stairs_up())
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Stairs ahead, changing to tracks")


def test_a_critical_battery_keeps_the_tracks_until_the_ground_is_level():
    c = DecisionCore()
    for r in stairs_up():
        c.on_ground(r)
    c.on_motion(MotionReport(NOW, 0.9, pitch_rad=0.4))
    c.on_health(health(battery=0.05))
    assert c.tick(NOW).mode == Mode.TRACKS
    for r in FLAT:
        c.on_ground(r)
    c.on_motion(MotionReport(NOW + 0.1, 0.9, pitch_rad=0.4))
    c.on_health(HealthReport(NOW + 0.1, 0.9, 0.05))
    d = c.tick(NOW + 0.1)
    assert (d.mode, d.reason) == (Mode.TRACKS, "On tracks until the ground is level")


# ---- a stale or doubtful report is ignored


@pytest.mark.parametrize(
    "flags",
    [{"actuator_fault": True}, {"motor_hot": True}, {"battery": 0.05}],
    ids=["fault", "hot motor", "battery"],
)
@pytest.mark.parametrize(
    "when",
    [{"age": LIM.health_max_age_s + 0.5}, {"trust": 0.2}],
    ids=["stale", "untrusted"],
)
def test_a_stale_or_untrusted_health_report_is_ignored(flags, when):
    assert decide(health(**when, **flags)).reason == "Level ground"


def test_a_report_a_second_old_still_counts():
    assert decide(health(age=1.0, actuator_fault=True)).reason == DRIVE_FAULT


def test_with_no_health_report_the_core_drives_as_before():
    assert decide().reason == "Level ground"
