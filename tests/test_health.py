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


# ---- a fault is held, and a stale report does not release it

HELD = 2.0  # Limits.fault_hold_s


def at(c, t, report=None, reports=FLAT, pitch=0.0):
    """One tick at time t with fresh ground reports, the health report if given, and the pitch."""
    for r in reports:
        c.on_ground(GroundReport(t, r.trust, r.source, r.ground, r.distance_m))
    c.on_motion(MotionReport(t, 0.9, pitch_rad=pitch))
    if report is not None:
        c.on_health(report)
    return c.tick(t)


@pytest.mark.parametrize("flag", ["actuator_fault", "overcurrent"])
def test_a_one_report_fault_pulse_stays_stopped_for_the_hold(flag):
    c = DecisionCore()
    assert at(c, NOW, health(**{flag: True})).reason == DRIVE_FAULT
    for dt in (0.1, 0.5, 1.0, HELD - 0.1):  # the next reports say all is well
        d = at(c, NOW + dt, HealthReport(NOW + dt, 0.9, 1.0))
        assert (d.stop, d.reason) == (True, DRIVE_FAULT), dt
    assert not at(c, NOW + HELD + 0.1, HealthReport(NOW + HELD + 0.1, 0.9, 1.0)).stop


@pytest.mark.parametrize("flag", ["actuator_fault", "overcurrent"])
def test_a_report_that_goes_stale_during_a_held_fault_keeps_the_stop(flag):
    c = DecisionCore()
    at(c, NOW, health(**{flag: True}))
    for dt in (1.0, LIM.health_max_age_s + 0.5, 30.0):  # no more health reports at all
        d = at(c, NOW + dt)
        assert (d.stop, d.reason) == (True, DRIVE_FAULT), dt
    d = at(c, NOW + 31.0, HealthReport(NOW + 31.0, 0.9, 1.0))  # until a fresh one says all is well
    assert not d.stop and d.reason == "Level ground"


# ---- on a flight only an actuator fault stops; overcurrent slows


def up(t):
    return (
        GroundReport(t, 0.9, CAM, Ground.STAIRS_UP),
        GroundReport(t, 0.9, DEPTH, Ground.STAIRS_UP, 1.0),
    )


def on_a_flight():
    """On tracks, pitched, as the core reads a flight."""
    c = DecisionCore()
    for i in range(5):
        at(c, NOW + i * 0.1, reports=up(NOW + i * 0.1), pitch=0.4)
    assert c.mode == Mode.TRACKS
    return c, NOW + 0.5


def test_overcurrent_on_a_flight_slows_down_and_says_so_instead_of_stopping():
    c, t = on_a_flight()
    d = at(c, t, HealthReport(t, 0.9, 1.0, overcurrent=True), reports=up(t), pitch=0.4)
    assert (d.mode, d.stop, d.speed_limit) == (Mode.TRACKS, False, LIM.slow)
    assert (d.reason, d.priority) == ("Motor overloaded, slowing down", Priority.WARNING)


def test_overcurrent_on_a_flight_stays_slow_through_a_pulse():
    c, t = on_a_flight()
    at(c, t, HealthReport(t, 0.9, 1.0, overcurrent=True), reports=up(t), pitch=0.4)
    d = at(c, t + 0.5, HealthReport(t + 0.5, 0.9, 1.0), reports=up(t + 0.5), pitch=0.4)
    assert (d.stop, d.reason) == (False, "Motor overloaded, slowing down")


def test_an_actuator_fault_on_a_flight_still_stops():
    c, t = on_a_flight()
    d = at(c, t, HealthReport(t, 0.9, 1.0, actuator_fault=True), reports=up(t), pitch=0.4)
    assert (d.stop, d.reason) == (True, DRIVE_FAULT)


def test_overcurrent_on_the_level_still_stops_on_tracks_too():
    c = DecisionCore()
    for i in range(3):
        at(c, NOW + i * 0.1, reports=up(NOW + i * 0.1), pitch=0.0)
    d = at(c, NOW + 0.3, health(overcurrent=True), reports=up(NOW + 0.3), pitch=0.0)
    assert (d.stop, d.reason) == (True, DRIVE_FAULT)


# ---- a battery that was not reported is not an empty one


class Msg:
    """What the ROS message carries: a publisher that sets only flags leaves battery at 0.0."""

    def __init__(self, battery=0.0, battery_known=False, **flags):
        self.trust, self.battery, self.battery_known = 0.9, battery, battery_known
        self.actuator_fault = self.motor_hot = self.overcurrent = False
        self.__dict__.update(flags)


def from_msg(m):
    return HealthReport.from_msg(NOW, m)


def test_flags_only_do_not_read_as_a_critical_battery():
    d = decide(from_msg(Msg(motor_hot=True)))
    assert d.reason == MOTOR_HOT  # not BATTERY_CRITICAL
    assert decide(from_msg(Msg())).reason == "Level ground"


def test_a_reported_empty_battery_is_still_critical():
    assert decide(from_msg(Msg(battery=0.0, battery_known=True))).reason == BATTERY_CRITICAL
