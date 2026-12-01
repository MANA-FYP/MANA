"""#342, the questions left after #344: what a yes to stairs down may carry the chair past.

Q3: after a yes the core took a 3D-camera drop up to down_drop_m near the flight's start for the
flight, with no second sensor; a 0.5 to 0.8 m pit there went by. Q2: the monitor's yes never
lapsed while the core itself said stop, so a deep stairs down could pass it after the gap.
Also: stairs down of unknown step are no flight's riser after a yes."""

import math

import pytest
from mana_core.decision import (
    ASK_DOWN,
    Command,
    Ground,
    GroundReport,
    MotionReport,
    ObstacleReport,
    Source,
)
from mana_core.monitor import Monitor

from tests.test_decision import CAM, CLS, DEPTH, LIM, NOW, SIM, fed, ground, yes_at
from tests.test_monitor import Watched

STOP_DROP = "Drop ahead, stopping"
STOP_STAIRS = "Stairs down ahead, stopping"
PITCHED = 0.1  # nose down on the flight, past level_rad: what lets one sensor's reading by


def drop(at, d, step, src=DEPTH):
    return GroundReport(at, 0.9, src, Ground.DROP, d, step)


# ---- Q3: the relabel after a yes needs a riser-high step, or a second sensor's stairs down


@pytest.mark.parametrize("step", [0.5, 0.63, 0.8])
def test_after_a_yes_a_pit_at_the_flights_start_while_level_stops(step):
    """A 0.5 to 0.8 m drop at 0 m, the 3D camera alone, right after riser-high stairs down were
    read where the yes was given, the chair level: a pit, not the flight."""
    c = yes_at(0.0, SIM)
    d = fed(c, (ground(CAM, Ground.FLAT), drop(NOW + 0.2, 0.0, step)), NOW + 0.2, 0.0)
    assert (d.stop, d.reason) == (True, STOP_DROP)


@pytest.mark.parametrize("pitch", [0.06, 0.2, 0.46])
@pytest.mark.parametrize("step", [0.37, 0.5, 0.63, 0.74])
def test_after_a_yes_the_tip_over_drop_just_after_riser_high_stairs_goes_on(step, pitch):
    """Gazebo run (reports.csv): riser-high stairs down at 0 m, 0.1 s later a 0.37 to 0.74 m drop
    at 0 m while the chair pitches over 0.06 to 0.46 rad: the hidden risers, the flight goes on."""
    c = yes_at(0.0, SIM)
    d = fed(c, (ground(CAM, Ground.FLAT), drop(NOW + 0.2, 0.0, step)), NOW + 0.2, pitch)
    assert not d.stop


@pytest.mark.parametrize("step", [0.5, 0.63, 0.8])
def test_after_a_yes_a_pitched_drop_with_no_recent_riser_high_stairs_stops(step):
    """Pitched, but the stairs down were last read 0.8 s before (more than tip_window_s): not
    the tip-over of the flight, a drop."""
    c = yes_at(0.0, SIM)
    for k in range(2, 8):  # 0.6 s of level floor from the camera, no stairs down
        fed(c, (ground(CAM, Ground.FLAT),), NOW + 0.1 + k / 10, 0.0)
    at = NOW + 0.9
    d = fed(c, (ground(CAM, Ground.FLAT), drop(at, 0.0, step)), at, 0.2)
    assert (d.stop, d.reason) == (True, STOP_DROP)


@pytest.mark.parametrize("step", [0.17, 0.25])
def test_after_a_yes_a_riser_high_drop_at_the_flights_start_is_the_flight(step):
    """The hidden risers past the top edge, read as one riser-high drop: the chair goes on."""
    c = yes_at(0.0, SIM)
    d = fed(c, (ground(CAM, Ground.FLAT), drop(NOW + 0.2, 0.0, step)), NOW + 0.2, PITCHED)
    assert not d.stop


def test_after_a_yes_a_deep_drop_with_a_second_sensors_stairs_down_is_still_the_flight():
    """A second sensor's own stairs down vouch for the flight, as before (#52, #173)."""
    c = yes_at(0.0, SIM)
    d = fed(c, (ground(CAM, Ground.STAIRS_DOWN), drop(NOW + 0.2, 0.0, 0.52)), NOW + 0.2, 0.0)
    assert not d.stop


# ---- stairs down of unknown step after a yes


def test_after_a_yes_stairs_down_of_unknown_step_with_a_second_sensor_stop():
    c = yes_at(1.0, SIM)
    both = (
        ground(CAM, Ground.STAIRS_DOWN),
        GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.2, math.nan),
    )
    d = fed(c, both, NOW + 0.2)
    assert (d.stop, d.reason) == (True, STOP_STAIRS)


def test_after_a_yes_stairs_down_with_a_riser_step_and_a_second_sensor_go_on():
    c = yes_at(1.0, SIM)
    both = (
        ground(CAM, Ground.STAIRS_DOWN),
        GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.2, 0.17),
    )
    assert not fed(c, both, NOW + 0.2).stop


# ---- Q2: the monitor's timers run while the core says stop


def _monitor_with_a_yes():
    m = Monitor()
    m.on_ground(GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.5, 0.17))
    m.check(NOW, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    assert not m.check(NOW + 0.1, False, 1.0).overridden and m.said_yes
    return m


@pytest.mark.parametrize("step", [0.6, 1.5, math.nan])
def test_after_a_stop_gap_a_deep_or_unknown_stairs_down_stops_the_monitor(step):
    """The core says stop for 3 s (a drop, an obstacle) with nothing seen: the yes lapses, and a
    deep stairs down after it is stopped for, not let by on the old yes."""
    m = _monitor_with_a_yes()
    for k in range(1, 31):
        m.check(NOW + 0.1 + k / 10, True, 0.0)
    t = NOW + 3.2
    m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.3, step))
    v = m.check(t, False, LIM.slow)
    assert v.stop and v.reason == "stairs down within the stop distance"


@pytest.mark.parametrize("step", [0.6, 1.5, math.nan])
def test_riser_high_stairs_just_seen_never_let_a_deep_or_unknown_one_by(step):
    """The monitor's yes and foot are kept by riser-high stairs down only: a deeper or unknown
    step right after them (a pit read as stairs down) is stopped for."""
    m = _monitor_with_a_yes()
    t = NOW + 0.2
    m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.3, step))
    v = m.check(t, False, LIM.slow)
    assert v.stop and v.reason == "stairs down within the stop distance"


def test_a_tree_that_goes_on_after_a_core_stop_gap_is_held_by_the_monitor():
    """Paired core and monitor, as core_node drives them: after the yes the core stops for an
    obstacle for 3.7 s, the stairs out of sight; then, with a fault in the tree that goes on, a
    0.6 m stairs down 0.2 m ahead. The monitor's yes lapsed in the gap: it stops the chair."""
    Watched.made, Watched.mount, Watched.tamper = [], SIM, None
    c = Watched()
    for k in range(3):
        c.on_ground(GroundReport(NOW + k / 10, 0.63, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(NOW + k / 10, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.65, 0.17, 2.62))
        c.on_motion(MotionReport(NOW + k / 10, 0.9))
        d = c.tick(NOW + k / 10)
    assert d.reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    for k in range(3, 40):
        at = NOW + k / 10
        c.on_ground(GroundReport(at, 0.9, CAM, Ground.FLAT))
        c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.FLAT))
        c.on_obstacle(ObstacleReport(at, 0.9, Source.LIDAR, 0.3))
        c.on_motion(MotionReport(at, 0.9))
        assert c.tick(at).stop
    at = NOW + 4.6  # the obstacle is gone
    c.on_ground(GroundReport(at, 0.9, CAM, Ground.FLAT))
    c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.2, 0.6))
    c.on_motion(MotionReport(at, 0.9))
    Watched.tamper = staticmethod(lambda dec: {"stop": False, "speed_limit": 1.0, "mode": dec.mode})
    try:
        dec = c.tick(at)
    finally:
        Watched.tamper = None
    assert dec.stop and c.monitor.overrides == 1


def test_the_monitor_agrees_with_the_core_at_the_tip_over():
    """Paired core and monitor, as core_node drives them: yes, riser-high stairs down, then the
    chair pitches over and the 3D camera reads a 0.5 then 0.37 m drop at 0 m (Gazebo, run 02).
    The core goes on and the monitor does not override it (its foot lets the drop by, as after
    any yes); level, the same drop stops the core."""
    for pitch, stops in ((0.0, True), (0.2, False)):
        Watched.made, Watched.mount, Watched.tamper = [], SIM, None
        c = Watched()
        for k in range(3):
            c.on_ground(GroundReport(NOW + k / 10, 0.63, CLS, Ground.STAIRS_UP))
            flight = GroundReport(NOW + k / 10, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.65, 0.17, 2.62)
            c.on_ground(flight)
            c.on_motion(MotionReport(NOW + k / 10, 0.9))
            d = c.tick(NOW + k / 10)
        assert d.reason == ASK_DOWN
        c.on_command(Command.YES, 0.9)
        for k in range(3, 30):
            at = NOW + k / 10
            c.on_ground(GroundReport(at, 0.63, CLS, Ground.STAIRS_UP))
            c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.0, 0.17, 2.62))
            c.on_motion(MotionReport(at, 0.9))
            c.tick(at)
        for k, step in enumerate((0.5, 0.37)):
            at = NOW + 3.0 + k / 10
            c.on_ground(GroundReport(at, 0.63, CLS, Ground.STAIRS_UP))
            c.on_ground(GroundReport(at, 0.9, CAM, Ground.FLAT))
            c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.DROP, 0.0, step, 2.9))
            c.on_motion(MotionReport(at, 0.9, pitch_rad=pitch))
            d = c.tick(at)
            assert d.stop is stops, (pitch, step, d.reason)
        assert c.monitor.overrides == 0  # it never has to step in: the core's own output agrees


def _yes_before_the_stairs_were_read():
    """Gazebo run 02: the yes given while the 3D camera read the hidden risers as a 0.25 m drop
    (the classifier seeing stairs), the flight's own stairs down read 0.2 s later."""
    m = Monitor()
    m.on_ground(GroundReport(NOW, 0.63, CLS, Ground.STAIRS_UP))
    m.on_ground(GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 1.6, 0.25))
    m.check(NOW, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    for k in range(1, 4):  # the core goes on, the monitor checks, no stairs down read yet
        t = NOW + k / 20
        m.on_ground(GroundReport(t, 0.63, CLS, Ground.STAIRS_UP))
        m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.DROP, 1.6, 0.25))
        assert not m.check(t, False, LIM.slow).overridden
    t = NOW + 0.2
    m.on_ground(GroundReport(t, 0.63, CLS, Ground.STAIRS_UP))
    m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.6, 0.17))
    assert not m.check(t, False, LIM.slow).overridden
    return m, t


@pytest.mark.parametrize("step", [0.35, 0.63, 0.8])
def test_the_monitor_lets_the_tip_over_drop_by_just_after_riser_high_stairs(step):
    """The monitor's foot is kept by the stairs read after the yes, not only before it: the
    tip-over drop 0.1 s after them is let by (Gazebo run 02: "a drop within the stop distance"
    for 0.2 s at the tip-over, the foot lapsed at the first check after the yes)."""
    m, t = _yes_before_the_stairs_were_read()
    t += 0.1
    m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.DROP, 0.0, step))
    assert not m.check(t, False, LIM.slow).overridden


@pytest.mark.parametrize("step", [0.35, 0.63, 0.8])
def test_the_monitor_stops_for_a_deep_drop_long_after_the_stairs(step):
    """A deeper than riser drop is the foot only within tip_window_s of riser-high stairs down."""
    m, t = _yes_before_the_stairs_were_read()
    t += 0.8
    m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.DROP, 0.0, step))
    v = m.check(t, False, LIM.slow)
    assert v.stop and v.reason == "a drop within the stop distance"


# ---- Gazebo, stairs_down: the 3D camera reads only a drop from the top edge on


def test_the_monitor_lets_the_drop_by_while_the_classifier_still_sees_the_stairs_down():
    """The yes given, riser-high stairs down read, then for 3 s the 3D camera only says drop
    (0.35 m, at 0 m) while the classifier says stairs down: the core's own rule (another sensor's
    stairs down vouch for it), so the monitor does not stop the chair at the top edge."""
    m = Monitor()
    m.on_ground(GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.5, 0.17))
    m.check(NOW, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    for k in range(1, 31):
        t = NOW + k / 10
        m.on_ground(GroundReport(t, 0.9, CAM, Ground.STAIRS_DOWN))  # as the scripted camera is
        m.on_ground(GroundReport(t, 0.9, DEPTH, Ground.DROP, 0.0, 0.35))
        assert not m.check(t, False, LIM.slow).overridden


def test_the_monitor_keeps_the_yes_while_the_device_is_pitched_on_the_flight():
    """Pitched on the flight the sensors may lose it (the classifier flat, the 3D camera blind):
    the yes holds as the core's does, and goes once the device is level."""
    m = _monitor_with_a_yes()
    for k in range(1, 41):
        t = NOW + 0.1 + k / 10
        m.on_motion(MotionReport(t, 0.9, pitch_rad=0.35))
        m.check(t, False, LIM.slow)
    assert m.said_yes
    for k in range(1, 21):
        t = NOW + 4.1 + k / 10
        m.on_motion(MotionReport(t, 0.9, pitch_rad=0.0))
        m.check(t, False, LIM.slow)
    assert not m.said_yes
