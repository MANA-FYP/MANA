"""A device that drives both ways (mana_core/two_way.py): it reads the sensors that look the way it
is asked to go, and each way keeps its own hazards."""

import math

import pytest
from mana_core.decision import (
    ASK_DOWN,
    ASK_TURN,
    DRIVE_FAULT,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    HealthReport,
    Limits,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.monitor import Monitor
from mana_core.two_way import TwoWayCore, TwoWayMonitor, mirrored, said_behind, way

# a chair 0.74 m long ahead of its centre and 0.46 m behind, sensors 0.45 m either way
AHEAD = Mount(front_wheels_m=0.74, front_tracks_m=0.74, camera_m=0.45, depth_camera_m=0.45)
BEHIND = Mount(front_wheels_m=0.46, front_tracks_m=0.92, camera_m=0.45, depth_camera_m=0.45)


def ground(t, kind=Ground.FLAT, d=math.nan, source=Source.DEPTH_CAMERA, step=math.nan):
    return GroundReport(t, 0.9, source, kind, d, step)


class Drive:
    """The core fed at 10 Hz with what the two ground sensors see each way."""

    def __init__(self, core):
        self.core, self.t = core, 0.0
        self.pitch = None  # the device's nose down, when it reports its motion
        self.ahead = {Source.CAMERA: (Ground.FLAT,), Source.DEPTH_CAMERA: (Ground.FLAT,)}
        self.behind = dict(self.ahead)

    def run(self, seconds=0.5):
        for _ in range(round(seconds * 10)):
            self.t += 0.1
            if self.pitch is not None:
                self.core.on_motion(MotionReport(self.t, 1.0, self.pitch, 0.0))
            for back, seen in ((False, self.ahead), (True, self.behind)):
                for source, reading in seen.items():
                    kind, d, step = (*reading, math.nan, math.nan)[:3]
                    report = ground(self.t, kind, d, source, step)
                    if isinstance(self.core, TwoWayCore):
                        self.core.on_ground(report, back)
                    elif not back:
                        self.core.on_ground(report)
            decision = self.core.tick(self.t)
        return decision


@pytest.mark.parametrize(
    "speed, before, after",
    [(-0.1, False, True), (0.1, True, False), (0.0, True, True), (0.005, False, False)],
)
def test_the_way_looked_is_the_way_asked_and_stays_when_standing(speed, before, after):
    assert way(speed, before) is after


def test_going_forward_what_is_behind_decides_nothing():
    drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
    drive.behind = {Source.CAMERA: (Ground.STAIRS_UP,), Source.DEPTH_CAMERA: (Ground.DROP, 0.0)}
    d = drive.run(2.0)
    assert (d.mode, d.stop, d.reason) == (Mode.WHEELS, False, "Level ground")


def test_reversing_to_stairs_the_rear_sensors_ask_for_tracks():
    drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
    stairs = (Ground.STAIRS_UP, 1.5)
    drive.behind = {Source.CAMERA: (Ground.STAIRS_UP,), Source.DEPTH_CAMERA: stairs}
    assert drive.run().mode == Mode.WHEELS  # still looking ahead
    drive.core.look(True)
    d = drive.run()
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Stairs ahead, changing to tracks")


def test_the_rear_distance_is_from_the_rear_of_the_device():
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.on_ground(ground(0.1, Ground.DROP, 1.0), True)
    core.on_ground(ground(0.1, Ground.DROP, 1.0), False)
    core.tick(0.1)
    assert core.ground[Source.DEPTH_CAMERA].distance_m == pytest.approx(1.0 - (0.74 - 0.45))
    core.look(True)
    assert core.ground[Source.DEPTH_CAMERA].distance_m == pytest.approx(1.0 - (0.46 - 0.45))


def test_a_drop_ahead_lets_the_device_back_away_and_is_held_when_it_turns_back():
    drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
    drive.ahead[Source.DEPTH_CAMERA] = (Ground.DROP, 0.3)
    assert drive.run().stop
    drive.core.look(True)
    assert not drive.run(1.0).stop  # backing away
    drive.core.look(False)
    del drive.ahead[Source.DEPTH_CAMERA]  # the 3D camera sees nothing now: no proof it is gone
    d = drive.run(1.0)
    assert d.stop and "Drop ahead" in d.reason
    drive.ahead[Source.DEPTH_CAMERA] = (Ground.FLAT,)
    assert not drive.run(1.0).stop


def test_a_held_edge_is_no_nearer_for_having_driven_the_other_way():
    core = TwoWayCore(None, Mount(top_mps=1.0), Mount(top_mps=1.0))
    drive = Drive(core)
    drive.ahead[Source.DEPTH_CAMERA] = (Ground.DROP, 0.3)
    drive.run()
    left = core._edge["drop"] - core.travelled_m
    core.look(True)
    drive.run(3.0)
    assert core.travelled_m > 2.0
    core.look(False)
    assert core._edge["drop"] - core.travelled_m == pytest.approx(left, abs=0.15)


def test_a_yes_to_stairs_down_does_not_outlive_a_change_of_way():
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.down_ok = True
    core.look(True)
    assert not core.down_ok


def test_obstacles_each_way_are_apart():
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.on_obstacle(ObstacleReport(0.1, 0.9, Source.DEPTH_CAMERA, 0.5), True)
    assert not core.tick(0.1).stop
    core.look(True)
    assert core.tick(0.2).reason == "Obstacle ahead, stopping"


def test_going_backwards_up_a_slope_is_not_going_down_it():
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.look(True)
    core.on_motion(MotionReport(0.1, 1.0, 0.5, 0.1))  # nose down: the way behind goes up
    core.tick(0.1)
    assert (core.motion.pitch_rad, core.motion.roll_rad) == (-0.5, -0.1)
    core.look(False)
    assert (core.motion.pitch_rad, core.motion.roll_rad) == (0.5, 0.1)
    assert mirrored(mirrored(core.motion)) == core.motion


def test_looking_ahead_only_it_decides_as_the_core_does():
    plain, two = Drive(DecisionCore(None, AHEAD)), Drive(TwoWayCore(None, AHEAD, BEHIND))
    for reading in [(Ground.FLAT,), (Ground.STAIRS_UP, 1.5), (Ground.DROP, 0.2), (Ground.FLAT,)]:
        for drive in (plain, two):
            drive.ahead[Source.DEPTH_CAMERA] = reading
        assert two.run(1.0) == plain.run(1.0)


def test_the_monitor_looks_the_same_way_as_the_core():
    monitor = TwoWayMonitor(None, AHEAD, BEHIND)
    monitor.on_ground(ground(1.0, Ground.DROP, 0.2), True)
    monitor.on_ground(ground(1.0), False)
    assert not monitor.check(1.0, False, 0.3).stop
    monitor.look(True)
    assert monitor.check(1.1, False, 0.3).stop


# ---- review of #388

TIPPY = Mount(
    com_height_m=1.0, com_fore_m=0.2, com_left_m=0.05, wheel_base_m=0.6, wheel_track_m=0.6
)


@pytest.mark.parametrize("pitch_deg, roll_deg", [(3, 1), (-3, -1), (5, -2), (0, 0)])
def test_the_tip_over_margin_is_the_same_whichever_way_it_looks(pitch_deg, roll_deg):
    pose = MotionReport(0.1, 1.0, math.radians(pitch_deg), math.radians(roll_deg))
    cores = DecisionCore(None, TIPPY), TwoWayCore(None, TIPPY, TIPPY), TwoWayCore(None, TIPPY)
    cores[2].look(True)
    decisions = []
    for core in cores:
        core.on_motion(pose)
        decisions.append(core.tick(0.1))
    plain, ahead, behind = (core._tip_margin_deg() for core in cores)
    assert ahead == pytest.approx(plain) and behind == pytest.approx(plain)
    assert decisions[2].stop == decisions[0].stop
    cores[2].look(False)
    assert cores[2]._tip_margin_deg() == pytest.approx(plain)


def down_a_flight():
    """Stairs down 0.8 m ahead seen by both sensors, a yes, then pitched on the flight."""
    drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
    stairs = (Ground.STAIRS_DOWN, 0.8, 0.17)
    drive.ahead = {Source.CAMERA: stairs, Source.DEPTH_CAMERA: stairs}
    drive.pitch = 0.0
    assert drive.run(1.0).reason == ASK_DOWN
    drive.core.on_command(Command.YES, 1.0)
    drive.pitch = 0.4
    assert drive.run(1.0).reason == "Going down the stairs on tracks"
    return drive


@pytest.mark.parametrize("behind_s", [0.1, 3.0])
def test_a_look_behind_on_a_flight_keeps_the_yes_to_stairs_down(behind_s):
    drive = down_a_flight()
    drive.core.look(True)
    assert not drive.core.down_ok  # no yes for what is behind
    assert not drive.run(behind_s).stop
    drive.core.look(False)
    d = drive.run(0.1)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")


@pytest.mark.parametrize("command", [Command.NO, Command.STOP])
def test_a_no_or_a_stop_while_looking_behind_takes_the_kept_yes_back(command):
    drive = down_a_flight()
    drive.core.look(True)
    drive.core.on_command(command, 1.0)
    drive.core.look(False)
    assert not drive.core.down_ok


def test_a_landing_reached_while_looking_behind_ends_the_kept_yes():
    drive = down_a_flight()
    drive.core.look(True)
    drive.pitch = 0.0
    drive.run(drive.core.limits.level_hold_s + 0.5)
    drive.pitch = 0.4  # another slope: not the flight the yes was for
    drive.core.look(False)
    assert not drive.core.down_ok


def test_a_clock_that_went_back_ends_the_kept_yes():
    drive = down_a_flight()
    drive.core.look(True)
    drive.t = 0.0
    drive.run(0.5)
    drive.core.look(False)
    assert not drive.core.down_ok


@pytest.mark.parametrize(
    "pitch, seconds",
    [(None, 20.0), (-0.1, 20.0), (0.0, 1.8), (0.08, 20.0)],
    ids=["motion-quiet", "nose-up", "level-under-level_hold_s", "a-ramp-not-a-flight"],
)
def test_a_kept_yes_lapses_off_its_flight_as_a_yes_in_use_does(pitch, seconds):
    """Kept for the way not driven, the yes lapses down_forget_s after the device was last nose
    down for that way: a quiet motion sensor, or ground never level for level_hold_s, must not
    carry it to the next stairs down (second review of #388)."""
    drive = down_a_flight()
    drive.ahead = {Source.CAMERA: (Ground.FLAT,), Source.DEPTH_CAMERA: (Ground.FLAT,)}
    drive.core.look(True)
    drive.pitch = pitch
    drive.run(seconds)
    stairs = (Ground.STAIRS_DOWN, 0.3, 0.17)
    drive.ahead = {Source.CAMERA: stairs, Source.DEPTH_CAMERA: stairs}
    drive.pitch = 0.4  # nose down again, at stairs down
    drive.run(0.2)
    drive.core.look(False)
    d = drive.core.tick(drive.t)
    assert (d.stop, d.reason) == (True, ASK_DOWN)


def monitor_down_a_flight():
    monitor = TwoWayMonitor(None, AHEAD, BEHIND)
    monitor.check(1.0, True, 0.0, asking=True)
    monitor.on_command(Command.YES, 1.0)
    monitor.on_motion(MotionReport(1.0, 1.0, 0.4, 0.0))
    monitor.on_ground(ground(1.0, Ground.STAIRS_DOWN, 0.1, step=0.17))
    assert not monitor.check(1.0, False, 0.3).stop
    return monitor


def test_the_monitor_keeps_the_yes_on_a_flight_too():
    monitor = monitor_down_a_flight()
    monitor.look(True)
    assert not monitor.said_yes
    monitor.check(1.1, False, 0.3)
    monitor.look(False)
    assert monitor.said_yes and not monitor.check(1.2, False, 0.3).stop


@pytest.mark.parametrize("command", [Command.NO, Command.STOP])
def test_a_no_or_a_stop_takes_the_monitor_s_kept_yes_back(command):
    monitor = monitor_down_a_flight()
    monitor.look(True)
    monitor.on_command(command, 1.0)
    monitor.look(False)
    assert not monitor.said_yes and not monitor.foot_ok


def test_the_monitor_s_kept_yes_ends_at_a_landing_as_the_core_s_does():
    monitor = monitor_down_a_flight()
    monitor.look(True)
    for i in range(1, 31):  # level for 3 s, looking behind
        t = 1.0 + i / 10
        monitor.on_motion(MotionReport(t, 1.0, 0.0, 0.0))
        monitor.check(t, False, 0.3)
    monitor.on_motion(MotionReport(4.1, 1.0, 0.4, 0.0))  # nose down again
    monitor.check(4.1, False, 0.3)
    monitor.look(False)
    assert not monitor.said_yes and not monitor.foot_ok


def test_a_monitor_yes_given_level_does_not_outlive_a_change_of_way():
    monitor = TwoWayMonitor(None, AHEAD, BEHIND)
    monitor.check(1.0, True, 0.0, asking=True)
    monitor.on_command(Command.YES, 1.0)
    monitor.look(True)
    monitor.look(False)
    assert not monitor.said_yes


def test_a_stop_behind_is_decided_at_the_first_tick_after_a_change_of_way():
    drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
    drive.behind[Source.DEPTH_CAMERA] = (Ground.DROP, 0.3)
    assert not drive.run(1.0).stop
    drive.core.look(True)
    assert drive.core.tick(drive.t).stop


def test_a_drive_fault_is_held_as_long_whichever_way_the_device_turns():
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.on_health(HealthReport(0.1, 1.0, actuator_fault=True))
    assert core.tick(0.1).reason == DRIVE_FAULT
    core.look(True)
    core.on_health(HealthReport(0.3, 1.0))  # reported clear, well within fault_hold_s
    assert core.tick(0.3).reason == DRIVE_FAULT


def test_the_bump_detector_does_not_carry_one_way_s_pitch_into_the_other():
    mount = Mount(proprio_vote=True, top_mps=1.0)
    core = TwoWayCore(None, mount, mount)
    core.on_motion(MotionReport(0.1, 1.0, 0.2, 0.0))
    before = core.proprio
    core.look(True)
    assert core.proprio is not before and core.proprio.vote is None


@pytest.mark.parametrize(
    "mount", [Mount(), Mount(proprio_vote=True, top_mps=1.0)], ids=["plain", "proprio"]
)
def test_every_attribute_of_the_core_and_the_monitor_is_named_per_way_or_shared(mount):
    """A new attribute of DecisionCore or Monitor must be put in two_way.py's VIEW (each way has
    its own) or SHARED (the device's): left out, it would be shared without anyone choosing so."""
    for plain, two in ((DecisionCore, TwoWayCore), (Monitor, TwoWayMonitor)):
        assert not set(two.VIEW) & set(two.SHARED)
        assert set(vars(plain(None, mount))) == set(two.VIEW) | set(two.SHARED), plain.__name__


@pytest.mark.parametrize(
    "ahead, behind",
    [
        ("Obstacle ahead, stopping", "Obstacle behind, stopping"),
        ("Drop ahead, stopping", "Drop behind, stopping"),
        ("Stairs ahead, changing to tracks", "Stairs behind, changing to tracks"),
        (ASK_DOWN, "Stairs down behind. Say yes to go down on tracks"),
        ("Cannot see the ground ahead, slowing down", "Cannot see the ground behind, slowing down"),
        # a sound's place and a sensed person's zone are told from the device, not the way driven
        ("A siren ahead, slowing down", "A siren ahead, slowing down"),
        ("Someone may be near (room ahead), slowing down",) * 2,
        ("Level ground", "Level ground"),
    ],
)
def test_what_is_said_of_the_way_behind(ahead, behind):
    assert said_behind(ahead) == behind


# ---- climb_reverse: a device that climbs only backwards (SAHARA, #376)


def climber(**limits):
    return Drive(TwoWayCore(Limits(climb_reverse=True, **limits), AHEAD, BEHIND))


def both(kind, d=math.nan, step=math.nan):
    """The camera names it, the 3D camera measures it."""
    return {Source.CAMERA: (kind,), Source.DEPTH_CAMERA: (kind, d, step)}


@pytest.mark.parametrize("kind", [Ground.STAIRS_UP, Ground.CURB])
def test_a_step_ahead_is_asked_to_be_climbed_backwards(kind):
    drive = climber()
    drive.ahead = both(kind, 1.5, 0.17)
    d = drive.run()
    assert (d.mode, d.stop, d.reason) == (Mode.WHEELS, True, ASK_TURN[kind])
    drive.ahead = both(Ground.FLAT)  # turned away from it
    d = drive.run(3.0)
    assert (d.stop, d.reason) == (False, "Level ground")


def test_backing_at_the_step_it_asks_for_tracks_as_for_any_step():
    drive = climber()
    drive.ahead = both(Ground.STAIRS_UP, 1.5, 0.17)
    assert drive.run().reason == ASK_TURN[Ground.STAIRS_UP]
    drive.ahead, drive.behind = both(Ground.FLAT), both(Ground.STAIRS_UP, 1.5, 0.17)
    drive.core.look(True)
    d = drive.run()
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Stairs ahead, changing to tracks")


def test_without_climb_reverse_a_step_ahead_changes_to_tracks():
    assert Limits().climb_reverse is False
    drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
    drive.ahead = both(Ground.STAIRS_UP, 1.5, 0.17)
    d = drive.run()
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Stairs ahead, changing to tracks")


def test_one_sensor_does_not_ask_to_turn_round():
    drive = climber()
    drive.ahead = {Source.CAMERA: (Ground.FLAT,), Source.DEPTH_CAMERA: (Ground.STAIRS_UP, 1.5)}
    assert drive.run().reason not in ASK_TURN.values()


def test_stairs_down_are_asked_about_before_any_turn():
    drive = climber()
    drive.ahead = {Source.CAMERA: (Ground.STAIRS_DOWN,), Source.DEPTH_CAMERA: (Ground.CURB, 1.5)}
    assert drive.run().reason == ASK_DOWN


def test_the_stair_rear_sensors_are_their_own_source_measured_from_the_end():
    """SAHARA's backrest camera and levelled lidar (Source.STAIR_REAR) report the gap from the
    chair's end: the core stops for one 0.3 m behind while reversing, and it does not take the
    place of the rear 3D camera's report (#401's rear reader), which says nothing is there."""
    core = TwoWayCore(None, AHEAD, BEHIND)
    core.on_obstacle(ObstacleReport(0.1, 0.9, Source.DEPTH_CAMERA, math.inf), True)
    core.on_obstacle(ObstacleReport(0.1, 0.9, Source.STAIR_REAR, 0.3), True)
    core.on_obstacle(ObstacleReport(0.1, 0.9, Source.DEPTH_CAMERA, math.inf), True)
    core.look(True)
    assert core.obstacles[Source.STAIR_REAR].distance_m == pytest.approx(0.3)  # no offset
    assert core.obstacles[Source.DEPTH_CAMERA].distance_m == math.inf
    assert core.tick(0.2).stop


def _reversed_after(forward_s):
    """Drive forward forward_s with both ways' sensors reporting (the rear 3D camera measuring
    ground to 1.5 m), then back up with the rear 3D camera gone and no odometry: how far it backs
    up before the blind stop (D20)."""
    m = dict(front_wheels_m=0.5, front_tracks_m=0.5, camera_m=0.4, depth_camera_m=0.4)
    m.update(top_mps=0.5, reaction_s=0.2, decel_mps2=1.0, depth_required=True)
    c = TwoWayCore(None, Mount(**m), Mount(**m))
    t = 0.0

    def feed(rear_depth=True):
        for back in (False, True):
            c.on_ground(GroundReport(t, 0.9, Source.CAMERA, Ground.FLAT), back)
            if back and not rear_depth:
                continue
            report = GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=1.5)
            c.on_ground(report, back)

    for _ in range(round(forward_s * 10)):
        t += 0.1
        feed()
        c.tick(t)
    c.look(True)
    start = c.travelled_m
    for _ in range(600):
        t += 0.1
        feed(rear_depth=False)
        d = c.tick(t)
        if d.stop:
            break
    from mana_core.decision import BLIND_STOP

    assert d.stop and d.reason == BLIND_STOP, d
    return c.travelled_m - start


def test_a_forward_drive_does_not_move_the_rear_camera_s_ground_back():
    """#476: look() moved the rear way's end of measured ground back by all the travel since the
    way was left, though the rear camera kept reporting during the forward drive, so that end was
    already current: after 10 m forward the device backed up 10.8 m on ground measured to 1.5 m.
    It backs up as far as it does with no forward drive first."""
    control = _reversed_after(0.1)
    assert control < 1.5
    assert _reversed_after(20.0) == pytest.approx(control, abs=0.1)
