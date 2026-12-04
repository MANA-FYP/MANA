"""A device that drives both ways (mana_core/two_way.py): it reads the sensors that look the way it
is asked to go, and each way keeps its own hazards."""

import math

import pytest
from mana_core.decision import (
    DecisionCore,
    Ground,
    GroundReport,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.two_way import TwoWayCore, TwoWayMonitor, mirrored, way

# a chair 0.74 m long ahead of its centre and 0.46 m behind, sensors 0.45 m either way
AHEAD = Mount(front_wheels_m=0.74, front_tracks_m=0.74, camera_m=0.45, depth_camera_m=0.45)
BEHIND = Mount(front_wheels_m=0.46, front_tracks_m=0.92, camera_m=0.45, depth_camera_m=0.45)


def ground(t, kind=Ground.FLAT, d=math.nan, source=Source.DEPTH_CAMERA, seen=math.nan):
    return GroundReport(t, 0.9, source, kind, d, math.nan, seen)


class Drive:
    """The core fed at 10 Hz with what the two ground sensors see each way."""

    def __init__(self, core):
        self.core, self.t = core, 0.0
        self.ahead = {Source.CAMERA: (Ground.FLAT,), Source.DEPTH_CAMERA: (Ground.FLAT,)}
        self.behind = dict(self.ahead)

    def run(self, seconds=0.5):
        for _ in range(round(seconds * 10)):
            self.t += 0.1
            for back, seen in ((False, self.ahead), (True, self.behind)):
                for source, reading in seen.items():
                    report = ground(self.t, *reading[:2], source=source)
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
