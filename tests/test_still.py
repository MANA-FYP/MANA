"""An obstacle beside or behind the device (decision.BESIDE, BEHIND): a stop that also holds the
turn and the reverse a host allows after other stops (DriveRequest.still). Pure Python."""

import math

from mana_core.decision import (
    BEHIND,
    BESIDE,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.monitor import Monitor

SIM = Mount(front_wheels_m=0.47, front_tracks_m=1.1, depth_camera_m=0.35, lidar_m=0.4)


def lidar(t, distance_m, label=""):
    return ObstacleReport(t, 0.9, Source.LIDAR, distance_m, label)


def test_beside_and_behind_stop_say_where_and_hold_the_turn_and_the_reverse():
    for label, said in (
        (BESIDE, "Obstacle beside, stopping"),
        (BEHIND, "Obstacle behind, stopping"),
    ):
        core = DecisionCore(Limits(), SIM)
        core.on_obstacle(lidar(1.0, 0.7, label))  # 0 m from the tracks' front
        dec = core.tick(1.0)
        assert dec.stop and dec.reason == said and core.still()
        assert core.tick(1.3).stop  # the report is still fresh
        dec = core.tick(1.6)  # stale: the stop holds hold_s from 1.3, and the hold with it
        assert dec.stop and dec.reason == said and core.still()
        dec = core.tick(1.9)
        assert not dec.stop and not core.still()


def test_an_obstacle_ahead_stops_as_before_and_leaves_the_turn_and_the_reverse():
    core = DecisionCore(Limits(), SIM)
    core.on_obstacle(lidar(1.0, 1.0))
    dec = core.tick(1.0)
    assert dec.stop and dec.reason == "Obstacle ahead, stopping" and not core.still()


def test_beside_further_than_the_stop_distance_does_not_stop():
    core = DecisionCore(Limits(), SIM)
    core.on_obstacle(lidar(1.0, 0.7 + 1.5, BESIDE))
    assert not core.tick(1.0).stop and not core.still()


def test_beside_is_never_taken_for_the_steps_ahead():
    """A lidar return as near as the start of a step the 3D camera sees is that step's riser,
    and does not stop the chair (readiness review); one beside the chair is not."""
    core = DecisionCore(Limits(), SIM)
    step = GroundReport(1.0, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_UP, 0.4, 0.15, 3.0)
    core.on_ground(step)
    core.on_obstacle(lidar(1.0, 0.7 + 0.2))  # the riser, seen by the lidar plane
    assert not core.tick(1.0).reason.startswith("Obstacle")
    core.on_obstacle(lidar(1.1, 0.7, BESIDE))
    assert core.tick(1.1).stop and core.still()
    monitor = Monitor(Limits(), SIM)
    monitor.on_ground(step)
    monitor.on_obstacle(lidar(1.1, 0.7, BESIDE))
    assert monitor.check(1.1, False, 1.0).stop


def test_a_clock_gone_back_drops_the_hold():
    core = DecisionCore(Limits(), SIM)
    core.on_obstacle(lidar(5.0, 0.7, BESIDE))
    assert core.tick(5.0).stop and core.still()
    assert not core.tick(1.0).stop and not core.still()
    assert math.isinf(core._seen_at.get("still", -math.inf))


def test_a_report_ahead_never_replaces_one_beside_or_behind():
    """Review of #395, finding 1: the core kept one report per source, and a thing close ahead
    replaced a person behind; the stop was then "Obstacle ahead" and the reverse was allowed."""
    core = DecisionCore(Limits(), SIM)
    core.on_obstacle(lidar(1.0, 0.7, BEHIND))
    core.on_obstacle(lidar(1.0, 0.35))  # 0.35 m ahead of the lidar: inside the tracks' length
    dec = core.tick(1.0)
    assert dec.stop and core.still() and dec.reason == "Obstacle behind, stopping"
    core.on_obstacle(lidar(1.1, math.inf, BESIDE))  # the sender: nothing beside or behind now
    core.on_obstacle(lidar(1.1, 0.35))
    assert core.tick(1.1).stop and core.still()  # held for hold_s from when it was last seen
    core.on_obstacle(lidar(1.6, 0.35))
    dec = core.tick(1.6)
    assert dec.stop and dec.reason == "Obstacle ahead, stopping" and not core.still()


def test_beside_and_behind_are_told_as_places_not_names():
    """Finding 9: "Beside ahead, move left a little." and "Stop. Beside ahead, less than a
    metre." The directions say where it is."""
    from mana_core.messages import direction

    core = DecisionCore(Limits(), SIM)
    core.on_obstacle(lidar(1.0, 0.7, BESIDE))
    core.tick(1.0)
    said = direction(core, 1.0)
    assert said is not None and said.text == "Stop. Obstacle beside."
