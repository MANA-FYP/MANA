"""The obstacle reason names what is in the way where the object detector names it and a range
sensor has it there (messages.named_reason): the game's a1 (campus5, 5 Dec), a person standing
2.5 m ahead of the SAHARA chair's centre (1.8 m from its front, where its sensors sit), was
"Obstacle ahead, stopping", as were a cable and a bottle. Pure Python."""

from mana_core.decision import (
    DecisionCore,
    Ground,
    GroundReport,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.messages import named_reason

NOW = 100.0
SAHARA = Mount(  # mana_sim config/robot_gate_sahara.yaml: every sensor at the front, 0.70 m
    front_wheels_m=0.70,
    front_tracks_m=0.70,
    camera_m=0.70,
    depth_camera_m=0.70,
    lidar_m=0.70,
    top_mps=1.0,
    reaction_s=0.5,
    decel_mps2=3.0,
)
STOP = "Obstacle ahead, stopping"


def core(*seen):
    c = DecisionCore(mount=SAHARA)
    c.on_ground(GroundReport(NOW, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
    c.on_motion(MotionReport(NOW, 0.9))
    for source, distance, label in seen:
        c.on_obstacle(ObstacleReport(NOW, 0.9, source, distance, label))
    c.tick(NOW)
    return c


def test_a_person_the_lidar_also_has_is_named_in_the_reason():
    c = core((Source.DETECTOR, 1.8, "person"), (Source.LIDAR, 1.82, ""))
    assert c.decision.reason.startswith("Obstacle ahead")  # the core's own reason stays
    tail = c.decision.reason.removeprefix("Obstacle")
    assert named_reason(c, c.decision.reason, NOW) == "Person" + tail
    assert named_reason(c, STOP, NOW) == "Person ahead, stopping"
    c = core(
        (Source.DETECTOR, 1.0, "bottle"), (Source.DEPTH_CAMERA, 1.05, "something on the floor")
    )
    assert named_reason(c, STOP, NOW) == "Bottle ahead, stopping"
    c = core(
        (Source.DETECTOR, 1.1, "floor cable"),
        (Source.DEPTH_CAMERA, 1.1, "something low across the path"),
    )
    assert named_reason(c, STOP, NOW) == "Cable ahead, stopping"


def test_no_name_without_a_range_sensor_there_or_for_a_thing_behind_a_nearer_one():
    assert named_reason(core((Source.DETECTOR, 1.8, "person")), STOP, NOW) == STOP
    c = core(
        (Source.DETECTOR, 3.0, "person"), (Source.LIDAR, 1.0, ""), (Source.DEPTH_CAMERA, 3.0, "")
    )
    assert named_reason(c, STOP, NOW) == STOP  # the person is not what stops it
    c = core((Source.DETECTOR, 1.8, "obstacle"), (Source.LIDAR, 1.8, ""))
    assert named_reason(c, STOP, NOW) == STOP  # the detector was not sure enough to name it
    c = core((Source.DETECTOR, 1.8, "person"), (Source.LIDAR, 1.8, ""))
    assert named_reason(c, "Drop ahead, stopping", NOW) == "Drop ahead, stopping"
    assert named_reason(c, STOP, NOW + 5.0) == STOP  # reports gone stale
