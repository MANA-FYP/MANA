"""flight_witness: the camera's stairs seen going forwards count for the same riser read behind.

Gazebo, campus5 flight A, 5 Dec (v13 and b14n's t11): the chair turned round at the foot and
backed towards the first riser; the rear camera's picture was the flight close up and the stairs
models called it level, the rear 3D camera read a step 0.18 m high at 0 m. The core held "Step
behind, stopping" (one sensor) and the climb never began."""

import math

from mana_core.decision import Ground, Source
from mana_core.two_way import TwoWayCore

from mana_sim import flight_witness as fw

# flight A: the first riser across x at y 12.4, the way up -y; the chair came down the stairwell
RISER, UP = (1.4, 12.4), -math.pi / 2
BACK = 3 * math.pi / 2  # turned round, backing: the way the chair goes is -y again, up


def seen_going_forwards(w: fw.FlightWitness, t: float = 10.0, height: float = 0.18) -> None:
    w.camera_stairs(t, 0.8)
    w.depth_step(t + 0.2, RISER, UP, height)


def rear_camera(chair_y: float) -> tuple[float, float]:
    """The rear 3D camera 0.45 m behind the chair's middle, the chair facing +y."""
    return (1.4, chair_y - 0.45)


def test_the_riser_read_behind_where_the_camera_saw_the_flight_is_confirmed():
    w = fw.FlightWitness()
    seen_going_forwards(w)
    # 20 s on, turned round, the chair's middle at y 13.64: the riser 0.79 m behind the camera,
    # in the rear 3D camera's near blind zone (read at 0 m, 0.181 m high)
    assert w.confirms(30.0, rear_camera(13.64), BACK, 0.0, 0.181) == 0.8
    # further back it reads the riser where it is
    assert w.confirms(30.0, rear_camera(14.6), BACK, 1.75, 0.18) == 0.8


def test_no_camera_stairs_going_forwards_no_witness():
    w = fw.FlightWitness()
    w.depth_step(10.2, RISER, UP, 0.18)  # the 3D camera alone saw it
    assert w.confirms(30.0, rear_camera(13.64), BACK, 0.0, 0.181) is None
    w.camera_stairs(5.0, 0.8)  # the camera's stairs, but long before the step
    w.depth_step(10.2, RISER, UP, 0.18)
    assert w.confirms(30.0, rear_camera(13.64), BACK, 0.0, 0.181) is None


def test_a_step_elsewhere_or_of_another_height_is_not_the_flight():
    w = fw.FlightWitness()
    seen_going_forwards(w)
    assert w.confirms(30.0, rear_camera(14.6), BACK, 0.8, 0.18) is None  # 1 m short of the riser
    assert w.confirms(30.0, rear_camera(13.64), BACK, 0.0, 0.10) is None  # a 10 cm curb
    assert w.confirms(30.0, (3.0, 13.2), BACK, 0.0, 0.18) is None  # 1.6 m to the side
    assert w.confirms(30.0, rear_camera(13.64), math.pi / 2, 0.0, 0.18) is None  # looking away
    assert w.confirms(80.0, rear_camera(13.64), BACK, 0.0, 0.18) is None  # a minute on
    assert w.confirms(30.0, rear_camera(16.0), BACK, 0.0, 0.18) is None  # 3.1 m away: not at 0 m


def test_the_core_takes_the_flight_with_the_kept_camera_and_not_without_it():
    """b14n's report sequence through the two-way core: stairs ahead (camera and 3D camera), the
    turn, then behind the 3D camera's step at 0 m and the rear camera's level ground."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
    from test_two_way import AHEAD, BEHIND, Drive

    for witness, reason in ((False, "Step ahead, stopping"), (True, "Stairs ahead, changing")):
        drive = Drive(TwoWayCore(None, AHEAD, BEHIND))
        drive.pitch = 0.0
        drive.ahead = {
            Source.CLASSIFIER: (Ground.STAIRS_UP,),
            Source.DEPTH_CAMERA: (Ground.STAIRS_UP, 1.35, 0.18),
        }
        assert drive.run(1.0).reason == "Stairs ahead, changing to tracks"
        drive.ahead = {Source.CLASSIFIER: (Ground.FLAT,), Source.DEPTH_CAMERA: (Ground.FLAT,)}
        drive.run(6.0)  # turning round: the front sees the stairwell's floor
        drive.behind = {
            Source.CLASSIFIER: (Ground.FLAT,),
            Source.DEPTH_CAMERA: (Ground.STAIRS_UP, 0.0, 0.181),
        }
        w = fw.FlightWitness()
        seen_going_forwards(w)
        if witness and w.confirms(30.0, rear_camera(13.64), BACK, 0.0, 0.181) is not None:
            drive.behind[Source.CAMERA] = (Ground.STAIRS_UP,)
        drive.core.look(True)  # said "behind" by core_node
        d = drive.run(4.0)
        assert d.reason.startswith(reason) and d.stop is (not witness), (witness, d)
