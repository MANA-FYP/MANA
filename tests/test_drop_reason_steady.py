"""The reason of a drop stop stays the same while the stop holds. Pure Python."""

from mana_core.decision import DecisionCore, Ground, GroundReport, MotionReport, Source

DEPTH, CAM = Source.DEPTH_CAMERA, Source.CAMERA


def test_a_held_drop_stop_does_not_flip_between_drop_and_stairs_down():
    # Gazebo, mws2, 4 Dec: at a 0.2 m ledge, turning on the spot, the 3D camera read a drop and
    # stairs down in turns, and the reason on the screen flipped with it several times a second
    c = DecisionCore()
    reasons = []
    for k in range(20):
        t = 100.0 + 0.1 * k
        kind = Ground.DROP if k % 2 == 0 else Ground.STAIRS_DOWN
        c.on_ground(GroundReport(t, 0.9, DEPTH, kind, 0.3, step_height_m=0.2))
        c.on_ground(GroundReport(t, 0.9, CAM, Ground.FLAT))
        c.on_motion(MotionReport(t, 0.9))
        d = c.tick(t)
        assert d.stop
        reasons.append(d.reason)
    assert set(reasons) == {"Drop ahead, stopping"}


def test_stairs_down_then_a_drop_is_called_a_drop():
    # komail0's review of #371: the 3D camera reads stairs down, then a drop; the reason must
    # change to the drop (as on main), not keep the stairs while the stop holds
    c = DecisionCore()
    reasons = []
    for k, kind in enumerate([Ground.STAIRS_DOWN] * 3 + [Ground.DROP] * 3):
        t = 100.0 + 0.1 * k
        step = 0.17 if kind == Ground.STAIRS_DOWN else 0.6
        c.on_ground(GroundReport(t, 0.9, DEPTH, kind, 0.3, step_height_m=step))
        c.on_ground(GroundReport(t, 0.9, CAM, Ground.FLAT))
        c.on_motion(MotionReport(t, 0.9))
        reasons.append(c.tick(t).reason)
    assert reasons[-1] == "Drop ahead, stopping"
