"""The game's recordings on the SAHARA chair (campus5, Gazebo, 5 Dec; b17r clips, run.jsonl): three
contacts, replayed with the poses and positions from those logs against the all-round view
(surround.py) with the game's footprint (game.Footprint: 0.70 m ahead of base_link, 0.79 m
behind, 0.375 m each side; people 0.25 m round, a bottle 0.05 m).

The game ran the gate with config/robot_gate_sahara.yaml (b15g-game), which names no all-round
cameras: the gate's footprint checks, its walker checks and the core's obstacle latch were all
off there. These tests show what the gate does with them on, in those same situations."""

import math

import numpy as np

from mana_sim import surround as sr

GAME_FP = sr.Footprint(front_m=0.70, rear_m=0.79, half_m=0.375)


def ring(x, y, r, n=24):
    """The ground-plane points of a round thing's outline at (x, y)."""
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


def body(pose, wx, wy):
    """A world point in the chair's frame (x ahead, y to the left)."""
    x, y, h = pose
    dx, dy = wx - x, wy - y
    return dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)


def seen(xy, fp=GAME_FP):
    """As solid() keeps them: what is inside the footprint is the robot itself."""
    return xy[sr.gap(xy, fp) > 0.0]


def test_c2_r1_driving_on_with_a_bottle_at_the_front_corner_is_held():
    """c2_r1, 16.0 s: after its turn on the spot the chair stood at (39.32, 1.92) facing west, the
    bottle (38.41, 1.51) 0.23 m past its front and 0.37 m to the left, under the front 3D camera's
    view; driven on at 0.6 m/s, its front corner touched it at 17.4 s with MANA at GO."""
    bx, by = body((39.32, 1.92, -3.1), 38.41, 1.51)
    assert 0.9 < bx < 0.95 and 0.36 < by < 0.375  # in the path by a few millimetres
    xy = seen(ring(bx, by, 0.05))
    fwd, _, why = sr.hold(xy, GAME_FP, 0.6, 0.0)
    assert fwd == 0.0 and why
    r = sr.report(xy, GAME_FP)
    assert r.label == "" and r.distance_m < 0.3  # in the path: the core stops


def test_b_r1_a_person_the_chair_stands_against_keeps_it_stopped():
    """b_r1 and b_r2, the end: the chair stood with a person 0.55 m ahead of base_link (the game's
    people are not solid: the chair was 0.4 m into them). What is inside the footprint reads as
    the robot itself, but their front, past the chair's front, is still there: in the path at 0 m.
    A person touching the front, as a solid one would, is in the path at 0 m too."""
    for ahead in (0.55, 0.70 + 0.25):
        xy = seen(ring(ahead, 0.0, 0.25))
        assert len(xy)
        r = sr.report(xy, GAME_FP)
        assert r.label == "" and r.distance_m < 0.11
        assert sr.hold(xy, GAME_FP, 0.6, 0.0)[0] == 0.0


def test_d_r5_a_walker_coming_head_on_beside_the_path_keeps_the_stop():
    """d_r5, 27.6 to 29.2 s: stopped at (16.39, 16.45) facing east, a walker came the other way
    along y 17 (0.55 m to the left of the chair's centre line) at about 0.74 m/s; MANA let go at
    29.2 s with them 1.39 m ahead, the chair drove off at 0.6 m/s and touched them at 29.8 s.
    Checked against the move the driver asks for, the walker is met within 0.5 m: the core
    keeps the stop."""
    tracker = sr.Tracker()
    for k in range(10):  # the lidar's scans for the last second, in the odometry frame
        t = 28.2 + 0.1 * k
        tracker.update(t, ring(18.50 - 0.74 * (t - 28.2), 17.0, 0.25, n=12))
    (w,) = tracker.moving()
    assert w.vx < -0.6
    pose = (16.39, 16.45, 0.0)
    asked = sr.walker_check((0.6, 0.0))
    ahead = sr.meeting(tracker.moving(), pose, GAME_FP, *asked, sr.DEFAULTS)
    assert ahead < 0.5


def test_c2_r5_passing_a_bottle_0_19_m_off_the_side_slows_the_chair():
    """c2_r5, 13.5 to 18.0 s: after going round a bottle (0.05 m round, lower than the game's
    lidar at 0.30 m) the chair passed it at 0.60 m/s under "Way clear, go ahead.", its side 0.19 m
    from the bottle (0.62 m off its centre line), from 1.11 m ahead to 0.30 m behind its centre.
    No sensor of the game's gate sees there; the all-round view has it close beside or just ahead
    of the front on every one of those poses, and the core slows (PASSING), and says no go-ahead
    over it (core_node.PASSING_SAYS)."""
    for bx in (1.11, 0.95, 0.75, 0.61, 0.46, 0.29, 0.14, -0.01, -0.14, -0.30):
        r = sr.report(seen(ring(bx, 0.62, 0.05)), GAME_FP)
        assert r.label in (sr.CLOSE_BESIDE, sr.NARROW_PASSAGE), bx
