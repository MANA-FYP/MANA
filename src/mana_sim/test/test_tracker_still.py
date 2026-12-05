"""A still thing whose lidar centroid wanders is not a walker (mana_sim.surround.Tracker)."""

import math

import numpy as np

from mana_sim import surround as sr


def cluster(x, y, n=6):
    return np.array([(x, y + 0.03 * i) for i in range(n)])


def test_a_wandering_centroid_is_not_a_walker_and_a_walker_is():
    """Gazebo, campus5, 5 Dec: the chair stood stopped ("in the path, 0 m") for a walker that was
    not there: the nearest person was 2.7 m off and walking away. A still thing's centroid that
    wanders a few centimetres between scans has a speed; it has not gone anywhere."""
    t = sr.Tracker()
    rng = np.random.default_rng(1)
    for k in range(30):  # 3 s of scans, the centroid jumping 3 cm towards the chair and back
        jitter = 0.03 if k % 2 else -0.03
        t.update(k * 0.1, cluster(2.0 + jitter, 0.5 + rng.normal(0, 0.005)))
    assert t.moving() == []
    w = sr.Tracker()
    for k in range(10):  # a person walking 1.1 m/s
        w.update(k * 0.1, cluster(3.0 - 0.11 * k, -1.0))
    assert len(w.moving()) == 1


def test_a_piece_of_wall_in_a_persons_shadow_is_not_a_walker():
    """Gazebo, campus5, 5 Dec: a person walking along the corridor 0.45 m from its wall cut the
    wall's scan into short pieces between their shadows; the pieces moved with the shadows at 1.3
    to 1.7 m/s and the chair was stopped for them."""
    t = sr.Tracker()
    for k in range(10):
        px = 3.0 - 0.13 * k  # the person, 1.0 m to the side, walking past
        person = np.array([(px + 0.04 * i, 1.0) for i in range(6)])
        # the wall 1.45 m to the side, seen from the origin: hidden behind the person from the
        # lidar's point of view, a short piece showing just past their shadow
        shadow_end = px * 1.45 / 1.0 + 0.3
        wall = np.array([(shadow_end + 0.05 * i, 1.45) for i in range(10)])
        xy = np.concatenate([person, wall])
        ranges = np.hypot(xy[:, 0], xy[:, 1])
        t.update(k * 0.1, xy, ranges)
    assert all(abs(w.y - 1.0) < 0.1 for w in t.moving())  # only the person


def test_a_walker_whose_legs_swing_is_seen_walking_straight():
    """Gazebo, campus5, 5 Dec: a person walking straight along the corridor at 1.1 m/s, their
    lidar centroid swinging 8 cm from side to side with their legs, was taken to head 23 degrees
    towards the standing chair 1.4 m to the side, and the chair was stopped for them."""
    t = sr.Tracker()
    for k in range(20):
        swing = 0.04 if k % 2 else -0.04
        t.update(k * 0.1, cluster(-3.0 + 0.11 * k, -1.4 + swing, n=4))
    (w,) = t.moving()
    assert abs(w.vy) < 0.05 and abs(w.vx - 1.1) < 0.1
    fp = sr.Footprint(0.8, 0.5, 0.371)
    assert sr.meeting([w], (0.0, 0.0, 0.0), fp, 0.0, 0.0) == float("inf")


def test_a_wall_piece_beside_the_path_is_not_a_walker_coming_into_it():
    """Gazebo, campus5, floor 2 corridor, 5 Dec (v12): the chair drove west 0.25 m from the north
    wall; a 0.6 m piece of it, its visible part sliding with the chair, was tracked at 0.21 m/s
    along the wall, 0.63 m beside the chair's middle, and its radius reached into the path: the
    chair was stopped three times for it. Already beside the path, it is the all-round view's
    report now (close beside), not one coming into it."""
    fp = sr.Footprint(0.80, 0.50, 0.371)
    wall = sr.Track(36.99, 17.93, 0.30, 0.0, vx=-0.21, vy=0.0, seen=12)
    assert sr.meeting([wall], (38.0, 17.3, math.pi), fp, 0.3, 0.0) == math.inf
    # one walking at the chair along its path still meets it, and one coming across it
    head_on = sr.Track(35.0, 17.3, 0.2, 0.0, vx=0.8, vy=0.0, seen=12)
    assert sr.meeting([head_on], (38.0, 17.3, math.pi), fp, 0.3, 0.0) < 2.0
    across = sr.Track(36.5, 18.6, 0.2, 0.0, vx=0.0, vy=-0.8, seen=12)
    assert sr.meeting([across], (38.0, 17.3, math.pi), fp, 0.3, 0.0) < 2.0


def test_a_walker_counts_once_its_velocity_is_the_line_through_half_a_second():
    """Gazebo, campus5, floor 2 corridor, 5 Dec (v12): a cluster in a classroom doorway beside
    the chair, seen 4 scans, its parallax read as 0.44 to 0.55 m/s towards the path: a stop with
    nobody within 2.9 m. Scan-to-scan speeds do not count; the line fit over window_s / 2 does."""
    t = sr.Tracker()
    for k in range(4):  # 0.3 s, 0.165 m: a thing that seems to come at 0.55 m/s
        t.update(k * 0.1, np.array([[35.63, 18.07 - 0.055 * k]]))
    assert t.moving() == []


def test_a_doorway_drifting_at_a_fifth_of_a_metre_a_second_is_standing():
    """Gazebo, campus5, floor 2 corridor, 5 Dec (v13, 90.6 s): a door jamb 0.7 m beside the
    chair, its visible part shifting as the chair passed, drifted at 0.21 m/s and the chair was
    stopped for it. Walking people go 0.5 m/s and more; slower is standing, and what stands is
    the all-round view's report."""
    t = sr.Tracker()
    for k in range(12):  # 1.1 s, 0.23 m along the wall
        t.update(k * 0.1, np.array([[36.93 - 0.021 * k, 17.93]]))
    assert t.moving() == []
    w = sr.Tracker()
    for k in range(12):  # a slow walker, 0.5 m/s
        w.update(k * 0.1, np.array([[36.93 - 0.05 * k, 17.0]]))
    assert len(w.moving()) == 1


def test_a_wall_end_seen_half_a_second_at_a_third_of_a_metre_a_second_is_no_walker():
    """b14n t16 (campus, 5 Dec, 20.0 s): a piece of the corridor's south wall beside the chair
    (28.15, 15.04), seen 6 scans, its visible part shifting at 0.32 m/s as the chair turned away:
    a 0.8 s stop with nothing within 1 m. A walker counts after 0.8 s of the line fit and at 0.4
    m/s or more (people walk 0.5 m/s and faster)."""
    t = sr.Tracker()
    for k in range(6):
        t.update(k * 0.1, np.array([[28.15 + 0.02 * k, 15.04 + 0.025 * k]]))
    assert t.moving() == []
    w = sr.Tracker()
    for k in range(10):  # a walker at 0.5 m/s, seen 0.9 s
        w.update(k * 0.1, np.array([[28.0 + 0.05 * k, 17.0]]))
    assert len(w.moving()) == 1
