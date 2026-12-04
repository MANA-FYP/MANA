"""A still thing whose lidar centroid wanders is not a walker (mana_sim.surround.Tracker)."""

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
