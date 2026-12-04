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
