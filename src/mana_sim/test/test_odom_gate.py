"""OdomCheck on synthetic pose streams: lidar drift in a degenerate stretch, wheel slip, no info."""

from mana_sim.odom_logic import OdomCheck

DT = 0.1


def run(slip_from=None, gain=1.25, drift=(), degenerate=(), known=True, end=120.0):
    """The chair drives 1 m/s along x. a = wheels (gain times the speed from slip_from), b = lidar
    odometry (true motion, but 2 m/s over the drift span: it slides). degenerate: spans where the
    scan is degenerate. Returns (first time untrusted or None, the check)."""
    c = OdomCheck()
    xa = xb = 0.0
    flagged = None
    n = int(end / DT)
    for i in range(1, n + 1):
        t = i * DT
        xa += DT * (gain if slip_from is not None and t >= slip_from else 1.0)
        xb += DT * (2.0 if any(a <= t < b for a, b in drift) else 1.0)
        deg = any(a <= t < b for a, b in degenerate) if known else None
        v = c.update(t, (xa, 0.0, 0.0), (xb, 0.0, 0.0), degenerate=deg)
        if not v.trusted and flagged is None:
            flagged = t
    return flagged, c


def test_drift_in_degenerate_stretch_does_not_flag_afterwards():
    flagged, c = run(drift=[(50, 70)], degenerate=[(48, 72)])
    assert flagged is None and c.trusted and c.agree


def test_drift_without_degeneracy_info_flags_as_before():
    flagged, _ = run(drift=[(50, 70)], known=False)
    assert flagged is not None and 50 <= flagged < 55


def test_slip_flags_within_two_windows():
    flagged, _ = run(slip_from=30, degenerate=[(48, 72)])
    assert flagged is not None and flagged - 30 <= 20


def test_slip_after_a_drift_episode_still_flags():
    flagged, _ = run(slip_from=90, drift=[(50, 70)], degenerate=[(48, 72)])
    assert flagged is not None and 90 <= flagged <= 110


def test_gated_verdict_compares_nothing_and_restarts_window():
    c = OdomCheck()
    v = c.update(5.0, (0, 0, 0), (9, 0, 0), degenerate=True)
    assert v.gated and v.gap_m == 0 and v.trusted
    assert not c.history


def test_no_degeneracy_info_is_the_old_behaviour():
    c1, c2 = OdomCheck(), OdomCheck()
    for i in range(1, 400):
        t, b = i * DT, i * DT * (1.5 if i > 100 else 1.0)
        assert c1.update(t, (t, 0, 0), (b, 0, 0)) == c2.update(
            t, (t, 0, 0), (b, 0, 0), degenerate=None
        )
