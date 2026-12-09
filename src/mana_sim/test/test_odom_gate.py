"""OdomCheck on synthetic pose streams: lidar drift in a degenerate stretch, wheel slip, no info."""

from mana_sim.odom_logic import OdomCheck, summarise

DT = 0.1


def run(slip_from=None, gain=1.25, drift=(), degenerate=(), known=True, end=120.0, latch=20.0):
    """The chair drives 1 m/s along x. a = wheels (gain times the speed from slip_from), b = lidar
    odometry (true motion, but 2 m/s over the drift span: it slides). degenerate: spans where the
    scan is degenerate. Returns (first time untrusted or None, the check)."""
    c = OdomCheck(latch_after_s=latch)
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
    flagged, _ = run(drift=[(50, 70)], known=False, latch=0.0)
    assert flagged is not None and 50 <= flagged < 55


def test_slip_flags_within_latch_window_and_gate():
    flagged, _ = run(slip_from=30, degenerate=[(48, 72)])
    assert (
        flagged is not None and flagged - 30 <= 20 + 10 + 24
    )  # latch_after_s + a window + the 24 s gated


def test_slip_after_a_drift_episode_still_flags():
    flagged, _ = run(slip_from=90, drift=[(50, 70)], degenerate=[(48, 72)])
    assert flagged is not None and 90 <= flagged <= 120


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


def drive(c, episodes=(), gain=1.25, slip_from=None, end=120.0):
    """a = wheels, b = lidar odometry at 1 m/s. During each episode (start, end) a reads `gain`
    times the speed (a disagreement that ends), from slip_from on for good. Returns the first
    time untrusted (or None) and the first time agree_recently was False."""
    xa = xb = 0.0
    latched = off = None
    for i in range(1, int(end / DT) + 1):
        t = i * DT
        slipping = (slip_from is not None and t >= slip_from) or any(
            a <= t < b for a, b in episodes
        )
        xa += DT * (gain if slipping else 1.0)
        xb += DT
        v = c.update(t, (xa, 0.0, 0.0), (xb, 0.0, 0.0))
        off = t if off is None and not v.agree_recently else off
        latched = t if latched is None and not v.trusted else latched
    return latched, off


def test_default_latch_is_20_s():
    assert OdomCheck().latch_after_s == 20.0


def test_short_disagreement_does_not_latch():
    c = OdomCheck()
    latched, off = drive(c, episodes=[(30, 39)])  # the clean run's 9 s
    assert off is not None  # the windowed signal did see it
    assert latched is None and c.trusted


def test_sustained_slip_latches_within_latch_after_plus_a_window():
    c = OdomCheck()
    latched, off = drive(c, slip_from=30)
    assert latched is not None
    assert latched - off >= c.latch_after_s - 2 * DT
    assert latched - 30 <= c.latch_after_s + c.window_s
    assert not c.trusted


def test_latch_holds_after_the_motions_agree_again_and_reset_clears_it():
    c = OdomCheck()
    latched, _ = drive(c, episodes=[(10, 60)])  # a long episode, then agreement
    assert latched is not None
    assert c.agree and not c.trusted  # windowed signal forgot, latch did not
    c.reset()
    assert c.trusted and c.agree and c.disagree_s == 0.0


def test_latch_after_zero_latches_on_first_disagreement():
    c = OdomCheck(latch_after_s=0.0)
    latched, off = drive(c, episodes=[(30, 39)])
    assert latched == off


def test_degenerate_stretch_is_not_counted_as_disagreement():
    c = OdomCheck()
    drive(c, episodes=[(30, 45)], end=46.0)
    before = c.disagree_s
    assert 0 < before < c.latch_after_s
    for k in range(1, 600):  # a long degenerate stretch
        v = c.update(46 + k, (0, 0, 0), (0, 0, 0), degenerate=True)
    assert v.gated and c.disagree_s == before and c.trusted


def test_a_stale_stretch_is_not_counted_as_disagreement():
    """#467: the stale branch returned without resetting the last compared time, so the next
    compared update added the whole 30 s dropout to disagree_s: about 5 s of disagreement before
    it and 1.5 s after it latched the position untrusted."""
    c = OdomCheck()
    t = 0.0
    while t < 6.0:  # the wheels say 1 m/s, the lidar odometry 0.5 m/s
        c.update(t, (t, 0, 0), (0.5 * t, 0, 0))
        t = round(t + DT, 2)
    before = c.disagree_s
    assert 0 < before < c.latch_after_s and not c.agree
    while t < 36.0:  # the lidar odometry goes quiet
        v = c.update(t, (6.0, 0, 0), (3.0, 0, 0), age_b_s=2.0)
        t = round(t + DT, 2)
        assert v.stale and not v.trusted  # not trusted while stale, but not latched
    assert c.disagree_s == before and c.trusted
    for _ in range(15):  # fresh again, still disagreeing
        v = c.update(t, (6.0 + (t - 36.0), 0, 0), (3.0, 0, 0))
        t = round(t + DT, 2)
    assert v.trusted and c.disagree_s < before + 1.5 + 1e-6


def test_no_window_spans_a_stale_stretch():
    """#467: the history is dropped while a source is stale, as for a degenerate stretch, so a
    source back from a dropout (perhaps restarted elsewhere) is compared afresh after
    min_span_s, not across the dropout."""
    c = OdomCheck()
    for i in range(1, 51):  # 5 s in agreement
        c.update(i * DT, (i * DT, 0, 0), (i * DT, 0, 0))
    c.update(5.5, (5.5, 0, 0), (5.0, 0, 0), age_b_s=2.0)
    assert not c.history
    # back, its pose jumped by 4 m while it was away: no window reaches back over the jump
    for i in range(1, 30):
        t = 5.5 + i * DT
        v = c.update(t, (t, 0, 0), (t + 4.0, 0, 0))
    assert v.agree_recently and v.trusted and v.gap_m < 1e-6


def rows(c, episodes=(), slip_from=None, gain=1.25, end=120.0):
    """The run's trace as summarise reads it, from the same drive as drive()."""
    xa = xb = 0.0
    out = []
    for i in range(1, int(end / DT) + 1):
        t = i * DT
        slipping = (slip_from is not None and t >= slip_from) or any(
            a <= t < b for a, b in episodes
        )
        xa += DT * (gain if slipping else 1.0)
        xb += DT
        v = c.update(t, (xa, 0.0, 0.0), (xb, 0.0, 0.0))
        out.append({"t": t, "gap_m": v.gap_m, "trusted": int(v.trusted), "degenerate": 0})
    return out


def test_the_summary_times_a_slip_from_the_latch():
    c = OdomCheck()
    s = summarise(rows(c, slip_from=30), slip_from_s=30)
    assert not s["flagged_before_slip"]
    assert c.latch_after_s - 2 * DT <= s["first_flag_delay_s"] <= c.latch_after_s + c.window_s


def test_a_false_alarm_latched_before_the_slip_gives_no_delay():
    c = OdomCheck()
    s = summarise(rows(c, episodes=[(5, 40)], slip_from=60), slip_from_s=60)
    assert s["flagged_before_slip"] and s["false_alarm_s"] > 0
    assert s["first_flag_delay_s"] is None  # the latch was up from the false alarm, not the slip
