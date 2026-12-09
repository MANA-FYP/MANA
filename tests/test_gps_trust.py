"""GPS trust (mana_core.gps_trust) on synthetic 1 Hz traces; noise is seeded."""

import random

from mana_core.gps_trust import GpsState, GpsTrust

OUT, IN, UNSURE = GpsState.OUTDOOR, GpsState.INDOOR, GpsState.UNSURE


def run(gt, trace, start=0.0):
    """trace: accuracies (None = no fix), one per second. Returns readings and state changes."""
    readings, changes = [], []
    for i, acc in enumerate(trace):
        before = gt.state
        r = gt.update(start + i, acc)
        readings.append(r)
        if r.state != before:
            changes.append((start + i, r.state))
    return readings, changes


def test_walking_in_through_a_doorway_changes_state_once():
    rng = random.Random(1)
    # 4 m in the open, worsening to 30 m over 10 s at the door, then 25 to 40 m inside
    trace = [4 + rng.uniform(-1, 1) for _ in range(20)]
    trace += [4 + 2.6 * i + rng.uniform(-2, 2) for i in range(10)]
    trace += [rng.uniform(25, 40) for _ in range(30)]
    _, changes = run(GpsTrust(), trace)
    assert [s for _, s in changes] == [IN]


def test_accuracy_oscillating_around_the_exit_level_does_not_flap():
    rng = random.Random(2)
    gt = GpsTrust()
    trace = [4.0] * 5 + [(11 if i % 2 else 19) + rng.uniform(-1, 1) for i in range(120)]
    _, changes = run(gt, trace)
    assert changes == []
    assert gt.state == OUT


def test_accuracy_oscillating_around_the_enter_level_does_not_flap():
    rng = random.Random(3)
    gt = GpsTrust()
    run(gt, [30.0] * 5)
    assert gt.state == IN
    _, changes = run(gt, [(6 if i % 2 else 10) + rng.uniform(-0.5, 0.5) for i in range(120)], 5)
    assert changes == []
    assert gt.state == IN


def test_a_multipath_jump_grows_the_bound_and_drops_trust_at_once():
    rng = random.Random(4)
    gt = GpsTrust()
    for i in range(20):
        r = gt.update(i, 4 + rng.uniform(-0.5, 0.5), pos_m=(1.2 * i, 0.0))
    assert r.trust > 0.9
    before = r.bound_m
    # the position leaps 40 m while the receiver still reports 4 m
    r = gt.update(20, 4.0, pos_m=(1.2 * 20 + 40, 0.0))
    assert r.bound_m > before + 30
    assert r.trust < 0.1
    # it is not forgotten on the next sample, and recovers slowly
    r = gt.update(21, 4.0, pos_m=(1.2 * 21 + 40, 0.0))
    assert r.trust < 0.2
    for i in range(22, 22 + 120):
        r = gt.update(i, 4.0, pos_m=(1.2 * i + 40, 0.0))
    assert r.trust > 0.9


def test_a_long_outage_is_unsure_after_the_dwell_not_before():
    gt = GpsTrust()
    run(gt, [4.0] * 10)
    r1, ch1 = run(gt, [None] * 2, 10)
    assert gt.state == OUT  # a short gap changes nothing
    _, ch2 = run(gt, [None] * 20, 12)
    assert [s for _, s in ch1 + ch2] == [UNSURE]
    assert ch2[0][0] == 10 + 3  # exit dwell of 3 s from the first missing fix
    r, _ = run(gt, [None], 40)
    assert r[0].bound_m > 40  # the bound keeps growing while nothing arrives


def test_coming_back_outdoors_takes_the_dwell_and_then_stays():
    rng = random.Random(5)
    gt = GpsTrust()
    run(gt, [rng.uniform(25, 40) for _ in range(20)])
    assert gt.state == IN
    trace = [3 + rng.uniform(0, 2) for _ in range(30)]
    _, changes = run(gt, trace, 20)
    assert [s for _, s in changes] == [OUT]
    assert changes[0][0] == 25  # 5 s of good fixes first


def test_signal_quality_and_enclosure_lower_trust_when_given():
    gt = GpsTrust()
    base = gt.update(0, 4.0).trust
    assert gt.update(1, 4.0, n_sats=5).trust < base
    assert gt.update(2, 4.0, snr_db=22).trust < base
    assert gt.update(3, 4.0, enclosure=0.9).trust < base
    assert gt.update(4, 4.0, n_sats=12, snr_db=40, enclosure=0.0).trust == base


def test_the_bound_is_larger_for_a_worse_fix_and_for_an_old_one():
    gt = GpsTrust()
    good = gt.update(0, 3.0).bound_m
    assert gt.update(1, 12.0).bound_m > good
    assert gt.update(2, 3.0, fix_age_s=3.0).bound_m > good


def test_recovery_after_a_long_outage_takes_the_enter_dwell():
    gt = GpsTrust()
    run(gt, [4.0] * 10 + [None] * 30)
    assert gt.state == UNSURE
    _, changes = run(gt, [4.0] * 10, 40)
    assert (45, OUT) in changes


def test_a_negative_fix_age_is_zero():
    a, b = GpsTrust(), GpsTrust()
    ra, rb = a.update(0.0, 4.0, fix_age_s=-3.0), b.update(0.0, 4.0, fix_age_s=0.0)
    assert ra == rb and ra.trust <= 1.0


def test_a_clock_going_back_restarts_the_dwell_timers():
    gt = GpsTrust()
    run(gt, [4.0] * 5, 100)
    run(gt, [30.0] * 2, 105)  # leave timer running from 105
    _, changes = run(gt, [30.0] * 6, 0)  # the clock jumps back to 0
    assert changes and changes[0][1] == IN and changes[0][0] <= 4


def test_a_clock_going_back_does_not_turn_the_time_into_a_multipath_bias():
    """The same good fix at the same place, before and after the clock jumps back 110 s (a world
    reset, a bag played again): the negative time since the last fix made a bias of 327 m, trust
    0 and INDOOR, for about 11 minutes."""
    gt = GpsTrust()
    for t in range(100, 111):
        gt.update(float(t), 3.0, pos_m=(0.0, 0.0))
    for t in range(0, 6):
        r = gt.update(float(t), 3.0, pos_m=(0.0, 0.0))
        assert r.trust > 0.9 and r.state == OUT and r.bound_m < 10.0, (t, r)
    # a real jump after the reset still counts
    r = gt.update(6.0, 3.0, pos_m=(60.0, 0.0))
    assert r.trust < 0.5


def test_a_stamp_a_little_out_of_order_keeps_a_multipath_bias():
    """An 80 m jump is multipath; a fix stamped 0.05 s before the last must not clear it."""
    gt = GpsTrust()
    for t in range(10):
        gt.update(float(t), 3.0, pos_m=(0.0, 0.0))
    assert gt.update(10.0, 3.0, pos_m=(80.0, 0.0)).trust == 0.0
    for t in (9.95, 11.0, 15.0):
        r = gt.update(t, 3.0, pos_m=(80.0, 0.0))
        assert r.trust == 0.0 and r.bound_m > 50.0, (t, r)


def test_with_no_fix_after_the_clock_goes_back_the_bound_is_unknown():
    gt = GpsTrust()
    for t in range(100, 111):
        gt.update(float(t), 3.0, pos_m=(0.0, 0.0))
    for t in (0.0, 50.0, 300.0):
        assert gt.update(t, None).bound_m == float("inf")
