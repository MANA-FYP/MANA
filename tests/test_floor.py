"""The barometric floor estimator on synthetic walks (seeded noise). Synthetic only: a real phone
walk with known floor changes is still to do."""

import math
import random

from mana_core.floor import FloorEstimator, FloorParams, pressure_to_height, replay

P0 = 1013.25
HZ = 2.0
FH = 4.0


def to_hpa(h):
    return P0 * math.exp(-h * 9.80665 * 0.0289644 / (8.31446 * 288.15))


def walk(legs, drift_hpa_h=0.0, noise=0.02, seed=1):
    """legs: (seconds, height at the end, stairs, stepping). Returns samples and the true floor
    (None while between floors) for each."""
    rnd = random.Random(seed)
    t, h = -10.0, 0.0  # 10 s of reference first
    samples, truth = [], []
    legs = [(10.0, 0.0, False, True)] + list(legs)
    for secs, end, stairs, stepping in legs:
        n = int(secs * HZ)
        h0 = h
        for k in range(1, n + 1):
            h = h0 + (end - h0) * k / n
            t += 1 / HZ
            p = to_hpa(h) - drift_hpa_h * t / 3600 + rnd.gauss(0, noise)
            samples.append((t, p, stairs, stepping))
            f = h / FH
            truth.append(round(f) if abs(f - round(f)) < 0.1 else None)
    return samples, truth


def accuracy(samples, truth, skip=0):
    online, smooth = replay(samples)
    ok = [(o.floor == t) for o, t in zip(online, truth, strict=True) if t is not None]
    ok_s = [(s == t) for s, t in zip(smooth, truth, strict=True) if t is not None]
    return sum(ok) / len(ok), sum(ok_s) / len(ok_s), online, smooth


def test_no_false_change_in_30_min_with_weather_drift():
    s, truth = walk([(1800, 0.0, False, False)], drift_hpa_h=0.6)
    acc, acc_s, online, smooth = accuracy(s, truth)
    print(f"floor accuracy still 30 min with drift: online {acc:.3f}, viterbi {acc_s:.3f}")
    assert acc == 1.0 and acc_s == 1.0
    assert {o.floor for o in online} == {0}
    assert not any(o.unsure for o in online[40:])


def test_stairs_up_one_floor():
    s, truth = walk(
        [(60, 0.0, False, True), (20, FH, True, True), (60, FH, False, False)], drift_hpa_h=0.3
    )
    acc, acc_s, online, smooth = accuracy(s, truth)
    print(f"floor accuracy stairs up one floor: online {acc:.3f}, viterbi {acc_s:.3f}")
    assert online[-1].floor == 1 and not online[-1].unsure
    assert acc >= 0.97 and acc_s >= 0.97


def test_stairs_up_two_floors_then_down_one():
    s, truth = walk(
        [
            (30, 0.0, False, True),
            (20, FH, True, True),
            (20, FH, False, True),
            (20, 2 * FH, True, True),
            (60, 2 * FH, False, False),
            (20, FH, True, True),
            (90, FH, False, False),
        ],
        drift_hpa_h=0.3,
        seed=2,
    )
    acc, acc_s, online, smooth = accuracy(s, truth)
    print(f"floor accuracy two floors up, one down: online {acc:.3f}, viterbi {acc_s:.3f}")
    assert online[-1].floor == 1 and not online[-1].unsure
    assert acc >= 0.97 and acc_s >= 0.97


def test_lift_ride_two_floors_without_steps():
    s, truth = walk(
        [(30, 0.0, False, True), (12, 2 * FH, False, False), (60, 2 * FH, False, False)]
    )
    acc, acc_s, online, smooth = accuracy(s, truth)
    print(f"floor accuracy lift ride two floors: online {acc:.3f}, viterbi {acc_s:.3f}")
    assert any(o.lift_like for o in online)
    assert online[-1].floor == 2 and not online[-1].unsure
    assert acc >= 0.97 and acc_s >= 0.97


def test_unsure_while_between_floors():
    s, _ = walk([(30, 0.0, False, True), (40, FH, True, True), (30, FH, False, False)])
    online, _ = replay(s)
    mid = online[2 * 10 + 60 + 20 : 2 * 10 + 60 + 50]  # 10 s after the start of the climb
    assert any(o.unsure for o in mid)
    assert not online[-1].unsure


def test_noisy_step_at_the_threshold_is_not_a_floor():
    # a door slam or a gust: the height jumps 1.2 m for 5 s and falls back, twice, and the
    # sensor is noisy; the person stays on floor 0
    s, truth = walk(
        [
            (60, 0.0, False, False),
            (1, 1.2, False, False),
            (5, 1.2, False, False),
            (1, 0.0, False, False),
            (60, 0.0, False, False),
            (1, 1.2, False, False),
            (5, 1.2, False, False),
            (1, 0.0, False, False),
            (60, 0.0, False, False),
        ],
        noise=0.04,
        seed=3,
    )
    acc, acc_s, online, smooth = accuracy(s, truth)
    print(f"floor accuracy noisy step at threshold: online {acc:.3f}, viterbi {acc_s:.3f}")
    assert acc == 1.0 and acc_s == 1.0
    assert not any(o.floor != 0 and not o.unsure for o in online)


def test_pressure_before_reference_is_start_floor_and_params_are_configurable():
    est = FloorEstimator(FloorParams(floor_h=3.5, start_floor=2))
    e = est.update(0.0, P0)
    assert e.floor == 2


def test_height_formula_is_8_33_m_per_hpa():
    assert abs(pressure_to_height(P0 - 1.0, P0) - 8.33) < 0.02


def test_bad_readings_are_ignored():
    s, _ = walk([(60, 0.0, False, False)])
    est = FloorEstimator()
    for k, x in enumerate(s):
        if k == 60:
            for bad in (float("nan"), 0.0, -5.0, float("inf"), 299.0, 1100.0):
                e = est.update(x[0], bad)
                assert e.floor == 0 and math.isfinite(e.height_m)
        e = est.update(*x)
    assert e.floor == 0 and not e.unsure and math.isfinite(e.height_m)
    assert all(math.isfinite(b) for b in est.belief)
    assert FloorEstimator().update(0.0, float("nan")).floor == 0


def test_still_2h_with_drift_stays_right_and_sure():
    for drift in (1.0, 1.5):
        s, truth = walk([(7200, 0.0, False, False)], drift_hpa_h=drift)
        online, _ = replay(s)
        wrong = [o for o in online if o.floor != 0 and not o.unsure]
        assert not wrong, drift
        assert not any(o.unsure for o in online[40:]), drift


def test_pressure_step_is_never_confidently_wrong():
    for hold in (30, 120, 600):
        s, _ = walk([(120, 0.0, False, False), (1, 2.5, False, False), (hold, 2.5, False, False)])
        online, _ = replay(s)
        assert not any(o.floor != 0 and not o.unsure for o in online[250:]), hold
        assert online[-1].unsure


def test_wrong_floor_height_never_confidently_wrong():
    global FH
    old = FH
    try:
        for fh, stairs in [(3.5, True), (4.5, True), (3.5, False), (4.5, False)]:
            FH = fh
            legs = [(30, 0.0, False, True)]
            for k in range(1, 6):
                legs += [(20, k * fh, stairs, stairs), (40, k * fh, False, False)]
            s, truth = walk(legs)
            online, _ = replay(s)  # estimator keeps floor_h = 4.0
            bad = [
                (k, o.floor, t)
                for k, (o, t) in enumerate(zip(online, truth, strict=True))
                if t is not None and not o.unsure and o.floor != t
            ]
            assert not bad, (fh, bad[:3])
            assert online[-1].unsure or online[-1].floor == 5
    finally:
        FH = old


def _lift_ride(est, t0):
    """A lift ride up 4 m in 20 s with no steps, every 0.5 s: how many readings looked like one."""
    seen = 0
    for i in range(41):
        seen += est.update(t0 + i * 0.5, to_hpa(min(4.0, i * 0.1)), stepping=False).lift_like
    return seen


def test_a_clock_going_back_does_not_stop_a_lift_being_seen():
    """The history kept from before the clock went back was never trimmed (t - its first time
    stayed negative) and the rate stayed 0: no lift was seen until the clock passed the old time."""
    est = FloorEstimator()
    for i in range(20):
        est.update(1000.0 + i, P0)
    assert _lift_ride(est, 0.0) >= _lift_ride(FloorEstimator(), 0.0) > 10
    assert len(est._hist) < 20


def test_a_reading_stamped_a_little_early_keeps_the_history():
    """Clearing it all made the rate a 0.5 s one, noisy enough to look like a lift."""
    est = FloorEstimator()
    for i in range(30):
        est.update(100.0 + 0.5 * i, P0)
    est.update(114.4, P0)
    assert len(est._hist) > 5
