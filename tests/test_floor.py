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


def test_height_formula_is_about_8_4_m_per_hpa():
    assert abs(pressure_to_height(P0 - 1.0, P0) - 8.5) < 0.2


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
