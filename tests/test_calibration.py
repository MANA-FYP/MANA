"""Calibrated margins, trust and the conflict score (mana_core.calibration)."""

import math
import random

import pytest
from mana_core.calibration import (
    AdaptiveMargin,
    TrustCalibrator,
    conflict,
    conflict_slows,
    conformal_margin,
)
from mana_core.decision import Ground, GroundReport, ObstacleReport, Source


def test_margin_is_the_corrected_quantile():
    errors = list(range(1, 100))  # 1..99, n = 99
    # ceil(100 * 0.9) = 90th smallest
    assert conformal_margin(errors, 0.1) == 90
    # too few errors for this alpha: no finite margin
    assert math.isinf(conformal_margin(errors[:10], 0.05))


def test_margin_is_never_negative():
    assert conformal_margin([-1.0] * 50, 0.1) == 0.0


def test_margin_sign_is_reported_minus_true():
    rng = random.Random(0)
    far = [rng.gauss(0.3, 0.1) for _ in range(200)]  # reports too far: unsafe
    near = [rng.gauss(-0.3, 0.1) for _ in range(200)]  # reports too near: safe
    assert conformal_margin(far, 0.05) > 0.3
    assert conformal_margin(near, 0.05) == 0.0


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01])
def test_held_out_coverage(alpha):
    rng = random.Random(1)
    n, draws, covered = 100, 400, 0.0
    for _ in range(draws):
        margin = conformal_margin([rng.gauss(0.05, 0.2) for _ in range(n)], alpha)
        covered += sum(rng.gauss(0.05, 0.2) <= margin for _ in range(50)) / 50
    assert covered / draws >= 1 - alpha - 0.01


def test_adaptive_margin_tracks_a_shift():
    rng = random.Random(2)
    alpha = 0.1
    calib = [rng.gauss(0.0, 0.1) for _ in range(200)]
    fixed = conformal_margin(calib, alpha)
    aci = AdaptiveMargin(calib, alpha, gamma=0.02)
    missed_fixed = missed_aci = 0
    after = [rng.gauss(0.2, 0.3) for _ in range(2000)]  # the sensor got worse
    for i, e in enumerate(after):
        if i >= 500:  # judged once it has had time to adapt
            missed_fixed += e > fixed
            missed_aci += e > aci.margin
        aci.update(e)
    assert missed_fixed / 1500 > 0.3
    assert abs(missed_aci / 1500 - alpha) < 0.05
    assert aci.margin >= aci.floor


def test_adaptive_margin_does_not_shrink_below_split_value():
    rng = random.Random(3)
    calib = [rng.gauss(0.0, 0.3) for _ in range(200)]
    aci = AdaptiveMargin(calib, 0.1)
    for _ in range(1000):
        aci.update(rng.gauss(0.0, 0.01))  # the sensor got much better
    assert aci.margin == aci.floor


def over_confident(rng, n):
    """Says 0.5 to 1.0 but is right only from 0.2 (at trust 0.5) to 0.8 (at trust 1.0)."""
    trust = [rng.uniform(0.5, 1.0) for _ in range(n)]
    right = [rng.random() < 0.2 + 0.6 * (t - 0.5) / 0.5 for t in trust]
    return trust, right


def test_calibrator_fixes_an_over_confident_sensor():
    rng = random.Random(4)
    train, held = over_confident(rng, 3000), over_confident(rng, 3000)
    cal = TrustCalibrator().fit(*train)
    raw = cal.ece(*held)
    fixed = cal.ece(*held, calibrated=True)
    assert raw > 0.2
    assert fixed < 0.05 < raw
    assert fixed < raw / 4


def test_calibrator_is_monotone_and_a_probability():
    rng = random.Random(5)
    cal = TrustCalibrator().fit(*over_confident(rng, 500))
    values = [cal.calibrate(t / 100) for t in range(0, 101)]
    assert values == sorted(values)
    assert all(0.0 <= v <= 1.0 for v in values)


def test_reliability_table_counts_every_sample():
    rng = random.Random(6)
    trust, right = over_confident(rng, 300)
    rows = TrustCalibrator().fit(trust, right).reliability_table(trust, right)
    assert sum(r[2] for r in rows) == 300
    assert all(lo <= mean <= hi for lo, hi, _, mean, _ in rows)


def ground(kind, d=math.nan, source=Source.DEPTH_CAMERA):
    return GroundReport(0.0, 0.9, source, kind, d)


def test_conflict_zero_when_they_agree():
    a, b = ground(Ground.DROP, 1.5), ground(Ground.DROP, 1.5, Source.CAMERA)
    assert conflict(a, b) == 0.0
    assert conflict(ground(Ground.FLAT), ground(Ground.FLAT)) == 0.0
    o = ObstacleReport(0.0, 0.9, Source.LIDAR, 2.0)
    assert conflict(o, ObstacleReport(0.0, 0.9, Source.DEPTH_CAMERA, 2.0)) == 0.0


def test_conflict_is_high_for_a_drop_against_flat_and_slows():
    drop, flat = ground(Ground.DROP, 1.0), ground(Ground.FLAT, 1.0, Source.CAMERA)
    assert conflict(drop, flat) == 1.0
    assert conflict_slows(drop, flat)
    assert not conflict_slows(drop, drop)


def test_conflict_is_symmetric_and_in_range():
    rng = random.Random(7)
    kinds = [Ground.FLAT, Ground.DROP, Ground.STAIRS_DOWN, Ground.CURB, Ground.UNKNOWN]
    reports = [ground(k, rng.uniform(0, 4)) for k in kinds for _ in range(4)]
    reports += [ObstacleReport(0.0, 0.9, Source.LIDAR, rng.uniform(0, 4)) for _ in range(4)]
    for a in reports:
        for b in reports:
            assert conflict(a, b) == conflict(b, a)
            assert 0.0 <= conflict(a, b) <= 1.0


def test_flat_floor_does_not_contradict_an_obstacle_on_it():
    box = ObstacleReport(0.0, 0.9, Source.LIDAR, 1.5)
    flat = ground(Ground.FLAT, 1.5, Source.CAMERA)
    for kind in (Ground.FLAT, Ground.RAMP, Ground.DROP, Ground.UNKNOWN):
        assert conflict(box, ground(kind, 1.5)) == 0.0 == conflict(ground(kind, 1.5), box)
    assert not conflict_slows(box, flat)
    # like with like still counts: two obstacles, 2 m apart
    assert conflict(box, ObstacleReport(0.0, 0.9, Source.DEPTH_CAMERA, 3.5)) == 1.0


def test_adaptive_margin_ignores_a_nan_or_infinite_error():
    rng = random.Random(8)
    aci = AdaptiveMargin([rng.gauss(0.0, 0.1) for _ in range(100)], 0.1)
    before = (aci.margin, aci.seen, aci.misses, list(aci._scores), aci._alpha_t)
    for bad in (math.nan, math.inf, -math.inf):
        assert aci.update(bad) == before[0]
    assert (aci.margin, aci.seen, aci.misses, list(aci._scores), aci._alpha_t) == before
    assert math.isfinite(aci.update(0.05))


def test_a_nan_calibration_error_is_left_out_of_the_margin():
    """One NaN among the calibration errors could make the quantile NaN, and max(0, nan) is 0: no
    margin at all (#497). It is now left out, as update() leaves it out."""
    errors = [0.05 * i for i in range(1, 40)]
    clean = conformal_margin(errors, 0.1)
    for at in range(len(errors) + 1):
        with_nan = errors[:at] + [math.nan] + errors[at:]
        assert conformal_margin(with_nan, 0.1) == clean
        aci = AdaptiveMargin(with_nan, alpha=0.1)
        assert aci.floor == aci.margin == clean
        assert all(math.isfinite(e) for e in aci._scores)
    assert conformal_margin(errors + [math.inf, -math.inf], 0.1) == clean
    with pytest.raises(ValueError):
        AdaptiveMargin([math.nan, math.nan], alpha=0.1)


def test_a_nan_trust_is_calibrated_as_the_lowest():
    # it raised StopIteration (#497)
    cal = TrustCalibrator().fit([0.2, 0.5, 0.9], [False, True, True])
    assert cal.calibrate(math.nan) == cal.calibrate(0.0) == 0.0


def test_conflict_grows_with_distance_disagreement():
    near, far = ground(Ground.DROP, 1.0), ground(Ground.DROP, 1.4)
    assert 0.0 < conflict(near, far) < conflict(near, ground(Ground.DROP, 3.0)) <= 1.0


def test_equal_raw_trusts_are_one_block_not_wrong_first():
    # Gazebo reports carry one fixed trust: 9 right and 1 wrong at it is 0.9, not the 0.0 of the
    # wrong ones sorted first
    cal = TrustCalibrator().fit([0.9] * 10, [False] + [True] * 9)
    assert cal.calibrate(0.9) == pytest.approx(0.9)
    assert cal.calibrate(0.5) == pytest.approx(0.9)


def test_too_few_calibration_errors_start_at_inf_and_do_not_stay_there():
    """10 errors cannot give a 95% margin (n < 1/alpha - 1): the margin starts at +inf. It used to
    stay there for good, whatever errors came; it is finite once 19 errors are in hand."""
    rng = random.Random(0)
    aci = AdaptiveMargin([rng.gauss(0.0, 0.1) for _ in range(10)], alpha=0.05)
    assert math.isinf(aci.margin)
    margins = [aci.update(rng.gauss(0.0, 0.1)) for _ in range(1000)]
    assert all(math.isinf(m) for m in margins[:8])  # 10 + 8 = 18 errors: still too few
    assert math.isfinite(margins[8])  # the 19th
    assert 0.1 < aci.margin < 0.4 and aci.miss_rate <= 0.05


def test_a_window_too_small_for_alpha_is_refused():
    """A window of 10 errors never holds the 19 a 95% margin needs: it would stay +inf."""
    with pytest.raises(ValueError):
        AdaptiveMargin([0.1] * 30, alpha=0.05, window=10)
    assert math.isfinite(AdaptiveMargin([0.1] * 30, alpha=0.05, window=19).margin)
