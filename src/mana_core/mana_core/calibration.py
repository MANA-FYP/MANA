"""Calibrated distance margins, calibrated trust and a conflict score (roadmap items 7 and 8 of
docs/navigation-literature.md). Pure Python; nothing here is called by the core yet (see the PR
for where to wire it).

Which error is unsafe: a hazard reported FARTHER than it is. So the score of a sample is
reported - true (positive: the sensor over-estimated the distance), and the margin is a quantile
of those scores. The core would stop or slow `margin` metres earlier than the report says.

- conformal_margin: split conformal prediction (Lindemann et al. 2023, arXiv 2210.10254), with the
  finite-sample level ceil((n+1)(1-alpha))/n, so a new error is within the margin with probability
  at least 1-alpha if it is exchangeable with the calibration errors.
- AdaptiveMargin: adaptive conformal inference (Gibbs and Candes 2021, arXiv 2106.00170), as used
  online for crowd navigation (Yao et al. 2025, arXiv 2508.05634): alpha moves up after a hit and
  down after a miss, so the long-run miss rate follows alpha when the errors drift.
- TrustCalibrator: isotonic regression (pool adjacent violators) from a sensor's raw trust to the
  rate at which its reports were right, with a reliability table and the expected calibration
  error (Guo et al. 2017, arXiv 1706.04599).
- conflict: how much two reports disagree, 0 to 1, as sensor conflict is turned into a
  degradation score (Schumann et al. 2024, arXiv 2409.20286); conflict_slows is the rule.
"""

import math
from collections import deque
from collections.abc import Sequence

CONFLICT_SLOW = 0.5  # conflict above this: slow down
CLEAR = ("FLAT", "RAMP")  # ground names that are not a hazard
DISTANCE_SCALE_M = 1.0  # two distances this far apart (and the same kind) are in full conflict


def _quantile(scores: Sequence[float], alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf when n is too small for that level."""
    s, n = sorted(scores), len(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if n == 0 or k > n:
        return math.inf
    return s[max(k, 1) - 1]


def conformal_margin(errors: Sequence[float], alpha: float) -> float:
    """The margin in metres to take off a reported distance, from errors = reported - true.
    Never negative. +inf when there are too few errors for this alpha (n < 1/alpha - 1).
    An error that is not finite is no measurement and is left out, as update() leaves it out:
    sorted() does not order NaN, and one NaN could give a NaN quantile and a margin of 0 (#497)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    return max(0.0, _quantile(_measured(errors), alpha))


def _measured(errors: Sequence[float]) -> list[float]:
    return [e for e in errors if math.isfinite(e)]


class AdaptiveMargin:
    """A margin kept up to date as errors arrive. Starts from the split-conformal value of the
    calibration errors, which is also its floor. update(error) takes the next reported - true
    and returns the margin to use for the one after; miss_rate says how often it was exceeded.
    With too few calibration errors for alpha that value is +inf: the margin is +inf until the
    errors seen, calibration and online, are enough for a finite one, which is then the floor.
    A +inf floor kept the margin at +inf for good, whatever errors came."""

    def __init__(
        self,
        errors: Sequence[float],
        alpha: float = 0.05,
        gamma: float = 0.02,
        window: int = 200,
    ):
        errors = _measured(errors)  # as update() and conformal_margin, NaN and inf left out (#497)
        if not errors:
            raise ValueError("needs calibration errors")
        if math.isinf(conformal_margin([0.0] * window, alpha)):  # the margin would stay +inf
            raise ValueError("window too small for alpha: needs at least 1/alpha - 1 errors")
        self.alpha, self.gamma = alpha, gamma
        self.floor = conformal_margin(errors, alpha)
        self._scores = deque(errors, maxlen=window)
        self._alpha_t = alpha
        self.misses = self.seen = 0
        self.margin = self.floor

    def _level(self) -> float:
        a = self._alpha_t
        if a <= 0.0:  # the online alpha went below zero: cover everything seen
            return max(self._scores)
        if a >= 1.0:
            return 0.0
        q = _quantile(self._scores, a)
        return max(self._scores) if math.isinf(q) else q

    def update(self, error: float) -> float:
        if not math.isfinite(error):  # no measurement: it must not enter the scores
            return self.margin
        miss = error > self.margin
        self.misses, self.seen = self.misses + miss, self.seen + 1
        self._alpha_t += self.gamma * (self.alpha - miss)
        self._scores.append(error)
        if math.isinf(self.floor):
            self.floor = conformal_margin(self._scores, self.alpha)
        self.margin = max(self.floor, self._level())
        return self.margin

    @property
    def miss_rate(self) -> float:
        return self.misses / self.seen if self.seen else 0.0


def reliability_table(
    confidence: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> list[tuple[float, float, int, float, float]]:
    """(low, high, n, mean confidence, share correct) for each of `bins` equal-width bins of
    confidence in 0..1 that has samples: the points of a reliability diagram."""
    rows = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidence) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            n = len(idx)
            mean_conf = sum(confidence[i] for i in idx) / n
            rows.append((lo, hi, n, mean_conf, sum(bool(correct[i]) for i in idx) / n))
    return rows


def expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    """Sum over bins of (share of samples) * |share correct - mean confidence|."""
    n = len(confidence)
    rows = reliability_table(confidence, correct, bins)
    return sum(c / n * abs(acc - conf) for _, _, c, conf, acc in rows) if n else 0.0


class TrustCalibrator:
    """Maps a sensor's raw trust to the share of its reports that were right at that trust.
    fit() takes logged (trust, was it right) pairs; calibrate() is monotone in the raw trust."""

    def __init__(self):
        self._x: list[float] = []  # mean raw trust of each pooled block
        self._y: list[float] = []  # share correct of each block, rising

    def fit(self, trust: Sequence[float], correct: Sequence[bool]) -> "TrustCalibrator":
        if len(trust) != len(correct) or not trust:
            raise ValueError("needs the same number, at least one, of trusts and outcomes")
        same: dict[float, list[float]] = {}  # reports with the same raw trust are one block
        for t, ok in zip(trust, correct, strict=True):
            row = same.setdefault(t, [0.0, 0.0, 0])
            row[0] += t
            row[1] += float(bool(ok))
            row[2] += 1
        blocks = []  # [sum of trust, sum correct, count], pooled while they do not rise
        for t in sorted(same):
            blocks.append(same[t])
            while (
                len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]
            ):
                last = blocks.pop()
                blocks[-1] = [a + b for a, b in zip(blocks[-1], last, strict=True)]
        self._x = [b[0] / b[2] for b in blocks]
        self._y = [b[1] / b[2] for b in blocks]
        return self

    def calibrate(self, trust: float) -> float:
        """The empirical correctness probability for this raw trust (linear between blocks)."""
        if not self._x:
            raise RuntimeError("fit() first")
        x, y = self._x, self._y
        if math.isnan(trust) or trust <= x[0]:  # an unknown trust is the lowest (#497)
            return y[0]
        if trust >= x[-1]:
            return y[-1]
        hi = next(i for i, v in enumerate(x) if v >= trust)
        w = (trust - x[hi - 1]) / (x[hi] - x[hi - 1])
        return y[hi - 1] + w * (y[hi] - y[hi - 1])

    def reliability_table(self, trust, correct, bins: int = 10, calibrated: bool = False):
        """The reliability diagram of the raw trust, or of the calibrated one."""
        conf = [self.calibrate(t) for t in trust] if calibrated else list(trust)
        return reliability_table(conf, correct, bins)

    def ece(self, trust, correct, bins: int = 10, calibrated: bool = False) -> float:
        conf = [self.calibrate(t) for t in trust] if calibrated else list(trust)
        return expected_calibration_error(conf, correct, bins)


def _kind(report) -> str:
    """The ground's name for a ground report (FLAT is clear ground), OBSTACLE for an obstacle."""
    ground = getattr(report, "ground", None)
    return "OBSTACLE" if ground is None else ground.name


def conflict(a, b) -> float:
    """0 to 1: how much two ground reports, or two obstacle reports, disagree, symmetric in a and
    b. 1 when one says clear ground and the other a hazard (a drop, stairs, a curb); 0.5 for two
    different hazards; for the same hazard, how far apart the distances are (|difference| over
    DISTANCE_SCALE_M, at most 1; 0 when either has no distance). Only like is compared with like:
    flat floor does not contradict a box standing on it, so a ground report against an obstacle
    report is 0."""
    ka, kb = _kind(a), _kind(b)
    if "UNKNOWN" in (ka, kb):  # says nothing, so nothing to disagree with
        return 0.0
    if (ka == "OBSTACLE") != (kb == "OBSTACLE"):  # ground against obstacle: not the same question
        return 0.0
    clear_a, clear_b = ka in CLEAR, kb in CLEAR
    if clear_a and clear_b:
        return 0.0
    if clear_a != clear_b:
        return 1.0
    if ka != kb:
        return 0.5
    da, db = a.distance_m, b.distance_m
    if not (math.isfinite(da) and math.isfinite(db)):
        return 0.0
    return min(1.0, abs(da - db) / DISTANCE_SCALE_M)


def conflict_slows(a, b, threshold: float = CONFLICT_SLOW) -> bool:
    """The rule for the core: two sensors in conflict above the threshold means slow."""
    return conflict(a, b) > threshold
