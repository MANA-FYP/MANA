"""Confidence bounds for the evaluation pack (tools/eval_pack.py), in pure Python.

    wilson(k, n)             95 percent interval for k events in n runs (Wilson score)
    clopper_pearson(k, n)    the exact interval for the same (never too narrow, a little wide)
    upper_bound(k, n)        the one-sided 95 percent upper limit, exact: what to quote for a
                             safety count, and 3/n when k is 0 (rule_of_three)
    rule_of_three(n)         with 0 events in n runs, the rate is below 3/n with 95 percent
                             confidence: 0 mishaps in 6,800 runs is below 4.4 in 10,000
    poisson_rate(k, exposure)  the exact interval for k events over some exposure (minutes, km)

conf is the confidence of a two-sided interval (0.95); upper_bound is one-sided, so it uses the
upper end of the two-sided 0.90 interval.
"""

import math
from statistics import NormalDist


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(0.5 + conf / 2)
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in logs so that n of a few thousand is safe."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        )
    return min(1.0, total)


def _poisson_cdf(k: int, mean: float) -> float:
    if mean <= 0.0:
        return 1.0
    return min(
        1.0, sum(math.exp(i * math.log(mean) - mean - math.lgamma(i + 1)) for i in range(k + 1))
    )


def _find(f, target: float, hi: float, rising: bool) -> float:
    """The x in [0, hi] where the monotone function f reaches target, by bisection."""
    lo = 0.0
    for _ in range(100):
        mid = (lo + hi) / 2
        below = f(mid) < target
        lo, hi = (mid, hi) if below == rising else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else _find(lambda p: 1 - _binom_cdf(k - 1, n, p), a, 1.0, True)
    hi = 1.0 if k >= n else _find(lambda p: _binom_cdf(k, n, p), a, 1.0, False)
    return lo, hi


def upper_bound(k: int, n: int) -> float:
    """One-sided 95 percent upper limit on the rate: 3/n (about) when k is 0."""
    return clopper_pearson(k, n, 0.90)[1]


def rule_of_three(n: int) -> float:
    """Upper 95 percent bound on a rate after n runs with no event."""
    return 3.0 / n if n else 1.0


def poisson_rate(k: int, exposure: float, conf: float = 0.95) -> tuple[float, float]:
    """Exact interval for events per unit of exposure (minutes, km), k events seen."""
    if exposure <= 0:
        return 0.0, math.inf
    a = (1 - conf) / 2
    top = k + 10 * math.sqrt(k + 1) + 20
    hi = _find(lambda m: _poisson_cdf(k, m), a, top, False)
    lo = 0.0 if k == 0 else _find(lambda m: 1 - _poisson_cdf(k - 1, m), a, top, True)
    return lo / exposure, hi / exposure
