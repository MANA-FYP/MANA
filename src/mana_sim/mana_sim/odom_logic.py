"""Two odometry sources that must agree, and what a lidar scan constrains. Pure Python, no ROS.

A second odometry that does not share the first one's errors (KISS-ICP, from the lidar alone,
beside the wheels or slam_toolbox) is a check on where the chair thinks it is: when the two
disagree about how far the chair moved in the last few seconds, the position is not to be
trusted, and stays so until it is reset (a relocalisation): the windowed signal alone forgets a
slip after one window, while the poses stay apart.

While the lidar is degenerate (a corridor, below) the lidar odometry slides and its motion says
nothing: no disagreement is counted, and the comparison window starts afresh when the scan fixes
the chair again, so that one drift episode neither flags the position nor leaks into the windows
after it. A slip, by contrast, shows in every window as the wheels moving more than the lidar.

The frames of the two sources differ, so each one's motion over the window is taken in
the body frame at the window's start; only that motion is compared, never the poses.

A lidar scan in a long corridor fixes the chair across the corridor but not along it, and the
lidar odometry then slides (SuperLoc, RELEAD). `localisability` reads that from the scan: the
point-to-line Hessian of the scan, H = sum of n nT over the points' normals n, has a small
eigenvalue along the direction the scan does not fix.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

Pose = tuple[float, float, float]  # x, y (m), yaw (rad)


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def body_delta(p0: Pose, p1: Pose) -> Pose:
    """How the chair moved from p0 to p1, in the body frame of p0: forward, left, turn."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    c, s = math.cos(-p0[2]), math.sin(-p0[2])
    return dx * c - dy * s, dx * s + dy * c, wrap(p1[2] - p0[2])


def delta_gap(a: Pose, b: Pose) -> tuple[float, float]:
    """The gap between two body-frame motions: metres, and radians of turn."""
    return math.hypot(a[0] - b[0], a[1] - b[1]), abs(wrap(a[2] - b[2]))


@dataclass(frozen=True)
class Verdict:
    gap_m: float  # how far the two sources' motions over the window are apart
    gap_yaw_rad: float
    trusted: (
        bool  # latched: False after latch_after_s of disagreement, until reset(); and while stale
    )
    agree_recently: bool = True  # the windowed signal: the motions over the window agree now
    stale: bool = False  # a source has not been heard from for stale_s
    gated: bool = False  # the lidar is degenerate: nothing compared, the window restarts


class OdomCheck:
    """Compares two sources over a sliding window of window_s seconds.

    Two outputs, because they answer different questions:
      agree_recently  the windowed signal. False when the motions over the window are more than
                      limit_m apart, True again once they are within half of it (so it does not
                      flicker at the limit). It forgets: ten seconds after a slip it reads True.
      trusted         the position. Latched: it goes False once agree_recently has been False for
                      latch_after_s without a break (default 20 s) and stays False until reset()
                      (a relocalisation), because after a slip the two poses differ for good though
                      the motions over the window agree again. One short disagreement (lidar
                      odometry noise: 9 s in a clean campus loop) does not latch; wheels reading
                      1.25x disagreed for 160 s of a slip run, the first window flag coming 14-18 s
                      after the slip began, so it latches about latch_after_s after that.
                      latch_after_s=0 latches on the first disagreeing window. Time gated as
                      degenerate is not counted. trusted is also False while either source is
                      older than stale_s (not latched: it returns when both are fresh).
    Under min_span_s of history there is nothing to compare. While degenerate is True, or either
    source is stale, nothing is compared and the history is dropped, so after it a window of
    min_span_s builds up afresh and no window spans that stretch; degenerate=None (not known) is
    the plain comparison."""

    def __init__(
        self,
        window_s: float = 10.0,
        limit_m: float = 0.3,
        min_span_s: float = 1.0,
        stale_s: float = 1.0,
        latch_after_s: float = 20.0,
    ) -> None:
        self.window_s, self.limit_m, self.min_span_s = window_s, limit_m, min_span_s
        self.stale_s, self.latch_after_s = stale_s, latch_after_s
        self.disagree_s = 0.0  # how long agree_recently has been False, compared time only
        self._last_t: float | None = None  # the previous compared update
        self.history: deque[tuple[float, Pose, Pose]] = deque()
        self.agree = True
        self.trusted = True
        self.last_gap = (0.0, 0.0)

    def reset(self) -> None:
        """The position has been fixed (relocalised): trust it again and compare afresh."""
        self.history.clear()
        self.agree = self.trusted = True
        self.disagree_s, self._last_t = 0.0, None
        self.last_gap = (0.0, 0.0)

    def update(
        self,
        t: float,
        a: Pose,
        b: Pose,
        age_a_s: float = 0.0,
        age_b_s: float = 0.0,
        degenerate: bool | None = None,
    ) -> Verdict:
        """a, b: the latest poses at time t; age_*_s: how long ago each source was heard;
        degenerate: the lidar does not fix the chair along some direction (None: not known)."""
        if max(age_a_s, age_b_s) > self.stale_s:  # a frozen pose against a moving one is no gap
            # as for the degenerate stretch below: the stale time is not compared time, so it adds
            # nothing to disagree_s, and no window spans it (a source back from a dropout may come
            # back from a restart). Left out, the whole gap was added at the next compared update
            # and latched the position untrusted after a few seconds of disagreement (#467)
            self.history.clear()
            self._last_t = None
            return Verdict(*self.last_gap, False, self.agree, True)
        if degenerate:
            self.history.clear()
            self._last_t = None  # the gated stretch adds nothing to the run, and does not end it
            return Verdict(0.0, 0.0, self.trusted, self.agree, gated=True)
        if self.history and t < self.history[-1][0]:
            self.history.clear()  # the clock went back
            self.disagree_s, self._last_t = 0.0, None
        self.history.append((t, a, b))
        while t - self.history[0][0] > self.window_s:
            self.history.popleft()
        t0, a0, b0 = self.history[0]
        if t - t0 < self.min_span_s:
            return Verdict(0.0, 0.0, self.trusted, self.agree)
        gap, gap_yaw = delta_gap(body_delta(a0, a), body_delta(b0, b))
        self.last_gap = (gap, gap_yaw)
        if self.agree and gap > self.limit_m:
            self.agree = False
        elif not self.agree and gap < self.limit_m / 2:
            self.agree = True
        if self.agree:
            self.disagree_s = 0.0
        else:
            if self._last_t is not None:
                self.disagree_s += t - self._last_t
            if self.disagree_s >= self.latch_after_s:
                self.trusted = False
        self._last_t = t
        return Verdict(gap, gap_yaw, self.trusted, self.agree)


def scan_points(scan) -> list[tuple[float, float] | None]:
    """The scan's echoes as x, y in the lidar frame, in order; None where there is no echo."""
    out: list[tuple[float, float] | None] = []
    for i, r in enumerate(scan.ranges):
        if not math.isfinite(r) or not scan.range_min <= r <= scan.range_max:
            out.append(None)
            continue
        a = scan.angle_min + i * scan.angle_increment
        out.append((r * math.cos(a), r * math.sin(a)))
    return out


def _axes(sxx: float, sxy: float, syy: float) -> tuple[float, float, float]:
    """Eigenvalues (large, small) of the symmetric 2x2 matrix, and the angle of the large one's
    eigenvector."""
    mean, spread = (sxx + syy) / 2, math.hypot((sxx - syy) / 2, sxy)
    return mean + spread, max(mean - spread, 0.0), 0.5 * math.atan2(2 * sxy, sxx - syy)


def normals(points, reach: int = 3, max_gap_m: float = 1.5, max_rms_m: float = 0.05):
    """The unit normal of the line through each echo and its neighbours (reach on each side),
    where they lie on one: not across a corner or a jump, and not on scattered echoes."""
    out = []
    for i, p in enumerate(points):
        if p is None:
            continue
        near = points[max(0, i - reach) : i + reach + 1]
        if len(near) < 2 * reach + 1 or any(q is None for q in near):
            continue
        if any(math.dist(q, r) > max_gap_m for q, r in zip(near, near[1:], strict=False)):
            continue
        n = len(near)
        mx, my = sum(q[0] for q in near) / n, sum(q[1] for q in near) / n
        sxx = sum((q[0] - mx) ** 2 for q in near) / n
        syy = sum((q[1] - my) ** 2 for q in near) / n
        sxy = sum((q[0] - mx) * (q[1] - my) for q in near) / n
        _, small, along = _axes(sxx, sxy, syy)
        if math.sqrt(small) > max_rms_m:
            continue
        out.append((-math.sin(along), math.cos(along)))  # across the line
    return out


@dataclass(frozen=True)
class Localisability:
    points: int  # echoes with a normal
    strong: float  # the Hessian's large eigenvalue per point, 0 to 1
    weak: float  # its small one per point: how well the scan fixes the chair along weak_axis_rad
    weak_axis_rad: float  # in the lidar frame, 0 = straight ahead
    degenerate: bool


def localisability(scan, degenerate_below: float = 0.05, min_points: int = 15) -> Localisability:
    """What a LaserScan fixes. Along a direction d the scan fixes the chair by the sum of (n . d)^2
    over the normals, per point: 1 when every normal lies along d, 0 when every normal is across
    it. weak and strong are the least and the most over all directions (the Hessian's eigenvalues
    per point). Degenerate when weak is under degenerate_below, or too few echoes have a normal:
    the scan does not fix the chair along weak_axis_rad (a long corridor)."""
    ns = normals(scan_points(scan))
    if not ns:
        return Localisability(0, 0.0, 0.0, 0.0, True)
    n = len(ns)
    sxx, syy = sum(x * x for x, _ in ns) / n, sum(y * y for _, y in ns) / n
    sxy = sum(x * y for x, y in ns) / n
    large, small, major = _axes(sxx, sxy, syy)
    return Localisability(
        n, large, small, wrap(major + math.pi / 2), small < degenerate_below or n < min_points
    )


def summarise(rows: list[dict], slip_from_s: float | None = None) -> dict:
    """What a run's trace says. rows: t (s), gap_m, trusted (0/1, latched), agree_recently (0/1,
    optional), degenerate (0/1), in time order. flagged_s: how long the position was called
    untrusted (latched, so to the end of the run once it flags); disagree_s: how long the windowed
    motions disagreed; false_alarm_s: of flagged_s, before the slip began (slip_from_s);
    first_flag_delay_s: from the slip's start to the first flag raised at or after it, None when
    none was (a flag latched by a false alarm before the slip does not count as finding it);
    flagged_before_slip: a false alarm raised the flag before the slip began."""
    if not rows:
        return {}
    dt = [b["t"] - a["t"] for a, b in zip(rows, rows[1:], strict=False)] + [0.0]
    flagged = [r["t"] for r in rows if not r["trusted"]]
    before = slip_from_s if slip_from_s is not None else math.inf
    raised = [
        b["t"]
        for a, b in zip([{"trusted": 1}, *rows], rows, strict=False)
        if a["trusted"] and not b["trusted"]
    ]
    after = [t for t in raised if slip_from_s is not None and t >= slip_from_s]
    degenerate = [r["t"] for r in rows if r["degenerate"]]
    return {
        "rows": len(rows),
        "max_gap_m": max(r["gap_m"] for r in rows),
        "flagged_s": sum(d for r, d in zip(rows, dt, strict=True) if not r["trusted"]),
        "false_alarm_s": sum(
            d for r, d in zip(rows, dt, strict=True) if not r["trusted"] and r["t"] < before
        ),
        "disagree_s": sum(
            d for r, d in zip(rows, dt, strict=True) if not r.get("agree_recently", r["trusted"])
        ),
        "first_flag_t": flagged[0] if flagged else None,
        "first_flag_delay_s": after[0] - slip_from_s if after else None,
        "flagged_before_slip": bool(flagged) and flagged[0] < before,
        "degenerate_s": sum(d for r, d in zip(rows, dt, strict=True) if r["degenerate"]),
        "first_degenerate_t": degenerate[0] if degenerate else None,
    }
