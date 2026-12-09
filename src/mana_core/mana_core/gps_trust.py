"""How far to trust GPS, as one number, a state and a position bound. Pure Python, no ROS.

Replaces a bare "accuracy worse than X for N seconds" switch. The ideas come from three lines of
work: integrity-constrained GNSS (a position is only usable with a protection radius you can
compare to the corridor width), indoor/outdoor detection from GNSS signal quality (accuracy, number
of satellites, signal-to-noise), and lidar enclosure cues (walls or a ceiling close around the
device). Only the accuracy is needed; every other input is optional and ignored when missing.

trust    0 to 1, the product of one factor per input, so any one bad cue lowers it.
state    OUTDOOR, INDOOR or UNSURE, with an enter and an exit threshold and a dwell time for each,
         so a person standing at a doorway does not flip it. INDOOR means fixes still come but
         are poor or the surroundings are enclosed; UNSURE means there are no usable fixes, so
         it is not known whether the person is inside or the receiver dropped out.
bound_m  an integrity-style radius: k * accuracy + a bias term (a recent position jump, a small
         fixed floor, and the distance a walker covers since the last fix). Compare it to the
         width of the corridor or path: if it is wider, GPS cannot place the person in it.
"""

import math
from dataclasses import dataclass
from enum import StrEnum


class GpsState(StrEnum):
    OUTDOOR = "outdoor"
    INDOOR = "indoor"
    UNSURE = "unsure"


@dataclass(frozen=True)
class GpsTrustParams:
    # accuracy factor is 1 at good_m and 0 at bad_m, linear between. A phone gets 3 to 5 m in the
    # open and 20 m and worse inside a building.
    good_m: float = 3.0
    bad_m: float = 25.0
    # Leave OUTDOOR below exit_trust (about 15 m, the old switch level) after exit_s; come back at
    # enter_trust (about 8 m, the old level) or better after enter_s. The gap between the two is
    # the hysteresis; the dwell times are what stop a doorway flapping. Coming back is slower
    # than leaving because a wrong "outdoor" is the more dangerous mistake.
    exit_trust: float = 0.45
    enter_trust: float = 0.78
    exit_s: float = 3.0
    enter_s: float = 5.0
    # INDOOR -> UNSURE after this long without a usable fix: a short gap is a tunnel, a long one
    # means the position is unknown.
    unsure_s: float = 10.0
    # A fix older than this is not used (phone fixes come at 1 Hz).
    max_age_s: float = 5.0
    # Satellites: 0 at 4 (the minimum for a fix) to 1 at 8. SNR in dB-Hz: 0 at 20, 1 at 35.
    sats_low: float = 4.0
    sats_ok: float = 8.0
    snr_low_db: float = 20.0
    snr_ok_db: float = 35.0
    # Share of lidar/depth returns with a ceiling or wall within a few metres. Open sky is below
    # enclosure_free; above it trust falls linearly to (1 - enclosure_weight) at full enclosure.
    enclosure_free: float = 0.3
    enclosure_weight: float = 0.5
    # Bound: k * accuracy + bias. 2.5 covers about 95 % of a 2-D error when accuracy is the
    # 68 % radius a phone reports.
    k: float = 2.5
    bias_floor_m: float = 1.0
    walk_mps: float = 1.5  # the bound grows at this rate with no fix
    # A jump bigger than a walker (or a chair) can move is multipath: its excess is added to the
    # bias, which then decays slowly so trust does not snap back on the next fix.
    max_speed_mps: float = 3.0
    bias_decay_mps: float = 0.5


@dataclass(frozen=True)
class GpsTrustReading:
    trust: float
    state: GpsState
    bound_m: float


def _ramp(x: float, low: float, high: float) -> float:
    return min(1.0, max(0.0, (x - low) / (high - low)))


class GpsTrust:
    def __init__(self, params: GpsTrustParams | None = None):
        self.p = params or GpsTrustParams()
        self.state = GpsState.OUTDOOR
        self.trust = 1.0
        self.bound_m = math.inf
        self._fix_bound = math.inf
        self._since: dict[str, float] = {}
        self._bias = 0.0
        self._last_fix_t: float | None = None
        self._last_pos: tuple[float, float, float] | None = None  # x, y, t
        self._now: float | None = None

    def _held(self, key: str, cond: bool, now: float, dwell: float) -> bool:
        """True once cond has been true without a break for dwell seconds."""
        if not cond:
            self._since.pop(key, None)
            return False
        return now - self._since.setdefault(key, now) >= dwell

    def update(
        self,
        now: float,
        accuracy_m: float | None,
        fix_age_s: float = 0.0,
        n_sats: int | None = None,
        snr_db: float | None = None,
        enclosure: float | None = None,
        pos_m: tuple[float, float] | None = None,
    ) -> GpsTrustReading:
        """accuracy_m is None when there is no fix. pos_m is the fix in local metres (east,
        north), only used to spot a jump."""
        p = self.p
        if self._now is not None and now < self._now:
            self._since.clear()  # the clock went back: dwell timers would never fire
            # and the last fix is from another run: a negative time since it added to the
            # multipath bias in _update_bias (0.5 x |dt| decaying, 3 x |dt| as a jump), 327 m
            # after a 110 s step back, and held the trust at 0 for about 11 minutes. Its bound
            # is unknown again, as at the start. The bias is kept: a stamp a little out of order
            # must not clear a real multipath jump, and it decays as before
            self._last_pos = self._last_fix_t = None
            self._fix_bound = math.inf
        self._now = now
        fix_age_s = max(0.0, fix_age_s)
        fresh = accuracy_m is not None and fix_age_s < p.max_age_s
        if fresh:
            self._last_fix_t = now - fix_age_s
        age = fix_age_s if self._last_fix_t is None else max(fix_age_s, now - self._last_fix_t)
        self._update_bias(now, accuracy_m if fresh else None, pos_m if fresh else None)

        if fresh:
            t = _ramp(p.bad_m - accuracy_m - self._bias, 0.0, p.bad_m - p.good_m)
            if n_sats is not None:
                t *= _ramp(n_sats, p.sats_low, p.sats_ok)
            if snr_db is not None:
                t *= _ramp(snr_db, p.snr_low_db, p.snr_ok_db)
            if enclosure is not None:
                t *= 1.0 - p.enclosure_weight * _ramp(enclosure, p.enclosure_free, 1.0)
            t *= 1.0 - age / p.max_age_s
            self._fix_bound = p.k * accuracy_m + self._bias + p.bias_floor_m
            self.bound_m = self._fix_bound + p.walk_mps * age
        else:
            t = 0.0
            # no usable fix: the last bound, grown by how far a walker could have gone since
            self.bound_m = self._fix_bound + p.walk_mps * age
        self.trust = t
        self._step(now, t, fresh)
        return GpsTrustReading(self.trust, self.state, self.bound_m)

    def _update_bias(self, now, accuracy_m, pos_m) -> None:
        p = self.p
        if self._last_pos is not None:
            self._bias = max(0.0, self._bias - p.bias_decay_mps * (now - self._last_pos[2]))
        if accuracy_m is None or pos_m is None:
            return
        if self._last_pos is not None:
            x, y, t0 = self._last_pos
            excess = math.dist(pos_m, (x, y)) - p.max_speed_mps * (now - t0) - accuracy_m
            self._bias = max(self._bias, excess)
        self._last_pos = (*pos_m, now)

    def _step(self, now: float, t: float, fresh: bool) -> None:
        p, S = self.p, GpsState
        if self.state == S.OUTDOOR:
            if self._held("leave", t < p.exit_trust, now, p.exit_s):
                self.state = S.INDOOR if fresh else S.UNSURE
                self._since.pop("leave", None)
            return
        if self._held("back", t >= p.enter_trust, now, p.enter_s):
            self.state = S.OUTDOOR
            self._since.pop("back", None)
        elif self.state == S.INDOOR and self._held("lost", not fresh, now, p.unsure_s):
            self.state = S.UNSURE
            self._since.pop("lost", None)
        elif self.state == S.UNSURE and self._held("seen", fresh, now, p.exit_s):
            self.state = S.INDOOR
            self._since.pop("seen", None)
