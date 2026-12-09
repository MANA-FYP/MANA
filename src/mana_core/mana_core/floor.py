"""Which floor the person is on, from air pressure: a small hidden Markov model.

The idea is the one in De Cock et al. 2021 (barometer plus an HMM over floors, about 99% floor
accuracy in multi-floor buildings) and Marjasz et al. 2024 (barometric detection of a floor
change). Pure Python, no dependencies, so the ROS core and the phone demo can both use it.

States: one per floor (`min_floor`..`max_floor`), plus one "changing floors" state. A floor only
changes by passing through the changing state, so a jump from one floor to another in one reading
is impossible and a noisy reading cannot flip the floor.

Observation: pressure becomes height above where the walk began (the first `ref_samples`
readings are the reference, taken on `start_floor`). Hypsometric formula, isothermal form:
h = R*T/(g*M) * ln(p0/p), with T = `temp_k`. That is 8.33 m per hPa near sea level (the
8.3 m/hPa rule of thumb), so a floor of 4 m is about 0.48 hPa. Slow weather drift is removed:
while the filter is sure of a floor and the height is steady, the offset between the measured
height and that floor's height is followed with a slow average (`drift_tau_s`), so it never eats
a real change (a floor takes seconds to climb, the drift takes hours). The follower has a time
constant of `drift_tau_s` (60 s), so it lags a steady drift by rate x tau: 1.5 hPa/h is 0.2 m.

Guards: a reading that is not a number, or outside 300 to 1100 hPa, is ignored and the last
estimate is returned. The floor is also reported `unsure` when the drift-corrected height is
more than `resid_frac` (0.3) of a floor away from the nearest floor: a wrong `floor_h` (beyond
about 3 floors), a pressure step that is not a floor change, or drift the follower has lost all
show up as `unsure` and not as a confident wrong floor (the drift follower does not run while it
is that far off, so a held step stays `unsure` until it goes away). Tested limits: still for 2 h
at 1.0 and 1.5 hPa/h the floor stays right and sure; a 0.3 hPa (2.5 m) step held 30 to 600 s is
`unsure`, never a confident wrong floor; 3.5 m and 4.5 m floors with `floor_h` left at 4 m, 5
floors up, are never confidently wrong (the first floors are still told right). Steps under about
1.2 m (0.15 hPa) are not seen and are absorbed as drift.

Optional events: `on_stairs` (the core sees stairs and the person is climbing) and `stepping`
(steps are being taken). Pressure moving steadily with no steps is lift-like. Both only make a
floor change more likely sooner; pressure still decides which floor.

Output: `Estimate`. `unsure` is set while changing, or when the best floor has a probability
below `unsure_below`. `viterbi` smooths a whole recording offline.

Synthetic only so far: not yet checked on a phone walk with known floor changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

R_AIR = 8.31446  # J/(mol K)
G = 9.80665  # m/s^2
M_AIR = 0.0289644  # kg/mol


def pressure_to_height(p_hpa: float, p0_hpa: float, temp_k: float = 288.15) -> float:
    """Metres above the reference pressure (hypsometric formula, isothermal)."""
    return R_AIR * temp_k / (G * M_AIR) * math.log(p0_hpa / p_hpa)


@dataclass
class FloorParams:
    floor_h: float = 4.0  # metres per floor (3.5 to 4.5 in the buildings seen)
    min_floor: int = -1
    max_floor: int = 6
    start_floor: int = 0
    temp_k: float = 288.15
    ref_samples: int = 10  # readings averaged into the reference pressure
    smooth_s: float = 2.0  # time constant of the height smoothing (barometer noise)
    sigma_m: float = 0.8  # how far from a floor's height still counts as being on it
    trans_m: float = 1.6  # farther than this from every floor means changing
    stay_s: float = 900.0  # mean time on a floor with no event (a floor change is rare)
    event_boost: float = 60.0  # leaving a floor is this much likelier with stairs or a lift
    change_s: float = 15.0  # mean time to finish changing
    rate_thr: float = 0.08  # m/s of height change that looks like a climb or a ride
    rate_boost: float = 2.0  # likelihood factor for changing when the rate is above rate_thr
    drift_tau_s: float = 60.0  # time constant of the weather drift follower
    drift_sure: float = 0.9  # the drift follower runs only above this floor probability
    drift_rate: float = 0.02  # ... and below this rate (m/s)
    unsure_below: float = 0.8  # best floor under this probability: floor unsure
    resid_frac: float = 0.3  # farther than this fraction of floor_h from the nearest floor: unsure
    changing_above: float = 0.4  # the changing state above this probability: changing


@dataclass
class Estimate:
    floor: int  # most likely floor (the one it would settle on)
    prob: float  # its probability
    changing: bool
    unsure: bool  # changing, or prob below the threshold: do not trust `floor`
    height_m: float  # drift-corrected height above the start
    lift_like: bool = False


@dataclass
class FloorEstimator:
    params: FloorParams = field(default_factory=FloorParams)
    record: bool = False  # keep what viterbi() needs

    def __post_init__(self):
        p = self.params
        self.floors = list(range(p.min_floor, p.max_floor + 1))
        n = len(self.floors)
        self._n = n
        self._i0 = self.floors.index(p.start_floor)
        # last index is the changing state
        self.belief = [0.0] * (n + 1)
        self.belief[self._i0] = 1.0
        self._ref: list[float] = []
        self._p0: float | None = None
        self._t: float | None = None
        self._hs: float | None = None  # smoothed raw height
        self._hist: list[tuple[float, float]] = []  # (t, smoothed raw height), last few seconds
        self._offset = 0.0
        self._rate = 0.0
        self.log: list[tuple[float, list[float], float]] = []  # (dt, log emission, boost)
        self.times: list[float] = []
        self._last = Estimate(p.start_floor, 1.0, False, False, 0.0)

    # -- model pieces, shared with viterbi

    def _transition(self, dt: float, boost: float) -> list[list[float]]:
        p, n = self.params, self._n
        leave = 1.0 - math.exp(-dt * boost / p.stay_s)
        arrive = 1.0 - math.exp(-dt / p.change_s)
        rows = []
        for i in range(n + 1):
            row = [0.0] * (n + 1)
            if i < n:
                row[i] = 1.0 - leave
                row[n] = leave
            else:
                row[n] = 1.0 - arrive
                for j in range(n):
                    row[j] = arrive / n
            rows.append(row)
        return rows

    def _emission(self, h: float, rate: float) -> list[float]:
        """Log likelihood of the (drift-corrected) height for each state."""
        p = self.params
        eps = 1e-9
        moving = abs(rate) > p.rate_thr
        out = []
        for f in self.floors:
            z = (h - f * p.floor_h) / p.sigma_m
            ll = math.log(math.exp(-0.5 * z * z) + eps)
            out.append(ll - (math.log(p.rate_boost) if moving else 0.0))
        z = p.trans_m / p.sigma_m  # density of a floor at the changing threshold
        out.append(
            math.log(math.exp(-0.5 * z * z) + eps) + (math.log(p.rate_boost) if moving else 0.0)
        )
        return out

    # -- input

    def update(
        self,
        t: float,
        pressure_hpa: float,
        on_stairs: bool = False,
        stepping: bool | None = None,
    ) -> Estimate:
        """One pressure reading (hPa) at time t (s). on_stairs: the core says the person is
        climbing stairs; stepping: steps are being taken (None: not known)."""
        p = self.params
        if not (math.isfinite(t) and math.isfinite(pressure_hpa) and 300.0 < pressure_hpa < 1100.0):
            return self._last
        if self._p0 is None:
            self._ref.append(pressure_hpa)
            if len(self._ref) >= p.ref_samples:
                self._p0 = sum(self._ref) / len(self._ref)
            self._t = t
            self._last = self._estimate(0.0, False)
            return self._last
        if self._t is not None and t < self._t:
            # the clock went back (a world reset, a bag played again): the history is from the
            # old clock, t - its first time stayed negative, it was never trimmed and the rate
            # stayed 0, so no lift was seen until the clock passed the old time. Only what is
            # after the new time goes: a reading stamped a little early keeps the 4 s of rate
            self._hist = [e for e in self._hist if e[0] <= t]
        dt = max(t - (self._t if self._t is not None else t), 1e-3)
        self._t = t
        raw = pressure_to_height(pressure_hpa, self._p0, p.temp_k)
        a = 1.0 - math.exp(-dt / p.smooth_s)
        self._hs = raw if self._hs is None else self._hs + a * (raw - self._hs)
        self._hist.append((t, self._hs))
        while len(self._hist) > 2 and t - self._hist[0][0] > 4.0:
            self._hist.pop(0)
        t0, h0 = self._hist[0]
        self._rate = (self._hs - h0) / (t - t0) if t > t0 else 0.0
        h = self._hs - self._offset
        lift = abs(self._rate) > p.rate_thr and stepping is False and not on_stairs
        boost = p.event_boost if (on_stairs or lift) else 1.0
        # predict, then weigh by the observation
        trans = self._transition(dt, boost)
        pred = [
            sum(self.belief[i] * trans[i][j] for i in range(self._n + 1))
            for j in range(self._n + 1)
        ]
        em = self._emission(h, self._rate)
        top = max(em)
        post = [pr * math.exp(e - top) for pr, e in zip(pred, em, strict=True)]
        s = sum(post) or 1.0
        self.belief = [x / s for x in post]
        if self.record:
            self.log.append((dt, em, boost))
            self.times.append(t)
        # drift: follow the offset to the sure floor when steady and close (a far offset is a step,
        # not drift: it stays unsure)
        i = max(range(self._n), key=lambda k: self.belief[k])
        near = abs(h - self.floors[i] * p.floor_h) <= p.resid_frac * p.floor_h
        if self.belief[i] > p.drift_sure and abs(self._rate) < p.drift_rate and near:
            self._offset += (dt / p.drift_tau_s) * (
                self._hs - self._offset - self.floors[i] * p.floor_h
            )
        self._last = self._estimate(h, lift)
        return self._last

    def _estimate(self, h: float, lift: bool) -> Estimate:
        p = self.params
        i = max(range(self._n), key=lambda k: self.belief[k])
        changing = self.belief[self._n] > p.changing_above
        prob = self.belief[i]
        off = abs(h - self.floors[i] * p.floor_h) > p.resid_frac * p.floor_h
        unsure = changing or prob < p.unsure_below or off
        return Estimate(self.floors[i], prob, changing, unsure, h, lift)

    # -- offline

    def viterbi(self) -> list[int | None]:
        """Most likely floor at every recorded reading (None while changing). Needs record=True."""
        if not self.log:
            return []
        n1 = self._n + 1
        v = [math.log(max(b, 1e-300)) for b in self.belief_start()]
        back = []
        for dt, em, boost in self.log:
            trans = self._transition(dt, boost)
            nv, bp = [], []
            for j in range(n1):
                best = max(range(n1), key=lambda i: v[i] + math.log(max(trans[i][j], 1e-300)))
                nv.append(v[best] + math.log(max(trans[best][j], 1e-300)) + em[j])
                bp.append(best)
            v = nv
            back.append(bp)
        k = max(range(n1), key=lambda j: v[j])
        path = [k]
        for bp in reversed(back[1:]):
            k = bp[k]
            path.append(k)
        path.reverse()
        return [None if k == self._n else self.floors[k] for k in path]

    def belief_start(self) -> list[float]:
        b = [0.0] * (self._n + 1)
        b[self._i0] = 1.0
        return b


def replay(
    samples: list[tuple], params: FloorParams | None = None
) -> tuple[list[Estimate], list[int | None]]:
    """samples: (t, pressure_hpa[, on_stairs[, stepping]]). Returns the online estimate at each
    reading and the Viterbi-smoothed floors (None while changing)."""
    est = FloorEstimator(params or FloorParams(), record=True)
    online = [est.update(*s) for s in samples]
    smooth = est.viterbi()
    # readings spent taking the reference have no log entry: they are the start floor
    pad = len(samples) - len(smooth)
    return online, [est.params.start_floor] * pad + smooth
