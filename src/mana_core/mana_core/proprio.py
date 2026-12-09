"""The proprioceptive vote: the chair's own body says its front has met a riser.

When the front wheels meet a step or a curb the nose lifts at once, before the 3D camera or the
camera can be asked anything: the IMU's pitch jumps nose up while the wheels are driven forward.
That is a third, independent witness for a step the sensors already see, and it still works when
one of them fails (the camera in the dark, the lidar's plane above the step). The core counts it as
one more sensor, only to confirm a step or a curb going up (decision.py, `_confirmed_step`, D17).

This file is the detector and nothing else: a short window of MotionReports in, a BumpVote out. It
decides nothing. Pure Python, no ROS.

The numbers come from the simulated chair (src/mana_sim/config/core.yaml, models/mana_chair): wheel
radius 0.15 m, axles 0.64 m apart, tracks lifted. A wheel meeting a step of height h rises its axle
by h over sqrt(r^2 - (r - h)^2) of travel (0.147 m for the 12 cm curb of the Gazebo route) and the
chassis pitches by asin(rise / wheelbase): 11 degrees for that curb, nearly all of it in the first
10 cm, at the first contact in a jerk. A 15 degree ramp rises 0.26 m per metre, so its first
0.15 m of travel pitch the chair only 3.5 degrees. A step of 17 cm (the stairs) is higher than the
wheel's radius: the wheel cannot mount it, the chair stalls against it and no vote is expected.
The chair drives at 0.36 m/s when slowed for a hazard (0.3 of 1.2 m/s).

Nose up is negative pitch (REP 103: positive is nose down, as the Gazebo IMU reports it).
"""

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ProprioParams:
    min_trust: float = 0.5  # reports below this are ignored (as Limits.min_trust)
    window_s: float = 2.0  # how long a pitch is kept: 0.15 m of travel at 0.075 m/s
    smooth_s: float = 0.05  # a pitch is the mean of the reports of this long: IMU noise
    # a pitch jump: this much nose up within spike_s (0.53 rad/s on average, 30 degrees a second).
    # A 12 cm curb gives 0.09 rad in the first 0.08 s at 0.36 m/s; a 15 degree ramp 0.02 rad.
    spike_rise_rad: float = 0.08
    spike_s: float = 0.15
    # or this much nose up within max_travel_m of driving (0.1 rad is 6 degrees, a lip of 6 cm over
    # the wheelbase): at 0.1 m/s a curb takes 0.3 s to give it, a 15 degree ramp never does
    min_rise_rad: float = 0.10
    max_travel_m: float = 0.15
    # only while driven forward: a chair standing still, or rolled by hand, is not meeting a step;
    # the travel rule only at low speed, where the jump is slow (above it the jump rule is quicker)
    min_mps: float = 0.05
    max_mps: float = 0.6
    # with a motor current rise reported with it (the hook: nothing sends one yet), a smaller
    # rise is enough, since two proprioceptive cues agree
    current_rise_rad: float = 0.04
    hold_s: float = 1.5  # a vote counts this long: a jump is over in a fraction of a second
    # the floor's level (#500): the 80th percentile of the nose up over the last level_m of driving,
    # one sample every level_step_m, of the travel measured (odometry), not of the speed allowed:
    # a chair standing with the joystick let go is still allowed its speed, and halfway down a curb
    # 6 s of that put 2.2 m of nose down in the level, and the rear wheels landing voted (#520).
    # An upper percentile, not the median, as a level too high only loses a vote (the core slows
    # for a possible step) and one too low makes a false one (#494):
    # - it holds the floor through a nose down of up to 2.4 m (80% of 3 m): going down a curb the
    #   nose is down for a wheelbase, 0.64 m, or 1.9 m if odometry counts three times too long;
    # - it learns a floor reading more nose down (a slope going down, an IMU mounted nose down)
    #   after 2.4 m: 6.7 s at 0.36 m/s, 24 s at 0.1 m/s;
    # - it comes back up within 0.6 m when that floor ends, before a curb there could be gone down.
    # There is no level until level_m was driven (8.3 s at 0.36 m/s), and none without odometry.
    # Nothing is learnt while the chair stands or creeps below min_mps.
    level_m: float = 3.0
    level_step_m: float = 0.02
    level_q: float = 0.8
    nose_up_sign: float = -1.0  # nose up = this times the pitch


@dataclass(frozen=True)
class BumpVote:
    stamp: float  # the report that completed the jump
    trust: float  # the least trust among the reports it was made from
    rise_rad: float  # how far the nose came up
    how: str  # "jump", "travel" or "current"


class ProprioDetector:
    def __init__(self, params: ProprioParams | None = None):
        self.params = params or ProprioParams()
        self.vote: BumpVote | None = None  # the last one
        self._reset()

    def _reset(self) -> None:
        self._raw: deque[tuple[float, float]] = deque()  # (stamp, nose up) for smooth_s
        self._hist: deque[tuple[float, float, float, float]] = deque()  # stamp, up, travel, trust
        self._travel = 0.0
        self._measured = 0.0  # the travel measured (odometry), for the floor's level only
        self._last: float | None = None
        n = max(1, round(self.params.level_m / self.params.level_step_m))
        self._floor: deque[float] = deque(maxlen=n)  # nose up, one every level_step_m of travel
        self._next_floor = 0.0  # the measured travel of the next sample
        self.level: float | None = None  # the floor's level (nose up), once level_m was driven

    def add(
        self,
        report,
        speed_mps: float = 0.0,
        motor_current_rise: bool = False,
        measured_mps: float | None = None,
    ):
        """One more MotionReport, with the speed the chair is driven at (as the core allowed it),
        and whether the motor current rose with it (the hook). Returns the vote when this report
        completes a jump, else None.

        measured_mps is the speed odometry measures, for the floor's level only: not finite when
        there is no fresh odometry, and then nothing is learnt of the floor. None takes speed_mps,
        for a caller whose speed is measured."""
        p = self.params
        if report.trust < p.min_trust or not math.isfinite(report.pitch_rad):
            return None
        if self._last is not None and report.stamp < self._last:
            self._reset()  # the clock went back: a world reset, a bag played again
        dt = 0.0 if self._last is None else report.stamp - self._last
        self._last = report.stamp
        measured = speed_mps if measured_mps is None else measured_mps
        moved = math.isfinite(measured) and measured >= p.min_mps
        if 0.0 < dt <= p.window_s:
            self._travel += max(speed_mps, 0.0) * dt
            if moved:
                self._measured += measured * dt
        up = p.nose_up_sign * report.pitch_rad
        self._raw.append((report.stamp, up))
        while self._raw[0][0] < report.stamp - p.smooth_s:
            self._raw.popleft()
        smooth = sum(u for _, u in self._raw) / len(self._raw)
        if speed_mps < p.min_mps:
            # a nose that came up while the chair stood (tilted back by a helper, the seat or the
            # tracks moving) is not a riser met: only what it does once driven counts (#495)
            self._hist.clear()
        if moved and self._measured >= self._next_floor:
            # only while it moves: a chair standing still learns nothing of the floor it is on
            self._next_floor = self._measured + p.level_step_m
            self._floor.append(smooth)
            if len(self._floor) == self._floor.maxlen:
                ups = sorted(self._floor)
                self.level = ups[round(p.level_q * (len(ups) - 1))]
        self._hist.append((report.stamp, smooth, self._travel, report.trust))
        while self._hist[0][0] < report.stamp - p.window_s:
            self._hist.popleft()
        if speed_mps < p.min_mps:
            return None
        how = None
        rise, trust = self._rise(lambda h: h[0] >= report.stamp - p.spike_s)
        if rise >= p.spike_rise_rad:
            how = "jump"
        elif motor_current_rise and rise >= p.current_rise_rad:
            how = "current"
        elif speed_mps <= p.max_mps:
            rise, trust = self._rise(lambda h: h[2] >= self._travel - p.max_travel_m)
            if rise >= p.min_rise_rad:
                how = "travel"
        if how is None:
            return None
        self.vote = BumpVote(report.stamp, trust, rise, how)
        return self.vote

    def _rise(self, within) -> tuple[float, float]:
        """How far the nose has come up above level, or above its lowest point if that is higher,
        among the entries that `within` accepts, and the least trust from there on.

        Only the part of a rise above level counts. Going down a curb the front wheels drop
        (nose down), and 0.64 m later the rear wheels drop and the nose comes back up to level in
        a jerk of up to 0.19 rad: no riser, the chair went down (#494). The look back cannot be
        a wheelbase of travel: the travel here is from the speed the core allows, not the speed
        the chair goes, and may be three times too long.

        Level is the floor's own (self.level) when the floor reads nose down: an IMU mounted a few
        degrees nose down, or a slope going down, and from pitch 0 a riser met there lost that much
        of its rise (an 8 cm curb gave no vote with 0.03 rad, a 10 cm one with 0.08) (#500). A floor
        reading nose up does not raise level above 0: at the top of a ramp the level is still the
        ramp's for 2.4 m, and a riser on the landing would lose its rise. Until the floor's level is
        known, level is 0, and in the first 2.4 m down a slope it is still the floor's before it: a
        riser met nose down then counts only its part above that, so it may give no vote, and the
        core does what it does without one."""
        picked = [h for h in self._hist if within(h)]
        low = min(range(len(picked)), key=lambda i: picked[i][1])
        base = max(picked[low][1], 0.0 if self.level is None else min(self.level, 0.0))
        return picked[-1][1] - base, min(h[3] for h in picked[low:])
