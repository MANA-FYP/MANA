"""The proprioceptive detector (proprio.py) on synthetic pitch traces of the simulated chair: a
riser hit gives a vote; a ramp foot, a rough floor, a step down and a chair standing still do not.
The traces follow the chair's geometry (models/mana_chair): wheels of 0.15 m radius, axles 0.64 m
apart, as a front wheel meets a 12 cm curb or the foot of a 15 degree ramp. Nose up is negative
pitch (REP 103)."""

import math
import random

import pytest
from mana_core.decision import MotionReport
from mana_core.proprio import ProprioDetector, ProprioParams

R, L = 0.15, 0.64  # wheel radius, distance between the axles
CURB = 0.12  # the Gazebo route's curb
CONTACT_S = 1.0  # when the front wheel first touches the riser in a trace


def riser_pitch(travel_m: float, h: float = CURB) -> float:
    """The chair's pitch, travel_m after the front wheel first touched a step of height h < R: the
    wheel centre goes round the step's edge, the axle rises, the chassis pitches about the rear."""
    if travel_m <= 0.0:
        return 0.0
    run = math.sqrt(R * R - (R - h) ** 2)  # how far the wheel travels while it climbs the edge
    rise = h if travel_m >= run else math.sqrt(R * R - (run - travel_m) ** 2) - (R - h)
    return -math.asin(rise / L)


def curb_down_pitch(travel_m: float, h: float = CURB) -> float:
    """The pitch going down a step of height h: the front wheels drop over its edge (nose down),
    and a wheelbase later the rear wheels drop and the chassis comes back to level."""
    front = -riser_pitch(travel_m, h)  # each axle drops as a wheel climbing the edge would rise
    rear = -riser_pitch(travel_m - L, h)
    return front - rear


def ramp_pitch(travel_m: float, degrees: float = 15.0) -> float:
    """The pitch as the front axle goes up the foot of a ramp, then the whole chair is on it."""
    a = math.radians(degrees)
    return -min(math.asin(max(travel_m, 0.0) * math.sin(a) / L), a)


def trace(pitch_of_travel, speed, hz=100, seconds=3.0, noise=0.0, wobble=0.0, seed=1, trust=0.9):
    """MotionReports of a chair driven at speed m/s that meets the obstacle at CONTACT_S: noise is
    the standard deviation of the pitch the IMU reads, wobble the amplitude of a 2 Hz roll of the
    floor."""
    rng = random.Random(seed)
    for i in range(int(seconds * hz)):
        t = i / hz
        pitch = pitch_of_travel(speed * (t - CONTACT_S))
        pitch += wobble * math.sin(2 * math.pi * 2.0 * t) + rng.gauss(0.0, noise)
        yield MotionReport(t, trust, pitch_rad=pitch), speed


def votes(reports, params=None):
    det = ProprioDetector(params)
    return [v for r, speed in reports if (v := det.add(r, speed)) is not None]


# ---- a riser hit gives a vote


@pytest.mark.parametrize("hz", [100, 10])
def test_a_riser_hit_at_0_1_mps_is_a_vote_from_its_travel(hz):
    got = votes(trace(riser_pitch, 0.1, hz))
    assert got and {v.how for v in got} == {"travel"}
    # the first vote comes while the wheel is still climbing the edge: within 0.15 m of travel
    assert CONTACT_S <= got[0].stamp <= CONTACT_S + 0.15 / 0.1
    assert got[0].rise_rad >= ProprioParams().min_rise_rad


@pytest.mark.parametrize("speed", [0.36, 0.6, 1.2])
def test_a_riser_hit_at_driving_speed_is_a_jump(speed):
    got = votes(trace(riser_pitch, speed))
    assert got and got[0].how == "jump"
    assert CONTACT_S <= got[0].stamp <= CONTACT_S + 0.15


def test_a_riser_hit_with_sensor_noise_still_gives_a_vote():
    got = votes(trace(riser_pitch, 0.1, noise=0.01, wobble=0.02, seed=3))
    assert got and got[0].stamp >= CONTACT_S


def test_the_vote_has_its_own_stamp_and_trust():
    reports = list(trace(riser_pitch, 0.36, trust=0.8))
    got = votes(reports)
    assert got[0].stamp == pytest.approx(CONTACT_S + 0.05, abs=0.1)
    assert got[0].trust == 0.8


def test_the_vote_trust_is_the_least_of_the_reports_it_was_made_from():
    det = ProprioDetector()
    out = []
    for r, speed in trace(riser_pitch, 0.36):
        trust = 0.6 if CONTACT_S - 0.02 <= r.stamp <= CONTACT_S + 0.02 else 0.9
        out.append(det.add(MotionReport(r.stamp, trust, pitch_rad=r.pitch_rad), speed))
    first = next(v for v in out if v is not None)
    assert first.trust == 0.6


# ---- what is not a riser


@pytest.mark.parametrize("speed", [0.1, 0.36, 0.6])
@pytest.mark.parametrize("degrees", [15.0, 20.0])
def test_the_foot_of_a_ramp_is_no_vote(speed, degrees):
    assert votes(trace(lambda s: ramp_pitch(s, degrees), speed)) == []


@pytest.mark.parametrize("hz", [100, 10])
@pytest.mark.parametrize("speed", [0.1, 0.36])
@pytest.mark.parametrize("seed", range(5))
def test_a_rough_floor_is_no_vote(hz, speed, seed):
    # the IMU noise of repeat.py (0.01 rad) and a 1.5 degree roll of the floor twice a second, for
    # half a minute
    flat = lambda s: 0.0  # noqa: E731
    assert votes(trace(flat, speed, hz, 30.0, noise=0.01, wobble=0.026, seed=seed)) == []


def test_a_step_down_is_no_vote():
    # nose down: the front wheels leave a curb
    assert votes(trace(lambda s: -riser_pitch(s), 0.36)) == []


@pytest.mark.parametrize("speed", [0.1, 0.36, 0.6, 1.2])
@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_the_rear_wheels_coming_down_a_curb_are_no_vote(speed, noise):
    """The rear wheels dropping a wheelbase after the front bring the nose back up from nose down
    to level, 0.19 rad in a jerk. It was a "jump" vote (a "travel" one at 0.1 m/s), though the
    chair went down, and the core took it for the second sensor of a curb ahead (#494)."""
    reports = trace(curb_down_pitch, speed, seconds=CONTACT_S + (L + 0.5) / speed, noise=noise)
    assert votes(reports) == []


@pytest.mark.parametrize("speed", [0.1, 0.36])
def test_a_riser_met_going_gently_downhill_is_still_a_vote(speed):
    # nose down 3 degrees (0.05 rad) when the front meets the curb: its part above level counts
    got = votes(trace(lambda s: 0.05 + riser_pitch(s), speed))
    assert got and CONTACT_S <= got[0].stamp <= CONTACT_S + 0.15 / speed


def test_a_nose_tilted_up_while_standing_still_is_no_vote_once_driven_off():
    """The nose came up 0.12 rad while the chair stood (a helper tilting it back), then it was
    driven off at 0.1 m/s on that pitch: the first report that moved gave a "travel" vote, since
    no travel was counted while it stood (#495)."""
    det = ProprioDetector()
    out = []
    for i in range(400):
        t = i / 100
        pitch = -0.12 * min(1.0, max(0.0, (t - 1.0) / 0.5))  # nose up from 1.0 s to 1.5 s, held
        out.append(det.add(MotionReport(t, 0.9, pitch_rad=pitch), 0.0 if t < 2.0 else 0.1))
    assert not any(out)
    # and a riser met once it is moving is a vote again
    for r, speed in trace(lambda s: -0.12 + riser_pitch(s), 0.1, seconds=3.0):
        out.append(det.add(MotionReport(r.stamp + 4.0, 0.9, pitch_rad=r.pitch_rad), speed))
    assert any(out)


def test_a_lip_of_two_centimetres_is_no_vote():
    assert votes(trace(lambda s: riser_pitch(s, 0.02), 0.36)) == []


def test_a_chair_standing_still_or_rolled_by_hand_is_no_vote():
    # the same jump, with the chair not driven: only travel and speed make it a bump
    assert votes(trace(riser_pitch, 0.0)) == []
    jump = [(r, 0.0) for r, _ in trace(riser_pitch, 0.36)]
    assert votes(jump) == []


def test_untrusted_and_unreadable_reports_are_ignored():
    assert votes(trace(riser_pitch, 0.36, trust=0.3)) == []
    det = ProprioDetector()
    assert det.add(MotionReport(0.0, 0.9, pitch_rad=math.nan), 0.36) is None


def test_the_clock_going_back_starts_the_window_again():
    det = ProprioDetector()
    for r, speed in trace(riser_pitch, 0.36, seconds=1.2):
        det.add(r, speed)  # the nose is up at the end
    # a world reset: level again from time 0, not a jump from the nose up of before
    out = [det.add(MotionReport(i / 100, 0.9, pitch_rad=0.0), 0.36) for i in range(20)]
    assert all(v is None or v is det.vote for v in out) and out[-1] is None


# ---- the hook for the motor current


def test_a_motor_current_rise_makes_a_smaller_jump_enough():
    small = lambda s: -0.05 * min(1.0, max(0.0, s / 0.02))  # 3 degrees in 2 cm of travel  # noqa: E731
    det = ProprioDetector()
    assert votes(trace(small, 0.36)) == []
    out = [det.add(r, speed, motor_current_rise=True) for r, speed in trace(small, 0.36)]
    got = [v for v in out if v is not None]
    assert got and got[0].how == "current"


def test_a_motor_current_rise_alone_is_no_vote():
    det = ProprioDetector()
    out = [det.add(r, speed, motor_current_rise=True) for r, speed in trace(lambda s: 0.0, 0.36)]
    assert not any(out)
