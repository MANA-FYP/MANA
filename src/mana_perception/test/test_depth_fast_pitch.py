"""A drop at 0 m read while the chair's pitch changes fast is UNKNOWN (depth.read_ground), and a
real drop is still a drop: seen level, seen with the pitch steady, and seen ahead at any rate.

fixtures/gazebo_tip_over_top.npz is the frame that stopped the chair in Gazebo's curb scenario
(1 Dec, ~/sim/out_b2p_diag/r1/curb on the lab): on tracks, tipping level over the top step,
pitch -0.257 rad from the IMU at the frame's own stamp, rising 0.64 rad/s over the 0.2 s before it.
The limit, 0.15 rad/s, is below the 0.22 rad/s of the chair climbing onto that curb, where a frame
read a drop at 0 m too (~/sim/out_b2p_br_v04/r3/curb); no frame of that one was kept.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mana_perception import depth as dp
from mana_perception import synthetic as syn

FRAME = np.load(Path(__file__).parent / "fixtures" / "gazebo_tip_over_top.npz")
TIPPING_RAD_S = 0.64  # measured over the 0.2 s before that frame


def gazebo_read(rate):
    cam = dp.Camera(*(float(FRAME[k]) for k in ("fx", "fy", "cx", "cy", "height_m", "pitch_rad")))
    settings = replace(dp.DEFAULTS, min_range_m=float(FRAME["min_range_m"]))
    return dp.read_ground(
        FRAME["depth"], cam, settings, float(FRAME["chair_pitch_rad"]), pitch_rate_rad_s=rate
    )


def test_tipping_over_the_top_step_the_landing_is_unknown_not_a_drop():
    # what the chair stopped for: the level landing, under the plane of the step it tips off
    before = gazebo_read(0.0)
    assert (before.ground, before.distance_m) == (dp.DROP, 0.0)
    assert before.step_height_m == pytest.approx(0.38, abs=0.02)
    r = gazebo_read(TIPPING_RAD_S)
    assert r.ground == dp.UNKNOWN
    assert math.isnan(r.distance_m) and math.isfinite(r.seen_to_m)
    assert gazebo_read(-TIPPING_RAD_S).ground == dp.UNKNOWN  # tipping nose down too


def edge_ground(edge_m, slope=0.0, drop_m=0.65):
    """Ground at the slope the chair stands on, then a drop_m drop at edge_m ahead."""
    return lambda x: np.where(x < edge_m, x * slope, -drop_m)


def read_edge(edge_m, pitch=0.0, rate=0.0):
    """A level chair (pitch 0), or one pitched nose up on a slope (REP 103: negative) that ends
    in a drop: the camera tilted by the slope, as tests/test_depth_slope.py renders it."""
    image = syn.render(edge_ground(edge_m, -math.tan(pitch)), dp.tilted(syn.CAMERA, pitch))
    return dp.read_ground(image, syn.CAMERA, chair_pitch_rad=pitch, pitch_rate_rad_s=rate)


@pytest.mark.parametrize("rate", [0.0, 0.1, -0.1, 0.15], ids=["level", "noise", "-noise", "limit"])
def test_a_drop_in_the_blind_zone_seen_level_is_a_drop(rate):
    r = read_edge(0.2, rate=rate)
    assert (r.ground, r.distance_m) == (dp.DROP, 0.0)
    assert r.step_height_m == pytest.approx(0.65, abs=0.03)


@pytest.mark.parametrize("pitch", [-0.12, 0.12], ids=["up-7deg", "down-7deg"])
def test_a_drop_in_the_blind_zone_seen_with_the_pitch_steady_is_a_drop(pitch):
    r = read_edge(0.2, pitch, rate=0.05)
    assert (r.ground, r.distance_m) == (dp.DROP, 0.0)


@pytest.mark.parametrize("rate", [0.0, 1.5])
def test_a_drop_seen_ahead_is_a_drop_however_fast_the_pitch_changes(rate):
    r = read_edge(1.2, rate=rate)
    assert r.ground == dp.DROP
    assert r.distance_m == pytest.approx(1.2, abs=0.1)


def test_what_it_gives_up_a_drop_at_0_m_seen_only_while_tipping_is_unknown():
    # the next frame with the pitch steady reads it again (the test above)
    assert read_edge(0.2, rate=1.0).ground == dp.UNKNOWN


def test_the_pitch_rate_is_over_the_last_window_of_motion_reports():
    rate = dp.PitchRate(window_s=0.2)
    assert rate.rad_s() == 0.0  # none yet: read as steady
    rate.add(10.0, -0.30)
    assert rate.rad_s() == 0.0  # one: read as steady
    for i in range(1, 31):  # 0.3 s of reports at 100 Hz, the pitch rising 1 rad/s
        rate.add(10.0 + i * 0.01, -0.30 + i * 0.01)
    assert rate.rad_s() == pytest.approx(1.0)
    assert rate.seen[-1][0] - rate.seen[0][0] <= 0.2 + 1e-9  # older reports dropped
    for i in range(31, 61):  # then steady
        rate.add(10.0 + i * 0.01, 0.0)
    assert rate.rad_s() == 0.0
    rate.add(5.0, 0.0)  # a clock that went back starts again
    assert rate.rad_s() == 0.0 and len(rate.seen) == 1
