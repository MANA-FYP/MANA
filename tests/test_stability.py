"""The static tip-over margin and the decision core's rule on it. Pure Python."""

import math

import pytest
from mana_core.decision import (
    TIP_SLOW,
    TIP_STAIRS,
    TIP_STOP,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    Mode,
    MotionReport,
    Mount,
    Priority,
    Source,
)
from mana_core.evaluate import run
from mana_core.scenarios import SCENARIOS
from mana_core.stability import margin_per_metre_of_height, tip_margin, with_payload

NOW = 100.0
RAD = math.radians
# a placeholder device: contact rectangle 0.64 x 0.70 m, centre of mass 0.68 m up
H, L, W = 0.68, 0.64, 0.70


def test_level_with_the_com_at_the_centre_is_the_half_polygon_over_the_height():
    m = tip_margin(0, 0, H, L, W)
    assert m.pitch_deg == pytest.approx(math.degrees(math.atan(L / 2 / H)))
    assert m.roll_deg == pytest.approx(math.degrees(math.atan(W / 2 / H)))


def test_on_a_slope_the_margin_is_less_by_the_slope_in_the_tilted_direction():
    level = tip_margin(0, 0, H, L, W).pitch_deg
    assert tip_margin(RAD(10), 0, H, L, W).pitch_deg == pytest.approx(level - 10)  # nose down
    assert tip_margin(RAD(-10), 0, H, L, W).pitch_deg == pytest.approx(level - 10)  # nose up
    assert tip_margin(RAD(10), 0, H, L, W).roll_deg == pytest.approx(
        tip_margin(0, 0, H, L, W).roll_deg
    )


def test_the_com_ahead_tips_forward_first():
    nose_down = tip_margin(RAD(5), 0, H, L, W, com_fore_m=0.1).pitch_deg
    nose_up = tip_margin(RAD(-5), 0, H, L, W, com_fore_m=0.1).pitch_deg
    assert nose_down < nose_up
    assert nose_down == pytest.approx(math.degrees(math.atan2(L / 2 - 0.1, H)) - 5)


def test_roll_left_side_up_tips_towards_the_right_edge():
    left_up = tip_margin(0, RAD(8), H, L, W).roll_deg
    assert left_up == pytest.approx(math.degrees(math.atan(W / 2 / H)) - 8)
    # a CoM to the left is further from the right edge: it tips later that way, earlier the other
    assert tip_margin(0, RAD(8), H, L, W, com_left_m=0.05).roll_deg > left_up
    assert tip_margin(0, RAD(-8), H, L, W, com_left_m=0.05).roll_deg < left_up


def test_a_margin_past_the_edge_is_negative():
    assert tip_margin(RAD(40), 0, H, L, W).pitch_deg < 0


def test_a_higher_payload_lowers_the_margin():
    base = (73.0, (0.0, 0.0, 0.28))
    low = with_payload(*base, 100.0, (0.0, 0.0, 0.5))
    high = with_payload(*base, 100.0, (0.0, 0.0, 0.9))
    assert high[2] > low[2]
    assert tip_margin(0, 0, high[2], L, W).least_deg < tip_margin(0, 0, low[2], L, W).least_deg
    assert with_payload(*base, 0.0, (0, 0, 9))[2] == pytest.approx(0.28)  # no rider, no change


def test_the_sensitivity_to_the_height_matches_a_finite_difference():
    pitch, roll, fore, left = RAD(3), RAD(2), 0.04, 0.01
    slope = margin_per_metre_of_height(pitch, roll, H, L, W, fore, left)
    step = 1e-5
    ahead = tip_margin(pitch, roll, H + step, L, W, fore, left).least_deg
    behind = tip_margin(pitch, roll, H - step, L, W, fore, left).least_deg
    assert slope < 0
    assert slope == pytest.approx((ahead - behind) / (2 * step), rel=1e-4)


# ---- the rule

CAM, DEPTH = Source.CAMERA, Source.DEPTH_CAMERA
CHAIR = Mount(
    com_height_m=H,
    wheel_base_m=L,
    wheel_track_m=W,
    track_length_m=1.6,
    track_spacing_m=0.48,
)
FLAT = (
    GroundReport(NOW, 0.9, CAM, Ground.FLAT, math.nan),
    GroundReport(NOW, 0.9, DEPTH, Ground.FLAT, math.nan),
)
STAIRS = (
    GroundReport(NOW, 0.9, CAM, Ground.STAIRS_UP, math.nan),
    GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_UP, 1.0),
)


def decide(pitch_deg=0.0, roll_deg=0.0, ground=FLAT, mount=CHAIR, core=None, at=NOW):
    core = core or DecisionCore(mount=mount)
    for g in ground:
        core.on_ground(g)
    core.on_motion(MotionReport(at, 0.9, RAD(pitch_deg), RAD(roll_deg)))
    return core, core.tick(at)


def test_level_ground_is_not_slowed():
    d = decide()[1]
    assert not d.stop and d.speed_limit == 1.0 and d.reason == "Level ground"


def test_a_tilt_below_the_slow_margin_slows_down_on_wheels():
    # level margin is 25 degrees in pitch: 12 degrees of slope leaves 13, under 15 and over 8
    d = decide(pitch_deg=12.0)[1]
    assert d.mode == Mode.WHEELS and not d.stop and d.reason == TIP_SLOW
    assert d.speed_limit == Limits().slow and d.priority == Priority.WARNING


def test_a_tilt_below_the_stop_margin_stops_on_wheels():
    d = decide(pitch_deg=-20.0)[1]
    assert d.stop and d.speed_limit == 0.0 and d.reason == TIP_STOP
    assert d.priority == Priority.URGENT
    assert decide(roll_deg=-22.0)[1].reason == TIP_STOP  # roll: right side up


def test_a_stop_holds_until_the_margin_is_back_up_by_the_release():
    core, d = decide(pitch_deg=-20.0)  # margin about 5
    assert d.reason == TIP_STOP
    _, d = decide(pitch_deg=-16.0, core=core, at=NOW + 0.1)  # 9: past the stop margin, in release
    assert d.reason == TIP_STOP
    _, d = decide(pitch_deg=-12.0, core=core, at=NOW + 0.2)  # 13: out, but still to be slowed
    assert not d.stop and d.reason == TIP_SLOW


def test_the_tipping_stop_comes_above_manual_mode():
    core = DecisionCore(mount=CHAIR)
    core.automatic = False
    d = decide(pitch_deg=-20.0, core=core)[1]
    assert d.stop and d.reason == TIP_STOP


def test_on_a_flight_on_tracks_it_does_not_stop_and_says_so():
    core = DecisionCore(mount=CHAIR)
    decide(ground=STAIRS, core=core)  # stairs ahead: tracks
    assert core.decision.mode == Mode.TRACKS
    # level margin on 1.6 m tracks is 50 degrees: nose up 45 leaves 5, under the stop margin
    d = decide(pitch_deg=-45.0, ground=STAIRS, core=core, at=NOW + 0.1)[1]
    assert d.mode == Mode.TRACKS and not d.stop and d.reason == TIP_STAIRS
    assert d.speed_limit == Limits().slow
    d = decide(pitch_deg=-35.0, ground=STAIRS, core=core, at=NOW + 0.2)[1]
    assert not d.stop and d.reason == TIP_SLOW


def test_unknown_geometry_leaves_the_decision_unchanged():
    for pitch in (0.0, 12.0, -20.0, 45.0):
        d = decide(pitch_deg=pitch, mount=Mount())[1]
        assert d == decide(pitch_deg=pitch, mount=Mount(), core=DecisionCore())[1]
        assert d.reason not in (TIP_SLOW, TIP_STOP, TIP_STAIRS)
    d = decide(pitch_deg=45.0, mount=Mount(com_height_m=H))[1]  # no support for the mode: off
    assert d.reason not in (TIP_SLOW, TIP_STOP, TIP_STAIRS)


def test_the_rule_never_fires_in_the_scripted_scenarios():
    for name, scenario in SCENARIOS.items():
        reasons = {s.reason for s in run(scenario).samples}
        assert not reasons & {TIP_SLOW, TIP_STOP, TIP_STAIRS}, name
