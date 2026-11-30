"""Two odometry sources that must agree, and what a lidar scan constrains (mana_sim.odom_logic,
no ROS): a drift between the sources shows as a growing disagreement, and a corridor scan has a
direction it does not fix while a room's scan has none."""

import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_sim"))

from mana_sim import odom_logic as ol  # noqa: E402

# -- the two sources ------------------------------------------------------------------------------


def straight(t, speed=0.5, yaw=0.3):
    """The chair on a straight line at a steady speed, heading yaw."""
    return speed * t * math.cos(yaw), speed * t * math.sin(yaw), yaw


def second_source(pose, gain=1.0, origin=(7.0, -3.0, 1.0)):
    """The same motion read by a source with its own frame (its origin elsewhere, turned) that
    reads the distance gain times as far: as wheels do when they slip."""
    x, y, yaw = pose
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x, y = x * gain, y * gain
    return origin[0] + c * x - s * y, origin[1] + s * x + c * y, yaw + origin[2]


def run(gain, seconds=20.0, window_s=10.0, limit_m=0.3, hz=10):
    check = ol.OdomCheck(window_s, limit_m, latch_after_s=0.0)  # latch on the first flag
    verdicts = []
    for i in range(int(seconds * hz) + 1):
        t = i / hz
        a = straight(t)
        verdicts.append((t, check.update(t, a, second_source(a, gain))))
    return verdicts


def test_sources_that_agree_have_no_gap_whatever_their_frames():
    gaps = [v.gap_m for _, v in run(1.0)]
    assert max(gaps) < 1e-6
    assert all(v.trusted for _, v in run(1.0))


def test_the_gap_grows_with_the_drift():
    last = [run(g)[-1][1].gap_m for g in (1.0, 1.05, 1.1, 1.3, 1.6)]
    assert last == sorted(last) and last[0] < 1e-6
    # 5 m moved in the 10 s window, 10 percent too far: half a metre
    assert math.isclose(run(1.1)[-1][1].gap_m, 0.5, rel_tol=1e-6)


def test_a_drift_is_flagged_and_a_small_one_is_not():
    assert all(v.trusted for _, v in run(1.02))  # 10 cm in the window
    flagged = [t for t, v in run(1.2) if not v.trusted]
    assert flagged and flagged[0] < 5.0  # 1 m in the window, flagged well within it


def test_nothing_to_compare_in_the_first_second():
    first = run(2.0)[:5]  # less than min_span_s of history
    assert all(v.gap_m == 0.0 and v.trusted for _, v in first)


def _slip_then_agree(check):
    states = []
    for i in range(400):
        t = i / 10
        a = straight(t)
        # slips between 5 s and 10 s only: the second source stands still for a while
        slip = min(max(t - 5.0, 0.0), 5.0) * 0.3
        b = (a[0] - slip * math.cos(a[2]), a[1] - slip * math.sin(a[2]), a[2])
        states.append((t, check.update(t, a, b)))
    return states


def test_untrusted_stays_untrusted_after_the_motions_agree_again():
    """After a slip the poses differ for good, though the motions over the window agree again."""
    states = _slip_then_agree(ol.OdomCheck(window_s=5.0, limit_m=0.3, latch_after_s=0.0))
    assert any(not v.trusted for t, v in states if 5.0 < t < 10.5)
    assert all(not v.trusted for t, v in states if t > 10.5)  # latched
    assert all(v.agree_recently for t, v in states if t > 16.0)  # the window holds no slip any more


def test_reset_trusts_again_and_starts_the_window_over():
    check = ol.OdomCheck(window_s=5.0, limit_m=0.3, latch_after_s=0.0)
    _slip_then_agree(check)
    assert not check.trusted
    check.reset()
    assert check.trusted and not check.history
    assert check.update(40.0, (0, 0, 0), (0, 0, 0)).trusted


def test_a_source_that_has_gone_quiet_is_not_trusted_but_not_latched():
    check = ol.OdomCheck(stale_s=1.0)
    assert check.update(0.0, (0, 0, 0), (0, 0, 0)).trusted
    v = check.update(0.1, (0, 0, 0), (0, 0, 0), age_a_s=1.5)
    assert not v.trusted and v.stale
    v = check.update(0.2, (0, 0, 0), (0, 0, 0), age_b_s=2.0)
    assert not v.trusted
    assert check.update(0.3, (0, 0, 0), (0, 0, 0)).trusted  # fresh again, and they never disagreed


def test_a_clock_that_goes_back_starts_the_window_again():
    check = ol.OdomCheck()
    for i in range(50):
        check.update(i / 10, (i / 10, 0, 0), (2 * i / 10, 0, 0))
    v = check.update(0.0, (0, 0, 0), (0, 0, 0))
    assert v.gap_m == 0.0


def test_the_yaw_gap_is_reported():
    check = ol.OdomCheck()
    v = None
    for i in range(30):
        t = i / 10
        v = check.update(t, (0, 0, 0.0), (0, 0, 0.2 * t))
    assert v.gap_yaw_rad > 0.3


# -- what a scan fixes -----------------------------------------------------------------------------


def cast(walls, n=180, fov=math.pi, range_max=12.0, noise=0.0, seed=1):
    """A LaserScan of walls (segments (x0, y0, x1, y1)) from the origin facing +x."""
    rng = random.Random(seed)
    ranges = []
    for i in range(n):
        a = -fov / 2 + i * fov / (n - 1)
        dx, dy = math.cos(a), math.sin(a)
        best = math.inf
        for x0, y0, x1, y1 in walls:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-9:
                continue
            t = (x0 * ey - y0 * ex) / den
            u = (x0 * dy - y0 * dx) / den
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        ranges.append(best + rng.gauss(0, noise) if best <= range_max else math.inf)
    return SimpleNamespace(
        ranges=ranges,
        angle_min=-fov / 2,
        angle_increment=fov / (n - 1),
        range_min=0.3,
        range_max=range_max,
    )


CORRIDOR = [(-60, -1.5, 60, -1.5), (-60, 1.5, 60, 1.5)]  # 3 m wide, longer than the lidar reaches
ROOM = [(-4, -4, 6, -4), (6, -4, 6, 4), (6, 4, -4, 4), (-4, 4, -4, -4)]  # 10 m by 8 m


def test_a_long_corridor_is_degenerate_along_its_axis():
    loc = ol.localisability(cast(CORRIDOR))
    assert loc.degenerate
    assert loc.weak < 0.01 and loc.strong > 0.95
    assert abs(math.sin(loc.weak_axis_rad)) < 0.05  # along the corridor: straight ahead (or back)


def test_a_corridor_stays_degenerate_with_sensor_noise():
    assert ol.localisability(cast(CORRIDOR, noise=0.005)).degenerate


def test_a_room_is_not_degenerate():
    loc = ol.localisability(cast(ROOM))
    assert not loc.degenerate
    assert loc.weak > 0.2


def test_a_corridor_that_ends_in_sight_fixes_the_chair_more_than_one_that_does_not():
    short = [(-60, -1.5, 8, -1.5), (-60, 1.5, 8, 1.5), (8, -1.5, 8, 1.5)]
    assert ol.localisability(cast(short)).weak > ol.localisability(cast(CORRIDOR)).weak


def test_a_scan_with_no_echoes_is_degenerate():
    empty = SimpleNamespace(
        ranges=[math.inf] * 50, angle_min=-1.0, angle_increment=0.04, range_min=0.3, range_max=12.0
    )
    loc = ol.localisability(empty)
    assert loc.degenerate and loc.points == 0


def test_the_weak_direction_follows_the_corridor_when_it_is_turned():
    turned = [
        (
            x0 * math.cos(0.5) - y0 * math.sin(0.5),
            x0 * math.sin(0.5) + y0 * math.cos(0.5),
            x1 * math.cos(0.5) - y1 * math.sin(0.5),
            x1 * math.sin(0.5) + y1 * math.cos(0.5),
        )
        for x0, y0, x1, y1 in CORRIDOR
    ]
    loc = ol.localisability(cast(turned, fov=math.pi))
    assert loc.degenerate
    off = ol.wrap(loc.weak_axis_rad - 0.5)
    assert min(abs(off), math.pi - abs(off)) < 0.05


# -- a run's trace ---------------------------------------------------------------------------------


def trace(flag_from, slip_from, until=60.0):
    return [
        {
            "t": float(t),
            "gap_m": 0.8 if t >= flag_from else 0.05,
            "trusted": int(t < flag_from),
            "degenerate": int(20 <= t < 30),
        }
        for t in range(int(until))
    ]


def test_the_summary_says_when_it_was_flagged_and_what_was_false():
    s = ol.summarise(trace(flag_from=35, slip_from=30), slip_from_s=30)
    assert s["first_flag_t"] == 35 and s["first_flag_delay_s"] == 5
    assert not s["flagged_before_slip"]
    assert s["false_alarm_s"] == 0 and s["flagged_s"] == 24
    assert s["degenerate_s"] == 10 and s["first_degenerate_t"] == 20
    assert s["max_gap_m"] == 0.8


def test_a_flag_before_the_slip_is_a_false_alarm():
    s = ol.summarise(trace(flag_from=10, slip_from=30), slip_from_s=30)
    assert s["false_alarm_s"] == 20 and s["flagged_before_slip"]
    # the flag latched at 10 is still up at 30: the slip was not found, so there is no delay
    assert s["first_flag_delay_s"] is None


def test_a_flag_latched_by_a_false_alarm_does_not_read_as_finding_the_slip():
    s = ol.summarise(trace(flag_from=5, slip_from=20), slip_from_s=20)
    assert s["false_alarm_s"] == 15 and s["first_flag_delay_s"] is None


def test_a_flag_raised_again_after_a_reset_times_the_slip():
    rows = trace(flag_from=5, slip_from=30)
    for r in rows:
        r["trusted"] = int(not (5 <= r["t"] < 10 or r["t"] >= 33))  # reset at 10, flagged at 33
    s = ol.summarise(rows, slip_from_s=30)
    assert s["flagged_before_slip"] and s["first_flag_delay_s"] == 3


def test_a_clean_run_is_never_flagged():
    s = ol.summarise(trace(flag_from=999, slip_from=30), slip_from_s=None)
    assert s["first_flag_t"] is None and s["flagged_s"] == 0 and s["first_flag_delay_s"] is None
    assert ol.summarise([]) == {}


def test_the_summary_counts_the_windowed_disagreement_apart_from_the_latched_flag():
    rows = [
        {
            "t": float(t),
            "gap_m": 0.0,
            "trusted": int(t < 10),
            "agree_recently": int(not 10 <= t < 15),
            "degenerate": 0,
        }
        for t in range(30)
    ]
    s = ol.summarise(rows)
    assert s["flagged_s"] == 19  # the last row spans no time
    assert s["disagree_s"] == 5
