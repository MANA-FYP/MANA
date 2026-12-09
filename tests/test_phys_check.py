"""The payload, slope and friction check's scoring (tools/phys_check.py), on traces made up to look
like runs. Pure Python: no ROS, no Gazebo."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import phys_check as pc  # noqa: E402


def row(t, y, v, wheels=None, slip=0, pitch=0.0, roll=0.0, reason="Level ground", stop=0):
    wheels = abs(v) if wheels is None else wheels
    return dict(zip(pc.FIELDS, (t, -30.5, y, 0.335, roll, pitch, math.pi / 2, v, wheels, slip,
                                0, stop, 1.0, reason), strict=True))  # fmt: skip


def braking(decel, v0=1.0, y0=0.0, line=2.0, said_after=0.0):
    """A chair at v0 that brakes at `decel` from y = line, sampled at 20 Hz. The core's drive
    request says stop from `said_after` s past the line on (None: never)."""
    rows, t, y, v, at = [], 0.0, y0, v0, None
    while t < 12.0:
        at = t if at is None and y >= line else at
        stop = said_after is not None and at is not None and t - at >= said_after - 1e-9
        rows.append(row(t, y, v, stop=int(stop)))
        v = v if y < line else max(0.0, v - decel * 0.05)
        y += v * 0.05
        t += 0.05
    return rows


def test_stopping_distance_is_how_far_it_goes_after_the_line_and_grows_on_low_friction():
    hard, soft = pc.stopping(braking(3.0), 2.0), pc.stopping(braking(0.8), 2.0)
    assert hard["stopped"] and soft["stopped"]
    assert hard["dist_m"] == pytest.approx(1.0**2 / (2 * 3.0), abs=0.08)
    assert soft["dist_m"] == pytest.approx(1.0**2 / (2 * 0.8), abs=0.08)
    assert soft["dist_m"] > 3 * hard["dist_m"] and soft["time_s"] > hard["time_s"]


def test_a_chair_that_never_stands_or_never_reaches_the_line_is_not_given_a_distance():
    assert not pc.stopping(braking(0.0), 2.0)["stopped"]
    assert not pc.stopping(braking(3.0, line=99.0)[:50], 2.0)["stopped"]


def test_a_chair_that_stands_without_the_core_asking_to_stop_is_no_stop():
    # the host lets the chair drive on unless the core stops it: a run that stood while the
    # drive request never said stop, or said it long after the line, shows nothing about MANA
    never = pc.stopping(braking(3.0, said_after=None), 2.0)
    late = pc.stopping(braking(3.0, said_after=2.0), 2.0)
    assert not never["stopped"] and not late["stopped"]
    assert never["why"] == late["why"] == "the core did not ask to stop"


def test_the_time_the_core_took_to_ask_to_stop_is_reported():
    st = pc.stopping(braking(3.0, said_after=0.2), 2.0)
    assert st["stopped"] and st["said_s"] == pytest.approx(0.2, abs=0.06)


def test_slip_is_counted_only_while_moving_and_the_gap_is_the_wheels_against_the_ground():
    rows = [row(0, 0, 0.0, wheels=0.1), row(1, 1, 1.0), row(2, 2, 1.0, wheels=1.6, slip=1)]
    s = pc.slip_stats(rows)
    assert s["moving"] == 2 and s["flagged"] == 1
    assert s["max_gap_mps"] == pytest.approx(0.6)


def test_the_margin_falls_with_the_payload_and_with_the_tilt():
    level = [row(0, 0, 0.0)]
    # pitch is nose down: nose up (a climb) takes the rear edge
    tilted = [row(0, 0, 0.0, pitch=math.radians(-5))]
    assert pc.margins(level, 0) == []  # no rider: the rule is off
    m100, m150 = pc.margins(level, 100)[0], pc.margins(level, 150)[0]
    assert m150 <= m100 < 90
    assert pc.margins(tilted, 150)[0] == pytest.approx(m150 - 5, abs=0.5)


def test_summary_of_a_traverse_splits_the_lane_by_patch():
    rows = [row(i * 0.05, -5 + i * 0.05 * 1.0, 1.0) for i in range(800)]
    samples = [[r[k] for k in pc.FIELDS] for r in rows]
    out = pc.summarise("traverse", 0, {"outcome": "reached", "why": "", "messages": [],
                                       "samples": samples})  # fmt: skip
    assert set(out["patches"]) == {"plain", "polished", "rubber", "split", "wet"}
    assert out["patches"]["polished"]["moving"] > 0 and out["mishap"] == ""
    assert pc.patch_of(-1.0) == "plain" and pc.patch_of(4.0) == "polished"
    assert pc.patch_of(10.0) == "rubber" and pc.patch_of(20.0) == "split"
    assert pc.patch_of(27.0) == "wet"


def test_a_tipping_stop_is_reported_with_where_it_stopped_and_whether_backing_off_released_it():
    tip = "Tipping risk, stopping"
    rows = [row(t * 0.5, 12.0 + min(t, 4) * 0.02, 0.3, pitch=-0.2, reason="Tilting, slowing down")
            for t in range(6)]  # fmt: skip
    rows += [row(3 + t * 0.5, 12.1, 0.0, pitch=-0.2, reason=tip) for t in range(10)]
    rows += [row(8 + t * 0.5, 12.1 - 0.1 * t, -0.2, pitch=-0.1, reason=tip) for t in range(4)]
    rows += [row(10 + t * 0.5, 11.7, 0.0, pitch=-0.1, reason="Level ground") for t in range(4)]
    trace = {"outcome": "tip_stop", "why": "", "messages": [],
             "samples": [[r[k] for k in pc.FIELDS] for r in rows]}  # fmt: skip
    out = pc.summarise("slope", 150, trace)["tip_stop"]
    assert out["y"] == pytest.approx(12.1) and out["pitch_deg"] == pytest.approx(-11.46, abs=0.1)
    assert out["backed_m"] == pytest.approx(0.4, abs=0.01) and out["released"]
    assert out["held_s"] == pytest.approx(7.0, abs=0.01)
    assert "tip_stop" not in pc.summarise("slope", 0, {**trace, "samples": []})


def test_the_table_says_why_a_brake_run_is_no_stop_and_how_soon_the_core_said_stop():
    def summary(rows):
        samples = [[r[f] for f in pc.FIELDS] for r in rows]
        trace = {"outcome": "stopped", "why": "", "samples": samples, "messages": []}
        return pc.summarise("brake_plain", 0.0, trace)

    line = pc.CASES["brake_plain"][2]
    said = pc.table([summary(braking(3.0, y0=line - 2.0, line=line, said_after=0.1))])
    never = pc.table([summary(braking(3.0, y0=line - 2.0, line=line, said_after=None))])
    assert "(said in 0.10 s)" in said
    assert "no stop: the core did not ask to stop" in never
