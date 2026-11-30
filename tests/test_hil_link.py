"""tools/hil_link.py on synthetic bridge logs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hil_link import LIMITS, analyse, check, load, main, percentile  # noqa: E402


def synthetic(seconds=60, rtt_ms=lambda i: 10.0, lose=lambda i: False, status=()):
    """Two streams at 20 Hz; echoes answer all but the lost ones. status: (t, value) events."""
    ev = [{"ev": "status", "t": 0.0, "v": 3}]
    for i in range(int(seconds * 20)):
        t = i * 0.05
        for s in ("wheels", "tracks"):
            ev.append({"ev": "cmd", "t": t, "stream": s, "seq": i + 1, "x": 0.3})
            if not lose(i):
                r = rtt_ms(i) / 1000.0
                ev.append({"ev": "echo", "t": t + r, "stream": s, "seq": i + 1, "rtt_s": r})
    ev += [{"ev": "status", "t": t, "v": v} for t, v in status]
    return sorted(ev, key=lambda e: e["t"])


def results(events, **limits):
    return {
        n: ok for n, ok, _ in check(analyse(events), {**LIMITS, "min_duration_s": 30, **limits})
    }


def test_percentile_interpolates_like_numpy():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 99) == pytest.approx(3.97)
    assert percentile([5], 99) == 5


def test_a_clean_link_passes_everything():
    assert all(results(synthetic()).values())


def test_a_slow_median_fails_the_median_and_the_99th_percentile_only():
    r = results(synthetic(rtt_ms=lambda i: 60.0))
    assert not r["median round trip"] and not r["99th percentile"]
    assert r["jitter"] and r["loss"]


def test_jitter_is_the_99th_percentile_minus_the_median():
    spiky = synthetic(rtt_ms=lambda i: 80.0 if i % 20 == 0 else 10.0)  # 5 % at 80 ms
    r = results(spiky)
    assert r["median round trip"] and not r["jitter"] and not r["99th percentile"]


def test_loss_and_the_longest_gap_are_counted_per_stream():
    link = analyse(synthetic(lose=lambda i: 100 <= i < 104))  # 4 in a row, 0.33 %
    assert link.max_gap == 4
    assert link.loss_pct == pytest.approx(100 * 8 / 2400, rel=0.01)
    r = results(synthetic(lose=lambda i: 100 <= i < 104))
    assert r["loss"] and not r["longest gap"]


def test_one_in_fifty_lost_fails_the_loss_limit():
    r = results(synthetic(lose=lambda i: i % 50 == 0))
    assert not r["loss"] and r["longest gap"]


def test_commands_at_the_very_end_are_not_counted_lost():
    ev = synthetic(seconds=10)
    last = max(e["t"] for e in ev)
    ev.append({"ev": "cmd", "t": last, "stream": "wheels", "seq": 9999, "x": 0.0})
    assert analyse(ev).loss_pct == 0.0


def test_a_trip_with_no_fault_is_a_false_trip_and_one_after_a_fault_is_not():
    assert not results(synthetic(status=[(20.0, 0)]))["false trips"]
    marked = synthetic(status=[(20.0, 0)]) + [{"ev": "fault", "t": 19.9, "name": "frozen_bridge"}]
    assert results(marked)["false trips"]


def test_a_board_that_never_armed_fails():
    ev = [e for e in synthetic() if e["ev"] != "status"]
    assert not results(ev)["armed"]


def test_a_short_run_fails_the_duration():
    assert not results(synthetic(seconds=20))["duration"]


def test_an_empty_log_fails_without_crashing():
    assert not all(results([]).values())


def test_main_prints_pass_or_fail_per_line_and_sets_the_exit_code(tmp_path, capsys):
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    for p, ev in ((good, synthetic()), (bad, synthetic(rtt_ms=lambda i: 60.0))):
        p.write_text("\n".join(json.dumps(e) for e in ev) + "\n")
    assert main([str(good), "--min-duration", "30"]) == 0
    assert main([str(bad), "--min-duration", "30"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  median round trip" in out and "PASS  loss" in out
    assert len(load(good.read_text().splitlines())) == len(synthetic())
