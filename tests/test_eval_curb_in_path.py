"""The counting in tools/eval_curb_in_path.py: rows, approaches, caught, false calls."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_curb_in_path as E  # noqa: E402


def b(s: str) -> np.ndarray:
    return np.array([c == "1" for c in s])


W = "w"


def test_label_from():
    assert E.label_from(0, None) == "clear"
    assert E.label_from(199, np.full(199, 1.0)) is None  # a sliver
    assert E.label_from(500, None) is None  # no depth
    assert E.label_from(500, np.full(500, 2.0)) == "curb"
    assert E.label_from(500, np.full(500, 5.0)) is None  # a far curb
    assert E.label_from(500, np.full(500, np.nan)) is None


def test_row_needs_three_next_to_each_other():
    assert E.rows(b("0111"), [W] * 4).tolist() == [False, False, False, True]
    assert E.rows(b("11"), [W] * 2).tolist() == [False, False]


def test_dropped_frame_breaks_a_row():
    # frame 2 was left out (hit False): the hits either side must not join
    assert not E.rows(b("11011"), [W] * 5).any()


def test_other_walk_breaks_a_row():
    assert not E.rows(b("111"), ["a", "a", "b"]).any()


def test_dropped_frame_splits_approaches():
    labels = ["curb", "curb", None, "curb", "curb"]
    assert E.approaches(labels, [W] * 5) == [(0, 1), (3, 4)]
    assert E.approaches(["curb", "curb", "curb"], ["a", "a", "b"]) == [(0, 1), (2, 2)]


def test_short_approach_is_never_caught():
    labels = ["clear", "curb", "curb", "clear"]
    runs = E.approaches(labels, [W] * 4)
    assert E.caught_count(b("0110"), [W] * 4, runs) == 0  # every frame hits, still no 3 in a row


def test_three_frame_approach_caught():
    labels = ["clear", "curb", "curb", "curb"]
    runs = E.approaches(labels, [W] * 4)
    assert E.caught_count(b("0111"), [W] * 4, runs) == 1
    assert E.caught_count(b("0101"), [W] * 4, runs) == 0


def test_hits_on_clear_frames_before_do_not_count():
    labels = ["clear", "clear", "curb", "curb", "curb"]
    runs = E.approaches(labels, [W] * 5)
    # rows would be on at frame 2 (hits 0, 1, 2), but only frame 2 is inside the approach
    assert E.rows(b("11100"), [W] * 5)[2]
    assert E.caught_count(b("11100"), [W] * 5, runs) == 0
    assert E.caught_count(b("00111"), [W] * 5, runs) == 1


def test_false_calls_once_per_run():
    labels = ["clear"] * 6
    row = b("011011")
    assert E.false_calls(row, labels) == 2  # a run of 2 counts once, the next run once


def test_false_call_only_on_clear_frames_and_dropped_breaks_run():
    labels = ["clear", "clear", None, "clear", "curb"]
    assert E.false_calls(b("11011"), labels) == 2  # the dropped frame splits the run; curb is no
    assert E.false_calls(b("00001"), labels) == 0  # false call
