"""demo/door_hardware.py and the middleware's wording: hardware cues on synthetic boxes."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo import door_hardware as dh  # noqa: E402
from demo.middleware import Middleware  # noqa: E402

DOOR = (100.0, 50.0, 300.0, 450.0)
ON_DOOR = (240.0, 200.0, 280.0, 260.0)
FAR_AWAY = (500.0, 200.0, 540.0, 260.0)


def test_push_plate_on_the_door_is_push():
    assert dh.way([DOOR], [("push_plate", 0.8, ON_DOOR)]) == "push"


def test_pull_handle_is_pull():
    assert dh.way([DOOR], [("pull_handle", 0.8, ON_DOOR)]) == "pull"


def test_push_plate_beats_pull_handle_on_the_same_door():
    parts = [("pull_handle", 0.9, ON_DOOR), ("push_plate", 0.5, ON_DOOR)]
    assert dh.way([DOOR], parts) == "push"


def test_knob_or_lever_says_nothing():
    assert dh.way([DOOR], [("knob_or_lever", 0.9, ON_DOOR)]) is None


def test_weak_or_distant_parts_are_ignored():
    assert dh.way([DOOR], [("push_plate", 0.2, ON_DOOR)]) is None
    assert dh.way([DOOR], [("push_plate", 0.9, FAR_AWAY)]) is None


def test_no_door_no_cue():
    assert dh.way([], [("push_plate", 0.9, ON_DOOR)]) is None


def test_part_on_the_edge_counts_and_the_largest_door_is_tried_first():
    edge = (295.0, 200.0, 315.0, 260.0)  # centre 305: inside the grown box (to 320)
    assert dh.way([DOOR], [("pull_handle", 0.7, edge)]) == "pull"
    small = (400.0, 100.0, 440.0, 160.0)
    parts = [("pull_handle", 0.7, (410.0, 120.0, 430.0, 140.0)), ("push_plate", 0.7, ON_DOOR)]
    assert dh.way([small, DOOR], parts) == "push"


def test_a_knob_or_lever_on_the_largest_door_is_not_outvoted_by_a_smaller_door():
    """The largest door that has any hardware gives the answer. With only a lever on it, the
    loop went on to a smaller door off to the side and said its pull handle (#493)."""
    small = (400.0, 100.0, 440.0, 160.0)
    parts = [("knob_or_lever", 0.9, ON_DOOR), ("pull_handle", 0.7, (410.0, 120.0, 430.0, 140.0))]
    assert dh.way([DOOR, small], parts) is None
    # a weak lever is no hardware: the smaller door still speaks
    weak = [("knob_or_lever", 0.2, ON_DOOR), parts[1]]
    assert dh.way([DOOR, small], weak) == "pull"


def test_wording_is_hedged_and_a_read_sign_always_wins():
    mw = Middleware()
    mw.on_door_hardware("push", 1.0)
    mw.on_door_hardware("pull", 20.0)
    said = [d["text"] for d in mw.decisions if d["kind"] == "door"]
    assert said == ["Door ahead. Push plate: push to open.", "Door ahead. Handle: probably pull."]
    mw = Middleware(on_foot=True)
    mw.on_door_sign("push", 1.0)
    mw.on_door_hardware("pull", 5.0)  # contradicts the sign: not said
    said = [d["text"] for d in mw.decisions if d["kind"] == "door"]
    assert said == ["Door ahead. Push to open."]
    mw.on_door_hardware("pull", 100.0)  # long after the sign: the hardware may speak again
    assert len([d for d in mw.decisions if d["kind"] == "door"]) == 2
