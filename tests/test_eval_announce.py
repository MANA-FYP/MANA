"""Tests for the naming evaluation (tools/eval_announce.py): judging, scoring, the threshold choice
and the persistence count, on hand-made records. Offline: no detector runs."""

import numpy as np
from PIL import Image

from tools import eval_announce as ea


def hist(**shares):
    h = [0] * 256
    for k, v in shares.items():
        h[int(k[1:])] = v
    return h


def test_a_box_is_right_on_its_class_neither_on_a_neighbour_unknown_on_unlabelled():
    accept, neutral = {20}, {24}
    assert ea.verdict(hist(c20=15, c1=85), accept, neutral) == "r"  # 15 % chair
    assert ea.verdict(hist(c24=50, c1=50), accept, neutral) == "n"  # a chair box on a sofa
    assert ea.verdict(hist(c0=60, c1=40), accept, neutral) == "u"  # mostly unlabelled
    assert ea.verdict(hist(c1=100), accept, neutral) == "w"  # a chair on a wall


def test_a_door_box_is_right_when_it_overlaps_a_labelled_door():
    door = (0, 0, 10, 20)
    assert ea.box_verdict((0, 0, 10, 18), [door]) == "r"
    assert ea.box_verdict((2, 2, 6, 10), [door]) == "r"  # inside the door: its handle side
    assert ea.box_verdict((30, 0, 40, 20), [door]) == "w"
    assert ea.box_verdict((0, 0, 10, 20), []) == "w"


def test_a_mask_image_is_judged_box_by_box(tmp_path):
    mask = np.ones((20, 20), np.uint8)  # wall
    mask[10:20, 0:10] = 20  # a chair at the bottom left
    path = tmp_path / "m.png"
    Image.fromarray(mask).save(path)
    image = Image.new("RGB", (20, 20))
    dets = [["chair", 0.9, 0, 10, 9, 19], ["chair", 0.8, 11, 0, 19, 9], ["mop", 0.9, 0, 0, 5, 5]]
    present, out = ea.judge_image("ade", image, path, dets)
    assert present["chair"] == 0.25 and "person" not in present
    assert [d[2] for d in out] == ["r", "w", "x"]  # a mop cannot be checked on ADE20K


def rec(dets, present=None, kind="ade", group="g", seq=0):
    return {"set": kind, "split": "fit", "group": group, "seq": seq, "present": present or {},
            "dets": [[label, conf, v, 0, 0, 1, 1] for label, conf, v in dets]}  # fmt: skip


def test_score_counts_wrong_boxes_false_alarms_and_recall():
    records = [
        rec([("chair", 0.9, "r")], {"chair": 0.2}),
        rec([("chair", 0.6, "w")]),  # no chair in the picture: a false alarm
        rec([("chair", 0.4, "w")]),  # below the threshold
        rec([], {"chair": 0.1}),  # missed
        rec([("chair", 0.9, "r")], kind="doors"),  # DoorDetect does not check chairs
    ]
    s = ea.score(records, "chair", 0.5)
    counts = (s["images"], s["right"], s["wrong"], s["negatives"], s["false_alarms"])
    assert counts == (4, 1, 1, 2, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["wrong_per_image"] == 0.25


def test_the_lowest_threshold_that_is_precise_enough_on_every_size_is_chosen(monkeypatch):
    a = [rec([("pole", 0.55, "w"), ("pole", 0.7, "r")])]
    b = [rec([("pole", 0.65, "w"), ("pole", 0.7, "r")])]
    assert ea.choose([a], "pole", 0.5) is None  # one right box proves nothing
    monkeypatch.setattr(ea, "MIN_RIGHT", 1)
    assert ea.choose([a], "pole", 0.5) == 0.6
    assert ea.choose([a, b], "pole", 0.5) == 0.7
    assert ea.choose([[rec([("pole", 0.99, "w")])]], "pole", 0.5) is None  # never precise


def test_names_said_are_counted_right_wrong_or_unchecked():
    r = rec([("person", 0.9, "r"), ("chair", 0.6, "w"), ("mop", 0.9, "x"), ("cup", 0.9, "w")])
    s = ea.said([r], {"person": 0.5, "chair": 0.5, "mop": 0.5, "cup": 0.5})
    assert (s["right"], s["wrong"], s["unchecked"]) == (1, 1, 1)  # a cup is never said
    assert ea.said([r], {"person": 0.5})["wrong"] == 0  # a class left out is not said


def test_persistence_holds_back_a_wrong_name_seen_once():
    walk = [rec([], kind="sanpo", seq=i) for i in range(5)]
    walk[4]["dets"] = [["pole", 0.9, "w", 0, 0, 1, 1]]
    p = ea.persistence(walk, {"pole": 0.5})
    assert (p["single"], p["demo_rule"], p["per_class"], p["frames"]) == (1, 0, 0, 5)
    for r in walk[2:4]:  # a person seen in two frames before: the demo's rule now lets it through
        r["dets"] = [["person", 0.9, "r", 0, 0, 1, 1]]
    p = ea.persistence(walk, {"pole": 0.5, "person": 0.5})
    assert (p["single"], p["demo_rule"], p["per_class"]) == (1, 1, 0)


def test_every_name_the_code_may_say_is_one_the_evaluation_scores():
    from mana_perception.detection import NAME_CONFIDENCE

    assert set(NAME_CONFIDENCE) <= set(ea.SAID)
