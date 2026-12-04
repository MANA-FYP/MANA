"""The cable and litter model's table (mana_perception.floor_hazards) and the scoring in
tools/floor_hazards.py: no model or data needed."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src" / "mana_perception", ROOT / "tools"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import floor_hazards as tool  # noqa: E402
from mana_perception.detection import Detection  # noqa: E402

from mana_perception import floor_hazards as fh  # noqa: E402


class Model:
    def __init__(self, found):
        self.found, self.asked = found, []

    def detect(self, jpeg, conf=0.3):
        self.asked.append(conf)
        return self.found, 64, 48

    def detect_image(self, image, conf=0.3):
        self.asked.append(conf)
        return self.found


def test_each_class_is_kept_over_its_own_confidence_under_its_own_label():
    model = Model(
        [
            Detection("cable", 0.9, 1, 2, 3, 4),
            Detection("cable", 0.1, 1, 2, 3, 4),
            Detection("litter", 0.6, 5, 6, 7, 8),
            Detection("person", 0.99, 0, 0, 9, 9),  # not one of its classes
        ]
    )
    table = {
        "cable": fh.FloorClass("floor cable", 0.5, "Cable ahead"),
        "litter": fh.FloorClass("litter", 0.7, "Something on the floor"),
    }
    kept = fh.FloorHazards(model, table).detect(b"")
    assert [(d.label, d.confidence) for d in kept] == [("floor cable", 0.9)]
    assert model.asked == [0.5]  # the model is run at the lowest of the table's confidences


@pytest.mark.skipif(importlib.util.find_spec("aiohttp") is None, reason="demo.server needs aiohttp")
def test_its_labels_differ_from_the_yoloe_names_the_demo_already_reacts_to():
    from demo.server import ON_THE_FLOOR

    assert not {c.label for c in fh.FLOOR_CLASSES.values()} & ON_THE_FLOOR


def test_the_side_and_the_sentence():
    assert fh.side(0.0) == "ahead"
    assert fh.side(math.radians(20)) == "left"  # bearings are positive to the left
    assert fh.side(-math.radians(20)) == "right"
    assert fh.sentence("Cable ahead", "left") == "Cable ahead, on your left."
    assert fh.sentence("Something on the floor", "ahead") == "Something on the floor."
    assert fh.say_for("floor cable") == "Cable ahead"
    assert fh.say_for("cable") is None  # YOLOE's own cable is not this model's


def test_the_parts_are_split_with_a_fixed_seed_and_keep_every_key():
    keys = [f"video_{i}" for i in range(100)]
    parts = tool.split_three(keys)
    assert parts == tool.split_three(list(reversed(keys)))
    assert sorted(parts) == sorted(keys)
    counts = {p: list(parts.values()).count(p) for p in ("train", "val", "test")}
    assert counts == {"train": 70, "val": 15, "test": 15}


def test_a_floor_crop_touches_no_box():
    import random

    boxes = [(0, 100, 1280, 150)]  # a band across the frame, above most of the floor
    x1, y1, x2, y2 = tool.free_crop(1280, 720, boxes, random.Random(0))
    assert y1 > 150 + 20
    assert tool.free_crop(1280, 720, [(0, 0, 1280, 720)], random.Random(0)) is None


def test_scoring_counts_found_objects_false_positives_and_false_alarms(tmp_path):
    lab = tmp_path / "labels" / "test"
    lab.mkdir(parents=True)
    (lab / "waste_a.txt").write_text("1 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.1 0.1\n")
    img = str(tmp_path / "images" / "test" / "waste_a.jpg")
    neg = str(tmp_path / "neg" / "test" / "sanpo_b.jpg")
    preds = {
        img: {
            "size": [100, 100],
            "dets": [["litter", 0.9, 40, 40, 60, 60], ["litter", 0.6, 80, 80, 90, 90]],
        },
        neg: {"size": [100, 100], "dets": [["litter", 0.4, 1, 1, 5, 5]]},
    }
    res = tool.score(preds, None, [0.3, 0.5], 0.3)
    low, high = res["classes"]["litter"]
    assert (low["recall"], low["precision"], low["fp_per_image"]) == (0.5, 0.5, 1.0)
    assert low["sanpo_alarms_per_image"] == 1.0 and high["sanpo_alarms_per_image"] == 0.0
    assert res["images"] == {"litter": 1, "sanpo": 1}
    json.dumps(res)


def test_the_yoloe_names_count_as_the_classes_they_stand_for():
    assert tool.hazard_of("plastic bag", False) == "litter"
    assert tool.hazard_of("cable", False) == "cable"
    assert tool.hazard_of("person", False) is None
    assert tool.hazard_of("litter", True) == "litter"
