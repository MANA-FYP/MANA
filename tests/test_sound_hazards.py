"""tools/sound_hazards.py (#47): scoring sirens and horns, without the models."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import sound_hazards as sh  # noqa: E402


def test_a_clip_scores_its_loudest_frame_of_any_of_the_classes():
    frames = np.zeros((3, 527))
    frames[1, 396] = 0.7  # a siren in the second frame
    frames[2, 324] = 0.9  # an ambulance's siren in the third
    frames[0, 0] = 1.0  # speech: not a siren
    assert sh.clip_score(frames, sh.SIRENS["efficientat"]) == pytest.approx(0.9)
    assert sh.clip_score(frames[0], sh.SIRENS["efficientat"]) == 0.0  # one row (EfficientAT)


def test_yamnets_classes_are_audiosets_six_lower():
    for table in (sh.SIRENS, sh.HORNS):
        assert [i - 6 for i in table["efficientat"]] == list(table["yamnet"])


def test_precision_recall_and_their_counts():
    scores = [0.9, 0.8, 0.6, 0.4, 0.2]
    labels = [True, False, True, True, False]
    assert sh.counts(scores, labels, 0.5) == (2, 1, 1)
    p, r, f1 = sh.precision_recall(scores, labels, 0.5)
    assert (p, r) == (pytest.approx(2 / 3), pytest.approx(2 / 3)) and f1 == pytest.approx(2 / 3)
    assert sh.precision_recall(scores, [False] * 5, 0.95) == (0.0, 0.0, 0.0)


def test_the_threshold_is_the_one_with_the_best_f1():
    scores = [0.9, 0.8, 0.6, 0.4, 0.2]
    labels = [True, False, True, True, False]
    assert sh.best_threshold(scores, labels) == pytest.approx(0.4)  # all 3 found, 1 wrong: F1 0.86


def test_average_precision():
    assert sh.average_precision([0.9, 0.8, 0.1], [True, True, False]) == pytest.approx(1.0)
    # positives at ranks 1 and 3: (1/1 + 2/3) / 2
    assert sh.average_precision([0.9, 0.8, 0.7], [True, False, True]) == pytest.approx(5 / 6)
    assert sh.average_precision([0.5], [False]) == 0.0


def test_efficientat_gets_ten_seconds_short_clips_padded_with_silence():
    short = np.ones(16000, dtype=np.float32)
    padded = sh.ten_seconds(short, 32000)
    assert padded.size == 320000 and padded[:16000].all() and not padded[16000:].any()
    long = np.ones(400000, dtype=np.float32)
    assert sh.ten_seconds(long, 32000) is long


def test_the_rule_counts_false_triggers_on_other_sounds_and_the_hazards_it_catches():
    rows = [
        dict(clip="a", fold="6", **{"class": "siren"}, siren="0.9", horn="0.0"),
        dict(clip="b", fold="6", **{"class": "siren"}, siren="0.1", horn="0.0"),  # missed
        dict(clip="c", fold="7", **{"class": "car_horn"}, siren="0.0", horn="0.2"),
        dict(clip="d", fold="7", **{"class": "dog_bark"}, siren="0.3", horn="0.0"),  # false
        dict(clip="e", fold="8", **{"class": "dog_bark"}, siren="0.0", horn="0.0"),
        dict(clip="f", fold="8", **{"class": "drilling"}, siren="0.0", horn="0.09"),  # false
    ]
    t = sh.rule_triggers(rows, {"siren": 0.22, "horn": 0.08})
    assert (t["negatives"], t["false"], t["positives"], t["caught"]) == (3, 2, 3, 2)
    assert t["by_class"] == {"dog_bark": [2, 1], "drilling": [1, 1]}
    assert sh.rule_triggers(rows, {"siren": 0.5, "horn": 0.5})["false"] == 0


def test_the_wilson_interval_holds_the_rate_and_is_wide_for_few_clips():
    lo, hi = sh.wilson(49, 3573)
    assert lo < 49 / 3573 < hi and hi - lo < 0.01
    assert sh.wilson(0, 0) == (0.0, 0.0)
