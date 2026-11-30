"""The counting and scoring of tools/eval_temporal_drops.py, without any depth model."""

import numpy as np

from tools import eval_temporal_drops as ev
from tools.score_walks import Mark


def test_events_merge_flagged_frames_close_together():
    times = [0, 0.2, 0.4, 0.6, 3.0, 3.2]
    flags = [True, False, True, False, True, True]
    assert ev.events(times, flags) == [(0, 0.4), (3.0, 3.2)]


def test_score_counts_recall_and_false_events_per_minute():
    marks = [Mark("w", "drop", 10, 12), Mark("w", "stairs_down", 40, 44)]
    evs = [(9, 9.5), (20, 21), (30, 31)]  # the first is within 3 s before the first mark
    r = ev.score(evs, marks, minutes=2.0)
    assert (r["caught"], r["recall"], r["false_events"], r["false_per_min"]) == (1, 0.5, 2, 1.0)


def test_score_without_marks_gives_only_the_rate():
    assert ev.score([(1, 2)], None, minutes=0.5) == {"events": 1, "per_min": 2.0}


def test_frames_of_a_folder_are_in_name_order(tmp_path):
    for n in ("b.jpg", "a.jpg", "notes.txt"):
        (tmp_path / n).write_bytes(n.encode())
    frames = ev.frames_of(tmp_path, 0.5, 20.0, None)
    assert [(t, j) for t, j, _ in frames] == [(0.0, b"a.jpg"), (0.5, b"b.jpg")]


def test_drop_flags_runs_the_demos_reader_on_a_flat_floor():
    # a plain slope is level floor: no frame is a drop, and the confirmer has nothing to confirm
    from demo import temporal_depth as td

    rows, cols = 48, 64
    depth = np.tile(np.linspace(8.0, 0.9, rows)[:, None], (1, cols)).astype(np.float32)
    frames = [(i * 0.2, b"", 0.4) for i in range(8)]
    flags, confirmed = ev.drop_flags([depth] * 8, frames, "t", td.DropConfirmer())
    assert not any(flags) and not any(confirmed)
