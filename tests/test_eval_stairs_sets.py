"""tools/eval_stairs_sets.py: which rendered frames are flight frames and at what distance, and how
a count is written. The classifier itself needs torch and the weights, so it is not run here."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import eval_stairs_sets as ev  # noqa: E402


def test_flight_frames_are_told_by_name_with_or_without_a_prefix():
    assert ev.flight_of("fA_L1_1.05_+0.0") == ("fA", 1.05)
    assert ev.flight_of("h_fB_L0_0.95_-0.2") == ("fB", 0.95)
    assert ev.flight_of("hr_fB_L1_2.00_+0.2") == ("fB", 2.0)


def test_other_frames_are_not_flights():
    assert ev.flight_of("corridor_east_2_a") is None
    assert ev.flight_of("sw_stairs_top_4_2.5") is None
    assert ev.flight_of("rnd_012") is None


def test_a_count_reads_as_hits_over_frames_and_a_percentage():
    assert ev.cell([32, 366]) == "32/366 (9 %)"
    assert ev.cell([0, 0]) == "0/0 (0 %)"
