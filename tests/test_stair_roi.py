"""stair_roi: only stairs on the ground ahead within reach count (Gazebo, campus5, 5 Dec: a plain
corridor's far end, walls and ceiling marked as stairs in the top third of SAHARA's front camera
frame, 1.3 to 3 percent of it, and the core slowed for "Possible step ahead" all along it)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_perception"))

from mana_perception import stair_roi  # noqa: E402

# SAHARA's front camera (config/sahara_mounts.yaml camera_link): 1.25 m up, 0.3 rad down, 640x480,
# 1.2 rad wide
CAM = (1.25, 0.3, 1.2, 640, 480)


def test_the_floor_5_m_ahead_is_seen_near_the_middle_and_the_whole_frame_without_a_reach():
    row = stair_roi.first_row(*CAM, 5.0)
    assert 200 < row < 225
    assert stair_roi.first_row(*CAM, 0.0) == 0
    assert stair_roi.first_row(*CAM, 1.0) > stair_roi.first_row(*CAM, 3.0)


def test_stairs_in_the_top_of_the_corridor_picture_are_not_counted():
    mask = np.zeros((256, 256), bool)
    mask[0:80, 0:45] = True  # where the segmenter put them (probe frame, x 12.5 on floor 0)
    assert mask.mean() > 0.02  # the phone's rule: stairs
    first = stair_roi.first_row(*CAM, 5.0) * 256 // 480
    assert stair_roi.ground_share(mask, first) < 0.02


def test_a_flight_ahead_on_the_ground_still_counts():
    mask = np.zeros((256, 256), bool)
    mask[130:256, 60:200] = True  # the first steps of a flight from 1.35 m on, on the floor
    first = stair_roi.first_row(*CAM, 5.0) * 256 // 480
    assert stair_roi.ground_share(mask, first) > 0.2
