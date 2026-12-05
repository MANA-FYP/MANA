"""A detection's distance from where its box meets the floor, on a camera whose mount is known
(mana_perception.detection.to_obstacles, ground)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_perception"))
from mana_perception import detection as det  # noqa: E402

W, H = 640, 480
FX = (W / 2) / math.tan(0.6)  # the SAHARA chair's front camera: 1.2 rad wide
CY = (H - 1) / 2
GROUND = (FX, CY, 0.95, 0.4)  # 0.95 m up, 0.4 rad down


def row_at(distance_m: float) -> float:
    """The image row where the floor this far ahead is seen."""
    ang = math.atan2(0.95, distance_m) - 0.4
    return CY + FX * math.tan(ang)


def test_a_person_beside_the_lane_cut_by_the_top_of_the_frame_is_not_in_the_path():
    """Gazebo, campus5, 5 Dec: a person walking in the corridor's other half, 2.5 m ahead and 1.1 m
    to the side, was cut by the top of the frame on the camera pitched 0.4 rad down; the box's
    width (0.4 m shoulders) gave 0.7 m and the person was "in the path": the chair stopped 9 times
    in 40 s with nothing in its lane."""
    y2 = row_at(2.5)
    x_side = W / 2 + FX * (1.1 - 0.2) / 2.5  # the person's nearer side, 0.9 m off the line
    box = det.Detection("person", 0.76, x_side, 0.0, x_side + 260.0, y2)
    old = det.to_obstacles([box], W, H, FX, 0.4, 1.2, 0.62)
    assert old and old[0].distance_m < 1.0  # what it did
    new = det.to_obstacles([box], W, H, FX, 0.4, 1.2, 0.62, GROUND)
    assert new == []  # 2.5 m ahead, beside the path
    ahead = det.Detection("person", 0.9, W / 2 - 40, 0.0, W / 2 + 220, y2)
    near = det.to_obstacles([ahead], W, H, FX, 0.4, 1.2, 0.62, GROUND)
    assert near and abs(near[0].distance_m - 2.5) < 0.05


def test_a_box_cut_by_the_bottom_of_the_frame_keeps_the_size_estimate():
    box = det.Detection("person", 0.9, 250, 10.0, 390, H - 1.0)
    with_ground = det.to_obstacles([box], W, H, FX, 0.4, 1.2, 0.62, GROUND)
    without = det.to_obstacles([box], W, H, FX, 0.4, 1.2, 0.62)
    assert [o.distance_m for o in with_ground] == [o.distance_m for o in without]


def test_a_person_behind_a_counter_reads_near_without_the_floor_and_far_with_it():
    """komail0's review of #371 (point 14): the simulated chair's camera (1.0 m up, 0.3 rad down),
    a person 1.5 m ahead behind a counter 0.8 m high 1.1 m ahead. Their box ends where the
    counter's top hides them, not at their feet: from the size the person is near (the core
    stops), from the box's bottom on the floor 5.5 m away (no stop). So detector_node uses the
    floor only with box_on_floor, off by default."""
    fy, cy, h, pitch = 500.0, 239.5, 1.0, 0.3

    def row(x, z):  # the image row of a point x ahead, z above the floor
        return cy + fy * math.tan(math.atan2(h - z, x) - pitch)

    hidden = 0.8 + (0.8 - h) / 1.1 * (1.5 - 1.1)  # the lowest part seen over the counter, 1.5 m on
    shoulders = fy * 0.45 / 1.5  # 0.45 m wide, in pixels
    top = max(0.0, row(1.5, 1.7))  # the head is above the frame: cut by its top
    box = det.Detection(
        "person", 0.9, 320 - shoulders / 2, top, 320 + shoulders / 2, row(1.5, hidden)
    )
    assert box.y2 < 470  # its bottom is in the picture: the counter, not the frame, cuts it
    sized = det.to_obstacles([box], 640, 480, fy, 0.4, 1.2, 0.7)
    assert sized and sized[0].distance_m < 2.0
    floor = det.to_obstacles([box], 640, 480, fy, 0.4, 1.2, 0.7, (fy, cy, h, pitch))
    assert floor and floor[0].distance_m > 4.0  # too far: the hidden feet


def test_the_detector_node_uses_the_floor_only_when_asked():
    import re

    root = Path(__file__).resolve().parents[1]
    node = (root / "src/mana_perception/mana_perception/detector_node.py").read_text()
    assert re.search(r'declare_parameter\("box_on_floor", False\)', node)
    assert re.search(r"if self\.box_on_floor else None", node)
