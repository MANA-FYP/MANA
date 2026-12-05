"""The part of a camera frame where the stairs classifier's "stairs" count: the ground ahead
within reach, below where the floor max_m away is seen. Stair pixels above it (the walls, the
ceiling and the far end of a corridor) are no stairs the device will meet: in Gazebo (campus5,
ground-floor corridor, 5 Dec) the segmenter marked 1.3 to 3 percent of the picture as stairs in
the top third of a frame of plain corridor, and the core slowed for "Possible step ahead" all
along it. Pure Python and numpy."""

from __future__ import annotations

import math

import numpy as np


def first_row(
    height_m: float, pitch_rad: float, hfov_rad: float, width: int, rows: int, max_m: float
) -> int:
    """The image row (0 at the top) at which the floor max_m ahead is seen, for a camera
    height_m above it, tilted pitch_rad down (square pixels); 0 when max_m is 0 (the whole
    frame)."""
    if max_m <= 0.0:
        return 0
    f = (width / 2.0) / math.tan(hfov_rad / 2.0)
    below_axis = math.atan2(height_m, max_m) - pitch_rad
    row = (rows - 1) / 2.0 + f * math.tan(below_axis)
    return int(min(max(row, 0.0), rows))


def ground_share(mask: np.ndarray, first: int) -> float:
    """The share of the picture's pixels that are stairs from row first down."""
    return float(mask[first:].sum()) / float(mask.size)
