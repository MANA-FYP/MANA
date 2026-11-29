"""Frame-to-frame check on the depth, so a drop is believed only when it stays (pure numpy).

A glossy floor makes the depth model flicker: one frame shows a hole in the floor, the next does
not. A real drop stays. This keeps the last few depth maps, brings each to the scale of the one
before (the model's scale drifts between frames), and measures where they disagree. A drop is
`confirmed` when the reader called it a drop in each of the last `need` frames and, in those
frames, the depth in the region where it is read agrees with itself.

    check = DropConfirmer(need=3)
    confirmed = check.update(depth, reading.ground == DROP)   # once per frame, in order

Nothing here reads or writes the demo's decisions: a caller decides what to do with the flag.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

# the middle strip of the lower half: where the reader looks for the ground ahead
PATH_REGION = (0.5, 1.0, 0.35, 0.65)  # rows from, to, columns from, to (shares of the picture)


def valid(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > 0)


def align(depth: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """`depth` scaled so its median matches `ref`'s over the pixels both have (the median of the
    ratio, so a patch that really changed does not pull the scale). Unchanged when they share no
    pixel."""
    both = valid(depth) & valid(ref)
    if not both.any():
        return depth
    return depth * float(np.median(ref[both] / depth[both]))


def disagreement(maps: Sequence[np.ndarray]) -> np.ndarray:
    """Per pixel, the mean of |log(a / b)| over each pair of maps that follow one another, after
    aligning the later to the earlier. 0.1 is about 10 % apart. NaN where a pixel is missing in a
    pair. Needs two maps."""
    if len(maps) < 2:
        raise ValueError("disagreement needs at least two depth maps")
    total = np.zeros(maps[0].shape, dtype=np.float64)
    for before, after in zip(maps, maps[1:], strict=False):
        both = valid(before) & valid(after)
        moved = align(after, before)
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.abs(np.log(moved / before))
        total += np.where(both, diff, np.nan)
    return total / (len(maps) - 1)


def region_slice(shape: tuple[int, int], region=PATH_REGION) -> tuple[slice, slice]:
    rows, cols = shape
    r0, r1, c0, c1 = region
    return slice(int(rows * r0), max(int(rows * r1), 1)), slice(
        int(cols * c0), max(int(cols * c1), 1)
    )


class DropConfirmer:
    """A drop is confirmed when it has been called in `need` frames in a row and, over those
    frames, no more than `max_share` of the region's pixels moved by more than `tol` (as a log
    ratio). A flicker breaks the run; noise of the glare keeps the share high."""

    def __init__(self, need=3, tol=0.1, max_share=0.2, region=PATH_REGION):
        self.need, self.tol, self.max_share, self.region = need, tol, max_share, region
        self.maps: deque[np.ndarray] = deque(maxlen=need)
        self.run = 0  # frames in a row called a drop
        self.share = float("nan")  # of the region, last frame

    def update(self, depth: np.ndarray, drop: bool, region=None) -> bool:
        """Add one frame in order; True when the drop is confirmed now. `region` (rows from, to,
        columns from, to, as shares) overrides where the drop is read."""
        if self.maps and self.maps[-1].shape != depth.shape:
            self.maps.clear()
            self.run = 0
        self.maps.append(depth)
        self.run = self.run + 1 if drop else 0
        self.share = float("nan")
        if self.run < self.need or len(self.maps) < self.need or self.need < 2:
            return self.need < 2 and drop
        rows, cols = region_slice(depth.shape, region or self.region)
        diff = disagreement([m[rows, cols] for m in self.maps])
        seen = np.isfinite(diff)
        if not seen.any():
            return False
        self.share = float(np.mean(diff[seen] > self.tol))
        return self.share <= self.max_share
