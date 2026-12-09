"""The stair-lines model's rule (mana_perception.stair_lines): stairs when at least 3 roughly
parallel step edges at a regular spacing are seen; and the 3D camera's depth moved into the colour
camera's view."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import stair_lines as sl  # noqa: E402

needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="no torch")
S = sl.SIZE


def edge_map(rows, slope=0.0, x0=0.2, x1=0.8, width=3):
    """An edge-probability map with one straight edge per row given (where it crosses the
    middle)."""
    prob = np.zeros((S, S), np.float32)
    for r in rows:
        for x in range(int(x0 * S), int(x1 * S)):
            y = int(round(r + slope * (x - S / 2)))
            prob[max(0, y - width // 2) : y + width // 2 + 1, x] = 0.9
    return prob


FLIGHT = [300, 250, 210, 178, 152]  # nearest first, the gaps shrinking with distance


def test_a_flight_of_parallel_edges_at_a_regular_spacing_is_found():
    edges = sl.lines(edge_map(FLIGHT))
    assert [round(e[0]) for e in edges] == FLIGHT
    assert sl.flight(edges) == 5


@pytest.mark.parametrize("slope", [-0.4, 0.25])
def test_a_flight_seen_at_an_angle_is_found(slope):
    assert sl.flight(sl.lines(edge_map(FLIGHT, slope=slope))) == 5


def test_one_edge_is_a_curb_not_a_flight():
    assert sl.flight(sl.lines(edge_map([250]))) == 1


def test_edges_at_irregular_spacings_are_not_one_flight():
    # gaps 20 then 150: a step and a far-off line, not a flight
    assert sl.flight(sl.lines(edge_map([300, 280, 130]))) == 2


def test_short_edges_are_not_step_edges():
    assert sl.lines(edge_map(FLIGHT, x0=0.45, x1=0.55)) == []


def test_no_edges_no_lines():
    assert sl.lines(np.zeros((S, S), np.float32)) == []


def test_the_depth_plane_reads_any_unit_alike_and_keeps_holes_at_0():
    metres = np.linspace(0.5, 5.0, 400, dtype=np.float32).reshape(20, 20)
    metres[0, :5] = np.nan
    mm = metres * 1000
    a, b = sl.depth_plane(metres), sl.depth_plane(mm)
    assert np.allclose(a, b) and (a[0, :5] == 0).all() and 0 < a[1:].min() and a.max() <= 1


def floor_depth(rows, cols, hfov, height, pitch):
    """Depth along the optical axis of a level floor, for a camera height m up, pitched down."""
    f = (cols / 2) / math.tan(hfov / 2)
    v = np.arange(rows, dtype=np.float64)[:, None] - (rows - 1) / 2
    down = pitch + np.arctan(v / f)  # each row's angle below the horizontal
    with np.errstate(divide="ignore"):
        ray = np.where(down > 0.01, height / np.sin(down), 0.0)  # along the row's ray
    return np.repeat(ray * np.cos(np.arctan(v / f)), cols, axis=1).astype(np.float32)


def test_the_3d_cameras_floor_lands_on_the_colour_cameras_floor():
    """The chair's mounts: colour 1.25 m, 0.3 rad; 3D camera 1.20 m, 0.6 rad, both 1.2 rad wide."""
    dep = floor_depth(240, 320, 1.2, 1.20, 0.6)
    got = sl.reproject(dep, 1.2, 1.20, 0.6, (240, 320), 1.2, 1.25, 0.3)
    want = floor_depth(240, 320, 1.2, 1.25, 0.3)
    seen = got > 0
    assert seen[-1].all() and not seen[0].any()  # the 3D camera looks lower
    middle = seen & (want > 0) & (want < 5.0)
    assert middle.sum() > 0.4 * got.size
    assert (np.abs(got[middle] - want[middle]) / want[middle]).max() < 0.03  # rounding


@needs_torch
@pytest.mark.parametrize("rows, label", [(FLIGHT, "stairs"), ([250], "level")])
def test_the_model_says_stairs_for_a_flight_and_level_for_one_edge(rows, label):
    import torch

    class Edges(torch.nn.Module):
        """Stands in for the network: the same edge map whatever the frame."""

        def __init__(self):
            super().__init__()
            p = np.clip(edge_map(rows), 1e-4, 1 - 1e-4)
            self.logit = torch.from_numpy(np.log(p / (1 - p)))[None, None]
            self.net = torch.nn.Module()
            self.net.backbone = {"0": [torch.nn.Conv2d(4, 1, 1)]}

        def forward(self, x):
            assert x.shape == (1, 4, S, S)
            return self.logit

    said, p = sl.StairLineModel(Edges()).classify(np.zeros((480, 640, 3), np.uint8))
    assert said == label and 0.5 < p <= 1.0


@needs_torch
def test_weights_that_cannot_be_loaded_give_no_model_and_say_why(tmp_path):
    said = []
    assert sl.StairLineModel.load(str(tmp_path / "missing.pt"), log=said.append) is None
    assert said and "missing.pt" in said[0]
