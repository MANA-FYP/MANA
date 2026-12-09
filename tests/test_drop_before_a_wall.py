"""A drop across the path with a wall standing on the lower floor just past it (#441).

The edge hides the lower floor between it and the wall: a ray over an edge 1.6 m out meets a floor
1 m lower only 3.2 m out, so a wall 1.9 m out stops it first, 0.19 m below our floor. main read the
ground as level (FLAT, seen to the edge) for drops 1.6 to 2.2 m out, and ended each corridor at the
wall, past the edge. The ground not seen is a drop, and the corridors end at the edge.

The scenes are drawn two ways. drop_and_wall draws the wall as part of the ground
(synthetic.render), so the rays over the edge meet its face below our floor, as they would.
issue_scene is #441's repro: boxes on a level floor laid over the drop, where those rays pass under
the wall to the lower floor behind it, so the wall's face is seen only from our floor's height up.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import depth as dp  # noqa: E402
from mana_perception import structure as st  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

CHAIR = st.Settings(body_m=0.75, device_width_m=0.8)  # as world.launch.py sets the node
W = 3.0  # half the width of a wall across the path


def drop_and_wall(at, wall=None):
    """The floor 1 m lower from at on, and a wall 0.3 m thick and 2 m tall standing on the lower
    floor from wall on, across the path."""

    def ground(a):
        h = np.where(a >= at, -1.0, 0.0)
        return h if wall is None else np.where((a >= wall) & (a < wall + 0.3), 1.0, h)

    return syn.render(ground)


def issue_scene(at, wall):
    drop = syn.render(lambda a: np.where(a >= at, -1.0, 0.0))
    image = syn.render_boxes([(wall, wall + 0.3, -W, W, -1.0, 1.0)])
    return np.where(image < syn.render_boxes([]) - 1e-6, np.minimum(image, drop), drop)


def frames(image, seeds=3):
    """The image clean and with stereo depth noise (as tests/test_structure.py)."""
    rng = np.random.default_rng(5)
    out = [image]
    for _ in range(seeds):
        seen = np.where(np.isfinite(image), image, 0.0)
        noisy = image * (1.0 + rng.normal(0.0, 1.0, image.shape) * 0.005 * seen)
        noisy[rng.random(image.shape) < 0.1] = np.nan
        out.append(noisy)
    return out


def assert_drop_at(image, at):
    r = dp.read_ground(image, syn.CAMERA)
    assert r.ground == dp.DROP and r.distance_m == pytest.approx(at, abs=0.05), r
    # its depth is not seen: never a step small enough for the core to take as stairs down
    assert math.isnan(r.step_height_m), r


def assert_way_ends_at(image, at):
    w = st.lanes(image, syn.CAMERA, CHAIR)
    for end in (w.left_m, w.ahead_m, w.right_m):
        assert at - 0.1 <= end <= at, w


ISSUE = [(1.2, 1.5), (1.2, 1.8), (1.2, 2.4), (1.6, 1.9), (1.6, 2.2), (1.6, 2.8), (2.2, 2.5)]
ISSUE.append((2.2, 2.8))


@pytest.mark.parametrize("at, wall", ISSUE)
def test_the_issue_s_scenes_read_a_drop_at_the_edge(at, wall):
    """#441's table: main read 1.6 and 2.2 m FLAT with the corridors open to the wall (1.9 to
    2.8 m), and 1.2 m STAIRS_DOWN or DROP of 0.20 to 0.22 m."""
    image = issue_scene(at, wall)
    assert_drop_at(image, at)
    assert_way_ends_at(image, at)


@pytest.mark.parametrize("at, wall", ISSUE)
def test_a_wall_seen_below_the_floor_past_an_edge_is_a_drop_at_the_edge(at, wall):
    """The same scenes with the wall's face below our floor seen. main read these FLAT, RAMP at
    0.97 or 1.37 m, CURB or STAIRS_UP, the corridors open to the wall."""
    for image in frames(drop_and_wall(at, wall)):
        assert_drop_at(image, at)
        assert_way_ends_at(image, at)


@pytest.mark.parametrize("at", [1.2, 1.6])
@pytest.mark.parametrize("gap", [0.1, 0.15, 0.2])
def test_a_wall_just_past_the_edge_still_leaves_a_drop(at, gap):
    """However short the ground not seen: the wall's face reaches below our floor, so it stands on
    a lower floor. main read a wall 0.1 to 0.2 m past the edge as FLAT, CURB or STAIRS_UP."""
    for image in frames(drop_and_wall(at, at + gap)):
        assert_drop_at(image, at)
        assert_way_ends_at(image, at)


def test_far_off_a_wall_just_past_the_edge_still_leaves_a_drop():
    """2.2 m out, a wall 0.2 m past the edge stands only 9 cm below our floor where the rays meet
    it: the ground still reads a drop at the edge. The corridors' points are too noisy there to
    tell it from a wall on our floor (they end at the wall); the ground reading stops the device."""
    for image in frames(drop_and_wall(2.2, 2.4)):
        assert_drop_at(image, 2.2)


@pytest.mark.parametrize("at", [1.2, 1.6, 2.2])
def test_a_drop_with_nothing_past_it_is_as_before(at):
    for image in frames(drop_and_wall(at)):
        r = dp.read_ground(image, syn.CAMERA)
        assert r.ground == dp.DROP and r.distance_m == pytest.approx(at, abs=0.05), r
        w = st.lanes(image, syn.CAMERA, CHAIR)
        assert w.ahead_m != math.inf, w  # not seen (NaN), or blocked where the lower floor is


@pytest.mark.parametrize(
    "at, lower", [(1.0, -0.3), (1.0, -1.0), (1.2, -0.3), (1.2, -1.0), (1.6, -0.3), (2.2, -0.3)]
)
def test_a_drop_with_nothing_past_it_ends_each_corridor_at_its_edge(at, lower):
    """The edge hides the lower floor just past it, so that floor comes into view further on: the
    corridors ended there, open past the edge (an edge at 1.2 m, 1 m deep: 2.43 m; at 2.2 m and
    0.3 m deep: 2.93 m). They end where the level floor seen before it does. (Deeper and further,
    the lower floor is out of reach: the corridors are not seen, NaN, as before.)"""

    def ground(a):
        return np.where(a >= at, lower, 0.0)

    for image in frames(syn.render(ground)):
        w = st.lanes(image, syn.CAMERA, CHAIR)
        for end in (w.left_m, w.ahead_m, w.right_m):
            assert at - 0.1 <= end <= at, (at, lower, w)


LEVEL = {  # name: (boxes, left, ahead, right): a wall or a doorway on our floor
    "wall 1.5 m": ([(1.5, 1.6, -W, W, 0.0, 2.5)], 1.5, 1.5, 1.5),
    "wall 1.9 m": ([(1.9, 2.0, -W, W, 0.0, 2.5)], 1.9, 1.9, 1.9),
    "wall 2.5 m": ([(2.5, 2.6, -W, W, 0.0, 2.5)], 2.5, 2.5, 2.5),
    "wall 3.0 m": ([(3.0, 3.1, -W, W, 0.0, 2.5)], 3.0, 3.0, 3.0),
    "doorway 1.2 m": (
        [(1.5, 1.6, -W, -0.6, 0.0, 2.5), (1.5, 1.6, 0.6, W, 0.0, 2.5)],
        1.5,
        math.inf,
        1.5,
    ),
    "doorway 1.2 m, a wall 2.6 m": (
        [(1.5, 1.6, -W, -0.6, 0.0, 2.5), (1.5, 1.6, 0.6, W, 0.0, 2.5)]
        + [(2.6, 2.7, -W, W, 0.0, 2.5)],
        1.5,
        2.6,
        1.5,
    ),
    "door 0.6 m": ([(1.5, 1.6, -W, -0.3, 0.0, 2.5), (1.5, 1.6, 0.3, W, 0.0, 2.5)], 1.5, 1.5, 1.5),
}


@pytest.mark.parametrize("name", LEVEL)
def test_a_wall_or_a_doorway_on_our_floor_reads_as_before(name):
    """Level floor is seen up to the foot of anything standing on it: nothing changes."""
    boxes, *ends = LEVEL[name]
    for image in frames(syn.render_boxes(boxes)):
        assert dp.read_ground(image, syn.CAMERA).ground == dp.FLAT, name
        w = st.lanes(image, syn.CAMERA, CHAIR)
        for got, want in zip((w.left_m, w.ahead_m, w.right_m), ends, strict=True):
            assert got == pytest.approx(want, abs=0.05), (name, w)
