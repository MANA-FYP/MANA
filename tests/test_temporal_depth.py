"""The frame-to-frame check on the depth (demo/temporal_depth.py), with made-up depth maps."""

import numpy as np
import pytest

from demo import temporal_depth as td

ROWS, COLS = 40, 60
HOLE = (slice(24, 40), slice(24, 36))  # inside the path region


def floor(rng, scale=1.0):
    """A floor: farther up the picture, with 1 % noise; `scale` is the model's scale drift."""
    base = np.linspace(6.0, 0.8, ROWS)[:, None] * np.ones((1, COLS))
    return base * scale * (1 + 0.01 * rng.standard_normal(base.shape))


def with_drop(depth):
    out = depth.copy()
    out[HOLE] *= 3.0  # the floor falls away
    return out


def run(frames, flags, **kw):
    check = td.DropConfirmer(**kw)
    return [check.update(f, d) for f, d in zip(frames, flags, strict=True)]


def test_align_removes_a_scale_change():
    rng = np.random.default_rng(0)
    a = floor(rng)
    assert np.allclose(td.align(a * 1.7, a), a, rtol=1e-6)


def test_disagreement_is_low_for_a_still_scene_whatever_the_scale():
    rng = np.random.default_rng(1)
    maps = [floor(rng, s) for s in (1.0, 1.3, 0.9)]
    assert np.nanmedian(td.disagreement(maps)) < 0.05


def test_disagreement_needs_two_maps():
    with pytest.raises(ValueError):
        td.disagreement([np.ones((4, 4))])


def test_stable_drop_is_confirmed_after_need_frames():
    rng = np.random.default_rng(2)
    frames = [with_drop(floor(rng, 1 + 0.05 * i)) for i in range(6)]
    got = run(frames, [True] * 6, need=3)
    assert got == [False, False, True, True, True, True]


def test_flickering_glare_drop_is_not_confirmed():
    rng = np.random.default_rng(3)
    frames, flags = [], []
    for i in range(12):
        f = floor(rng)
        if i % 2 == 0:  # glare: a hole in one frame, gone in the next
            f = with_drop(f)
        frames.append(f)
        flags.append(i % 2 == 0)
    assert not any(run(frames, flags, need=3))


def test_glare_that_stays_called_a_drop_but_noisy_is_not_confirmed():
    rng = np.random.default_rng(4)
    frames = []
    for _ in range(8):  # called a drop every frame, but the region's depth jumps about
        f = floor(rng)
        f[HOLE] *= rng.uniform(1.5, 4.0, f[HOLE].shape)
        frames.append(f)
    assert not any(run(frames, [True] * 8, need=3))


def test_a_drop_that_appears_is_confirmed_after_need_frames():
    rng = np.random.default_rng(5)
    onset = 5
    frames = [floor(rng) if i < onset else with_drop(floor(rng)) for i in range(onset + 5)]
    flags = [i >= onset for i in range(len(frames))]
    got = run(frames, flags, need=3)
    assert not any(got[: onset + 2])  # the first two frames of it are not enough
    assert got[onset + 2] and all(got[onset + 2 :])


def test_no_drop_called_is_never_confirmed():
    rng = np.random.default_rng(6)
    frames = [floor(rng) for _ in range(6)]
    assert not any(run(frames, [False] * 6))


def test_a_change_of_picture_size_starts_over():
    rng = np.random.default_rng(7)
    check = td.DropConfirmer(need=2)
    big = with_drop(floor(rng))
    assert not check.update(big, True)
    assert not check.update(big[::2, ::2], True)  # a run of one in the new size
    assert check.update(big[::2, ::2], True)
