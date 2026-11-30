"""tools/finetune_depth_glossy.py and tools/eval_depth_glossy.py: the augmentation, the pseudo-label
masking and the NLL loss, on tiny tensors (CPU)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "src" / "mana_perception")]

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)


def ft():
    import finetune_depth_glossy as m

    return m


def test_training_frames_and_false_drop_folder_must_be_different_walks(tmp_path):
    m = ft()
    for d in ("train/walk_a", "eval/walk_b", "eval/walk_a"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "session.jsonl").write_text("")
    with pytest.raises(SystemExit):
        m.check_disjoint(tmp_path / "train", tmp_path / "train")
    with pytest.raises(SystemExit):
        m.check_disjoint(tmp_path / "train", tmp_path / "eval")  # walk_a in both
    (tmp_path / "eval" / "walk_a" / "session.jsonl").unlink()
    m.check_disjoint(tmp_path / "train", tmp_path / "eval")


def test_the_licence_note_names_the_non_commercial_sources():
    assert "NON-COMMERCIAL" in ft().LICENSE_NOTE and "Booster" in ft().LICENSE_NOTE


@needs_torch
def test_tone_map_keeps_range_shape_and_brightness_order():
    import torch

    img = torch.rand(4, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    out = ft().random_tone_map(img, torch.Generator().manual_seed(1))
    assert out.shape == img.shape
    assert out.min() >= 0 and out.max() <= 1
    for i in range(4):  # a brighter pixel never comes out darker
        a, b = img[i].flatten(), out[i].flatten()
        order = a.argsort()
        assert (b[order][1:] - b[order][:-1] >= -1e-6).all()


@needs_torch
def test_tone_map_is_repeatable_with_a_seed_and_varies_between_pictures():
    import torch

    img = torch.full((6, 3, 4, 4), 0.5)
    a = ft().random_tone_map(img, torch.Generator().manual_seed(3))
    b = ft().random_tone_map(img, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)
    assert a.flatten(1).mean(1).unique().numel() > 1


@needs_torch
def test_pseudo_target_takes_inpainted_depth_inside_glass_and_own_depth_outside():
    import torch

    orig = torch.full((1, 2, 2), 1.0)
    inp = torch.full((1, 2, 2), 3.0)
    glass = torch.tensor([[[True, False], [False, False]]])
    target, w = ft().pseudo_target(orig, inp, glass, w_glass=1.0, w_rest=0.2)
    assert target[0, 0, 0] == 3.0 and target[0, 0, 1] == 1.0
    assert w[0, 0, 0] == 1.0 and w[0, 1, 1] == pytest.approx(0.2)


@needs_torch
def test_pseudo_target_ignores_glass_pixels_whose_inpainted_depth_is_unusable():
    import torch

    orig = torch.ones(1, 1, 3)
    inp = torch.tensor([[[float("nan"), 0.0, 2.0]]])
    glass = torch.ones(1, 1, 3, dtype=torch.bool)
    target, w = ft().pseudo_target(orig, inp, glass)
    assert w[0, 0, 0] == 0 and w[0, 0, 1] == 0 and w[0, 0, 2] > 0
    assert target[0, 0, 2] == 2.0


@needs_torch
def test_nll_is_lowest_where_the_variance_matches_the_error():
    import math

    import torch

    pred = torch.full((1, 4, 4), math.e)  # log-depth 1
    target = torch.ones(1, 4, 4)  # log-depth 0: error 1
    w = torch.ones(1, 4, 4)
    loss = lambda s: ft().nll_loss(pred, target, torch.full((1, 4, 4), s), w).item()  # noqa: E731
    assert loss(0.0) < loss(-2.0) and loss(0.0) < loss(2.0)  # the minimum is at s = log(e^2) = 0
    assert loss(0.0) == pytest.approx(0.5)


@needs_torch
def test_nll_and_depth_loss_are_zero_with_no_weight_and_nll_has_a_gradient():
    import torch

    pred = torch.full((1, 2, 2), 2.0, requires_grad=True)
    target = torch.ones(1, 2, 2)
    zero = torch.zeros(1, 2, 2)
    assert ft().depth_loss(pred, target, zero).item() == 0
    s = torch.zeros(1, 2, 2, requires_grad=True)
    ft().nll_loss(pred, target, s, torch.ones(1, 2, 2)).backward()
    assert pred.grad is not None and s.grad is not None


@needs_torch
def test_logvar_head_starts_at_zero_and_does_not_pass_gradient_into_the_depth():
    import torch

    head = ft().make_logvar_head()
    d = torch.rand(2, 8, 8, requires_grad=True)
    out = head(torch.rand(2, 3, 8, 8), d)
    assert out.shape == (2, 8, 8) and out.abs().max() == 0
    out.sum().backward()
    assert d.grad is None


def test_depth_scores_are_exact_for_a_perfect_and_a_scaled_prediction():
    import eval_depth_glossy as ev

    gt = np.full((20, 20), 2.0)
    s = ev.depth_scores(gt.copy(), gt)
    assert s["raw"]["absrel"] == 0 and s["raw"]["d1"] == 1
    s = ev.depth_scores(
        gt * 1.5, gt
    )  # 50 % too far: wrong raw, right once the median scale is removed
    assert s["raw"]["absrel"] == pytest.approx(0.5) and s["raw"]["d1"] == 0
    assert s["scaled"]["absrel"] == pytest.approx(0) and s["scaled"]["d1"] == 1


def test_depth_scores_skip_unlabelled_pixels_and_too_few():
    import eval_depth_glossy as ev

    gt = np.zeros((20, 20))
    assert ev.depth_scores(np.ones((20, 20)), gt) is None
    gt[:10] = 2.0
    pred = np.where(gt > 0, 2.0, 99.0)  # the unlabelled half is wrong but not counted
    assert ev.depth_scores(pred, gt)["raw"]["absrel"] == 0
