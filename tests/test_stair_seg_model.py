"""The stairs segmentation models as the chair's camera runs them (mana_perception.stair_seg), with
the phone demo's rule: "stairs" when at least 2 percent of the picture is stairs."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="no torch")


@needs_torch
@pytest.mark.parametrize("bias, label", [(10.0, "stairs"), (-10.0, "level")])
def test_a_frame_is_stairs_when_enough_of_it_is(tmp_path, bias, label):
    import torch
    from mana_perception.stair_seg import StairSegModel, UNet

    model = UNet(3)
    with torch.no_grad():
        model.out.weight.zero_()
        model.out.bias.fill_(bias)  # every pixel stairs, or none
    path = tmp_path / "m.pt"
    torch.save(model.state_dict(), path)
    seg = StairSegModel.load(str(path))
    said, p = seg.classify(np.zeros((120, 160, 3), np.uint8))
    assert said == label and 0.9 < p <= 1.0


@needs_torch
def test_weights_that_cannot_be_loaded_give_no_model_and_say_why(tmp_path):
    from mana_perception.stair_seg import StairSegModel

    said = []
    assert StairSegModel.load(str(tmp_path / "missing.pt"), log=said.append) is None
    assert said and "missing.pt" in said[0]


@needs_torch
def test_the_training_tool_and_the_demo_use_the_same_models():
    from mana_perception import stair_seg
    from tools import train_stair_seg

    assert train_stair_seg.UNet is stair_seg.UNet
    assert train_stair_seg.Pretrained is stair_seg.Pretrained


needs_torchvision = pytest.mark.skipif(
    importlib.util.find_spec("torchvision") is None, reason="no torchvision"
)


@needs_torch
@needs_torchvision
@pytest.mark.parametrize("bias, label", [(10.0, "stairs"), (-10.0, "level")])
def test_pretrained_weights_are_loaded_and_read_as_the_unet_ones(tmp_path, bias, label):
    """The LR-ASPP weights (--arch pretrained, as rgb_mend_s1.pt, the game's stairs weights) load
    from their net.* keys and are read with the same rule."""
    import torch
    from mana_perception.stair_seg import Pretrained, StairSegModel

    model = Pretrained(pretrained=False)
    with torch.no_grad():
        for head in (model.net.classifier.low_classifier, model.net.classifier.high_classifier):
            head.weight.zero_()
            head.bias.fill_(bias / 2)  # the two heads are added: every pixel stairs, or none
    path = tmp_path / "p.pt"
    torch.save(model.state_dict(), path)
    seg = StairSegModel.load(str(path))
    assert isinstance(seg.models[0], Pretrained)
    said, p = seg.classify(np.zeros((120, 160, 3), np.uint8))
    assert said == label and 0.9 < p <= 1.0


GAME = ROOT / "tests" / "fixtures" / "stairs_game"
WEIGHTS = os.environ.get("MANA_STAIRS_WEIGHTS", "")


@needs_torch
@pytest.mark.skipif(not WEIGHTS, reason="set MANA_STAIRS_WEIGHTS to the stairs weights")
@pytest.mark.parametrize(
    "frame, label",
    [
        ("flight_a_front.jpg", "stairs"),  # floor 2's landing, 1.05 m from flight A, lamps on
        ("flight_b_front.jpg", "stairs"),  # the half landing, 0.98 m from flight B, lamps on
        ("landing_wall_rear.jpg", "level"),  # the rear camera there: the stairwell's wall
    ],
)
def test_the_stairs_weights_read_the_game_stairwell(frame, label):
    """Frames from the game (campus5, SAHARA's cameras, 9 Dec). stairs_plain.pt read flight B
    from the half landing as level, so MANA stopped for a step and never turned round."""
    from mana_perception.stair_seg import StairSegModel
    from PIL import Image

    seg = StairSegModel.load(WEIGHTS)
    assert seg is not None
    rgb = np.asarray(Image.open(GAME / frame).convert("RGB"))
    assert seg.classify(rgb)[0] == label
