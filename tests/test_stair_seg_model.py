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
    """The LR-ASPP weights (--arch pretrained, as rgb_mend_s2.pt, one of the game's two stairs
    weights) load from their net.* keys and are read with the same rule."""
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


def fixed(rows: int):
    """A 'segmenter' that marks the top rows of the picture as stairs, whatever it is shown."""
    import torch

    class Fixed(torch.nn.Module):
        def forward(self, x):
            out = torch.full((1, 1, x.shape[2], x.shape[3]), -10.0)
            out[:, :, :rows] = 10.0
            return out

    return Fixed()


@needs_torch
@pytest.mark.parametrize(
    "rows, share, label", [(13, 0.02, "stairs"), (13, 0.10, "level"), (26, 0.10, "stairs")]
)
def test_a_model_with_a_share_of_its_own_is_held_to_it(rows, share, label):
    """13 of 256 rows is 5 % of the picture: stairs against 2 %, level against 10 %."""
    from mana_perception.stair_seg import StairSegModel

    seg = StairSegModel([fixed(rows)], shares=[share])
    assert seg.classify(np.zeros((120, 160, 3), np.uint8))[0] == label


@needs_torch
def test_with_shares_of_their_own_any_one_model_makes_the_frame_stairs():
    from mana_perception.stair_seg import StairSegModel

    img = np.zeros((120, 160, 3), np.uint8)
    # stairs_plain at 2 % OR rgb_mend_s2 at 10 %: the first sees 5 %, the second 5 %
    assert StairSegModel([fixed(13), fixed(13)], shares=[0.02, 0.10]).classify(img)[0] == "stairs"
    assert StairSegModel([fixed(13), fixed(13)], shares=[0.10, 0.10]).classify(img)[0] == "level"
    assert StairSegModel([fixed(0), fixed(26)], shares=[0.02, 0.10]).classify(img)[0] == "stairs"


@needs_torch
def test_shares_are_read_from_the_path_and_left_out_without_them(tmp_path):
    import torch
    from mana_perception.stair_seg import MIN_SHARE, StairSegModel, UNet

    path = tmp_path / "u.pt"
    torch.save(UNet(3).state_dict(), path)
    assert StairSegModel.load(f"{path}@0.02,{path}@0.1").shares == [0.02, 0.1]
    assert StairSegModel.load(f"{path},{path}@0.1").shares == [MIN_SHARE, 0.1]
    assert StairSegModel.load(f"{path},{path}").shares is None  # one mask, as before
