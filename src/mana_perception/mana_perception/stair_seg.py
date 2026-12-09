"""Stairs found pixel by pixel on a camera frame: the segmentation models of
tools/train_stair_seg.py (a small U-Net, or LR-ASPP on an ImageNet MobileNetV3), and the rule the
phone demo's StairSegmenter uses to call a frame "stairs" (demo/vision.py). Here so that the
chair's camera (classifier_node, segmenter parameter) can run the same models as the phone. Needs
torch, and torchvision for the pretrained model.
"""

from __future__ import annotations

import torch
import torch.nn as nn

SIZE = 256  # frames are resized to this square, as in training
MIN_SHARE = 0.02  # of the picture's pixels: fewer stair pixels is level ground (demo/vision.py)


def conv(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """A small U-Net that outputs one stair/not-stair logit per pixel."""

    def __init__(self, in_ch: int = 3):
        super().__init__()
        self.e1 = conv(in_ch, 32)
        self.e2 = conv(32, 64)
        self.e3 = conv(64, 128)
        self.b = conv(128, 256)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.d3 = conv(256, 128)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.d2 = conv(128, 64)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.d1 = conv(64, 32)
        self.out = nn.Conv2d(32, 1, 1)
        self.p = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.p(e1))
        e3 = self.e3(self.p(e2))
        b = self.b(self.p(e3))
        d = self.d3(torch.cat([self.u3(b), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.out(d)


class Pretrained(nn.Module):
    """torchvision's LR-ASPP on a MobileNetV3-Large backbone pretrained on ImageNet (BSD-3), with
    one stair logit per pixel: a backbone that has seen a million photos, against the U-Net's
    from-scratch features, for frames from walks it never saw. RGB only."""

    def __init__(self, pretrained: bool = True, in_ch: int = 3):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large

        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = lraspp_mobilenet_v3_large(weights_backbone=weights, num_classes=1)
        if in_ch == 4:  # RGB + depth: a fourth input plane whose weights start as the RGB mean
            old = self.net.backbone["0"][0]
            new = nn.Conv2d(
                4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False
            )
            with torch.no_grad():
                new.weight[:, :3] = old.weight
                new.weight[:, 3:] = old.weight.mean(1, keepdim=True)
            self.net.backbone["0"][0] = new
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x[:, :3] - self.mean) / self.std
        if x.shape[1] > 3:  # depth is 0..1 (metres / CLIP_M); bring it to about the colour scale
            z = torch.cat([z, (x[:, 3:] - 0.45) / 0.225], 1)
        return self.net(z)["out"]


class StairSegModel:
    """classify(rgb) -> ("stairs" or "level", probability), as ground_classifier.GroundModel
    says it, from one or more weights files: one mask, a pixel stairs when any model says so;
    or, with shares, the frame stairs when any one model marks its own share of it."""

    def __init__(self, models, min_share: float = MIN_SHARE, size: int = SIZE, shares=None):
        self.models, self.min_share, self.size = models, min_share, size
        # each model's own share of the picture that makes a frame stairs (load's path@share):
        # the frame is stairs when any one model marks that much of it. None: one mask, the most
        # any model gives each pixel, against min_share
        self.shares: list[float] | None = shares
        # (height_m, pitch_rad, hfov_rad, max_m) of the camera: only the ground within max_m
        # counts (stair_roi); None: the whole picture, as on the phone
        self.ground_roi: tuple[float, float, float, float] | None = None

    @classmethod
    def load(cls, path: str, log=None) -> StairSegModel | None:
        """path: one weights file, or several separated by commas, each with its own share as
        file@share if wanted (for example a.pt@0.02,b.pt@0.10). None if one cannot be loaded."""
        try:
            models, shares = [], []
            for one in path.split(","):
                one, _, share = one.strip().partition("@")
                shares.append(float(share) if share else None)
                state = torch.load(one, map_location="cpu")
                if any(k.startswith("net.") for k in state):  # --arch pretrained
                    model = Pretrained(pretrained=False)
                else:
                    model = UNet(int(state["e1.0.weight"].shape[1]))
                model.load_state_dict(state)
                models.append(model.eval())
            given = any(v is not None for v in shares)
            return cls(
                models, shares=[MIN_SHARE if v is None else v for v in shares] if given else None
            )
        except Exception as e:  # torch, torchvision or the weights missing
            if log:
                log(f"stairs segmentation not loaded ({path}): {e}")
            return None

    def classify(self, rgb) -> tuple[str, float]:
        """rgb: an HxWx3 uint8 array. Colour-only models; one trained with depth is not run."""
        import numpy as np
        from PIL import Image

        small = np.asarray(Image.fromarray(rgb).resize((self.size, self.size)), dtype="float32")
        x = torch.from_numpy((small / 255.0).transpose(2, 0, 1)[None].copy())
        shares = self.shares or [self.min_share] * len(self.models)
        with torch.inference_mode():
            run = [
                (torch.sigmoid(m(x))[0, 0], share)
                for m, share in zip(self.models, shares, strict=True)
                if not hasattr(m, "e1") or m.e1[0].in_channels == 3
            ]
        probs = [p for p, _ in run]
        mask = torch.stack(probs).max(0).values.numpy() if probs else np.zeros((1, 1))
        stairs = mask > 0.5
        first = 0
        if self.ground_roi is not None:
            from mana_perception import stair_roi

            h, w = rgb.shape[:2]
            first = stair_roi.first_row(*self.ground_roi[:3], w, h, self.ground_roi[3])
            first = int(first * stairs.shape[0] / h)  # in the mask's rows
            stairs[:first] = False
        if self.shares is not None:  # each model against its own share
            for p, share in run:
                own = p.numpy() > 0.5
                own[:first] = False
                if own.sum() / own.size >= share:
                    return "stairs", float(p.numpy()[own].mean())
            return "level", float(1.0 - mask[first:].mean())
        if stairs.sum() / stairs.size < self.min_share:
            return "level", float(1.0 - mask[first:].mean())
        return "stairs", float(mask[stairs].mean())
