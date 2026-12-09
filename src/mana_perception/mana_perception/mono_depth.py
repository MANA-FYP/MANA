"""Metric depth from one colour image: MANA's camera-only mode (mono_depth_node; the models and
why: docs/depth_models.md).

A monocular depth model turns the colour camera's image into a depth image in metres along the
optical axis, the same image a 3D camera gives, so depth_node reads the ground and what stands in
the path from it unchanged. The models (licences checked per checkpoint, docs/depth_models.md):

  da3-metric-l   Depth Anything 3 Metric Large (depth-anything/DA3METRIC-LARGE, Apache-2.0). Its
                 output is depth for a 300-pixel focal length: metres = focal * output / 300, the
                 focal in pixels of the image the network sees (the FAQ of
                 ByteDance-Seed/Depth-Anything-3)
  dav2-indoor-s  Depth Anything V2 Metric Indoor Small (the phone demo's, demo/depth.py)
  dav2-outdoor-s Depth Anything V2 Metric Outdoor Small
  moge2-s        MoGe-2 ViT-S (Ruicheng/moge-2-vits-normal, MIT), given the lens's field of view
  moge2-b        MoGe-2 ViT-B (Ruicheng/moge-2-vitb-normal, MIT)
  da3-s          Depth Anything 3 Small (Apache-2.0): depth up to a scale only; Scale sets it

The heavy packages (torch, transformers, depth_anything_3, moge) are imported only when a model is
loaded, so the rest of MANA (and the tests) run without them.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from mana_perception import depth as dp

# spec: (kind, default weights: a Hugging Face id or a local folder, metric)
MODELS = {
    "da3-metric-l": ("da3", "depth-anything/DA3METRIC-LARGE", True),
    "dav2-indoor-s": ("hf", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", True),
    "dav2-outdoor-s": ("hf", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", True),
    "moge2-s": ("moge", "Ruicheng/moge-2-vits-normal", True),
    "moge2-b": ("moge", "Ruicheng/moge-2-vitb-normal", True),
    "da3-s": ("da3", "depth-anything/DA3-SMALL", False),
}
DA3_FOCAL = 300.0  # DA3 Metric's canonical focal length, in pixels


def resize(depth: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """A depth image to rows x cols, bilinear, pixel centres kept (numpy only)."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape == (rows, cols):
        return depth
    r_in, c_in = depth.shape
    y = np.clip((np.arange(rows) + 0.5) * r_in / rows - 0.5, 0, r_in - 1)
    x = np.clip((np.arange(cols) + 0.5) * c_in / cols - 0.5, 0, c_in - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, r_in - 1), np.minimum(x0 + 1, c_in - 1)
    wy, wx = (y - y0)[:, None], (x - x0)[None, :]
    top = depth[y0][:, x0] * (1 - wx) + depth[y0][:, x1] * wx
    bottom = depth[y1][:, x0] * (1 - wx) + depth[y1][:, x1] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


@dataclass
class Estimator:
    """One loaded model. Called with an RGB image (rows, cols, 3, uint8) and the camera's focal
    length in pixels at that image's size; returns metres along the optical axis, (rows, cols)."""

    spec: str
    run: object  # (rgb, fx) -> depth at some size
    metric: bool
    device: str
    last_s: float = 0.0  # how long the last image took
    peak_mb: float = 0.0  # the GPU memory the model has used at most (0 on the CPU)
    _cuda: bool = field(default=False, repr=False)

    def __call__(self, rgb: np.ndarray, fx: float) -> np.ndarray:
        t = time.perf_counter()
        out = self.run(rgb, fx)
        out = resize(out, rgb.shape[0], rgb.shape[1])
        if self._cuda:
            import torch

            self.peak_mb = max(self.peak_mb, torch.cuda.max_memory_allocated() / 2**20)
        self.last_s = time.perf_counter() - t
        return out


def free_gpu() -> None:
    """Gives back the GPU memory torch holds in reserve (after a failed frame), if torch is here."""
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_for(asked: str = "") -> str:
    """cuda when asked for it (or by default) and torch has a GPU, else cpu."""
    import torch

    asked = asked or os.environ.get("MANA_DEVICE", "") or "cuda"
    if asked.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return asked


def load(spec: str, weights: str = "", device: str = "", fp16: bool = True, res: int = 0):
    """The model for spec (MODELS), on device; weights: a local folder or another Hugging Face id
    for it. res: the long side of the image the network sees (0: the model's own default).
    Raises when it cannot load (unknown spec, packages or weights missing)."""
    if spec not in MODELS:
        raise ValueError(f"unknown depth model {spec!r}: one of {', '.join(MODELS)}")
    kind, default, metric = MODELS[spec]
    weights = os.path.expanduser(weights or default)
    dev = device_for(device)
    half = fp16 and dev.startswith("cuda")
    import torch

    if kind == "hf":
        run = _hf(weights, dev, half, res or 518)
    elif kind == "da3":
        run = _da3(weights, dev, half, res or 504, metric)
    else:
        run = _moge(weights, dev, half, res)
    torch.set_grad_enabled(False)
    return Estimator(spec, run, metric, dev, _cuda=dev.startswith("cuda"))


def _hf(name, dev, half, res):
    import torch
    from transformers import AutoModelForDepthEstimation

    model = AutoModelForDepthEstimation.from_pretrained(name).eval()
    model = (model.half() if half else model).to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def run(rgb, fx):
        rows, cols = rgb.shape[:2]
        s = res / max(rows, cols)  # the long side at res, both sides multiples of 14
        h, w = (max(14, round(v * s / 14) * 14) for v in (rows, cols))
        x = torch.from_numpy(rgb.copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0
        x = torch.nn.functional.interpolate(x, (h, w), mode="bicubic", align_corners=False)
        x = ((x - mean) / std).to(torch.float16 if half else torch.float32)
        with torch.inference_mode():
            out = model(pixel_values=x).predicted_depth
        return out[0].float().cpu().numpy()

    return run


def _da3(name, dev, half, res, metric):
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")  # not three lines of timings a frame
    import torch
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(name).eval()
    if half:
        # the backbone in half precision (its forward runs under autocast); the depth head stays
        # in float32, as DA3 runs it with autocast off: its inputs are made float32 for it
        model.model.backbone.half()

        def as_float(_mod, args, kwargs):
            def f(v):
                if torch.is_tensor(v) and v.is_floating_point():
                    return v.float()
                return type(v)(f(x) for x in v) if isinstance(v, (list, tuple)) else v

            return f(args), {k: f(v) for k, v in kwargs.items()}

        model.model.head.register_forward_pre_hook(as_float, with_kwargs=True)
    model = model.to(dev)

    def run(rgb, fx):
        with torch.inference_mode():
            pred = model.inference([rgb], process_res=res, process_res_method="upper_bound_resize")
        out = np.asarray(pred.depth[0], dtype=np.float32)
        return da3_metres(out, fx, rgb.shape[1]) if metric else out

    return run


def da3_metres(out: np.ndarray, fx: float, image_cols: int) -> np.ndarray:
    """DA3 Metric's output in metres: focal * output / 300, the focal in pixels of the image the
    network saw (out's width), not of the camera's image."""
    return out * (fx * out.shape[1] / image_cols) / DA3_FOCAL


def _moge(name, dev, half, res):
    import torch
    from moge.model.v2 import MoGeModel

    if os.path.isdir(name):
        name = os.path.join(name, "model.pt")
    model = MoGeModel.from_pretrained(name).eval().to(dev)

    def run(rgb, fx):
        x = torch.from_numpy(rgb.copy()).to(dev).permute(2, 0, 1).float() / 255.0
        fov = math.degrees(2 * math.atan(rgb.shape[1] / (2 * fx)))
        kw = {"num_tokens": res} if res else {}
        with torch.inference_mode():
            out = model.infer(x, fov_x=fov, use_fp16=half, apply_mask=True, **kw)
        return out["depth"].float().cpu().numpy()

    return run


# --- the scale, for a model without metres of its own (or to correct one) ---------------------
def floor_scale(depth: np.ndarray, cam: dp.Camera, rows_share=0.15, strip=0.3, spread=0.15):
    """The factor that puts the floor in the bottom rows of the image's middle strip at
    cam.height_m below the camera (as demo/depth.py's floor_scale), or None when those rows do not
    agree (not one floor) or the camera does not see the floor there."""
    rows, cols = depth.shape
    v = np.arange(rows - max(3, int(rows * rows_share)), rows)
    u = slice(int(cols * (0.5 - strip / 2)), int(cols * (0.5 + strip / 2)))
    down = (v - cam.cy) / cam.fy * math.cos(cam.pitch_rad) + math.sin(cam.pitch_rad)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0) & (down[:, None] > 0.05)
    if ok.sum() < 20:
        return None
    each = (cam.height_m / (z * down[:, None]))[ok]
    mid = float(np.median(each))
    q1, q3 = np.percentile(each, [25, 75])
    return mid if (q3 - q1) / mid <= spread else None


UP = 0.15  # a frame's own floor scale this far above the held one is still level floor


def below_tol(height_m: float, blind_m: float = dp.DEFAULTS.blind_m) -> float:
    """How far below the held scale a frame's own may lie and still be taken. Ground lower than
    the chair's by d, under the camera, gives an own scale h / (h + d) of the held one; the reader
    calls the nearest ground blind_m off the chair's level an edge (depth.Settings), so anything
    lower than h / (h + blind_m) may be such an edge: about 5 % at 1.2 m."""
    return blind_m / (height_m + blind_m)


def gated(own: float | None, held: float, down: float, up: float = UP) -> float:
    """The scale for one frame: its own floor scale when it is no more than `down` below the held
    one and no more than `up` above it, else the held one. A frame's own scale puts its bottom rows
    at the floor, which takes out the model's error frame by frame (its depth bends and shifts
    between frames). But past a kerb or the top of stairs the bottom rows are the lower ground, and
    their own scale would lift it to the chair's level and hide the drop (demo/depth.py Reader,
    #138): lower ground gives a smaller own scale, so below the held one only `down` is allowed
    (below_tol), and the drop shows. Above it (the floor read nearer: the model, or a step up) the
    allowance is the wider `up`."""
    ok = own is not None and held * (1.0 - down) <= own <= held * (1.0 + up)
    return own if ok else held


class Scale:
    """The held scale for gated(), for a camera height_m above the floor. Learned as the median of
    the first `learn` frames in a row whose bottom rows are one floor (floor_scale); until then a
    metric model keeps a frame's own scale, else its own metres (1.0), and a model without metres
    gets none (None: nothing is published). Once learned it follows only the frames gated() takes,
    by `follow` of the difference, so a chair waiting at a kerb does not pull it down to the kerb.

    It is learned again when the frames keep disagreeing one way, which is a change of the model's
    scale (indoors to outdoors, dusk) rather than an edge: `relearn` frames in a row above it; or,
    below it, `relearn` frames in a row over which the chair has also travelled `relearn_m`. Lower
    ground under the camera stops the chair, so it does not travel on through it: frames below the
    held scale with the chair standing still never move it. Frames whose own scale is outside
    `bounds` (not this camera's floor; metric models only) teach nothing."""

    def __init__(self, height_m: float, metric: bool = True, learn: int = 3, follow: float = 0.1,
                 up: float = UP, relearn: int = 10, relearn_m: float = 1.0,
                 bounds=(0.5, 2.0), held: float | None = None):  # fmt: skip
        self.down, self.up, self.metric = below_tol(height_m), up, metric
        self.learn, self.follow, self.relearn, self.relearn_m = learn, follow, relearn, relearn_m
        self.bounds = bounds if metric else None
        self.held = held
        self._seen: list[float] = []
        self._above: list[float] = []
        self._below: list[float] = []
        self._below_m = 0.0

    def factor(self, depth: np.ndarray, cam: dp.Camera, travelled_m: float = 0.0) -> float | None:
        """The scale for this frame of the model's own depth; travelled_m: how far the chair went
        since the last frame (0 when not known: then the held scale never moves down by a jump)."""
        own = floor_scale(depth, cam)
        if own is not None and self.bounds and not self.bounds[0] <= own <= self.bounds[1]:
            own = None
        if self.held is None:
            self._seen = [*self._seen, own] if own is not None else []
            if len(self._seen) >= self.learn:
                self.held = float(np.median(self._seen))
            return own if own is not None else (1.0 if self.metric else None)
        if own is None:
            return self.held
        k = gated(own, self.held, self.down, self.up)
        if k == own:
            self.held += (own - self.held) * self.follow
            self._above, self._below, self._below_m = [], [], 0.0
        elif own > self.held:
            self._above, self._below, self._below_m = [*self._above, own], [], 0.0
            if len(self._above) >= self.relearn:
                self.held, k, self._above = float(np.median(self._above)), own, []
        else:
            self._below, self._above = [*self._below, own], []
            self._below_m += max(0.0, travelled_m)
            if len(self._below) >= self.relearn and self._below_m >= self.relearn_m:
                self.held, k = float(np.median(self._below[-self.relearn :])), own
                self._below, self._below_m = [], 0.0
        return k
