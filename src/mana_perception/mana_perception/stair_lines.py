"""Stairs as lines: the step edges (the nosings and the corners under them) a StairNet-style model
finds in a colour frame and a depth image, and the rule that calls a frame "stairs": at least
MIN_LINES roughly parallel edges at a regular spacing. tools/train_stair_lines.py trains the model.

StairNet (Wang et al. 2022, arXiv 2201.05275) and its RGB-D version (StairNetV2, arXiv 2212.01098)
find stairs as their step edges, from colour and from colour with depth; neither released its code.
This model takes their output (the edges as lines) and input (colour and depth), on our own network:
torchvision's LR-ASPP on an ImageNet MobileNetV3 (mana_perception.stair_seg.Pretrained, a fourth
input plane for depth) that marks each pixel on an edge, and a small Hough-style count of the edges.

On the chair it is the camera's half of the two-sensor stairs rule. It reads the 3D camera's depth
image too, moved into the colour camera's view (reproject), so the two halves share that input; the
3D camera's own reader (mana_perception.depth) measures steps from the depth geometry alone, this
one is a learnt model of how step edges look in colour and depth together. Needs torch and
torchvision.
"""

from __future__ import annotations

import math

import numpy as np

SIZE = 320  # frames are resized to this square, as in training
EDGE_P = 0.5  # a pixel is on an edge when the model says so with at least this probability
MIN_LEN = 0.15  # of the picture's width: a shorter run of edge pixels is not a step edge
MIN_LINES = 3  # parallel, regularly spaced edges that make a flight
MAX_RATIO = 2.5  # neighbouring gaps between edges differ by at most this factor (perspective)
SLOPES = np.tan(np.radians(np.arange(-30, 31, 5)))  # the edges' tilts tried, about the horizontal


def depth_plane(depth: np.ndarray) -> np.ndarray:
    """A depth image (any unit) as the model's fourth plane: 0..1 against the image's own far
    distances (95th percentile), so metres, millimetres and 8-bit depth images read alike; 0 where
    there is no reading."""
    d = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    ok = d > 0
    if ok.sum() < 16:
        return np.zeros(d.shape, np.float32)
    scale = float(np.percentile(d[ok], 95))
    return np.where(ok, np.clip(d / scale, 0.0, 1.25) / 1.25, 0.0).astype(np.float32)


def reproject(depth, hfov, height, pitch, out_shape, out_hfov, out_height, out_pitch):
    """The 3D camera's depth image (metres along its optical axis; height above the floor and pitch
    down of its mount) as the colour camera would see it, at the same place on the chair but
    out_height high and pitched out_pitch: depth along the colour camera's axis, out_shape (rows,
    cols), 0 where the 3D camera saw nothing."""
    rows, cols = depth.shape
    f = (cols / 2.0) / math.tan(hfov / 2.0)
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float32)
    z = np.nan_to_num(np.asarray(depth, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = (u - (cols - 1) / 2.0) / f * z
    y = (v - (rows - 1) / 2.0) / f * z
    c, s = math.cos(pitch - out_pitch), math.sin(pitch - out_pitch)
    below = out_height - height  # the 3D camera sits this much lower
    y2 = c * y + s * z + below * math.cos(out_pitch)
    z2 = -s * y + c * z + below * math.sin(out_pitch)
    r2, c2 = out_shape
    f2 = (c2 / 2.0) / math.tan(out_hfov / 2.0)
    ok = (z > 0) & (z2 > 0.05)
    u2 = np.round(x[ok] / z2[ok] * f2 + (c2 - 1) / 2.0).astype(int)
    v2 = np.round(y2[ok] / z2[ok] * f2 + (r2 - 1) / 2.0).astype(int)
    zz = z2[ok]
    inside = (u2 >= 0) & (u2 < c2) & (v2 >= 0) & (v2 < r2)
    u2, v2, zz = u2[inside], v2[inside], zz[inside]
    order = np.argsort(-zz)  # far first, so the nearest point of a pixel is written last
    out = np.zeros(out_shape, np.float32)
    out[v2[order], u2[order]] = zz[order]
    # the two views differ by a tilt, so a few pixels get no point: take a neighbour's
    pad = np.pad(out, 1)
    near = np.max([pad[i : i + r2, j : j + c2] for i in range(3) for j in range(3)], axis=0)
    return np.where(out > 0, out, near)


def lines(prob: np.ndarray, edge_p: float = EDGE_P, min_len: float = MIN_LEN) -> list:
    """The step edges in an edge-probability map: (row where the edge crosses the middle column,
    slope, edge pixels along it), nearest (lowest) first, for the tilt that explains most edge
    pixels; each edge at least min_len of the width long."""
    h, w = prob.shape
    ys, xs = np.nonzero(prob > edge_p)
    if len(ys) == 0:
        return []
    gap = max(2, int(0.02 * h))  # edges nearer than this are one edge
    best: list = []
    for k in SLOPES:
        y0 = np.round(ys - k * (xs - w / 2.0)).astype(int) + h  # rows -h..2h, shifted to 0..3h
        prof = np.bincount(y0, minlength=3 * h).astype(np.float32)
        top = np.max([np.roll(prof, d) for d in (-1, 0, 1)], axis=0)  # an edge is a few rows thick
        mid = prof + np.roll(prof, 1) + np.roll(prof, -1)  # highest in an edge's middle row
        wide = np.max([np.roll(mid, d) for d in range(-gap, gap + 1)], axis=0)
        peaks = np.nonzero((top >= min_len * w) & (mid >= wide))[0]
        prof = top
        found, last = [], -10 * h
        for p in peaks:  # the first of equal neighbours only
            if p - last > gap:
                found.append((float(p - h), float(k), float(prof[p])))
                last = p
        if sum(f[2] for f in found) > sum(f[2] for f in best):
            best = found
    return sorted(best, key=lambda e: -e[0])


def flight(edges: list, max_ratio: float = MAX_RATIO) -> int:
    """How many edges (nearest first) make the longest run at a regular spacing: each gap within
    max_ratio of the one before it, as perspective shrinks the far steps."""
    rows = [e[0] for e in edges]
    if len(rows) < 2:
        return len(rows)
    gaps = [a - b for a, b in zip(rows, rows[1:], strict=False)]
    run = most = 2
    for g0, g1 in zip(gaps, gaps[1:], strict=False):
        run = run + 1 if g1 > 0 and 1 / max_ratio <= g1 / g0 <= max_ratio else 2
        most = max(most, run)
    return most


class StairLineModel:
    """classify(rgb, depth) -> ("stairs" or "level", probability), as StairSegModel says it."""

    def __init__(self, model, size: int = SIZE, min_lines: int = MIN_LINES, edge_p: float = EDGE_P):
        self.model, self.size, self.min_lines, self.edge_p = model, size, min_lines, edge_p
        self.ground_roi: tuple[float, float, float, float] | None = None  # as StairSegModel's

    @classmethod
    def load(cls, path: str, log=None) -> StairLineModel | None:
        try:
            import torch

            from mana_perception.stair_seg import Pretrained

            state = torch.load(path, map_location="cpu")
            in_ch = int(state["net.backbone.0.0.weight"].shape[1])
            model = Pretrained(pretrained=False, in_ch=in_ch)
            model.load_state_dict(state)
            return cls(model.eval())
        except Exception as e:  # torch, torchvision or the weights missing
            if log:
                log(f"stair lines model not loaded ({path}): {e}")
            return None

    def edges(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> np.ndarray:
        """The edge probability of each pixel, size x size. depth: in the colour frame's view
        (reproject), any unit; None: no depth (the plane is 0, as for a hole)."""
        import torch
        from PIL import Image

        s = self.size
        x = np.asarray(Image.fromarray(rgb).resize((s, s)), dtype=np.float32) / 255.0
        planes = [x.transpose(2, 0, 1)]
        if self.model.net.backbone["0"][0].in_channels == 4:
            d = np.zeros((s, s), np.float32)
            if depth is not None:
                d = np.asarray(Image.fromarray(depth_plane(depth)).resize((s, s), Image.NEAREST))
            planes.append(d[None])
        t = torch.from_numpy(np.concatenate(planes)[None].copy())
        with torch.inference_mode():
            return torch.sigmoid(self.model(t))[0, 0].numpy()

    def classify(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> tuple[str, float]:
        prob = self.edges(rgb, depth)
        first = 0
        if self.ground_roi is not None:
            from mana_perception import stair_roi

            h, w = rgb.shape[:2]
            first = stair_roi.first_row(*self.ground_roi[:3], w, h, self.ground_roi[3])
            first = int(first * prob.shape[0] / h)
        found = [e for e in lines(prob, self.edge_p) if e[0] >= first]
        if flight(found) < self.min_lines:
            return "level", float(1.0 - prob[first:].mean())
        on = prob > self.edge_p
        return "stairs", float(prob[on].mean())
