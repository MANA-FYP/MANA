"""Stair masks for Gazebo frames of the campus5 stairwell, from the true depth: each pixel's point
in the world, and whether it lies on a flight's steps (mana_sim.campus_world's stairs: flight A and
flight B of every storey). Writes them in SANPO's layout, so that tools/train_stair_seg.py can add
them to its training frames (--extra-root):

    python3 tools/label_gazebo_stairs.py FRAMES [FRAMES ...] --out ROOT [--height 1.25 --pitch 0.3]

FRAMES: folders of tools/mono_depth_collect.py frames (cam_rgb, cam_depth, meta: the probe's x, y,
z of the floor under it, yaw). ROOT/train/gazebo_<folder>/front/{video_frames,segmentation_masks}/
<name>.png; a stair pixel's mask is 15 in the red channel (SANPO's stairs). Only the stairwell's
flights are labelled: frames that show other steps (the entrance steps, kerbs) must be left out
(--skip). A pixel on a riser or a tread counts; the walls, handrails and landings do not.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

from mana_sim import campus_world as cw  # noqa: E402

STAIR_ID = 15  # SANPO's stairs class (tools/train_stair_seg.py)
MOUNT_X, HFOV = 0.45, 1.2  # the probe's cameras (tools/mono_depth_collect.py)
EDGE_M = 0.03  # how far off a step's faces a point still counts (depth and rounding)
WALL_M = 0.05  # points this near the stairwell's walls and spine are the walls


def points(
    depth: np.ndarray, x: float, y: float, z: float, yaw: float, height: float, pitch: float
):
    """The world point (X, Y, Z) behind each pixel of a depth image along the optical axis."""
    rows, cols = depth.shape
    f = (cols / 2.0) / math.tan(HFOV / 2.0)
    v, u = np.mgrid[0:rows, 0:cols].astype("float32")
    d = depth.astype("float32")
    left = -(u - (cols - 1) / 2.0) / f * d
    up = -(v - (rows - 1) / 2.0) / f * d
    ahead = d * math.cos(pitch) + up * math.sin(pitch) + MOUNT_X
    rise = -d * math.sin(pitch) + up * math.cos(pitch)
    c, s = math.cos(yaw), math.sin(yaw)
    return x + ahead * c - left * s, y + ahead * s + left * c, z + height + rise


def on_steps(px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """True where a point lies on a riser or a tread of flight A or B of any storey."""
    out = np.zeros(px.shape, bool)
    run_end = cw.LANDING_Y - (cw.RISERS - 1) * cw.TREAD
    flights = (
        ((cw.STAIR[0], cw.STAIR_SPINE[0]), -1.0, cw.LANDING_Y, 0.0),  # A: south from the landing
        ((cw.STAIR_SPINE[1], cw.STAIR[1]), 1.0, run_end, cw.RISERS * cw.RISE),  # B: north
    )
    for k in range(cw.LEVELS):
        floor = cw.level_z(k)
        for (x0, x1), way, y0, base in flights:
            inside = (px > x0 + WALL_M) & (px < x1 - WALL_M)
            run = (py - y0) * way  # metres along the flight from its first riser
            for slack in (0.0, EDGE_M):  # a point on a riser may come out just short of it
                step = np.floor((run + slack) / cw.TREAD) + 1  # the step a point is over
                ok = inside & (run > -EDGE_M) & (step <= cw.RISERS - 1)
                top = floor + base + np.clip(step, 1, cw.RISERS - 1) * cw.RISE
                out |= ok & (pz < top + EDGE_M) & (pz > top - cw.RISE - EDGE_M)
    return out


def label(folder: Path, out: Path, height: float, pitch: float, skip: tuple[str, ...]) -> int:
    from PIL import Image

    vf = out / "train" / f"gazebo_{folder.name}" / "front" / "video_frames"
    sm = vf.parent / "segmentation_masks"
    vf.mkdir(parents=True, exist_ok=True)
    sm.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(folder.glob("*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        if any(s in meta["name"] for s in skip):
            continue
        depth = np.nan_to_num(z["cam_depth"].astype("float32"), nan=0.0, posinf=0.0)
        px, py, pz = points(depth, meta["x"], meta["y"], meta["z"], meta["yaw"], height, pitch)
        mask = np.zeros((*depth.shape, 3), np.uint8)
        mask[..., 0] = np.where(on_steps(px, py, pz) & (depth > 0.1), STAIR_ID, 0)
        Image.fromarray(z["cam_rgb"]).save(vf / f"{p.stem}.png")
        Image.fromarray(mask).save(sm / f"{p.stem}.png")
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frames", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--height",
        type=float,
        default=1.25,
        help="the colour camera above the frame's own z (meta z: a probe raised for the rear "
        "mount already has the raise in its z, so it is 1.25 there too)",
    )
    ap.add_argument("--pitch", type=float, default=0.3, help="its tilt down, rad")
    ap.add_argument("--skip", nargs="*", default=["sw_steps", "sw_kerb", "sw_cut"])
    a = ap.parse_args(argv)
    for folder in a.frames:
        print(folder, label(folder, a.out, a.height, a.pitch, tuple(a.skip)), "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
