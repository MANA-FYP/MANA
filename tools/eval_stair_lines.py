"""Score the stair-lines model (mana_perception.stair_lines) frame by frame: how often it calls
"stairs" on each set, for each count of parallel edges (--lines) the rule could ask for.

    python3 tools/eval_stair_lines.py --weights runs/stair_lines.pt --flat DAY LAMPS:0.35 \\
        --flights FLIGHTS --live LIVE --sanpo datasets/sanpo --realsense RS

  flat      Gazebo frames (tools/mono_depth_collect.py) whose true depth reads flat or a ramp:
            false stairs. FOLDER:RAISE_M for frames taken with the probe raised (rear mount).
  flights   Gazebo frames named fA_<level>_<metres>_<yaw> or fB_...: stairs found at 0.6-1.5 m (A),
            0.6-1.2 m (B). Both take the 3D camera's depth moved into the colour camera's view.
  live      .npy colour frames saved from the game (no depth saved with them: colour only).
  sanpo     SANPO's test walks: stairs found on frames whose mask is at least 2 % stairs, false
            stairs on frames with no stairs pixel (depth_npy, else depth_dav2).
  realsense the RealSense test frames of the Mendeley RGB-D stair set (color/, depth/): every one
            shows stairs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "tools"))

from mana_perception import stair_lines as sl  # noqa: E402

COUNTS = (2, 3, 4, 5)


def split_spec(spec: str) -> tuple[Path, float]:
    folder, _, raise_m = spec.partition(":")
    return Path(folder), float(raise_m or 0.0)


def gazebo(folder: Path, raise_m: float, keep):
    """(name, rgb, depth in the colour view) of the frames keep(meta, npz) accepts."""
    import train_stair_lines as tsl

    for p in sorted(folder.glob("*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        if keep(meta, z, raise_m):
            yield meta["name"], z["cam_rgb"], tsl.chair_depth(z, raise_m)


def is_flat(meta, z, raise_m) -> bool:
    import mono_depth_eval as mde

    from mana_perception import depth as dp

    h, pitch = mde.MOUNTS["dep"]
    cam = dp.Camera.from_fov(mde.SIZE[1], mde.SIZE[0], mde.HFOV, h + raise_m, pitch)
    t = mde.reading(np.nan_to_num(mde.truth(z, "dep"), nan=0.0), cam)
    return mde.NAMES[t["ground"]] in ("flat", "ramp")


def flight_of(name: str):
    parts = name.split("_")
    for i, p in enumerate(parts[:-2]):
        if p in ("fA", "fB"):
            return p, float(parts[i + 2])
    return None


def near_flight(meta, z, raise_m) -> bool:
    got = flight_of(meta["name"])
    return bool(got) and 0.6 <= got[1] <= (1.5 if got[0] == "fA" else 1.2)


def sanpo(root: Path, cap: int):
    """('stairs' or 'flat', rgb, depth) of SANPO's test walks: up to cap of each."""
    got = {"stairs": [], "flat": []}
    for vf in sorted((root / "test").glob("*/*/video_frames")):
        for f in sorted(vf.glob("*.png")):
            m = vf.parent / "segmentation_masks" / f.name
            if not m.exists():
                continue
            share = (np.asarray(Image.open(m).convert("RGB"))[..., 0] == 15).mean()
            kind = "stairs" if share >= 0.02 else "flat" if share == 0 else None
            if kind:
                got[kind].append(f)
    rng = np.random.default_rng(0)
    for kind, frames in got.items():
        for i in sorted(rng.permutation(len(frames))[:cap]):
            f = frames[i]
            cam = f.parent.parent
            d = cam / "depth_npy" / (f.stem + ".npy")
            d = d if d.exists() else cam / "depth_dav2" / (f.stem + ".npy")
            depth = np.load(d).astype(np.float32) if d.exists() else None
            yield kind, np.asarray(Image.open(f).convert("RGB")), depth


def realsense(folder: Path):
    for c in sorted((folder / "color").glob("*.png")):
        d = folder / "depth" / c.name.replace("color", "Depth")
        depth = np.asarray(Image.open(d).convert("L"), np.float32) if d.exists() else None
        yield c.stem, np.asarray(Image.open(c).convert("RGB")), depth


def counts(model, rgb, depth) -> int:
    """The regular run of parallel edges in one frame."""
    return sl.flight(sl.lines(model.edges(rgb, depth), model.edge_p))


def row(name: str, got: tuple[list[int], list[bool]]) -> str:
    runs, said = got
    n = len(runs)
    cells = " | ".join(f"{sum(r >= k for r in runs)}/{n}" for k in COUNTS)
    if not said:
        return f"| {name} | {cells} |"
    both = sum(r >= sl.MIN_LINES and s for r, s in zip(runs, said, strict=True))
    return f"| {name} | {cells} | {sum(said)}/{n} | {both}/{n} |"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--edge-p", type=float, default=sl.EDGE_P)
    ap.add_argument("--flat", nargs="*", default=[])
    ap.add_argument("--flights", nargs="*", default=[])
    ap.add_argument("--live", type=Path)
    ap.add_argument("--sanpo", type=Path)
    ap.add_argument("--sanpo-cap", type=int, default=300)
    ap.add_argument("--realsense", type=Path)
    ap.add_argument("--no-depth", action="store_true", help="colour only (the depth plane 0)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--baseline", help="also a stairs segmentation model (stair_seg, 2 %% rule)")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)
    model = sl.StairLineModel.load(a.weights, log=print)
    if model is None:
        return 1
    model.edge_p = a.edge_p

    base = None
    if a.baseline:
        from mana_perception.stair_seg import StairSegModel

        base = StairSegModel.load(a.baseline, log=print)

    def run(frames):
        runs, said = [], []
        for _, rgb, d in frames:
            runs.append(counts(model, rgb, None if a.no_depth else d))
            if base is not None:
                said.append(base.classify(rgb)[0] == "stairs")
        return runs, said

    print(f"{a.weights} edge_p {a.edge_p}{' no depth' if a.no_depth else ''}")
    tail = f" {Path(a.baseline).name} | both (>= {sl.MIN_LINES} and it) |" if a.baseline else ""
    print("| set | " + " | ".join(f">= {k} edges" for k in COUNTS) + " |" + tail)
    print("|---|" + "---|" * (len(COUNTS) + 2 * bool(a.baseline)))
    for spec in a.flat:
        folder, raise_m = split_spec(spec)
        print(row(f"flat {folder.name} (false)", run(gazebo(folder, raise_m, is_flat))), flush=True)
    for spec in a.flights:
        folder, raise_m = split_spec(spec)
        frames = list(gazebo(folder, raise_m, near_flight))
        for f in ("fA", "fB"):
            sub = [x for x in frames if f"{f}_" in x[0]]
            print(row(f"{folder.name} {f} near", run(sub)), flush=True)
    if a.live:
        for p in sorted(a.live.glob("*.npy")):
            rgb = np.load(p)
            print(row(f"live {p.stem} (colour only)", run([(p.stem, rgb, None)])), flush=True)
    if a.sanpo:
        frames = list(sanpo(a.sanpo, a.sanpo_cap))
        for kind in ("stairs", "flat"):
            sub = [x for x in frames if x[0] == kind]
            print(row(f"SANPO test {kind}", run(sub)), flush=True)
    if a.realsense:
        print(row("RealSense test (all stairs)", run(realsense(a.realsense))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
