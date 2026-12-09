"""The RGB stairs classifier (mana_perception.stair_seg, the rule classifier_node runs: stairs
when at least 2 percent of the picture is stairs) on four sets, for one or more weights files:

  flat    Gazebo frames (tools/mono_depth_collect.py) whose true depth reads flat or a ramp: false
          stairs. --raise for frames taken with the probe raised (the rear camera's mount).
  flights Gazebo frames named fA_<level>_<metres>_<yaw> (flight A from its foot) and fB_...
          (flight B from the half landing), metres from the 3D camera to the first riser: stairs
          found at 0.6-1.5 m (A) and 0.6-1.2 m (B). Any prefix before fA_/fB_ is ignored.
  live    .npy frames saved from the game's cameras, named *_A* or *_B* (stairs) or *_flat*.
  sanpo   SANPO's test walks (real photos, the segmenter's own training source): stairs found on
          frames with stairs in their mask, false stairs on frames without (--cap of each).

    python3 tools/eval_stairs_sets.py --weights a.pt b.pt --flat DAY LAMPS --flights F \\
        --live LIVE --sanpo datasets/sanpo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "tools"))

import mono_depth_eval as mde  # noqa: E402

from mana_perception import depth as dp  # noqa: E402


def flat_frames(folder: Path, raise_m: float):
    """(name, rgb) of the frames whose true depth reads flat or a ramp."""
    h, pitch = mde.MOUNTS["dep"]
    cam = dp.Camera.from_fov(mde.SIZE[1], mde.SIZE[0], mde.HFOV, h + raise_m, pitch)
    for meta, f in mde.frames(folder):
        t = mde.reading(np.nan_to_num(mde.truth(f, "dep"), nan=0.0), cam)
        if mde.NAMES[t["ground"]] in ("flat", "ramp"):
            yield meta["name"], f["cam_rgb"]


def flight_of(name: str) -> tuple[str, float] | None:
    """('fA' or 'fB', metres) from a flight frame's name, None for any other."""
    parts = name.split("_")
    for i, p in enumerate(parts[:-2]):
        if p in ("fA", "fB"):
            return p, float(parts[i + 2])
    return None


def flight_frames(folder: Path):
    for meta, f in mde.frames(folder):
        got = flight_of(meta["name"])
        near = got and 0.6 <= got[1] <= (1.5 if got[0] == "fA" else 1.2)
        if near:
            yield got[0], f["cam_rgb"]


def sanpo_frames(root: Path, cap: int):
    """('stairs' or 'level', rgb) of SANPO's test frames: up to cap of each."""
    from PIL import Image

    from tools import train_stair_seg as ts

    got = {"stairs": 0, "level": 0}
    for fp, mp in ts.list_pairs(root, "test"):
        kind = "stairs" if ts.has_stairs(mp) else "level"
        if got[kind] < cap:
            got[kind] += 1
            yield kind, np.asarray(Image.open(fp).convert("RGB"))
        if min(got.values()) >= cap:
            return


def tally(model, items) -> dict:
    """{group: [said stairs, frames]} over (group, rgb) items."""
    out: dict[str, list[int]] = {}
    for group, rgb in items:
        said = model.classify(np.ascontiguousarray(rgb))[0] == "stairs"
        n = out.setdefault(group, [0, 0])
        n[0], n[1] = n[0] + said, n[1] + 1
    return out


def cell(n: list[int]) -> str:
    return f"{n[0]}/{n[1]} ({100 * n[0] / max(n[1], 1):.0f} %)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--flat", type=Path, nargs="*", default=[])
    ap.add_argument("--raise", dest="raise_m", type=float, default=0.0)
    ap.add_argument("--flights", type=Path, nargs="*", default=[])
    ap.add_argument("--live", type=Path)
    ap.add_argument("--sanpo", type=Path)
    ap.add_argument("--cap", type=int, default=300)
    a = ap.parse_args(argv)
    from mana_perception.stair_seg import StairSegModel

    for w in a.weights:
        model = StairSegModel.load(w, log=print)
        if model is None:
            return 1
        rows = []
        for folder in a.flat:
            n = tally(model, (("flat", rgb) for _, rgb in flat_frames(folder, a.raise_m)))
            rows.append((f"flat {folder.name}: false stairs", n.get("flat", [0, 0])))
        for folder in a.flights:
            n = tally(model, flight_frames(folder))
            rows += [(f"{folder.name} {k}: stairs found", n.get(k, [0, 0])) for k in ("fA", "fB")]
        if a.live:
            items = []
            for p in sorted(a.live.glob("*.npy")):
                kind = "flat" if "_flat" in p.stem else p.stem
                items.append((kind, np.load(p)))
            for k, n in sorted(tally(model, items).items()):
                rows.append((f"live {k}: said stairs", n))
        if a.sanpo:
            n = tally(model, sanpo_frames(a.sanpo, a.cap))
            rows.append(("SANPO test stairs frames: stairs found", n.get("stairs", [0, 0])))
            rows.append(("SANPO test level frames: false stairs", n.get("level", [0, 0])))
        print(f"\n{w}\n| set | count |\n|---|---|")
        for name, n in rows:
            print(f"| {name} | {cell(n)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
