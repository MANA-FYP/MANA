"""Curb ahead (or, with --class-id 1 2, road or curb: the walkway has ended), per frame, on SANPO
walks the model never trained on: how often it finds one in the walking path within 3 m, and how
often it calls one on frames with no curb in the path, the false alarms a person walking would
hear.

    python3 tools/eval_curb_in_path.py --root datasets/sanpo --class-id 2 \
        --weights runs/curb_pre_0.pt [more weights]

The walks are the ones `train_stair_seg.py --class-id 2 --val-walks` holds out (rebuilt the same
way), and every frame of them is scored, not only the balanced ones it validated on. The path is
the middle third of the picture's lower half. A frame has a curb ahead when SANPO labels at least
200 curb pixels there and SANPO's stereo depth puts the nearest tenth of them within 3 m; it is
clear when no curb pixel is labelled there; the rest (a curb further off, or a sliver) is left out.
The model calls a curb ahead when its curb pixels cover at least SHARE of the path (several shares
are reported); "3 in a row" asks for that on 3 frames of a walk next to each other, as the demo's
glass does. A frame left out (or from another walk) breaks a row and ends an approach: frames are
never joined across a gap.

An approach is a run of curb-ahead frames, next to each other in one walk. It is caught when 3 hit
frames in a row all lie inside it. Hits on the clear frames before it do not count, so an approach
of 1 or 2 frames can never be caught (it is still counted, and reported as short). A false call is
a run of clear frames, next to each other, on each of which the 3-in-a-row signal is on; each run
counts once.

The held-out walks also picked the saved epoch (best val IoU), so these numbers are a little
kinder than a walk chosen after training would give. The share is swept over four values on these
same walks (nothing was fixed beforehand), so the best of them is a little kinder again. Frame order
is path order (the order of the file names), which is true time order only if SANPO's names sort by
time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SHARES = (0.005, 0.01, 0.02, 0.05)
NEAR_M = 3.0


def held_walks(root: Path, cap: int = 4000) -> tuple[set[str], list[tuple[Path, Path]]]:
    """The walks train_stair_seg --val-walks holds out, and every frame of the train split."""
    import train_stair_seg as T

    allp = T.list_pairs(root, "train")
    rng = np.random.default_rng(0)
    rng.shuffle(allp)
    target, other = [], []
    for fp, mp in allp:
        (target if T.has_stairs(mp) else other).append((fp, mp))
        if len(target) >= cap and len(other) >= cap:
            break
    data = target + other[: len(target)]
    walks = sorted({T.walk_of(fp) for fp, _ in data})
    np.random.default_rng(0).shuffle(walks)
    return set(walks[: max(1, len(walks) // 6)]), allp


def label_from(n_path: int, z: np.ndarray | None) -> str | None:
    """'curb' (a curb in the path within NEAR_M), 'clear' (none in the path) or None (left out).

    n_path: labelled pixels in the path; z: their depths in metres, None when there is no depth.
    """
    if n_path == 0:
        return "clear"
    if n_path < 200 or z is None:
        return None
    z = z[np.isfinite(z) & (z > 0)]
    return "curb" if z.size and np.percentile(z, 10) <= NEAR_M else None


def truth(mp: Path, fp: Path) -> str | None:
    """label_from for one frame, reading its mask and SANPO's depth."""
    import train_stair_seg as T
    from PIL import Image

    red = np.asarray(Image.open(mp).convert("RGB"))[..., 0]
    h, w = red.shape
    path = np.isin(red[h // 2 :, w // 3 : 2 * w // 3], T.TARGET_IDS)
    n = int(path.sum())
    dp = T.depth_of(fp, "depth_npy")
    if n < 200 or not dp.exists():
        return label_from(n, None)
    d = np.asarray(Image.fromarray(np.load(dp).astype(np.float32)).resize((w, h), Image.NEAREST))
    return label_from(n, d[h // 2 :, w // 3 : 2 * w // 3][path])


def rows(hit: np.ndarray, walk: list[str]) -> np.ndarray:
    """True where this frame and the 2 before it are hits, next to each other in one walk.

    hit and walk cover every frame in order; a left-out frame has hit False, so it breaks a row.
    """
    row = np.zeros(len(hit), bool)
    for k in range(2, len(hit)):
        row[k] = hit[k] and hit[k - 1] and hit[k - 2] and walk[k] == walk[k - 1] == walk[k - 2]
    return row


def approaches(labels: list[str | None], walk: list[str]) -> list[tuple[int, int]]:
    """(first, last) frame of each run of 'curb' frames next to each other in one walk."""
    runs, k = [], 0
    while k < len(labels):
        if labels[k] != "curb":
            k += 1
            continue
        e = k
        while e + 1 < len(labels) and labels[e + 1] == "curb" and walk[e + 1] == walk[k]:
            e += 1
        runs.append((k, e))
        k = e + 1
    return runs


def caught_count(hit: np.ndarray, walk: list[str], runs: list[tuple[int, int]]) -> int:
    """Approaches with 3 hit frames in a row all inside them (hits before them do not count)."""
    return sum(bool(rows(hit[k : e + 1], walk[k : e + 1]).any()) for k, e in runs)


def false_calls(row: np.ndarray, labels: list[str | None]) -> int:
    """Runs of clear frames, next to each other, with `row` on at every one; each counted once."""
    bad = row & np.array([t == "clear" for t in labels], bool)
    return int((bad & ~np.concatenate(([False], bad[:-1]))).sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("weights", type=Path, nargs="*", help="weights, as --weights")
    ap.add_argument("--weights", type=Path, nargs="+", default=[], dest="weights_opt")
    ap.add_argument("--class-id", type=int, nargs="+", help="as the model was trained (default 2)")
    a = ap.parse_args(argv)
    wlist = a.weights_opt + a.weights
    if not wlist:
        ap.error("give the weights with --weights")
    import torch
    import train_stair_seg as T

    T.TARGET_IDS = tuple(a.class_id or [T.CURB_ID])
    held, allp = held_walks(a.root)
    frames = sorted((fp, mp) for fp, mp in allp if T.walk_of(fp) in held)
    labels = [truth(mp, fp) for fp, mp in frames]
    keep = [i for i, t in enumerate(labels) if t is not None]
    n_curb = sum(t == "curb" for t in labels)
    print(f"held-out walks {len(held)}, frames {len(frames)}: curb ahead {n_curb}, "
          f"clear {len(keep) - n_curb}, left out {len(frames) - len(keep)}",
          flush=True)  # fmt: skip
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = T.StairSeg([frames[i] for i in keep], target_ids=T.TARGET_IDS)
    s0, s1 = T.IMG // 2, (T.IMG // 3, 2 * (T.IMG // 3))
    walk = [T.walk_of(fp) + str(fp.parent.parent.name) for fp, _ in frames]
    is_curb = np.array([t == "curb" for t in labels])
    is_clear = np.array([t == "clear" for t in labels])
    runs = approaches(labels, walk)
    short = sum(e - k < 2 for k, e in runs)
    walks_with = len(
        {T.walk_of(frames[k][0]) for k, _ in runs}
    )  # an approach is per walk and camera
    for wpath in wlist:
        model = T.Pretrained(pretrained=False).to(dev)
        model.load_state_dict(torch.load(wpath, map_location=dev))
        model.eval()
        share = []
        with torch.no_grad():
            for b in range(0, len(data), 32):
                x = torch.stack([data[j][0] for j in range(b, min(b + 32, len(data)))]).to(dev)
                p = (torch.sigmoid(model(x)) > 0.5).float()[:, 0, s0:, s1[0] : s1[1]]
                share += p.mean(dim=(1, 2)).cpu().tolist()
        for s in SHARES:
            hit = np.zeros(len(frames), bool)  # left-out frames stay False: they break a row
            hit[keep] = np.array(share) >= s
            row = rows(hit, walk)
            print(f"{wpath.name} share {s:.3f}: found {hit[is_curb].mean():.1%} of "
                  f"{is_curb.sum()} curb-ahead frames, false on {hit[is_clear].mean():.1%} of "
                  f"{is_clear.sum()} clear | 3 in a row: found {row[is_curb].mean():.1%}, false "
                  f"{row[is_clear].mean():.1%} | approaches caught "
                  f"{caught_count(hit, walk, runs)} of {len(runs)} ({short} under 3 frames, "
                  f"from {walks_with} walks) | "
                  f"false calls {false_calls(row, labels)}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
