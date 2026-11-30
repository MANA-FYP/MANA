"""Mendeley's RGB-D stair dataset, converted to the layout tools/train_stair_seg.py reads.

    python3 tools/prep_mendeley_stairs.py --out datasets/mendeley_stairs
    python3 tools/train_stair_seg.py --root datasets/sanpo --extra-root datasets/mendeley_stairs ...

The set: "RGB-D stair dataset" (Beihang University, DOI 10.17632/6kffmjt7g2.1, CC BY 4.0). Its
train and val folders have `images/`, `depthes/`, `labels/` (stair lines) and `segmentations/`
(512 x 512 grey: 128 riser, 255 tread, 0 background); its test folder has no masks, so none of it
is used and this set is only ever *training* data: the held-out number stays SANPO's test walks,
comparable to the RGB-only 0.34.

It is fetched through Mendeley's public API: the dataset listing carries, for each file, a
`content_details.download_url`. The listing has folder ids but not folder names, so each folder
is told from its first file (colour image, grey mask with only 0/128/255, depth image) and the
masks are matched to their colour and depth folders by file name. What it found is printed.

Written out as SANPO lays it out (session = a block of 60 files, so --val-walks has walks to
hold out): <out>/train/<session>/camera_mendeley/{video_frames,segmentation_masks,depth_npy}.
Stairs are red channel 15 in the mask, as in SANPO. The page does not say how depth is encoded:
16-bit images are read as millimetres, 8-bit ones as 0..255 over --depth-range metres; check the
printed depth range and pass --depth-scale (metres per unit) if it is wrong. Training with
`--depth-channel --depth-source dav2` (the default) does not use this depth at all.

Caveats. Depth holes (value 0) are written as NaN, not 0 m, so they are invalid, not a surface.
The units of the 8-bit depth are unknown (the page does not say): the 0..255 over --depth-range
reading is a guess. Riser (128) and tread (255) are merged into one stairs class here. The frames
are close-ups of stairs, a domain shift from SANPO's walking views. The set is derived from
"Stair dataset with depth maps" (Wang et al., 2023): that upstream licence must be checked
before derived use, whatever Mendeley's CC BY 4.0 says.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATASET = "6kffmjt7g2"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET}"


def _request(url: str) -> urllib.request.Request:
    """Python's default user agent gets 403 Forbidden from Mendeley (lab PC, 30 Nov)."""
    return urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset download)"})


STAIR_ID = 15  # as tools/train_stair_seg.py
BLOCK = 60  # files per session


def role_of(path: Path) -> str:
    """What a downloaded file is: image, depth, seg, or other (label text, point cloud...)."""
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        return "other"
    im = Image.open(path)
    if im.mode in ("RGB", "RGBA", "P"):
        return "image"
    vals = set(np.unique(np.asarray(im)).tolist())
    return "seg" if vals <= {0, 128, 255} else "depth"


def folder_roles(listing: list[dict], fetch) -> dict[str, str]:
    """folder id -> role, from the first image file of each folder (fetch(entry) -> local path)."""
    first: dict[str, dict] = {}
    for e in listing:
        if Path(e["filename"]).suffix.lower() in (".png", ".jpg", ".jpeg"):
            first.setdefault(e["folder_id"], e)
    return {fid: role_of(fetch(e)) for fid, e in first.items()}


def stems(listing: list[dict], folder: str) -> set[str]:
    return {Path(e["filename"]).stem for e in listing if e["folder_id"] == folder}


def match_folders(
    listing: list[dict], roles: dict[str, str]
) -> list[tuple[str, str | None, str | None]]:
    """(seg folder, its colour folder, its depth folder) for each mask folder: the colour and
    depth folder with the most file names in common."""
    by_role = defaultdict(list)
    for fid, r in roles.items():
        by_role[r].append(fid)
    out = []
    for seg in by_role["seg"]:
        s = stems(listing, seg)

        def best(role: str, s=s) -> str | None:
            c = sorted(by_role[role], key=lambda f: -len(s & stems(listing, f)))
            return c[0] if c and s & stems(listing, c[0]) else None

        out.append((seg, best("image"), best("depth")))
    return out


def depth_metres(path: Path, scale: float | None, rng_m: float) -> np.ndarray | None:
    im = Image.open(path)
    if im.mode in ("RGB", "RGBA", "P"):
        return None  # a colour-mapped depth: not a measurement
    a = np.asarray(im).astype(np.float32)
    if scale is None:
        scale = 0.001 if a.max() > 255 else rng_m / 255.0
    m = a * scale
    m[a == 0] = np.nan  # 0 is a hole (no reading), not a surface at 0 m
    return m.astype(np.float16)


def convert(rgb: Path, seg: Path, depth: Path | None, cam: Path, stem: str, scale, rng_m) -> bool:
    for d in ("video_frames", "segmentation_masks", "depth_npy"):
        (cam / d).mkdir(parents=True, exist_ok=True)
    s = np.asarray(Image.open(seg).convert("L"))
    mask = np.zeros((*s.shape, 3), np.uint8)
    mask[..., 0] = np.where(s > 0, STAIR_ID, 0)
    Image.open(rgb).convert("RGB").save(cam / "video_frames" / f"{stem}.png")
    Image.fromarray(mask).save(cam / "segmentation_masks" / f"{stem}.png")
    if depth is not None and (m := depth_metres(depth, scale, rng_m)) is not None:
        np.save(cam / "depth_npy" / f"{stem}.npy", m)
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("datasets/mendeley_stairs"))
    ap.add_argument("--cache", type=Path, help="where downloads go (default: <out>/_download)")
    ap.add_argument("--listing", type=Path, help="a saved copy of the API listing (offline)")
    ap.add_argument("--depth-scale", type=float, help="metres per depth-image unit")
    ap.add_argument("--depth-range", type=float, default=10.0, help="metres for 255, 8-bit depth")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    cache = a.cache or a.out / "_download"
    cache.mkdir(parents=True, exist_ok=True)

    if a.listing:
        listing = json.loads(a.listing.read_text())["files"]
    else:
        try:
            with urllib.request.urlopen(_request(API), timeout=120) as r:
                listing = json.load(r)["files"]
        except Exception as e:  # no network, or the API moved
            print(f"cannot read Mendeley's listing {API}: {e}", file=sys.stderr)
            return 1

    def fetch(e: dict) -> Path:
        p = cache / e["folder_id"] / e["filename"]
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(_request(e["content_details"]["download_url"])) as r:
                p.write_bytes(r.read())
        return p

    roles = folder_roles(listing, fetch)
    print("folders:", dict(Counter(roles.values())), flush=True)
    groups = match_folders(listing, roles)
    if not groups:
        print(
            "no folder of masks found: the dataset's layout is not what this expects",
            file=sys.stderr,
        )
        return 1
    n = nd = 0
    for gi, (seg, img, dep) in enumerate(groups):
        by = {
            f: {Path(e["filename"]).stem: e for e in listing if e["folder_id"] == f}
            for f in (seg, img, dep)
            if f
        }
        names = sorted(set(by[seg]) & set(by.get(img, {})))
        print(f"folder {gi}: {len(names)} frames, depth {'yes' if dep else 'no'}", flush=True)

        def work(item, by=by, img=img, dep=dep, seg=seg, gi=gi):
            k, stem = item
            cam = a.out / "train" / f"mendeley_{gi}_{k // BLOCK:03d}" / "camera_mendeley"
            d = fetch(by[dep][stem]) if dep and stem in by[dep] else None
            return convert(
                fetch(by[img][stem]),
                fetch(by[seg][stem]),
                d,
                cam,
                stem,
                a.depth_scale,
                a.depth_range,
            )

        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(work, enumerate(names)))
        n += len(res)
        nd += sum(res)
    print(f"wrote {n} frames, {nd} with depth, to {a.out}")
    sample = sorted(a.out.glob("train/*/*/depth_npy/*.npy"))[:50]
    if sample:
        v = np.concatenate([np.load(p).ravel() for p in sample]).astype(np.float32)
        ok = v[np.isfinite(v)]  # holes (NaN) left out
        if ok.size:
            print(
                f"depth over 50 frames (metres, {1 - ok.size / v.size:.1%} holes left out): "
                f"min {ok.min():.2f} median {np.median(ok):.2f} max {ok.max():.2f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
