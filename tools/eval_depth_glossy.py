"""Score a depth model (the demo's, or a fine-tuned one) on glossy floors, glass and plain scenes.

    python3 tools/eval_depth_glossy.py --model runs/depth_glossy/seed0/model --booster-cache C \\
        --glossy ~/route/glossy_eval --train-frames ~/route/glossy_train \\
        --sanpo datasets/sanpo --out result.json

Three scores, each skipped when its data is not given:

  Booster held-out scenes (tools/finetune_depth_glossy.py --prepare-only caches them): AbsRel and
      delta1 in metres, raw and with the median scale of each picture removed (the demo scales
      the depth to the floor itself, so the second one is what the demo sees), over all labelled
      pixels and over the pixels of the material mask (anything but 0: glass or mirror; the mask
      codes
      are the dataset's, read from its README).
  False drops on glossy frames: --glossy is a folder of recordings (demo/recording.py) of ground
      that has NO drop, stairs down or edge in it (a glossy corridor). Each frame goes through the
      demo's depth model, tilt and ground reader (demo.depth.Reader, as the server does), and a
      frame whose ground reads DROP or STAIRS_DOWN is a false drop. Reported per frame that has a
      reading, and also the share of frames with a reading at all.
  No regression on plain scenes: SANPO test frames with stereo depth (tools/fetch_sanpo_depth.py),
      the project's existing depth set, same AbsRel and delta1.

The model is loaded with the demo's own DepthModel.load, so this scores what the phone demo would
run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from finetune_depth_glossy import check_disjoint  # noqa: E402

from demo import depth as dz  # noqa: E402
from demo import recording  # noqa: E402

dp = dz.dp
MIN_M, MAX_M = 0.1, 20.0


def depth_scores(pred: np.ndarray, gt: np.ndarray, region: np.ndarray | None = None) -> dict | None:
    """AbsRel and delta1 of pred against gt over the labelled pixels (0 = no label), raw and with
    pred scaled by the median ratio. None when too few pixels count."""
    ok = (gt > MIN_M) & (gt < MAX_M) & (pred > 0) & np.isfinite(pred)
    if region is not None:
        ok &= region
    if ok.sum() < 50:
        return None
    p, g = pred[ok].astype(np.float64), gt[ok].astype(np.float64)
    out = {}
    for name, q in (("raw", p), ("scaled", p * np.median(g / p))):
        out[name] = {
            "absrel": float(np.mean(np.abs(q - g) / g)),
            "d1": float(np.mean(np.maximum(q / g, g / q) < 1.25)),
        }
    return out


def mean_scores(rows: list[dict]) -> dict:
    """Average per-picture scores, each picture counting once."""
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        **{
            f"{k}_{m}": float(np.mean([r[k][m] for r in rows]))
            for k in ("raw", "scaled")
            for m in ("absrel", "d1")
        },
    }


def resize_to(a: np.ndarray, shape, nearest=True) -> np.ndarray:
    from PIL import Image

    im = Image.fromarray(a.astype(np.float32) if a.dtype != np.uint8 else a)
    return np.asarray(im.resize((shape[1], shape[0]), Image.NEAREST if nearest else Image.BILINEAR))


def jpeg_of(rgb: np.ndarray) -> bytes:
    import io

    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=95)
    return b.getvalue()


def eval_booster(model, cache: Path) -> dict:
    allp, tom = [], []
    for f in sorted(cache.glob("val/*.npz")) + sorted(cache.glob("test/*.npz")):
        d = np.load(f)
        pred = model.estimate(jpeg_of(d["image"]))
        gt = resize_to(d["depth"].astype(np.float32), pred.shape)
        cat = resize_to(d["cat"], pred.shape)
        for rows, region in ((allp, None), (tom, cat > 0)):
            s = depth_scores(pred, gt, region)
            if s:
                rows.append(s)
    return {"all": mean_scores(allp), "tom": mean_scores(tom)}


def eval_sanpo(model, root: Path, every: int = 1, limit: int = 300) -> dict:
    from PIL import Image

    rows = []
    frames = sorted(root.glob("test/*/*/depth_npy/*.npy"))[:: max(1, every)][:limit]
    for npy in frames:
        photo = npy.parent.parent / "video_frames" / (npy.stem + ".png")
        if not photo.exists():
            continue
        with Image.open(photo) as im:
            pred = model.estimate(jpeg_of(np.asarray(im.convert("RGB"))))
        s = depth_scores(pred, resize_to(np.load(npy).astype(np.float32), pred.shape))
        if s:
            rows.append(s)
    return mean_scores(rows)


def eval_false_drops(model, folder: Path) -> dict:
    """Frames of ground with no drop in it, read as the server reads them. A recording's frames go
    in
    order through one Reader (it holds the scale learned from level floor), the tilt from the latest
    motion message."""

    bad, read, total = 0, 0, 0
    for rec in sorted(p.parent for p in folder.rglob("session.jsonl")):
        reader, gravity = dz.Reader(dz.Mount()), None
        for n, line in enumerate(recording.read(rec)):
            msg = line.get("msg", {})
            if msg.get("type") == "motion" and "ax" in msg:
                gravity = (msg["ax"], msg["ay"], msg["az"])
            if "frame" not in line:
                continue
            jpg = (rec / line["frame"]).read_bytes()
            seen = reader.read(
                model.estimate(jpg), None if gravity is None else dz.camera_pitch(*gravity), n
            )
            total += 1
            if seen.reading is not None:
                read += 1
                bad += seen.reading.ground in (dp.DROP, dp.STAIRS_DOWN)
    return {
        "frames": total,
        "with_reading": read,
        "false_drop_frames": bad,
        "false_drop_rate": bad / read if read else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--model", default=dz.MODEL, help="the demo's default, or a folder from the fine-tune"
    )
    ap.add_argument("--booster-cache", type=Path)
    ap.add_argument("--glossy", type=Path, help="recordings of ground with no drop in it")
    ap.add_argument(
        "--train-frames",
        type=Path,
        help="the --frames the model was fine-tuned on: refused if it shares a recording with "
        "--glossy",
    )
    ap.add_argument("--sanpo", type=Path)
    ap.add_argument("--sanpo-limit", type=int, default=300)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.train_frames and a.glossy:
        check_disjoint(a.train_frames, a.glossy)

    m = dz.DepthModel.load(a.model)
    if m is None:
        raise SystemExit(f"cannot load {a.model}")
    result = {"model": a.model}
    if a.booster_cache and a.booster_cache.exists():
        result["booster"] = eval_booster(m, a.booster_cache)
    if a.glossy and a.glossy.exists():
        result["glossy"] = eval_false_drops(m, a.glossy)
    if a.sanpo and a.sanpo.exists():
        result["sanpo"] = eval_sanpo(m, a.sanpo, limit=a.sanpo_limit)
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
