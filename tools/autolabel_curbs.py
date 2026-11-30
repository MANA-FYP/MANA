"""Pre-label curbs and stairs going down with an open-vocabulary detector and a promptable
segmenter, for a person to check a sample of.

    python3 tools/autolabel_curbs.py --frames datasets/sanpo/train --out runs/autolabel \
        --max-frames 2000
    # a person marks runs/autolabel/check.csv (ok or bad per row), then:
    python3 tools/autolabel_curbs.py --out runs/autolabel --score-check runs/autolabel/check.csv

Grounding DINO is asked for "curb", "road edge", "stairs going down" and "step down"; each box
it returns goes to SAM 2 as a prompt, and the mask becomes a YOLO-seg polygon. Classes: 0 curb
("curb", "road edge"), 1 stairs_down ("stairs going down", "step down"), 2 stairs_unknown (a
bare "stairs" or "step": the direction is not known, it may be stairs up, so it is not used for
training until a person has checked it). No auto-label is trained on before the precision sample
is scored, including a check for stairs-up frames labelled stairs_down. It writes
<out>/labels/<frame>.txt (YOLO-seg; <frame> is its path under --frames joined by _, as SANPO
numbers frames within each session), <out>/labels.csv (frame, class, score, the phrase),
<out>/contact_sheet.jpg (a seeded random 50 labelled frames, numbered, masks drawn) and
<out>/check.csv (one row per label of those 50: fill the last column with ok or bad). These are
machine labels: nothing here has been looked at until check.csv is filled, and the precision
that --score-check prints is for the sample only (with a 95 percent Wilson interval), not for the
whole run.

Models, pinned to a commit (research use allowed: both Apache-2.0):
  IDEA-Research/grounding-dino-base  12bdfa3120f3e7ec7b434d90674b3396eccf88eb  Apache-2.0
  facebook/sam2.1-hiera-small        ee5bba1d82bb8749febdf90f45e84b687142ba03  Apache-2.0
Needs torch and a transformers release that has Sam2Model (5.x); the GPU is shared, so the
process stays under 10 GB.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DINO = ("IDEA-Research/grounding-dino-base", "12bdfa3120f3e7ec7b434d90674b3396eccf88eb")
SAM = ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03")
PROMPTS = ["curb", "road edge", "stairs going down", "step down"]
NAMES = ["curb", "stairs_down", "stairs_unknown"]
SHEET_N = 50
COLS = (255, 160, 0), (0, 200, 255), (200, 200, 200)


def class_of(phrase: str) -> int | None:
    """Grounding DINO's phrase for a box -> 0 curb, 1 stairs_down, 2 stairs_unknown (None: not one
    we asked for). A phrase can be a merge of the prompts (it returns word spans), so look for the
    key words. Direction comes only from the explicit prompts ("stairs going down", "step down"):
    a bare "stairs" or "step" could be stairs up, so it is stairs_unknown."""
    p = phrase.lower()
    if "stair" in p or "step" in p:
        return 1 if "down" in p else 2
    if "curb" in p or "edge" in p:
        return 0
    return None


def polygon(mask: np.ndarray, eps: float = 0.003) -> list[float] | None:
    """The largest outline of a boolean mask as a YOLO-seg polygon (x y ... in 0..1), or None."""
    import cv2

    h, w = mask.shape
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True)[:, 0, :]
    if len(c) < 3:
        return None
    return [float(v) for x, y in c for v in (x / w, y / h)]


# TODO(#305): use the shared Wilson interval from mana_core.stats once it is on main.
def wilson(ok: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = ok / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def precision_from_check(path: Path) -> str:
    """check.csv with a verdict (ok or bad) in its last column -> a precision line per class."""
    rows = [r for r in csv.reader(path.open()) if r][1:]
    out = []
    for cls in (*NAMES, None):
        sel = [r for r in rows if cls is None or r[1] == cls]
        ok = sum(r[-1].strip().lower() == "ok" for r in sel)
        bad = sum(r[-1].strip().lower() == "bad" for r in sel)
        n = ok + bad
        if n == 0:
            continue
        lo, hi = wilson(ok, n)
        out.append(
            f"{cls or 'all':12s} checked {n:3d}  ok {ok:3d}  precision {ok / n:.2f} "
            f"(95% {lo:.2f} to {hi:.2f})"
        )
    skipped = sum(r[-1].strip().lower() not in ("ok", "bad") for r in rows)
    out.append(f"{skipped} rows had no verdict and are not counted")
    return "\n".join(out)


def contact_sheet(items: list[tuple[Path, list[tuple[int, list[float]]]]], out: Path) -> None:
    """items: (frame, [(class, polygon)]); numbered tiles, masks filled, 5 per row."""
    tw, th, cols = 320, 180, 5
    rows = -(-len(items) // cols)
    sheet = Image.new("RGB", (cols * tw, rows * th))
    for k, (fp, polys) in enumerate(items):
        tile = Image.open(fp).convert("RGB").resize((tw, th))
        over = ImageDraw.Draw(tile, "RGBA")
        for cls, poly in polys:
            pts = [(poly[i] * tw, poly[i + 1] * th) for i in range(0, len(poly), 2)]
            over.polygon(pts, fill=(*COLS[cls], 110), outline=COLS[cls])
        over.rectangle((0, 0, 34, 16), fill=(0, 0, 0, 200))
        over.text((3, 2), str(k), fill=(255, 255, 255))
        sheet.paste(tile, ((k % cols) * tw, (k // cols) * th))
    sheet.save(out, quality=88)


def find_frames(root: Path, cap: int, seed: int) -> list[Path]:
    """Images under root (only those in a video_frames folder when there is one), a seeded
    random `cap` of them."""
    fs = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    fs = [p for p in fs if "video_frames" in p.parts] or fs
    random.Random(seed).shuffle(fs)
    return fs[:cap]


def frame_name(fp: Path, root: Path) -> str:
    """A frame's name in the outputs: its path under --frames, joined by _ and without the suffix
    (t1/camera_chest/video_frames/000000.png -> t1_camera_chest_video_frames_000000). SANPO
    numbers frames within each session, so the file name alone is not unique."""
    return "_".join(fp.relative_to(root).with_suffix("").parts)


def save_labels(out: Path, root: Path, fp: Path, polys: list[tuple[int, list[float]]]) -> None:
    lines = [f"{c} " + " ".join(f"{v:.5f}" for v in poly) for c, poly in polys]
    (out / "labels" / f"{frame_name(fp, root)}.txt").write_text("\n".join(lines) + "\n")


def write_tables(out: Path, root: Path, rows, labelled, seed: int) -> list:
    """labels.csv (rows: frame path, class, score, phrase), the contact sheet and check.csv of a
    seeded sample of the labelled frames; frames named by frame_name. Returns the sample."""
    with (out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "class", "score", "phrase"])
        w.writerows([(frame_name(fp, root), *r) for fp, *r in rows])
    sample = random.Random(seed).sample(labelled, min(SHEET_N, len(labelled)))
    if sample:
        contact_sheet(sample, out / "contact_sheet.jpg")
        with (out / "check.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tile", "class", "frame", "verdict"])
            for k, (fp, polys) in enumerate(sample):
                for cls, _ in polys:
                    w.writerow([k, NAMES[cls], frame_name(fp, root), ""])
    return sample


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--frames",
        type=Path,
        help="a folder of frames (searched for video_frames/, or its own images)",
    )
    ap.add_argument("--out", type=Path, default=Path("runs/autolabel"))
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--box-threshold", type=float, default=0.35)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--score-check", type=Path, help="a filled-in check.csv: print the precision and stop"
    )
    a = ap.parse_args(argv)

    if a.score_check:
        print(precision_from_check(a.score_check))
        return 0
    if not a.frames or not a.frames.is_dir():
        print(f"no frames folder: {a.frames}", file=sys.stderr)
        return 1
    frames = find_frames(a.frames, a.max_frames, a.seed)
    if not frames:
        print(f"no images under {a.frames}", file=sys.stderr)
        return 1

    import torch

    try:
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            Sam2Model,
            Sam2Processor,
        )
    except ImportError as e:
        print(
            f"this transformers has no Grounding DINO or SAM 2 ({e}): upgrade it", file=sys.stderr
        )
        return 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, 10 / total))
    dp = AutoProcessor.from_pretrained(DINO[0], revision=DINO[1])
    dm = (
        AutoModelForZeroShotObjectDetection.from_pretrained(DINO[0], revision=DINO[1])
        .eval()
        .to(dev)
    )
    sp = Sam2Processor.from_pretrained(SAM[0], revision=SAM[1])
    sm = Sam2Model.from_pretrained(SAM[0], revision=SAM[1]).eval().to(dev)
    text = ". ".join(PROMPTS) + "."

    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    rows: list[tuple[Path, str, float, str]] = []
    labelled: list[tuple[Path, list[tuple[int, list[float]]]]] = []
    for n, fp in enumerate(frames):
        img = Image.open(fp).convert("RGB")
        with torch.inference_mode():
            inp = dp(images=img, text=text, return_tensors="pt").to(dev)
            out = dm(**inp)
            kw = dict(text_threshold=a.text_threshold, target_sizes=[img.size[::-1]])
            try:
                res = dp.post_process_grounded_object_detection(
                    out, inp.input_ids, threshold=a.box_threshold, **kw
                )[0]
            except TypeError:  # older transformers: box_threshold
                res = dp.post_process_grounded_object_detection(
                    out, inp.input_ids, box_threshold=a.box_threshold, **kw
                )[0]
            phrases = res.get("text_labels", res.get("labels"))
            keep = [
                (b, float(s), str(p))
                for b, s, p in zip(res["boxes"], res["scores"], phrases, strict=True)
                if class_of(str(p)) is not None
            ]
            polys: list[tuple[int, list[float]]] = []
            if keep:
                boxes = [[[float(v) for v in b] for b, _, _ in keep]]
                si = sp(images=img, input_boxes=boxes, return_tensors="pt").to(dev)
                so = sm(**si, multimask_output=False)
                masks = sp.post_process_masks(so.pred_masks.cpu(), si["original_sizes"])[0]
                for (_, s, p), m in zip(keep, masks, strict=True):
                    poly = polygon(m[0].numpy().astype(bool))
                    if poly:
                        polys.append((class_of(p), poly))
                        rows.append((fp, NAMES[class_of(p)], round(s, 3), p))
        if polys:
            save_labels(a.out, a.frames, fp, polys)
            labelled.append((fp, polys))
        if n % 100 == 0:
            print(f"{n}/{len(frames)} frames, {len(labelled)} with a label", flush=True)

    sample = write_tables(a.out, a.frames, rows, labelled, a.seed)
    counts = {n: sum(r[1] == n for r in rows) for n in NAMES}
    print(
        f"{len(frames)} frames, {len(labelled)} with a label, labels {counts}; "
        f"sheet of {len(sample)}: {a.out}/contact_sheet.jpg"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
