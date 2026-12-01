"""Which object names the phone detector can say without saying something wrong.

    python3 tools/eval_announce.py --weights yoloe-26s-mana52.pt --imgsz 640 416 \\
        --sanpo datasets/sanpo --ade ADEChallengeData2016 --doors doorhw/data --out runs/announce

The detector (mana_perception.detection.Detector, as the phone demo and the ROS node run it) looks
at every image once per --imgsz, down to --floor confidence, and its boxes are cached in
<out>/dets_<imgsz>.jsonl (delete the file, or --redo, to run it again). Each box is then judged
against the labels the data set has:

- SANPO (real walks, chest and head cameras) and ADE20K (indoor and street photos) have masks: a box
  named c is right when at least COVER of its pixels are labelled as c (CHECK says which labels
  count as c, and which neighbouring labels make it neither right nor wrong: a "chair" on a sofa).
  A box that is mostly unlabelled pixels is unknown, not wrong. Any other is wrong.
- DoorDetect has door boxes: a "door" is right when it overlaps one (IoU 0.3, or most of either
  box inside the other).

Only the classes a data set labels are judged on it; the others are not counted either way.
Thresholds are chosen on the fit part (SANPO's training walks, the first --ade-fit ADE20K training
images, DoorDetect's train and val) and reported on the held-out part (SANPO's test walks, ADE20K's
2,000 validation images, DoorDetect's test images), so the numbers reported are not the ones the
thresholds were fitted to.

For each class and threshold: right, wrong, precision, wrong boxes per image, false alarms per image
on the images with none of the class (or its neighbours) at all, and recall: the share of images
holding the class (at least MIN_SHARE of the frame) in which a right box of it was found.

Persistence (demo/server.py persistent()) is scored on SANPO's walks, whose frames are 10 video
frames apart (slower than the phone's 5 a second), without the path and distance filters the
server applies first: a frame says a class when it was seen in OBSTACLE_FRAMES of the last
OBSTACLE_WINDOW frames, by the demo's rule (any obstacle seen counts) and per class.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

COVER = 0.10  # share of a box's pixels that must be the class for it to be right
UNKNOWN = 0.5  # a box with at least this share of unlabelled pixels is unknown, not wrong
MIN_SHARE = 0.005  # an image holds a class when this share of its pixels is the class
NEAR_SHARE = 0.05  # and holds it near when this share: what the walker must hear of first
GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95
P_MIN = 0.98  # the precision a class must reach on the fit part to be named
MIN_RIGHT = 20  # and the right boxes it must have there at that threshold: fewer proves nothing
FRAMES_PER_10_MIN = 3000  # the phone's detector, about 5 frames a second

# What the code does now: an obstacle is said when its trust (confidence in good light) reaches the
# core's min_trust 0.5; stairs and doors are used from 0.3 (demo/server.py STAIRS_CONFIDENCE,
# DOOR_CONFIDENCE); any other name is only shown, from the detector's 0.3.
SPOKEN = 0.5
USED_AT = {"stairs": 0.3, "door": 0.3, "glass door": 0.3}
# The names of the demo's YOLOE list that reach the core as obstacles: those with a typical height
# (mana_perception.detection.OBSTACLE_HEIGHT_M) and those measured where they meet the floor
# (demo/server.py ON_THE_FLOOR).
SAID = [
    "person", "bicycle", "motorcycle", "car", "bus", "truck", "dog", "chair", "bench", "couch",
    "potted plant", "suitcase", "table", "desk", "wheelchair", "trash can", "traffic cone", "box",
    "pole", "pillar", "shelf", "cabinet", "backpack", "handbag", "mop", "broom", "bucket",
    "squeegee", "wiper", "plastic bag", "cable", "wet floor sign", "ladder", "cart",
]  # fmt: skip

# class ->(labels that make it right, neighbouring labels that make it neither), by data set.
# SANPO ids are labelmap.json's, ADE20K's are objectInfo150.txt's Idx (0 is unlabelled in both).
CHECK = {
    "sanpo": {
        "person": ({12}, {13}),  # pedestrian; rider
        "stairs": ({15}, {2}),  # stairs; a curb is one step
        "pole": ({24}, {22, 23, 25}),  # pole; traffic sign, traffic light, bus stop
        "car": ({21}, {13, 26}),  # vehicle; rider, bike rack
        "bus": ({21}, {13, 26}),
        "truck": ({21}, {13, 26}),
        "motorcycle": ({21, 13}, {26}),
        "bicycle": ({21, 13}, {26}),
        "dog": ({14}, set()),  # animal
    },
    "ade": {
        "person": ({13}, set()),
        "chair": ({20, 31, 32, 76}, {111, 24, 98, 70, 40}),
        "couch": ({24}, {31, 20, 32, 98, 8}),
        "table": ({16, 65, 34, 57, 74}, {46, 71, 100, 45}),
        "desk": ({34, 16, 65}, {46, 71, 100, 74}),
        "bench": ({70}, {32, 24, 20, 31}),
        "door": ({15, 59}, {36, 11}),
        "glass door": ({15, 59}, {36, 11, 9}),  # shop doors are often labelled window
        "stairs": ({54, 60, 122}, {97}),
        "pole": ({94, 88}, {43, 44, 137}),
        "pillar": ({43}, {94, 41}),
        "shelf": ({25, 63}, {11, 56, 100, 36, 45}),
        "cabinet": ({11, 36, 45, 100}, {25, 63, 56, 51, 46, 74}),
        "box": ({42}, {45, 56, 138}),
        "trash can": ({139}, {112, 113, 126}),
        "potted plant": ({18, 126, 67}, {5, 73}),
        "tv": ({90, 144, 142, 131}, {75}),
        "laptop": ({75}, {144, 142, 90}),
        "lamp": ({37, 86, 135, 83}, {88}),
        "bottle": ({99}, {136}),
        "cup": ({148}, {136}),
        "book": ({68}, {63}),
        "backpack": ({116}, {93}),  # ADE20K's "bag" is any bag
        "handbag": ({116}, {93}),
        "plastic bag": ({116}, {93}),
        "suitcase": ({116}, {93, 42}),
        "bicycle": ({128}, {117}),
        "motorcycle": ({117}, {128}),
        "car": ({21, 103}, {84, 81}),
        "bus": ({81}, {84, 103, 21}),
        "truck": ({84}, {21, 103, 81}),
        "dog": ({127}, set()),
    },
    "doors": {"door": (None, None), "glass door": (None, None)},  # judged by box overlap
}

OBSTACLE_FRAMES, OBSTACLE_WINDOW = 3, 5  # as demo/server.py


def verdict(hist, accept: set[int], neutral: set[int]) -> str:
    """r(ight), n(either), u(nknown) or w(rong) for a box whose label histogram is hist."""
    total = sum(hist)
    if total == 0:
        return "u"
    if sum(hist[i] for i in accept) >= COVER * total:
        return "r"
    if sum(hist[i] for i in neutral) >= COVER * total:
        return "n"
    return "u" if hist[0] >= UNKNOWN * total else "w"


def overlap(a, b) -> tuple[float, float]:
    """IoU of two (x1, y1, x2, y2) boxes, and the intersection over the smaller one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0, 0.0
    inter = w * h
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter), inter / min(area(a), area(b))


def box_verdict(box, truth: list) -> str:
    return "r" if any(i >= 0.3 or s >= 0.6 for i, s in (overlap(box, t) for t in truth)) else "w"


# ---- the data sets: (set, part, group, seq, image path, judge)


def sanpo_items(root: Path):
    for part, split in (("train", "fit"), ("test", "report")):
        for session in sorted((root / part).iterdir()):
            for cam in sorted(p for p in session.iterdir() if p.is_dir()):
                for f in sorted((cam / "video_frames").glob("*.png")):
                    mask = cam / "segmentation_masks" / f.name
                    if mask.exists():
                        yield "sanpo", split, session.name, int(f.stem), f, mask


def ade_items(root: Path, fit: int):
    train = sorted((root / "images" / "training").glob("*.jpg"))
    train = train[:: max(1, len(train) // fit)][:fit]  # spread: the files are in scene order
    for split, part, files in (
        ("fit", "training", train),
        ("report", "validation", sorted((root / "images" / "validation").glob("*.jpg"))),
    ):
        for f in files:
            yield "ade", split, f.stem, 0, f, root / "annotations" / part / f"{f.stem}.png"


def door_items(root: Path):
    for part, split in (("train", "fit"), ("val", "fit"), ("test", "report")):
        for f in sorted((root / "images" / part).glob("*.jpg")):
            yield "doors", split, f.stem, 0, f, root / "labels" / part / f"{f.stem}.txt"


def judge_image(kind: str, image, labels: Path, dets) -> tuple[dict, list]:
    """The share of the image holding each checked class (0 when absent but a neighbour is there,
    missing when neither is), and each detection with its verdict (x: not checkable here)."""
    import numpy as np
    from PIL import Image

    w, h = image.size
    table = CHECK[kind]
    if kind == "doors":
        truth = []
        for line in labels.read_text().splitlines() if labels.exists() else []:
            k, cx, cy, bw, bh = (float(v) for v in line.split())
            if int(k) == 0:
                cx, cy, bw, bh = cx * w, cy * h, bw * w, bh * h
                truth.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        share = max(((t[2] - t[0]) * (t[3] - t[1]) / (w * h) for t in truth), default=None)
        present = {c: share for c in table if share is not None}
        out = []
        for label, conf, *box in dets:
            v = box_verdict(box, truth) if label in table else "x"
            out.append([label, conf, v, *box])
        return present, out
    with Image.open(labels) as m:
        mask = np.asarray(m)
    if mask.ndim == 3:
        mask = mask[..., 0]  # SANPO: the class id is in the red channel
    counts = np.bincount(mask.ravel(), minlength=256)
    present = {}
    for c, (accept, neutral) in table.items():
        a = counts[list(accept)].sum() / mask.size
        if a > 0 or counts[list(neutral)].sum() > 0:
            present[c] = float(a)
    out = []
    for label, conf, x1, y1, x2, y2 in dets:
        v = "x"
        if label in table:
            crop = mask[max(0, int(y1)) : int(y2) + 1, max(0, int(x1)) : int(x2) + 1]
            v = verdict(np.bincount(crop.ravel(), minlength=256).tolist(), *table[label])
        out.append([label, conf, v, x1, y1, x2, y2])
    return present, out


def detect_all(detector, items, floor: float, cache: Path) -> None:
    from PIL import Image

    with cache.open("w") as out:
        for n, (kind, split, group, seq, path, labels) in enumerate(items):
            with Image.open(path) as im:
                image = im.convert("RGB")
            found = detector.detect_image(image, conf=floor)
            dets = [[d.label, round(d.confidence, 4), d.x1, d.y1, d.x2, d.y2] for d in found]
            present, dets = judge_image(kind, image, labels, dets)
            rec = {"set": kind, "split": split, "group": group, "seq": seq, "image": path.name}
            out.write(json.dumps({**rec, "present": present, "dets": dets}) + "\n")
            if n % 500 == 0:
                print(f"  {n} images", flush=True)


# ---- scoring


def score(records: list[dict], cls: str, t: float) -> dict:
    """Counts for one class at one threshold, over the images whose set can check it."""
    s = dict(images=0, right=0, wrong=0, neither=0, unknown=0, negatives=0, false_alarms=0)
    s.update(positives=0, found=0, near=0, near_found=0)
    for r in records:
        if cls not in CHECK[r["set"]]:
            continue
        s["images"] += 1
        kept = [d for d in r["dets"] if d[0] == cls and d[1] >= t]
        for d in kept:
            s[{"r": "right", "w": "wrong", "n": "neither", "u": "unknown"}[d[2]]] += 1
        share = r["present"].get(cls)
        hit = any(d[2] == "r" for d in kept)
        if share is None:
            s["negatives"] += 1
            s["false_alarms"] += sum(d[2] == "w" for d in kept)
        elif share >= MIN_SHARE:
            s["positives"] += 1
            s["found"] += hit
            if share >= NEAR_SHARE:
                s["near"] += 1
                s["near_found"] += hit
    judged = s["right"] + s["wrong"]
    s["precision"] = s["right"] / judged if judged else None
    s["recall"] = s["found"] / s["positives"] if s["positives"] else None
    s["near_recall"] = s["near_found"] / s["near"] if s["near"] else None
    s["wrong_per_image"] = s["wrong"] / s["images"] if s["images"] else None
    s["false_alarms_per_image"] = s["false_alarms"] / s["negatives"] if s["negatives"] else None
    return s


def choose(fits: list[list[dict]], cls: str, start: float, p_min: float = P_MIN):
    """The lowest threshold from start up at which, on every fit set (one per image size), the
    class's precision reaches p_min with at least MIN_RIGHT right boxes; None when there is none."""
    for t in (g for g in GRID if g >= start - 1e-9):
        rows = [score(f, cls, t) for f in fits]
        if all(r["right"] >= MIN_RIGHT and r["precision"] >= p_min for r in rows):
            return t
    return None


def said(records: list[dict], thresholds: dict) -> dict:
    """Over SANPO and ADE20K images: the obstacle names (SAID) that would be said, per image, as
    right, wrong, or not checkable (a class the set does not label, or a box on a neighbour or
    on unlabelled pixels)."""
    out = {"images": 0, "right": 0, "wrong": 0, "unchecked": 0}
    for r in records:
        if r["set"] == "doors":
            continue
        out["images"] += 1
        for label, conf, v, *_ in r["dets"]:
            t = thresholds.get(label)
            if label in SAID and t is not None and conf >= t:
                out[{"r": "right", "w": "wrong"}.get(v, "unchecked")] += 1
    for k in ("right", "wrong", "unchecked"):
        out[f"{k}_per_image"] = out[k] / out["images"] if out["images"] else None
    return out


def persistence(records: list[dict], thresholds: dict) -> dict:
    """Frames of SANPO walks in which a wrong name would be said: on every frame it is seen, by the
    demo's rule (any named obstacle in OBSTACLE_FRAMES of the last OBSTACLE_WINDOW frames), and
    by the same rule per class. A frame counts as wrong for a class when every box of it there
    that can be judged is wrong. Also each count per 10 minutes at the phone's frame rate."""
    walks = defaultdict(list)
    for r in records:
        if r["set"] == "sanpo":
            walks[r["group"]].append(r)
    out = {"single": 0, "demo_rule": 0, "per_class": 0, "frames": 0, "walks": len(walks)}
    for frames in walks.values():
        frames.sort(key=lambda r: r["seq"])
        seen_any, seen = [], defaultdict(list)
        for r in frames:
            out["frames"] += 1
            named = defaultdict(list)
            for d in r["dets"]:
                t = thresholds.get(d[0])
                if t is not None and d[1] >= t:
                    named[d[0]].append(d[2])
            seen_any.append(bool(named))
            for cls in set(seen) | set(named):
                seen[cls].append(cls in named)
            held_any = sum(seen_any[-OBSTACLE_WINDOW:]) >= OBSTACLE_FRAMES
            for cls, vs in named.items():
                judged = [v for v in vs if v in "rw"]
                if not judged or "r" in judged:
                    continue
                out["single"] += 1
                out["demo_rule"] += held_any
                out["per_class"] += sum(seen[cls][-OBSTACLE_WINDOW:]) >= OBSTACLE_FRAMES
    for k in ("single", "demo_rule", "per_class"):
        rate = out[k] / out["frames"] * FRAMES_PER_10_MIN if out["frames"] else None
        out[f"{k}_per_10_min"] = rate
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", default="yoloe-26s-mana52.pt")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 416])
    ap.add_argument("--sanpo", type=Path)
    ap.add_argument("--ade", type=Path)
    ap.add_argument("--ade-fit", type=int, default=3000, help="ADE20K training images to fit on")
    ap.add_argument("--doors", type=Path, help="DoorDetect in YOLO form (class 0 door)")
    ap.add_argument("--floor", type=float, default=0.25, help="lowest confidence kept")
    ap.add_argument("--out", type=Path, default=Path("runs/announce"))
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    data = {}
    for size in a.imgsz:
        cache = a.out / f"dets_{size}.jsonl"
        if a.redo or not cache.exists():
            from mana_perception.detection import Detector

            detector = Detector.load(a.weights, size)
            if detector is None:
                print(f"cannot load {a.weights}")
                return 2
            items = []
            if a.sanpo:
                items += list(sanpo_items(a.sanpo))
            if a.ade:
                items += list(ade_items(a.ade, a.ade_fit))
            if a.doors:
                items += list(door_items(a.doors))
            print(f"imgsz {size}: {len(items)} images", flush=True)
            detect_all(detector, items, a.floor, cache)
        data[size] = [json.loads(line) for line in cache.read_text().splitlines()]
    report = run(data)
    (a.out / "announce.json").write_text(json.dumps(report, indent=1) + "\n")
    print(tables(report))
    return 0


def run(data: dict) -> dict:
    sizes = sorted(data, reverse=True)
    fit = {s: [r for r in data[s] if r["split"] == "fit"] for s in sizes}
    held = {s: [r for r in data[s] if r["split"] == "report"] for s in sizes}
    classes = sorted({c for table in CHECK.values() for c in table})
    count = lambda part: {k: sum(r["set"] == k for r in part) for k in CHECK}  # noqa: E731
    report = {
        "sizes": sizes,
        "images": {"fit": count(fit[sizes[0]]), "report": count(held[sizes[0]])},
        "rule": {"p_min": P_MIN, "min_right": MIN_RIGHT, "cover": COVER},
        "classes": {},
    }
    for cls in classes:
        now = USED_AT.get(cls, SPOKEN)
        chosen = choose([fit[s] for s in sizes], cls, now)
        row = {"now": now, "chosen": chosen, "sizes": {}}
        for s in sizes:
            row["sizes"][s] = {
                "fit_now": score(fit[s], cls, now),
                "now": score(held[s], cls, now),
                "chosen": None if chosen is None else score(held[s], cls, chosen),
                "sweep": {t: score(held[s], cls, t) for t in GRID},
            }
        report["classes"][cls] = row
    named_now = {c: USED_AT.get(c, SPOKEN) for c in SAID}
    named_new = {c: r["chosen"] for c, r in report["classes"].items() if r["chosen"] and c in SAID}
    report["named"] = named_new  # what mana_perception.detection.NAME_CONFIDENCE is to hold
    report["said"] = {
        s: {"now": said(held[s], named_now), "chosen": said(held[s], named_new)} for s in sizes
    }
    report["persistence"] = {
        s: {"now": persistence(data[s], named_now), "chosen": persistence(data[s], named_new)}
        for s in sizes
    }
    return report


def tables(report: dict) -> str:
    def f(v, p=2):
        return "-" if v is None else f"{v:.{p}f}"

    lines = [f"Images: {json.dumps(report['images'])}, rule {json.dumps(report['rule'])}", ""]
    for s in report["sizes"]:
        lines += [
            f"## imgsz {s}, held-out part",
            "",
            "| Class | Now | Wrong | P | R | R near | Chosen | Wrong | P | R | R near | FA/img |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cls, row in report["classes"].items():
            n, c = row["sizes"][s]["now"], row["sizes"][s]["chosen"] or {}
            lines.append(
                f"| {cls} | {row['now']} | {n['wrong']} | {f(n['precision'])} | "
                f"{f(n['recall'])} | {f(n['near_recall'])} | {row['chosen'] or 'not named'} | "
                f"{c.get('wrong', '-')} | {f(c.get('precision'))} | {f(c.get('recall'))} | "
                f"{f(c.get('near_recall'))} | {f(c.get('false_alarms_per_image'), 4)} |"
            )
        lines += ["", f"Obstacle names said: {json.dumps(report['said'][s])}"]
        lines += ["", f"Persistence on SANPO walks: {json.dumps(report['persistence'][s])}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
