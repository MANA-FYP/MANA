"""Score object detectors on the SANPO test part, the same way for every model (#49, #51).

    python3 tools/eval_detector.py --data datasets/sanpo_yolo --weights yolo26n.pt yoloe-26n-mana.pt
    python3 tools/eval_detector.py --data datasets/sanpo_yolo --weights runs/yolo26s/best.pt \\
        --imgsz 640 --json docs/eval/yolo26s.json

--data is the folder tools/sanpo_to_yolo.py writes. Each frame goes through
mana_perception.detection.Detector.detect_image, the call the ROS node and the phone demo make, so
the scores and times are those of the detector MANA runs.

Zero-shot models (YOLO26n on COCO, the demo's open-vocabulary YOLOE-26) do not use SANPO's class
names, so a fixed table, TO_SANPO, says which of their names count as which SANPO class. A model
fine-tuned on SANPO already uses SANPO's names. Only the SANPO classes a model can name are scored
for it; the others are listed as "not named". A prediction that overlaps a box of a neighbouring
class (a "person" on a SANPO "rider") is neither right nor wrong and is left out.

For each class: the objects in the test part, AP at IoU 0.5 (all-point, as VOC and Ultralytics
compute it), and the precision and recall at each --conf: 0.3, the lowest confidence the node
keeps (and the demo's stairs use), and 0.5, the lowest that becomes an obstacle (the node's
min_confidence, the core's min_trust). For stairs, at the first of them, also
the recall per session: the share of each test walk's stairs frames in which a staircase was found,
averaged over the walks, because neighbouring frames of one walk are near copies. The time per
frame is the median on this machine, after a warm-up.

SANPO's boxes come from its masks, so they include objects far off and a few pixels high. What MANA
must react to is near, so every score is also given for the near objects alone: boxes at least
--min-height (10 %) of the frame's height. Smaller boxes, and predictions that fall on them or are
themselves that small, are then left out, as COCO scores its size bands.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

DEFAULT_IOU = 0.5
IOU = DEFAULT_IOU  # the overlap match() needs; main() sets it from --iou for its run
WARMUP = 3
LOW_CONF = 0.01  # the model is run this low so AP sees the whole precision-recall curve

# A zero-shot model's name -> the SANPO class it counts as. Names not here are not scored.
# bicycle and motorcycle are left out: whether SANPO's "vehicle" holds them is not stated.
TO_SANPO = {
    "person": "pedestrian",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "train": "vehicle",
    "stairs": "stairs",
    "door": "opening-door",
    "glass door": "opening-door",
    "pole": "pole",
    "pillar": "pole",
    "traffic light": "traffic light",
    "stop sign": "traffic sign",
    "dog": "animal",
    "cat": "animal",
    "bird": "animal",
    "horse": "animal",
}
# A prediction of the first class on a box of one of these is not counted either way.
NEIGHBOURS = {"pedestrian": {"rider"}, "vehicle": {"rider"}}


@dataclass(frozen=True)
class Box:
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 1.0

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def iou(a: Box, b: Box) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path: Path, names: list[str], width: float, height: float) -> list[Box]:
    """The boxes of one YOLO label file (class cx cy w h, 0 to 1) in pixels."""
    found = []
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        k, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        found.append(Box(names[int(k)], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return found


def mapping(model_names, sanpo_names) -> dict[str, str]:
    """The model's name -> SANPO class, for the names that count as one."""
    sanpo = set(sanpo_names)
    out = {}
    for name in model_names:
        if name in sanpo:  # fine-tuned on SANPO: its names are SANPO's
            out[name] = name
        elif TO_SANPO.get(name) in sanpo:
            out[name] = TO_SANPO[name]
    return out


# Several model names count as one SANPO class (car, bus, truck and train are all "vehicle"), but
# the model's own NMS keeps one box per its name: a van seen as a car 0.62 and a truck 0.41 gives
# two "vehicle" boxes on one object, and the second was scored a false positive (#506). So the
# mapped boxes go through NMS again per SANPO class, at Ultralytics' own default IoU, before they
# are matched. Boxes of one model name already went through it at that IoU, so only boxes of
# different names that became one class are merged.
MERGE_IOU = 0.7


def merge(preds: list[Box], iou_max: float = MERGE_IOU) -> list[Box]:
    """The boxes left by NMS within each class: highest confidence first, a box overlapping one
    already kept of its class by more than iou_max is dropped."""
    kept: list[Box] = []
    for p in sorted(preds, key=lambda b: -b.conf):
        if not any(k.cls == p.cls and iou(k, p) > iou_max for k in kept):
            kept.append(p)
    return kept


def match(preds: list[Box], truth: list[Box], ignore: list[Box] = (), min_px: float = 0.0):
    """(class, conf, right) for each prediction kept, and the truth boxes that were found.

    Highest confidence first, each prediction takes the unfound truth box of its class it overlaps
    most, if at IoU IOU or more (0.5 unless --iou). One that finds none is dropped when it lies on
    a neighbouring class's box, on an ignored box of its own class (one too small for the band), or
    is itself shorter than min_px, as COCO scores its size bands; any other is wrong."""
    found = [False] * len(truth)
    out = []
    for p in sorted(preds, key=lambda b: -b.conf):
        best, best_iou = -1, IOU
        for i, t in enumerate(truth):
            if t.cls == p.cls and not found[i]:
                v = iou(p, t)
                if v >= best_iou:
                    best, best_iou = i, v
        if best >= 0:
            found[best] = True
            out.append((p.cls, p.conf, True))
        elif any(t.cls in NEIGHBOURS.get(p.cls, ()) and iou(p, t) >= IOU for t in truth):
            continue
        elif p.height < min_px or any(t.cls == p.cls and iou(p, t) >= IOU for t in ignore):
            continue
        else:
            out.append((p.cls, p.conf, False))
    return out, found


def average_precision(scored: list[tuple[float, bool]], positives: int) -> float:
    """Area under the precision-recall curve, precision made non-increasing (all-point)."""
    if positives == 0:
        return float("nan")
    scored = sorted(scored, key=lambda s: -s[0])
    tp = fp = 0
    recall, precision = [0.0], [1.0]
    for _conf, right in scored:
        tp += right
        fp += not right
        recall.append(tp / positives)
        precision.append(tp / (tp + fp))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return sum((recall[i] - recall[i - 1]) * precision[i] for i in range(1, len(recall)))


@dataclass
class Tally:
    positives: dict = field(default_factory=lambda: defaultdict(int))
    scored: dict = field(default_factory=lambda: defaultdict(list))  # class -> [(conf, right)]
    stairs: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))  # session -> [hit, n]

    def add(self, session, preds, truth, classes: set[str], conf: float, min_px: float = 0.0):
        """Score one frame. Truth boxes shorter than min_px are left out of the band. The
        predictions are merged per SANPO class first (merge)."""
        preds = merge(preds)
        truth = [
            t for t in truth if t.cls in classes or any(t.cls in v for v in NEIGHBOURS.values())
        ]
        ignore = [t for t in truth if t.height < min_px]
        truth = [t for t in truth if t.height >= min_px]
        kept, _ = match(preds, truth, ignore, min_px)
        for t in truth:
            if t.cls in classes:
                self.positives[t.cls] += 1
        for cls, c, right in kept:
            self.scored[cls].append((c, right))
        if "stairs" in classes and any(t.cls == "stairs" for t in truth):
            _, found = match([p for p in preds if p.conf >= conf], truth)  # as the node sees it
            hit = any(f and t.cls == "stairs" for t, f in zip(truth, found, strict=True))
            self.stairs[session][0] += hit
            self.stairs[session][1] += 1

    def rows(self, classes: set[str], confs: list[float]) -> list[dict]:
        """Per class: objects, AP50, and precision and recall at each threshold ("precision" and
        "recall" alone are at the first)."""
        out = []
        for cls in sorted(classes):
            n = self.positives[cls]
            row = {"class": cls, "objects": n, "ap50": average_precision(self.scored[cls], n)}
            row["at"] = {}
            for conf in confs:
                kept = [r for c, r in self.scored[cls] if c >= conf]
                tp = sum(kept)
                row["at"][conf] = {
                    "precision": tp / len(kept) if kept else float("nan"),
                    "recall": tp / n if n else float("nan"),
                }
            row.update(row["at"][confs[0]])
            out.append(row)
        return out

    def stairs_by_session(self) -> dict:
        shares = [hit / n for hit, n in self.stairs.values() if n]
        return {
            "sessions": len(shares),
            "frames": sum(n for _, n in self.stairs.values()),
            "frames_found": sum(hit for hit, _ in self.stairs.values()),
            "mean_recall_per_session": statistics.mean(shares) if shares else float("nan"),
            "sessions_found_at_all": sum(1 for s in shares if s > 0),
        }


def test_frames(data: Path, part: str):
    """(session, image, label file) of every frame in a part, in order."""
    for image in sorted((data / "images" / part).iterdir()):
        if image.suffix.lower() in (".png", ".jpg", ".jpeg"):
            yield image.name.split("__")[0], image, data / "labels" / part / f"{image.stem}.txt"


def evaluate(
    detector,
    data: Path,
    part: str,
    conf: float | list[float],
    limit: int | None = None,
    min_height: float = 0.0,
) -> dict:
    """Scores over every object, and over the near ones (box at least min_height of the frame's
    height) when min_height is set: what MANA has to react to is near."""
    from PIL import Image

    confs = [conf] if isinstance(conf, int | float) else list(conf)
    conf = confs[0]  # stairs per walk are counted at the first
    sanpo = json.loads((data / "parts.json").read_text())["names"]
    to_sanpo = mapping(detector.model.names.values(), sanpo)
    classes = set(to_sanpo.values())
    bands = {"all": 0.0}
    if min_height > 0:
        bands[f"near (box at least {min_height:.0%} of the frame's height)"] = min_height
    tallies = {band: Tally() for band in bands}
    times, frames = [], 0
    for i, (session, path, labels) in enumerate(test_frames(data, part)):
        if limit is not None and i >= limit:
            break
        with Image.open(path) as im:
            image = im.convert("RGB")
        start = time.perf_counter()
        found = detector.detect_image(image, conf=LOW_CONF)
        if i >= WARMUP:
            times.append(time.perf_counter() - start)
        frames += 1
        preds = [
            Box(to_sanpo[d.label], d.x1, d.y1, d.x2, d.y2, d.confidence)
            for d in found
            if d.label in to_sanpo
        ]
        truth = read_labels(labels, sanpo, image.width, image.height)
        for band, tally in tallies.items():
            tally.add(session, preds, truth, classes, conf, bands[band] * image.height)
    result = {
        "conf": confs,
        "imgsz": detector.imgsz,
        "iou": IOU,
        "frames": frames,
        "not_named": sorted(set(sanpo) - classes),
        "ms_per_frame": 1000 * statistics.median(times) if times else float("nan"),
        "bands": {},
    }
    for band, tally in tallies.items():
        result["bands"][band] = {"classes": tally.rows(classes, confs)}
        if "stairs" in classes:
            result["bands"][band]["stairs"] = tally.stairs_by_session()
    return result


def table(name: str, r: dict) -> str:
    def f(v):
        return "n/a" if v != v else f"{v:.2f}"  # nan

    lines = [
        f"### {name}",
        "",
        f"{r['frames']} frames, imgsz {r['imgsz']}, a match at IoU {r.get('iou', 0.5)}, "
        f"precision (P) and recall (R) at conf "
        f"{' and '.join(str(c) for c in r['conf'])}, "
        f"{r['ms_per_frame']:.0f} ms per frame on this machine.",
    ]
    for band, b in r["bands"].items():
        lines += ["", f"Objects: {band}", ""]
        head = "".join(f" P {c} | R {c} |" for c in r["conf"])
        lines += [
            f"| Class | Objects | AP{round(100 * r.get('iou', 0.5))} |{head}",
            "|---|---:|---:|" + "---:|" * 2 * len(r["conf"]),
        ]
        for c in b["classes"]:
            cells = "".join(
                f" {f(c['at'][k]['precision'])} | {f(c['at'][k]['recall'])} |" for k in r["conf"]
            )
            lines.append(f"| {c['class']} | {c['objects']} | {f(c['ap50'])} |{cells}")
        if "stairs" in b:
            s = b["stairs"]
            lines += [
                "",
                f"Stairs: found in {s['frames_found']} of {s['frames']} frames; "
                f"mean recall per session {f(s['mean_recall_per_session'])} over "
                f"{s['sessions']} sessions, {s['sessions_found_at_all']} found at least once.",
            ]
    lines += ["", "Not named by this model: " + (", ".join(r["not_named"]) or "none")]
    return "\n".join(lines)


def main(argv=None) -> int:
    global IOU
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("datasets/sanpo_yolo"))
    ap.add_argument("--weights", nargs="+", default=["yolo26n.pt"])
    ap.add_argument("--part", default="test")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument(
        "--conf",
        type=float,
        nargs="+",
        default=[0.3, 0.5],
        help="thresholds: the node keeps 0.3, and 0.5 becomes an obstacle",
    )
    ap.add_argument("--limit", type=int, help="score only the first N frames (a quick look)")
    ap.add_argument(
        "--min-height", type=float, default=0.1, help="near band: box height share of the frame"
    )
    ap.add_argument("--json", type=Path, help="also write the results here")
    ap.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU,
        help="the overlap a match needs (0.5; a looser one shows how much is box extent)",
    )
    a = ap.parse_args(argv)
    before, IOU = IOU, a.iou  # match() reads it at each call
    try:
        return run(a)
    finally:
        IOU = before  # so a later call in the same process starts from its own --iou


def run(a) -> int:
    from mana_perception.detection import Detector

    results = {}
    for weights in a.weights:
        detector = Detector.load(weights, a.imgsz)
        if detector is None:
            print(f"cannot load {weights}: is ultralytics installed and the file there?")
            return 2
        name = Path(weights).name
        results[name] = evaluate(detector, a.data, a.part, a.conf, a.limit, a.min_height)
        print(table(name, results[name]) + "\n", flush=True)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
