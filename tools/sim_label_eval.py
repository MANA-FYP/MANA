"""Precision and recall of each detector on the frames Gazebo labelled (#382).

    ~/demo-venv/bin/python tools/sim_label_eval.py --frames runs/labels \\
        --models ~/mana_models --out runs/labels/eval.json [--update docs/results.md]

Reads the frames of tools/sim_labels.py (RGB + the bounding-box camera's boxes, one label id per
object from mana_sim.city_labels), runs each model on the RGB, and scores per class:

- ground truth: the union of the camera's boxes of one object; boxes shorter than MIN_PX pixels
  on both sides are **ignored** (far or almost hidden): a detection on an ignored box costs
  nothing and its miss costs nothing;
- a detection counts for a class when the model's name for it maps to that class (SYNONYMS), it
  is matched greedily by IoU >= 0.5, each ground-truth box at most once;
- precision and recall at confidence 0.3 and 0.5, as the SANPO tables in docs/results.md.

Needs ultralytics (the demo's venv) and numpy; mana_sim on PYTHONPATH (run from the repo with
PYTHONPATH=src/mana_sim). No ROS and no Gazebo: the capture already happened.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "mana_sim"))
from mana_sim import city_labels  # noqa: E402

MIN_PX = 18  # a ground-truth box shorter than this on both sides is ignored
IOU = 0.5
THRESHOLDS = (0.3, 0.5)
IMGSZ = 416  # the laptop default, as the SANPO tables (docs/results.md #49, #51)

# which of a model's names count for each ground-truth class
SYNONYMS = {
    "person": {"person", "pedestrian"},
    "chair": {"chair"},
    "bench": {"bench"},
    "table": {"dining table", "table", "desk"},
    "pole": {"pole"},
    "backpack": {"backpack"},
    "bottle": {"bottle"},
    "bag": {"handbag", "bag", "plastic bag"},
    "box": {"box", "cardboard box", "package", "suitcase"},
}


def truth(record: dict) -> list[dict]:
    """The camera's boxes joined per object (one label id = one object), classed and filtered."""
    by_id: dict[int, list] = defaultdict(list)
    for b in record["boxes"]:
        by_id[int(b["label"])].append(b)
    out = []
    for label, parts in sorted(by_id.items()):
        cls = city_labels.class_of(label)
        if cls is None:
            continue
        x0 = min(p["x0"] for p in parts)
        y0 = min(p["y0"] for p in parts)
        x1 = max(p["x1"] for p in parts)
        y1 = max(p["y1"] for p in parts)
        ignore = (x1 - x0) < MIN_PX and (y1 - y0) < MIN_PX
        out.append({"cls": cls, "box": (x0, y0, x1, y1), "ignore": ignore})
    return out


def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def score(frames: list[tuple[list[dict], list[dict]]], threshold: float) -> dict:
    """frames: (ground truth, detections {cls, conf, box}) -> per class tp, fp, truths."""
    tally: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "truths": 0})
    for gt, detections in frames:
        for g in gt:
            if not g["ignore"]:
                tally[g["cls"]]["truths"] += 1
        for cls in {g["cls"] for g in gt} | {d["cls"] for d in detections}:
            boxes = [g for g in gt if g["cls"] == cls]
            taken = [False] * len(boxes)
            dets = sorted(
                (d for d in detections if d["cls"] == cls and d["conf"] >= threshold),
                key=lambda d: -d["conf"],
            )
            for d in dets:
                best, best_iou = None, IOU
                for i, g in enumerate(boxes):
                    if not taken[i] and iou(d["box"], g["box"]) >= best_iou:
                        best, best_iou = i, iou(d["box"], g["box"])
                if best is None:
                    tally[cls]["fp"] += 1
                elif boxes[best]["ignore"]:
                    taken[best] = True  # costs nothing, counts nothing
                else:
                    taken[best] = True
                    tally[cls]["tp"] += 1
    return dict(tally)


def detect(model, names_to_cls: dict, rgb: np.ndarray) -> list[dict]:
    result = model.predict(rgb[..., ::-1], imgsz=IMGSZ, conf=0.1, verbose=False)[0]
    out = []
    for b in result.boxes:
        name = result.names[int(b.cls)]
        cls = names_to_cls.get(str(name).lower())
        if cls:
            out.append({"cls": cls, "conf": float(b.conf), "box": tuple(map(float, b.xyxy[0]))})
    return out


def mapping(names) -> dict:
    """Model name (lower) -> ground-truth class, for the names this model has."""
    out = {}
    values = [str(n).lower() for n in (names.values() if isinstance(names, dict) else names)]
    for cls, syn in SYNONYMS.items():
        for name in values:
            if name in syn:
                out[name] = cls
    return out


START = "<!-- sim labels: made by tools/sim_label_eval.py, do not edit by hand -->"
END = "<!-- end of sim labels -->"


def main(argv=None) -> int:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True, help="the folder tools/sim_labels.py wrote")
    ap.add_argument("--models", required=True, help="folder with the .pt weights")
    ap.add_argument("--out", required=True, help="the scores as JSON")
    args = ap.parse_args(argv)
    frames = sorted(Path(args.frames).glob("*.json"))
    records = [json.loads(f.read_text()) for f in frames]
    rgbs = [np.load(f.with_suffix(".npz"))["rgb"] for f in frames]
    truths = [truth(r) for r in records]
    counted = sum(1 for t in truths for g in t if not g["ignore"])
    print(f"{len(frames)} frames, {counted} ground-truth objects (and the ignored small ones)")

    weights = {
        "YOLO26n (COCO, zero-shot)": "yolo26n.pt",
        "YOLO26n fine-tuned on SANPO": "yolo26n_best.pt",
        "YOLOE-26n with the demo's names": "yoloe-26n-mana.pt",
    }
    results = {}
    for title, file in weights.items():
        path = Path(args.models) / file
        if not path.exists():
            print(f"{title}: {path} not found, skipped")
            continue
        model = YOLO(str(path))
        names_to_cls = mapping(model.names)
        scored_classes = sorted(set(names_to_cls.values()))
        detections = [detect(model, names_to_cls, rgb) for rgb in rgbs]
        results[title] = {
            "weights": file,
            "classes": scored_classes,
            "at": {
                str(t): score(list(zip(truths, detections, strict=True)), t) for t in THRESHOLDS
            },
        }
        print(f"{title}: classes {scored_classes}")
    out = {
        "frames": len(frames),
        "imgsz": IMGSZ,
        "iou": IOU,
        "min_px": MIN_PX,
        "truths": counted,
        "models": results,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
