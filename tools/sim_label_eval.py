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

# the same models on real data, copied from docs/results.md so the tables sit side by side:
# "Zero-shot detectors on the SANPO test split (#51, #49)" (near objects, 2,331 frames) and
# "A first fine-tune on SANPO, on a laptop CPU (#49)". SANPO has no chair, bench, table,
# backpack, bottle or box class, so only person and pole have real rows.
REAL = {
    "YOLO26n (COCO, zero-shot)": {
        "person": ("0.85", "0.67", "0.91", "0.54"),
        "pole": ("not in COCO",) * 4,
    },
    "YOLO26n fine-tuned on SANPO": {
        "person": ("0.87", "0.71", "0.93", "0.63"),
        "pole": ("0.33", "0.09", "0.43", "0.04"),
    },
    "YOLOE-26n with the demo's names": {
        "person": ("0.85", "0.67", "0.91", "0.49"),
        "pole": ("0.73", "0.01", "0.71", "0.00"),
    },
}


def _pr(cell: dict) -> tuple[str, str]:
    tp, fp, truths = cell["tp"], cell["fp"], cell["truths"]
    p = f"{tp / (tp + fp):.2f}" if tp + fp else "-"
    r = f"{tp / truths:.2f}" if truths else "-"
    return p, r


def to_section(out: dict) -> str:
    lines = [
        "## Each detector on frames labelled by Gazebo's cameras (#382)",
        "",
        START,
        "",
        f"The capture world (`mana_sim/city_labels.py`) is the city with one labelled visual per "
        f"object and a rig carrying an RGB, a segmentation and a bounding-box camera at the "
        f"chair camera's height; `tools/sim_labels.py` moved the rig over "
        f"{out['frames']} views and kept the frames, headless on the laptop's processor. Ground "
        f"truth is the bounding-box camera's boxes as it gave them "
        f"({out['truths']} boxes; a box under {out['min_px']} px on both sides is ignored, far "
        f"or almost hidden). A detection counts at IoU {out['iou']} with a box of its class, each "
        f"box once, image size {out['imgsz']} as the SANPO tables. The segmentation maps are "
        "kept beside the frames and were not needed for the scoring. The GT boxes drawn on "
        "their frames sit in `runs/labels/overlays/`; the note after the table says what they "
        "show about these boxes.",
        "",
        "Beside each class, the same model's precision and recall on real data, **copied, not "
        "re-measured**, from the SANPO test split tables in this file (near objects; SANPO "
        "labels no chair, bench, table, backpack, bottle, bag or box, so those classes have no "
        "real row). Simulated frames are textured boxes and a frozen walking-person mesh: a "
        "sim-to-real gap in both directions is expected (#40 measured the detector on Gazebo's "
        "camera before). Only classes whose GT boxes are sound can say anything about that "
        "gap; see the note after the table.",
        "",
        "| Model | Class | GT boxes | P at 0.3 | R at 0.3 | P at 0.5 | R at 0.5 "
        "| Real P at 0.3 | Real R at 0.3 | Real P at 0.5 | Real R at 0.5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for title, result in out["models"].items():
        first = title
        low, high = result["at"]["0.3"], result["at"]["0.5"]
        for cls in result["classes"]:
            if cls not in low and cls not in high:
                continue
            cell3 = low.get(cls, {"tp": 0, "fp": 0, "truths": 0})
            cell5 = high.get(cls, {"tp": 0, "fp": 0, "truths": 0})
            p3, r3 = _pr(cell3)
            p5, r5 = _pr(cell5)
            real = REAL.get(title, {}).get(cls, ("-",) * 4)
            lines.append(
                f"| {first} | {cls} | {cell5['truths']} | {p3} | {r3} | {p5} | {r5} "
                f"| {real[0]} | {real[1]} | {real[2]} | {real[3]} |"
            )
            first = ""
    lines += [
        "",
        "```bash",
        "python3 -m mana_sim.city_labels --out /tmp/labels_city.sdf",
        "gz sim -s -r --headless-rendering /tmp/labels_city.sdf &",
        "python3 tools/sim_labels.py --out runs/labels",
        "~/demo-venv/bin/python tools/sim_label_eval.py --frames runs/labels \\",
        "    --models ~/mana_models --out runs/labels/eval.json --update docs/results.md",
        "```",
        "",
        END,
    ]
    return "\n".join(lines) + "\n"


def update_file(path: Path, section: str) -> None:
    """In place of the old section, or at the end (as mana_sim.gazebo_results)."""
    text = path.read_text() if path.exists() else ""
    a, b = text.find(START), text.find(END)
    if a != -1 and b != -1:
        a = text.rfind("## ", 0, a)
        text = text[:a] + section.rstrip("\n") + text[b + len(END) :]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, newline="\n")


def main(argv=None) -> int:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", required=True, help="the folder tools/sim_labels.py wrote")
    ap.add_argument("--models", required=True, help="folder with the .pt weights")
    ap.add_argument("--out", required=True, help="the scores as JSON")
    ap.add_argument("--update", help="write the section into this file (docs/results.md)")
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
    if args.update:
        update_file(Path(args.update), to_section(out))
        print(f"updated {args.update}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
