"""Build a YOLO dataset of doors and their hardware, for the push or pull guess in
demo/door_hardware.py.

    python3 tools/door_hardware_data.py --out ~/doorhw/data
    python3 tools/door_hardware_data.py --out data --doordetect DoorDetect-Dataset \
        --extra roboflow_push_plates --extra roboflow_door_handles

Sources (the licences are in docs/datasets.md):
  DoorDetect (Arduengo et al. 2021): cloned from GitHub unless --doordetect names a folder. Its
      classes are door, handle, cabinet door and refrigerator door. "handle" does not say pull
      handle from lever, so it stays its own class here and is never used to guess a direction.
  --extra FOLDER (repeatable): a YOLO export (data.yaml with names, images and labels in any
      sub-folders), for example a Roboflow Universe download. Roboflow needs a login, so these
      are put on the disk by hand; nothing is fetched for them.

Classes: door, handle, pull_handle, push_plate, knob_or_lever. A source class is mapped by its
name (map_name); a class that fits none (cabinet door, refrigerator door, window ...) is dropped,
and an image left with no box is dropped with it, not kept as a background image, as it may still
show the dropped object. Parts are split by image group with a fixed seed (a Roboflow image and
its augmented copies are one group), so no picture is in two parts. Writes images/<part>/,
labels/<part>/, data.yaml and README.md (the boxes of each class in each part).

Nothing runs on import.
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

CLASSES = ["door", "handle", "pull_handle", "push_plate", "knob_or_lever"]
PARTS = ("train", "val", "test")
DOORDETECT_URL = "https://github.com/MiguelARD/DoorDetect-Dataset.git"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def map_name(name: str) -> str | None:
    """A source class name -> one of CLASSES, or None to drop it. By words, so "Push Plate",
    "push_bar" and "push-plate" agree; an unknown word is dropped, not guessed."""
    words = set(re.findall(r"[a-z]+", name.lower()))
    if words & {"cabinet", "refrigerator", "fridge", "window", "drawer", "car", "gate"}:
        return None
    if "push" in words and words & {"plate", "bar", "pad", "panic", "paddle"}:
        return "push_plate"
    if "pull" in words and words & {"handle", "bar", "grip"}:
        return "pull_handle"
    if "dhandle" in words or ("d" in words and "handle" in words):
        return "pull_handle"
    if words & {"knob", "knobs", "lever", "levers"}:
        return "knob_or_lever"
    if words & {"handle", "handles"}:
        return "handle"
    if words & {"door", "doors"}:
        return "door"
    return None


def parse_names(text: str) -> list[str]:
    """The class names in a YOLO data.yaml (or obj.names, one per line): the list after "names:",
    inline ["a", "b"], a "- a" list or a "0: a" map. Pure text, no YAML library."""
    if "names" not in text:  # darknet obj.names: one name a line
        return [line.strip() for line in text.splitlines() if line.strip()]
    after = text.split("names:", 1)[1]
    first, _, rest = after.partition("\n")
    if first.strip().startswith("["):
        return [s.strip().strip("'\"") for s in first.strip().strip("[]").split(",") if s.strip()]
    found: dict[int, str] = {}
    for line in rest.splitlines():
        if line and not line[0].isspace() and not line.startswith("-"):
            break  # the next top-level key
        m = re.match(r"\s*(\d+)\s*:\s*(.+)", line)
        if m:
            found[int(m.group(1))] = m.group(2).strip().strip("'\"")
        elif line.strip().startswith("- "):
            found[len(found)] = line.strip()[2:].strip().strip("'\"")
    return [found[i] for i in sorted(found)]


def class_map(names: list[str]) -> dict[int, int | None]:
    """Source class id -> id in CLASSES (None: dropped)."""
    out: dict[int, int | None] = {}
    for i, name in enumerate(names):
        target = map_name(name)
        out[i] = None if target is None else CLASSES.index(target)
    return out


def convert_label(text: str, mapping: dict[int, int | None]) -> tuple[list[str], Counter]:
    """The lines of one YOLO label file with their classes mapped. A line that is not
    "class cx cy w h" with the four numbers in 0..1 is skipped (polygons, bad rows); the
    Counter says kept, dropped (class mapped to None or unknown) and bad."""
    kept: list[str] = []
    count: Counter = Counter()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(parts[0])
            box = [float(v) for v in parts[1:]]
        except ValueError:
            count["bad"] += 1
            continue
        if len(box) != 4 or not all(0.0 <= v <= 1.0 for v in box) or box[2] <= 0 or box[3] <= 0:
            count["bad"] += 1
        elif mapping.get(cls) is None:
            count["dropped"] += 1
        else:
            kept.append(f"{mapping[cls]} " + " ".join(f"{v:.6f}" for v in box))
            count["kept"] += 1
    return kept, count


def group_key(source: str, stem: str) -> str:
    """The picture a file comes from: a Roboflow export names augmented copies
    "name_jpg.rf.<hash>", and all of them are one group."""
    return f"{source}/{stem.split('_jpg.rf.')[0].split('.rf.')[0]}"


def split_groups(
    keys: list[str], seed: int = 0, val: float = 0.1, test: float = 0.1
) -> dict[str, str]:
    """Group key -> part, by a seeded shuffle of the sorted keys: the same inputs and seed always
    give the same parts. With 3 or more groups every part gets at least one."""
    keys = sorted(set(keys))
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_val = max(1, round(n * val)) if n >= 3 else 0
    n_test = max(1, round(n * test)) if n >= 3 else 0
    parts = ["val"] * n_val + ["test"] * n_test + ["train"] * (n - n_val - n_test)
    return dict(zip(keys, parts, strict=True))


def readme(counts: dict[str, Counter], images: Counter, dropped: Counter) -> str:
    """The README.md text: images and boxes of each class in each part."""
    rows = ["| class | " + " | ".join(PARTS) + " | all |", "|---|" + "---|" * (len(PARTS) + 1)]
    for i, name in enumerate(CLASSES):
        per = [counts[p][i] for p in PARTS]
        rows.append(f"| {name} | " + " | ".join(map(str, per)) + f" | {sum(per)} |")
    img = [images[p] for p in PARTS]
    rows.append("| (images) | " + " | ".join(map(str, img)) + f" | {sum(img)} |")
    return (
        "# Door hardware dataset\n\n"
        "Written by tools/door_hardware_data.py. Boxes of each class in each part:\n\n"
        + "\n".join(rows)
        + f"\n\nSource boxes dropped (cabinet or refrigerator doors, unknown names): "
        f"{dropped['dropped']}; malformed rows skipped: {dropped['bad']}; images left with no "
        f"box: {dropped['images']}.\n\n"
        "`handle` is a source handle that does not say pull handle from lever (DoorDetect); "
        "only `pull_handle`, `push_plate` and `knob_or_lever` from the extra sources say more. "
        "A class with 0 boxes has no data and cannot be learnt.\n"
    )


def collect(folder: Path, source: str) -> list[tuple[str, Path, Path]]:
    """(group key, image, label file) of every image under folder that has a label file: its path
    with the last images/ folder swapped for labels/, or the same path when there is none."""
    found = []
    for image in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        label = image.with_suffix(".txt")
        parts = list(label.parts)
        if "images" in parts:  # the last images folder of the path becomes labels
            k = len(parts) - 1 - parts[::-1].index("images")
            label = Path(*parts[:k], "labels", *parts[k + 1 :])
        if label.exists():
            found.append((group_key(source, image.stem), image, label))
    return found


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def build(sources: list[tuple[str, Path]], out: Path, seed: int = 0) -> dict[str, Counter]:
    """Write the dataset from (source name, folder) pairs. Each folder holds a data.yaml or
    obj.names with the class names."""
    items = []  # (key, image, mapped lines, source)
    dropped: Counter = Counter()
    for source, folder in sources:
        file = next((f for f in (folder / "data.yaml", folder / "obj.names") if f.exists()), None)
        if file is None:
            sys.exit(f"{folder}: no data.yaml or obj.names")
        mapping = class_map(parse_names(file.read_text(encoding="utf-8")))
        for key, image, label in collect(folder, source):
            lines, count = convert_label(label.read_text(encoding="utf-8"), mapping)
            dropped.update({k: v for k, v in count.items() if k != "kept"})
            if lines:
                items.append((key, image, lines, source))
            else:
                dropped["images"] += 1
    part_of = split_groups([k for k, *_ in items], seed)
    for part in PARTS:  # written from scratch: a rerun leaves nothing of an older split
        for kind in ("images", "labels"):
            shutil.rmtree(out / kind / part, ignore_errors=True)
            (out / kind / part).mkdir(parents=True)
    counts = {p: Counter() for p in PARTS}
    images: Counter = Counter()
    for n, (key, image, lines, source) in enumerate(items):
        part = part_of[key]
        name = f"{source}_{n:05d}"
        link_or_copy(image, out / "images" / part / f"{name}{image.suffix.lower()}")
        (out / "labels" / part / f"{name}.txt").write_text("\n".join(lines) + "\n")
        images[part] += 1
        counts[part].update(int(line.split()[0]) for line in lines)
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnames:\n{names}\n"
    )
    (out / "README.md").write_text(readme(counts, images, dropped))
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--doordetect", type=Path, help="a clone of DoorDetect-Dataset (else cloned)")
    p.add_argument("--extra", type=Path, action="append", default=[], help="a YOLO export folder")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    doordetect = a.doordetect
    if doordetect is None:
        doordetect = a.out / "_src" / "DoorDetect-Dataset"
        if not doordetect.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", DOORDETECT_URL, str(doordetect)], check=True
            )
    sources = [("doordetect", doordetect)] + [(f"extra{i}", f) for i, f in enumerate(a.extra)]
    counts = build(sources, a.out, a.seed)
    print((a.out / "README.md").read_text())
    if not any(counts[p][CLASSES.index("push_plate")] for p in PARTS):
        print("warning: no push_plate boxes: add one with --extra", file=sys.stderr)


if __name__ == "__main__":
    main()
