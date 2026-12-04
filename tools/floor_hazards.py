"""Cables and litter on the floor, from the colour camera: open data, a small detector for the two,
and its score next to the demo's YOLOE. The depth cannot see a thin cable (the stereo or the depth
model merges it into the floor), so this is the camera's part.

    python -I tools/floor_hazards.py fetch --out DATA               # each licence checked first
    python -I tools/floor_hazards.py build --raw DATA --sanpo SANPO --out DATA/yolo
    python -I tools/floor_hazards.py train --data DATA/yolo --base yolo26s.pt --out RUNS
    python -I tools/floor_hazards.py eval --data DATA/yolo --weights W.pt --out W.json

fetch downloads only sources whose licence its official page states as CC BY 4.0 or CC0 (checked
in the page or the API, not taken from this file), each into its own folder, and writes
LICENCES.md next to them:
- Indoor Waste Image Dataset (Mendeley Data dy7smxr93r): 4,000 frames of 400 sweeping-robot videos
  in indoor public places, boxes of paper, plastic, cap and shell, all counted here as "litter".
- REMODEL electric wires (University of Bologna, amsacta 6654): 28,584 chroma-key composites of
  wires on other backgrounds with masks, and 62 real photos of 4 scenes. The archive is 39 GB
  served at about 0.2 MB/s, so only --wires training pairs and the real photos are read out of it,
  by HTTP range requests.
Left out: TACO (most images carry no licence or ODbL), Roboflow's cable set (its download needs an
account key).

build writes a YOLO dataset (class 0 cable, 1 litter). Litter is split by video (70/15/15), the
wire composites 85/15 into train and val (they carry no source id), and the 62 real wire photos are
the cable test. Negatives, scored for false alarms: crops of the litter frames that hold no box
(their own split's videos), and SANPO frames (CC BY 4.0, a chest or head camera on walks) with no
object, person, vehicle, pole or stairs pixel in the lower middle of the frame and mostly walkable
ground there: val from 6 held-out SANPO training walks, test from SANPO's own test walks, and the
other training walks as background images in train.

eval runs a model once at a low confidence on the test (or --split val) images, then scores each
class: precision, recall and false positives per image on its own positives, and false alarms per
image on the negatives, at each --conf; a found object is one overlapped at IoU --iou (0.3: a box
around a thin wire or a scrap of paper is loose either way). The demo's YOLOE is scored through
TO_HAZARD: its "cable" as cable, its "plastic bag" and "box" as litter, the names it would report.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import random
import sys
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from eval_detector import Box, iou  # noqa: E402

CLASSES = ("cable", "litter")
# the demo's YOLOE names (demo/build_detector.py) that stand for each class
TO_HAZARD = {"cable": "cable", "plastic bag": "litter", "box": "litter"}
OPEN_LICENCES = ("CC BY 4.0", "CC0 1.0")
SEED = 0

MENDELEY_ID = "dy7smxr93r"
MENDELEY_API = "https://data.mendeley.com/public-api/datasets/"
REMODEL_PAGE = "https://amsacta.unibo.it/id/eprint/6654"
REMODEL_ZIP = "https://amsacta.unibo.it/id/eprint/6654/1/REMODEL.zip"
CC_BY = "creativecommons.org/licenses/by/4.0"

# SANPO mask ids (red channel): what may stand in the path, and the ground one walks on
SANPO_THINGS = {12, 13, 14, 15, 20, 21, 24, 25, 26}
SANPO_WALKABLE = {1, 2, 3, 5, 6, 17}
SANPO_VAL_WALKS = 6
CABLE_REPEAT = 8
NEGS = ("waste_floor", "sanpo", "other")  # the labelled negatives: no object of the class


def get(url: str, headers: dict | None = None, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "mana-fetch", **(headers or {})}
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
    raise AssertionError


# ---- fetch


class RangeFile(io.RawIOBase):
    """A remote file read by HTTP range requests, so zipfile can list a large archive."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, self.size + off)[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = get(self.url, {"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def member_bytes(url: str, info: zipfile.ZipInfo) -> bytes:
    """One archive member read by itself: its local header, then its data."""
    start = info.header_offset
    head = get(url, {"Range": f"bytes={start}-{start + 29}"})
    skip = 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    first = start + skip
    data = get(url, {"Range": f"bytes={first}-{first + info.compress_size - 1}"})
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{info.filename}: compression {info.compress_type}")
    if zlib.crc32(data) != info.CRC:
        raise ValueError(f"{info.filename}: CRC mismatch")
    return data


def inside(folder: Path, name: str) -> Path | None:
    """folder/name, or None for a name that would leave the folder."""
    dest = (folder / name).resolve()
    return dest if folder.resolve() in dest.parents else None


def safe_unzip(path: Path, folder: Path) -> None:
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            dest = inside(folder, info.filename)
            if dest is None or info.is_dir():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))


def fetch_waste(out: Path) -> str | None:
    meta = json.loads(get(MENDELEY_API + MENDELEY_ID))
    lic = meta.get("data_licence") or {}
    if lic.get("short_name") not in OPEN_LICENCES:
        print(f"indoor waste: licence {lic.get('short_name')!r} is not open; skipped")
        return None
    folder = out / "indoor_waste"
    folder.mkdir(parents=True, exist_ok=True)
    for f in meta["files"]:
        name = Path(f["filename"]).name
        target = folder / name
        if not target.exists():
            target.write_bytes(get(f["content_details"]["download_url"]))
        safe_unzip(target, folder / {"images.zip": "img", "annotations.zip": "ann"}[name])
    return (
        f"## Indoor Waste Image Dataset\n\n- Source: https://data.mendeley.com/datasets/{MENDELEY_ID}"
        f" (version {meta.get('version')}, DOI {meta.get('doi', {}).get('id')})\n"
        f"- Licence: {lic['full_name']} ({lic['short_name']}), {lic['url']}\n"
        f"- Licence text from the API: {lic.get('description')}\n- Folder: indoor_waste/\n"
    )


def fetch_wires(out: Path, count: int, workers: int, licensed) -> None:
    """The real test photos, then up to count training pairs; licensed(text) is called once
    the licence is confirmed, before the slow download, so LICENCES.md is there even if it
    is stopped early (build counts what is on disk)."""
    page = get(REMODEL_PAGE).decode("utf-8", "replace")
    if CC_BY not in page:
        print("REMODEL: the page does not state CC BY 4.0; skipped")
        return
    licensed(
        "## REMODEL electric wires dataset (University of Bologna)\n\n"
        f"- Source: {REMODEL_PAGE} (REMODEL.zip, 39 GB; the 124 test files and up to {count}"
        f" training pairs drawn with seed {SEED}, read out by HTTP range requests; build's"
        " counts.json gives how many were used)\n"
        f"- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://{CC_BY}/,"
        " as stated on the source page and in its README\n- Folder: remodel/\n"
    )
    folder = out / "remodel"
    folder.mkdir(parents=True, exist_ok=True)
    infos = {
        i.filename: i for i in zipfile.ZipFile(io.BufferedReader(RangeFile(REMODEL_ZIP))).infolist()
    }
    train = sorted(n for n in infos if n.startswith("train/train/imgs/") and n.endswith(".png"))
    pick = random.Random(SEED).sample(train, min(count, len(train)))
    names = [n for n in infos if n.startswith("test/test/") and not n.endswith("/")]
    names += [x for n in pick for x in (n, n.replace("/imgs/", "/masks/"))]

    def one(name):
        dest = inside(folder, name)
        if dest is None or dest.exists():
            return
        data = member_bytes(REMODEL_ZIP, infos[name])
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dest)

    with cf.ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(one, names), 1):
            if i % 200 == 0:
                print(f"REMODEL: {i}/{len(names)}", flush=True)


SKIPPED = """## Not used

- TACO (https://github.com/pedropro/TACO): the code is MIT, but of the 1,500 images in its
  annotations.json 715 carry no licence, 466 are ODbL (OpenLitterMap) and 319 just "CC"; not an
  open licence we can confirm per image.
- Roboflow cable segmentation (universe.roboflow.com/yolo-elkjk/cable-segmentation-mfeuz): the
  download API answers 401 without an account key.
- SANPO (CC BY 4.0, https://github.com/google-research-datasets/sanpo_dataset) is used for
  negatives from the copy already on the lab PC (tools/fetch_sanpo.py).
"""


def fetch(a) -> int:
    out = Path(a.out)
    parts = []

    def licensed(text: str) -> None:
        parts.append(text)
        (out / "LICENCES.md").write_text(
            "# Licences of the floor hazard data\n\n" + "\n".join(parts) + "\n" + SKIPPED
        )

    waste = fetch_waste(out)
    if waste:
        licensed(waste)
    fetch_wires(out, a.wires, a.workers, licensed)
    return 0


# ---- build


def split_three(keys: list, seed: int = SEED, shares=(0.7, 0.15)) -> dict:
    """key -> train, val or test, shuffled with a fixed seed."""
    keys = sorted(keys)
    random.Random(seed).shuffle(keys)
    a, b = round(len(keys) * shares[0]), round(len(keys) * (shares[0] + shares[1]))
    return {k: "train" if i < a else "val" if i < b else "test" for i, k in enumerate(keys)}


def yolo_line(cls: int, x1, y1, x2, y2, w, h) -> str:
    cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def write(out: Path, part: str, name: str, image, lines: list[str]) -> None:
    (out / "images" / part).mkdir(parents=True, exist_ok=True)
    (out / "labels" / part).mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(out / "images" / part / f"{name}.jpg", quality=92)
    (out / "labels" / part / f"{name}.txt").write_text("".join(x + "\n" for x in lines))


def write_negative(out: Path, part: str, name: str, image) -> None:
    folder = out / "neg" / part
    folder.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(folder / f"{name}.jpg", quality=92)


def free_crop(w: int, h: int, boxes, rng: random.Random, tries: int = 20, margin: int = 20):
    """A half-size window in the lower 70 % of the frame (the floor) touching no box, or None."""
    cw, ch = w // 2, h // 2
    for _ in range(tries):
        x, y = rng.randint(0, w - cw), rng.randint(int(h * 0.3), h - ch)
        if all(
            bx2 + margin < x or bx1 - margin > x + cw or by2 + margin < y or by1 - margin > y + ch
            for bx1, by1, bx2, by2 in boxes
        ):
            return x, y, x + cw, y + ch
    return None


def build_waste(raw: Path, out: Path) -> dict:
    from PIL import Image

    anns = sorted((raw / "indoor_waste" / "ann").glob("*.json"))
    video = {p: p.stem.rsplit("_", 1)[0] for p in anns}
    part_of = split_three(list(set(video.values())))
    rng = random.Random(SEED)
    counts = defaultdict(int)
    for p in anns:
        a = json.loads(p.read_text())
        image = Image.open(raw / "indoor_waste" / "img" / f"{p.stem}.jpg")
        w, h = image.size
        boxes = []
        for s in a["shapes"]:
            (x1, y1), (x2, y2) = s["points"][:2]
            boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        part = part_of[video[p]]
        write(out, part, f"waste_{p.stem}", image, [yolo_line(1, *b, w, h) for b in boxes])
        counts[f"litter_{part}_images"] += 1
        counts[f"litter_{part}_boxes"] += len(boxes)
        crop = free_crop(w, h, boxes, rng)
        if crop is not None:
            if part == "train":  # a background image: floor with nothing on it
                write(out, part, f"wastefloor_{p.stem}", image.crop(crop), [])
            else:
                write_negative(out, part, f"wastefloor_{p.stem}", image.crop(crop))
            counts[f"wastefloor_{part}"] += 1
    return dict(counts)


def mask_boxes(mask, min_share: float = 0.0005) -> list[tuple[int, int, int, int]]:
    """A box around each connected wire in a binary mask (8-connected); bits under min_share of
    the image are left out."""
    import numpy as np
    from scipy import ndimage

    on = np.asarray(mask.convert("L")) > 127
    labels, n = ndimage.label(on, structure=np.ones((3, 3)))
    found = []
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None or (labels[sl] == i).sum() < min_share * on.size:
            continue
        found.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return found


def build_wires(raw: Path, out: Path, max_side: int = 1280) -> dict:
    from PIL import Image

    base = raw / "remodel"
    counts = defaultdict(int)
    train = sorted((base / "train/train/imgs").glob("*.png"), key=lambda p: int(p.stem))
    rng = random.Random(SEED)
    val = set(rng.sample(train, round(len(train) * 0.15)))
    pairs = [(p, p.parent.parent / "masks" / p.name, "val" if p in val else "train") for p in train]
    pairs += [
        (p, base / "test/test/masks" / p.name, "test")
        for p in sorted((base / "test/test/imgs").glob("*.jpg"))
    ]
    for img, mask, part in pairs:
        if not mask.exists():
            continue
        image, m = Image.open(img), Image.open(mask)
        scale = min(1.0, max_side / max(image.size))
        if scale < 1.0:
            size = (round(image.width * scale), round(image.height * scale))
            image, m = image.resize(size), m.resize(size, Image.NEAREST)
        w, h = image.size
        boxes = mask_boxes(m)
        write(
            out, part, f"remodel_{part}_{img.stem}", image, [yolo_line(0, *b, w, h) for b in boxes]
        )
        counts[f"cable_{part}_images"] += 1
        counts[f"cable_{part}_boxes"] += len(boxes)
    return dict(counts)


def clear_path(mask_png: Path) -> bool:
    """Nothing standing in the lower middle of a SANPO frame, and mostly walkable ground there."""
    import numpy as np
    from PIL import Image

    ids = np.asarray(Image.open(mask_png).convert("RGB"))[..., 0]
    h, w = ids.shape
    region = ids[h // 2 :, w // 4 : 3 * w // 4]
    if np.isin(region, list(SANPO_THINGS)).any():
        return False
    return np.isin(region, list(SANPO_WALKABLE)).mean() >= 0.5


def build_sanpo(sanpo: Path, out: Path, every_train: int = 30, every_test: int = 10) -> dict:
    from PIL import Image

    counts = defaultdict(int)
    walks = sorted(p for p in (sanpo / "train").glob("*/*") if p.is_dir())
    val = set(random.Random(SEED).sample(walks, SANPO_VAL_WALKS))
    jobs = [
        (w, "val" if w in val else "train", every_test if w in val else every_train) for w in walks
    ]
    jobs += [
        (w, "test", every_test)
        for w in sorted(p for p in (sanpo / "test").glob("*/*") if p.is_dir())
    ]
    for walk, part, every in jobs:
        for mask in sorted((walk / "segmentation_masks").glob("*.png"))[::every]:
            frame = walk / "video_frames" / mask.name
            if not frame.exists() or not clear_path(mask):
                continue
            image = Image.open(frame)
            image = image.resize((1280, round(1280 * image.height / image.width)))
            name = f"sanpo_{walk.parent.name[:8]}_{walk.name}_{mask.stem}"
            if part == "train":
                write(out, part, name, image, [])
            else:
                write_negative(out, part, name, image)
            counts[f"sanpo_{part}"] += 1
    return dict(counts)


def build(a) -> int:
    raw, out = Path(a.raw), Path(a.out)
    counts = {**build_waste(raw, out), **build_wires(raw, out)}
    if a.sanpo:
        counts.update(build_sanpo(Path(a.sanpo), out))
    # the few wire composites (the archive is slow to read) are listed CABLE_REPEAT times, so
    # the model sees cables about as often as a tenth of the litter frames
    train_list = []
    for p in sorted((out / "images" / "train").glob("*.jpg")):
        train_list += [str(p.resolve())] * (CABLE_REPEAT if p.name.startswith("remodel_") else 1)
    (out / "train.txt").write_text("\n".join(train_list) + "\n")
    yaml = (
        f"path: {out.resolve()}\ntrain: train.txt\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    )
    (out / "data.yaml").write_text(yaml)
    (out / "counts.json").write_text(json.dumps(counts, indent=1, sort_keys=True))
    print(json.dumps(counts, indent=1, sort_keys=True))
    return 0


# ---- train


def train(a) -> int:
    from ultralytics import YOLO

    model = YOLO(a.base)
    model.train(
        data=str(Path(a.data) / "data.yaml"), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        seed=SEED, deterministic=True, workers=a.workers, project=a.out, name=a.name,
        exist_ok=True, patience=a.patience, plots=False,
    )  # fmt: skip
    return 0


# ---- eval


def hazard_of(name: str, names_are_hazards: bool) -> str | None:
    return name if names_are_hazards and name in CLASSES else TO_HAZARD.get(name)


def predict(a) -> dict:
    """image -> [hazard class, conf, x1, y1, x2, y2] and its size, at --low confidence."""
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(a.weights)
    if a.prompts:
        names = [n.strip() for n in a.prompts.split(",")]
        model.set_classes(names, model.get_text_pe(names))
    own = set(CLASSES) <= set(model.names.values())
    prompt_map = json.loads(a.prompt_map) if a.prompt_map else {}
    data = Path(a.data)
    images = sorted((data / "images" / a.split).glob("*.jpg")) + sorted(
        (data / "neg" / a.split).glob("*.jpg")
    )
    if a.extra:
        images += sorted(Path(a.extra).rglob("*.jpg"))
    out = {}
    for path in images:
        image = Image.open(path).convert("RGB")
        r = model(image, imgsz=a.imgsz, conf=a.low, verbose=False)[0]
        dets = []
        for b in r.boxes:
            name = r.names[int(b.cls[0])]
            cls = prompt_map.get(name) or hazard_of(name, own)
            if cls is not None:
                dets.append(
                    [
                        cls,
                        round(float(b.conf[0]), 4),
                        *(round(float(v), 1) for v in b.xyxy[0].tolist()),
                    ]
                )
        out[str(path)] = {"size": image.size, "dets": dets}
    return out


def kind_of(path: str, extra: str | None) -> str:
    """Which set an image scores in: cable or litter positives, or a negative set."""
    name = Path(path).name
    if extra and Path(path).is_relative_to(Path(extra)):
        return "phone"
    if "/neg/" in Path(path).as_posix():
        return "sanpo" if name.startswith("sanpo_") else "waste_floor"
    return "cable" if name.startswith("remodel_") else "litter"


def score(preds: dict, extra: str | None, confs, min_iou: float) -> dict:
    """Per class and confidence: on its positives precision, recall and false positives per image;
    on every negative set false alarms per image and the share of images with one."""
    groups = defaultdict(list)
    for path, p in preds.items():
        groups[kind_of(path, extra)].append((path, p))
    res: dict = {"images": {k: len(v) for k, v in groups.items()}, "classes": {}, "pick": {}}
    for cls in CLASSES:
        rows = []
        for c in confs:
            row = {"conf": c}
            tp = fn = fp = 0
            for path, p in groups.get(cls, []):
                w, h = p["size"]
                image = Path(path)  # .../images/<part>/<name>.jpg -> .../labels/<part>/<name>.txt
                label = image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt"
                truth = [
                    Box(
                        cls,
                        (cx - bw / 2) * w,
                        (cy - bh / 2) * h,
                        (cx + bw / 2) * w,
                        (cy + bh / 2) * h,
                    )
                    for k, cx, cy, bw, bh in (
                        map(float, ln.split())
                        for ln in label.read_text().splitlines()
                        if ln.strip()
                    )
                    if CLASSES[int(k)] == cls
                ]
                found = [False] * len(truth)
                for d in sorted(
                    (d for d in p["dets"] if d[0] == cls and d[1] >= c), key=lambda d: -d[1]
                ):
                    box = Box(cls, *d[2:6])
                    best = max(
                        (i for i in range(len(truth)) if not found[i]),
                        key=lambda i: iou(box, truth[i]),
                        default=None,
                    )
                    if best is not None and iou(box, truth[best]) >= min_iou:
                        found[best] = True
                        tp += 1
                    else:
                        fp += 1
                fn += found.count(False)
            n = len(groups.get(cls, []))
            row.update(
                precision=round(tp / (tp + fp), 3) if tp + fp else None,
                recall=round(tp / (tp + fn), 3) if tp + fn else None,
                fp_per_image=round(fp / n, 3) if n else None,
            )
            other = next(k for k in CLASSES if k != cls)  # the other class's photos hold none
            for neg in ("waste_floor", "sanpo", other, "phone"):
                items = groups.get(neg, [])
                hits = [sum(d[0] == cls and d[1] >= c for d in p["dets"]) for _, p in items]
                if items:
                    key = "other" if neg == other else neg
                    row[f"{key}_alarms_per_image"] = round(sum(hits) / len(items), 4)
                    row[f"{key}_images_with_alarm"] = sum(h > 0 for h in hits)
            rows.append(row)
        res["classes"][cls] = rows
        # the least confidence with no false alarm on the labelled negatives (pick it on val)
        res["pick"][cls] = next(
            (r["conf"] for r in rows if not any(r.get(f"{n}_images_with_alarm") for n in NEGS)),
            None,
        )
    return res


def evaluate(a) -> int:
    cache = Path(a.out).with_suffix(".preds.json")
    if cache.exists() and not a.again:
        preds = json.loads(cache.read_text())
    else:
        preds = predict(a)
        cache.write_text(json.dumps(preds))
    confs = [float(c) for c in a.conf.split(",")]
    res = score(preds, a.extra, confs, a.iou)
    res.update(weights=a.weights, imgsz=a.imgsz, split=a.split, iou=a.iou, prompts=a.prompts)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["images"]), "pick:", json.dumps(res["pick"]))
    for cls, rows in res["classes"].items():
        for r in rows:
            print(cls, json.dumps(r))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--wires", type=int, default=400, help="REMODEL training pairs to read out")
    f.add_argument("--workers", type=int, default=12)
    b = sub.add_parser("build")
    b.add_argument("--raw", required=True)
    b.add_argument("--sanpo", help="the sanpo-eval tree (tools/fetch_sanpo.py), for negatives")
    b.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--base", default="yolo26s.pt")
    t.add_argument("--out", required=True)
    t.add_argument("--name", default="floor")
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--workers", type=int, default=4)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--out", required=True, help="the scores (JSON); predictions are kept beside it")
    e.add_argument("--split", default="test", choices=("val", "test"))
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--low", type=float, default=0.05)
    e.add_argument("--conf", default=",".join(f"{c / 20:.2f}" for c in range(1, 20)))
    e.add_argument("--iou", type=float, default=0.3)
    e.add_argument("--extra", help="a folder of unlabelled frames scored for false alarms only")
    e.add_argument("--prompts", help="YOLOE only: comma-separated names to look for instead")
    e.add_argument("--prompt-map", help='JSON {prompt name: "cable" or "litter"} for --prompts')
    e.add_argument(
        "--again", action="store_true", help="run the model again, not the kept predictions"
    )
    a = p.parse_args(argv)
    return {"fetch": fetch, "build": build, "train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
