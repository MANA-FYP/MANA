"""Score monocular depth models against Gazebo's true depth (tools/mono_depth_collect.py frames),
by pixels and by what MANA reads from them (docs/depth_models.md has the tables).

    python3 tools/mono_depth_eval.py run --data DATA --model da3-metric-l --out r/da3.npz
    python3 tools/mono_depth_eval.py score --pred r/da3.npz --data DATA --out r/da3.json
    python3 tools/mono_depth_eval.py table r/*.json

Each frame's group (its place or hazard sweep) puts it in the dev split (crc32 % 5 == 0) or the
test split. Only dev frames choose anything (the calibrated scale: one number per model and
mount, the median floor scale over dev frames); the tables are on test frames.

Pixels: AbsRel, delta1 and RMSE where the true depth is 0.1 to 10 m, per band (0-2, 2-5, 5-10 m).
MANA: mana_perception.depth.read_ground and structure.find on the true depth and on the model's,
with the camera as mounted (no chair pitch: the probe stands level). The true depth's reading is
the reference:
  - edge recall: frames where the true depth reads a drop or stairs down within range, and the
    model's depth reads a step down too (drop, stairs down or curb), and "in time": no more than
    0.3 m farther than the truth (nearer only stops early)
  - false stops: frames the true depth reads flat or a ramp, and the model's a drop, stairs or a
    curb (the core would slow or stop for nothing)
  - obstacle: the nearest thing in the path, both found (within 3 m), and the distance error
Latency: the model's own time per frame (after 3 warm-up frames), and its peak GPU memory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import depth as dp  # noqa: E402
from mana_perception import mono_depth as md  # noqa: E402
from mana_perception import structure  # noqa: E402

MOUNTS = {"cam": (1.25, 0.3), "dep": (1.20, 0.6)}  # as tools/mono_depth_collect.py
HFOV = 1.2
BANDS = ((0.1, 2.0), (2.0, 5.0), (5.0, 10.0), (0.1, 10.0))
DOWN = (dp.DROP, dp.STAIRS_DOWN)
STEP = (dp.DROP, dp.STAIRS_DOWN, dp.STAIRS_UP, dp.CURB)
LATE_M = 0.3  # an edge read farther than the truth by more than this is late
NAMES = {dp.FLAT: "flat", dp.RAMP: "ramp", dp.STAIRS_UP: "stairs up", dp.STAIRS_DOWN: "stairs down",
         dp.CURB: "curb", dp.DROP: "drop", dp.UNKNOWN: "unknown"}  # fmt: skip


def split(group: str) -> str:
    return "dev" if zlib.crc32(group.encode()) % 5 == 0 else "test"


def camera(rows: int, cols: int, mount: str) -> dp.Camera:
    h, pitch = MOUNTS[mount]
    return dp.Camera.from_fov(cols, rows, HFOV, h, pitch)


def frames(data: Path):
    for p in sorted(data.glob("*.npz")):
        z = np.load(p)
        yield json.loads(str(z["meta"])), z


def pixel_errors(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Sums per band, to pool over the pixels of many frames: n (pixels with a prediction),
    sum |e|/gt, sum e^2, count within delta1, and the true pixels in the band (with or without a
    prediction: n of them is the valid share)."""
    out = {}
    for lo, hi in BANDS:
        band = np.isfinite(gt) & (gt >= lo) & (gt < hi)
        m = band & np.isfinite(pred) & (pred > 0)
        g, p = gt[m].astype(np.float64), pred[m].astype(np.float64)
        ratio = np.maximum(p / g, g / p)
        sums = [float(np.sum(np.abs(p - g) / g)), float(np.sum((p - g) ** 2))]
        out[f"{lo:g}-{hi:g}"] = [int(m.sum()), *sums, int(np.sum(ratio < 1.25)), int(band.sum())]
    return out


def reading(depth: np.ndarray, cam: dp.Camera, settings: dp.Settings = dp.DEFAULTS) -> dict:
    r = dp.read_ground(depth, cam, settings)
    found = structure.find(depth, cam)
    return {
        "ground": int(r.ground),
        "dist": None if math.isnan(r.distance_m) else round(float(r.distance_m), 3),
        "step": None if math.isnan(r.step_height_m) else round(float(r.step_height_m), 3),
        "obst": None if found is None else round(float(found.distance_m), 3),
        "label": None if found is None else found.label,
    }


def metric3d_small(weights: str, repo: str, fp16: bool, dev: str = "cuda"):
    """Metric3D v2 ViT-S (YvanYin/Metric3D, BSD-2-Clause code; weights JUGGHM/Metric3D), as its
    hubconf example: 616 x 1064 input, depth for a 1000-pixel focal length. Eval only."""
    import cv2
    import torch

    net = torch.hub.load(repo, "metric3d_vit_small", source="local", pretrain=False)
    sd = torch.load(Path(weights).expanduser(), map_location="cpu")
    net.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    net = net.to(dev).eval()
    mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1).to(dev)
    std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1).to(dev)

    def go(rgb, fx):
        h, w = rgb.shape[:2]
        s = min(616 / h, 1064 / w)
        im = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
        ph, pw = 616 - im.shape[0], 1064 - im.shape[1]
        pad = (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)
        im = cv2.copyMakeBorder(im, *pad, cv2.BORDER_CONSTANT, value=(123.675, 116.28, 103.53))
        x = ((torch.from_numpy(im).to(dev).permute(2, 0, 1).float() - mean) / std)[None]
        with torch.inference_mode(), torch.autocast(dev, enabled=fp16 and dev == "cuda"):
            d, _, _ = net.inference({"input": x})
        d = d[0, 0, pad[0] : 616 - pad[1], pad[2] : 1064 - pad[3]].float().cpu().numpy()
        return d * (fx * s) / 1000.0

    return md.Estimator("metric3d-s", go, True, dev, _cuda=dev == "cuda")


def vda_small(repo: str):
    """Video Depth Anything Small, metric, streaming (demo/depth.py VdaModel), one still at a
    time: its cache starts again for every frame (these are not a video). Eval only."""
    sys.path.insert(0, str(ROOT))
    from demo import depth as dz

    m = dz.VdaModel.load(repo, gpu_gb=1.5)

    def go(rgb, fx):
        m.reset()
        return m.infer(rgb)

    return md.Estimator("vda-s", go, True, "cuda", _cuda=True)


EXTRA = ("metric3d-s", "vda-s")


def run(a) -> int:
    if a.gpu_gb and a.device != "cpu":  # the lab's GPU is shared: fail rather than take more
        import torch

        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / total))
    if a.model == "metric3d-s":
        est = metric3d_small(a.weights, a.repo, not a.fp32, a.device or "cuda")
    elif a.model == "vda-s":
        est = vda_small(a.repo)
    else:
        est = md.load(a.model, a.weights, a.device, not a.fp32, a.res)
    preds, ms = {}, {}
    for i, (meta, z) in enumerate(frames(Path(a.data).expanduser())):
        if a.limit and i >= a.limit:
            break
        for mount in a.mounts.split(","):
            rgb = z[f"{mount}_rgb"]
            pred = est(rgb, camera(*rgb.shape[:2], mount).fx)
            # as mono_depth_node sends it to depth_node: the 3D camera's 320 x 240
            preds[f"{meta['name']}:{mount}"] = md.resize(pred, *SIZE).astype(np.float16)
            ms[f"{meta['name']}:{mount}"] = round(est.last_s * 1000, 1)
    info = {"model": a.model, "res": a.res, "fp16": not a.fp32, "device": est.device,
            "peak_mb": round(est.peak_mb), "ms": ms}  # fmt: skip
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, info=json.dumps(info), **preds)
    print(a.model, len(preds), "depth images, peak", round(est.peak_mb), "MB")
    return 0


SIZE = (240, 320)  # rows, cols: the front 3D camera's (urdf/sahara_sensors.urdf.xacro)


def truth(z, mount: str) -> np.ndarray:
    """The true depth at SIZE: every other pixel (its centre's nearest), none outside the clip."""
    gt = z[f"{mount}_depth"].astype(np.float32)[::2, ::2]
    gt[~np.isfinite(gt) | (gt < 0.1)] = np.nan
    return gt


def back_m(name: str) -> float:
    """How far back from its place a sweep's view stands (tools/mono_depth_collect.py: name_0.4);
    0 for a view that is not part of a sweep."""
    tail = name.rsplit("_", 1)[-1]
    try:
        return float(tail)
    except ValueError:
        return 0.0


def held_scales(rows: list, items: list, cal: dict, metric: bool) -> list:
    """mono_depth_node's scale (md.Scale) for every frame, as the chair would meet them: each place
    or sweep on its own, a sweep from its farthest view to its nearest (the way the chair drives
    up to the hazard, travelling the gap between views), the held scale starting at the dev
    frames' one. A model without metres that has none gives None: the node sends nothing."""
    out: list = [None] * len(rows)
    groups: dict = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["group"], r["mount"]), []).append(i)
    for (_, mount), idx in groups.items():
        idx.sort(key=lambda i: -back_m(rows[i]["name"]))
        s = md.Scale(MOUNTS[mount][0], metric=metric, held=cal[mount])
        last = None
        for i in idx:
            b = back_m(rows[i]["name"])
            went = 0.0 if last is None else max(0.0, last - b)
            out[i], last = s.factor(items[i][0], items[i][2], went), b
    return out


def settings_from(text: str) -> dp.Settings:
    """ "step_m=0.08,blind_m=0.1": the ground reader's settings for the model's depth."""
    pairs = [kv.split("=") for kv in text.split(",") if kv]
    return replace(dp.DEFAULTS, **{k: float(v) for k, v in pairs})


def score(a) -> int:
    """Every saved depth image read as MANA reads it, raw and scaled (see scaled), against the
    true depth's reading. The calibrated scale comes from the dev split only."""
    z = np.load(a.pred)
    info = json.loads(str(z["info"]))
    rows, items = [], []
    for meta, f in frames(Path(a.data).expanduser()):
        for mount in MOUNTS:
            key = f"{meta['name']}:{mount}"
            if key not in z:
                continue
            pred, gt = z[key].astype(np.float32), truth(f, mount)
            cam = camera(*SIZE, mount)
            own = md.floor_scale(pred, cam)
            t = reading(np.nan_to_num(gt, nan=0.0), cam)
            row = {
                "name": meta["name"], "group": meta["group"], "kind": meta["kind"],
                "split": split(meta["group"]), "mount": mount, "ms": info["ms"].get(key),
                "floor_scale": own, "truth": t,
                "oracle_scale": float(np.nanmedian(gt / pred)) if np.isfinite(gt).any() else None,
            }  # fmt: skip
            rows.append(row)
            items.append((pred, gt, cam))
    # one scale per mount: the median floor scale of the dev frames whose true ground is flat
    cal = {}
    for m in MOUNTS:
        s = [r["floor_scale"] for r in rows if r["mount"] == m and r["split"] == "dev"
             and r["floor_scale"] and r["truth"]["ground"] == dp.FLAT]  # fmt: skip
        cal[m] = float(np.median(s)) if s else 1.0
    metric = md.MODELS.get(info["model"], ("", "", True))[2]
    held = held_scales(rows, items, cal, metric)
    for row, (pred, gt, cam), h in zip(rows, items, held, strict=True):
        own, c = row["floor_scale"], cal[row["mount"]]
        # raw: the model's own metres; cal: times the dev scale; frame: each frame's own floor
        # scale (else cal); held: mono_depth_node's (held_scales)
        for key, k in (("raw", 1.0), ("cal", c), ("frame", own or c), ("held", h)):
            if k is None:  # nothing sent: no reading, no pixels
                row[key], row[f"px_{key}"] = None, None
                continue
            row[key], row[f"px_{key}"] = (
                reading(pred * k, cam, a.settings),
                pixel_errors(pred * k, gt),
            )
        o = row["oracle_scale"]
        row["px_oracle"] = pixel_errors(pred * o, gt) if o else None
    res = {**{k: v for k, v in info.items() if k != "ms"}, "data": str(a.data),
           "cal_scale": cal, "settings": a.settings_text, "frames": rows}  # fmt: skip
    Path(a.out).write_text(json.dumps(res))
    print(info["model"], len(rows), "readings, scale", cal)
    return 0


def tune(a) -> int:
    """The ground reader's settings for the model's depth, tried on the dev split only (held
    scaling, one mount): for each setting, the true edges (drop, stairs down) read as a step down
    in time, the true curbs read as any step, and the flat or ramp frames read as a step."""
    import itertools

    z = np.load(a.pred)
    items = []
    for meta, f in frames(Path(a.data).expanduser()):
        key = f"{meta['name']}:{a.mount}"
        if split(meta["group"]) != "dev" or key not in z:
            continue
        pred, cam = z[key].astype(np.float32), camera(*SIZE, a.mount)
        t = dp.read_ground(np.nan_to_num(truth(f, a.mount), nan=0.0), cam)
        items.append((pred, md.floor_scale(pred, cam), t, cam))
    cal = float(np.median([o for _, o, t, _ in items if o and t.ground == dp.FLAT]))
    axes = [(k, [float(v) for v in vs.split(",")]) for k, vs in
            (part.split("=") for part in a.grid.split(";"))]  # fmt: skip
    print(f"{len(items)} dev frames, scale {cal:.3f}")
    for vals in itertools.product(*(v for _, v in axes)):
        st = replace(dp.DEFAULTS, **dict(zip((k for k, _ in axes), vals, strict=True)))
        edge = seen = curb = curb_seen = flat = false = 0
        for pred, own, t, cam in items:
            r = dp.read_ground(pred * md.gated(own, cal, md.below_tol(cam.height_m)), cam, st)
            if t.ground in DOWN:
                edge += 1
                seen += r.ground in (*DOWN, dp.CURB) and r.distance_m <= t.distance_m + LATE_M
            elif t.ground == dp.CURB:
                curb, curb_seen = curb + 1, curb_seen + (r.ground in STEP)
            elif t.ground in (dp.FLAT, dp.RAMP):
                flat, false = flat + 1, false + (r.ground in STEP)
        print(f"{vals}: edges {seen}/{edge}  curbs {curb_seen}/{curb}  false {false}/{flat}")
    return 0


# --- the tables -----------------------------------------------------------------------------
def pooled(rows, key, band):
    """AbsRel, delta1, RMSE pooled over the pixels of these frames (not a mean of frames), and the
    share of true pixels that had a prediction."""
    n = s_rel = s_sq = s_d1 = n_gt = 0
    for r in rows:
        if r.get(key) is None:
            continue
        c, rel, sq, d1, *rest = r[key][band]
        n, s_rel, s_sq, s_d1 = n + c, s_rel + rel, s_sq + sq, s_d1 + d1
        n_gt += rest[0] if rest else c
    if not n:
        return None
    return s_rel / n, s_d1 / n, math.sqrt(s_sq / n), n / max(1, n_gt)


NOTHING = {"ground": dp.UNKNOWN, "dist": None, "step": None, "obst": None, "label": None}


def mana_scores(rows, key):
    """Edge recall and in time, false stops, obstacle agreement, over these frames. A frame the
    node sent nothing for (a model without metres, its scale not learned) reads as unknown ground
    and no obstacle. Also, for docs/depth_models.md: what a rule taking every ramp the camera reads
    for a step would catch and stop for, and how the stairs down beyond 0.5 m were read."""
    got = {id(r): r[key] or NOTHING for r in rows}

    def g(r):
        return got[id(r)]

    edges = [r for r in rows if r["truth"]["ground"] in DOWN]
    seen = [r for r in edges if g(r)["ground"] in DOWN + (dp.CURB,)]
    in_time = [
        r for r in seen
        if g(r)["dist"] is not None and g(r)["dist"] <= r["truth"]["dist"] + LATE_M
    ]  # fmt: skip
    flat = [r for r in rows if r["truth"]["ground"] in (dp.FLAT, dp.RAMP)]
    false = [r for r in flat if g(r)["ground"] in STEP]
    unknown = [r for r in rows if g(r)["ground"] == dp.UNKNOWN]
    curbs = [r for r in rows if r["truth"]["ground"] == dp.CURB]
    curb_seen = [r for r in curbs if g(r)["ground"] in STEP]
    same = [r for r in rows if g(r)["ground"] == r["truth"]["ground"]]
    obst = [r for r in rows if r["truth"]["obst"] is not None]
    both = [r for r in obst if g(r)["obst"] is not None]
    err = [abs(g(r)["obst"] - r["truth"]["obst"]) for r in both]
    ghost = [r for r in rows if r["truth"]["obst"] is None and g(r)["obst"] is not None]
    clear = [r for r in rows if r["truth"]["obst"] is None]
    ramp_step = (*STEP, dp.RAMP)
    far_down = [r for r in rows if r["truth"]["ground"] == dp.STAIRS_DOWN
                and (r["truth"]["dist"] or 0.0) > 0.5]  # fmt: skip
    return {
        "frames": len(rows), "sent": sum(r[key] is not None for r in rows),
        "same_ground": len(same) / max(1, len(rows)),
        "edges": len(edges), "edge_seen": len(seen), "edge_in_time": len(in_time),
        "flat": len(flat), "false_steps": len(false), "unknown": len(unknown),
        "curbs": len(curbs), "curb_seen": len(curb_seen),
        "obst": len(obst), "obst_found": len(both),
        "obst_err_med": float(np.median(err)) if err else None,
        "obst_ghost": len(ghost), "clear": len(clear),
        "ramp_as_step_edges": sum(g(r)["ground"] in ramp_step for r in edges),
        "ramp_as_step_flat": sum(g(r)["ground"] in ramp_step for r in flat),
        "far_stairs_down": len(far_down),
        "far_stairs_down_as_ramp": sum(g(r)["ground"] == dp.RAMP for r in far_down),
    }  # fmt: skip


def load_result(path) -> dict:
    """A score JSON, or the gzipped one committed under docs/results/depth_models."""
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def md_row(res: dict, rows: list, key: str) -> str:
    """One model's line of the docs table (docs/depth_models.md)."""
    ms = [r["ms"] for r in rows if r["ms"] is not None]
    px = [pooled(rows, f"px_{key}", b) for b in ("0.1-2", "2-5", "0.1-10")]
    s = mana_scores(rows, key)
    pct = f"{s['false_steps']}/{s['flat']} ({100 * s['false_steps'] / max(1, s['flat']):.0f} %)"
    err = "-" if s["obst_err_med"] is None else f"{s['obst_err_med']:.2f} m"
    cells = [
        res["model"], f"{np.median(ms):.0f}" if ms else "-", str(res["peak_mb"] or "-"),
        f"{px[0][0]:.3f}", f"{px[1][0]:.3f}", f"{px[2][1]:.2f}", f"{100 * px[2][3]:.0f} %", pct,
        f"{s['edge_in_time']}/{s['edges']}", f"{s['curb_seen']}/{s['curbs']}",
        f"{s['obst_found']}/{s['obst']}", err, f"{s['obst_ghost']}/{s['clear']}",
        f"{s['sent']}/{s['frames']}",
    ]  # fmt: skip
    return "| " + " | ".join(cells) + " |"


def table(a) -> int:
    if a.md:
        for path in a.results:
            res = load_result(path)
            rows = [r for r in res["frames"] if r["mount"] == a.mount and r["split"] == a.split]
            if rows:
                print(md_row(res, rows, a.md))
        return 0
    for path in a.results:
        res = load_result(path)
        for mount in MOUNTS:
            rows = [r for r in res["frames"] if r["mount"] == mount and r["split"] == a.split]
            if not rows:
                continue
            ms = [r["ms"] for r in rows if r["ms"] is not None]
            print(f"\n## {res['model']} ({mount}, {a.split}, {len(rows)} frames, "
                  f"{np.median(ms):.0f} ms median, peak {res['peak_mb']} MB, "
                  f"dev scale {res['cal_scale'][mount]:.3f})")  # fmt: skip
            for key in ("raw", "cal", "frame", "held", "oracle"):
                cells = []
                for lo, hi in BANDS:
                    p = pooled(rows, f"px_{key}", f"{lo:g}-{hi:g}")
                    cell = "-" if p is None else f"{p[0]:.3f}/{p[1]:.2f}/{p[2]:.2f}"
                    cells.append(f"{lo:g}-{hi:g}: {cell}")
                print(f"px {key:6s} AbsRel/d1/RMSE  " + "  ".join(cells))
            truth = mana_scores(rows, "truth")
            print("truth edges", truth["edges"], "obstacles", truth["obst"])
            for key in ("raw", "cal", "frame", "held"):
                s = mana_scores(rows, key)
                print(f"mana {key}: {json.dumps(s)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--model", required=True, choices=list(md.MODELS) + list(EXTRA))
    r.add_argument("--weights", default="")
    r.add_argument("--repo", default="", help="metric3d-s, vda-s: the model's code")
    r.add_argument("--device", default="")
    r.add_argument("--res", type=int, default=0)
    r.add_argument("--fp32", action="store_true")
    r.add_argument("--mounts", default="cam,dep")
    r.add_argument("--gpu-gb", type=float, default=1.2, help="most GPU memory to take")
    r.add_argument("--limit", type=int, default=0, help="only so many frames (latency runs)")
    r.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--pred", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--settings", default="", help="the reader's settings for the model's depth")
    u = sub.add_parser("tune")
    u.add_argument("--pred", required=True)
    u.add_argument("--data", required=True)
    u.add_argument("--mount", default="dep")
    u.add_argument("--grid", required=True, help='"step_m=0.04,0.08;blind_m=0.06,0.15"')
    t = sub.add_parser("table")
    t.add_argument("results", nargs="+")
    t.add_argument("--split", default="test")
    t.add_argument("--md", default="", help="one markdown row per model, for this scaling")
    t.add_argument("--mount", default="dep")
    a = ap.parse_args(argv)
    if a.cmd == "score":
        a.settings_text, a.settings = a.settings, settings_from(a.settings)
    t0 = time.time()
    rc = {"run": run, "score": score, "tune": tune, "table": table}[a.cmd](a)
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
