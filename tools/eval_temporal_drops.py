"""Do fewer false drops and the same real ones come out of the depth when it is checked over time?

    python3 tools/eval_temporal_drops.py ~/route/walk1_cam --backend dav2 --second moge2 \\
        --marks ~/route/marks.csv --out ~/route/temporal_walk1_cam.json

The input is a phone recording (a folder with session.jsonl, as demo.server --record writes it:
the tilt comes from its motion messages), a folder of frames (.jpg or .png, in name order, one
every --step-s seconds, tilted --pitch-deg), or a video file.

Each frame goes through the demo's own ground reader (demo.depth.Reader, imported, not copied) on
the depth of a backend, and a frame is a "drop" when it reads a drop or stairs down. Modes:

  perframe:<A>   today's rule on backend A (the first), and perframe:<B> on the second
  temporal       A's drops that stayed over --need frames with a steady depth (demo.temporal_depth)
  agree          frames where A and B both read a drop
  temporal+agree both of the above

Backends: dav2 (what the demo runs), vda (Video Depth Anything small, metric; Apache-2.0 for the
small model; needs its repo and checkpoint, --vda-repo), moge2 (MoGe-2, MIT code; pip install
git+https://github.com/microsoft/MoGe). Each is loaded only when asked for. Drops are counted as
events: flagged frames less than --merge-s apart are one. With --marks (the CSV of
tools/score_walks.py) the recall of the stairs_down and drop marks is given, and the events that
fit no mark count as false, per minute.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src" / "mana_perception")]

from demo import depth as dz  # noqa: E402
from demo import temporal_depth as td  # noqa: E402
from mana_perception import depth as dp  # noqa: E402
from tools import score_walks as sw  # noqa: E402

DROPS = (dp.DROP, dp.STAIRS_DOWN)
STEPS_PER_S = 1.8  # walker's steps per second: the reader's relearn timing has no step count here
VIDEO = (".mp4", ".mov", ".avi", ".mkv", ".webm")


# ---------------------------------------------------------------- frames


def jpeg_of(path: Path) -> bytes:
    if path.suffix.lower() in (".jpg", ".jpeg"):
        return path.read_bytes()
    import io

    from PIL import Image

    with Image.open(path) as im:
        out = io.BytesIO()
        im.convert("RGB").save(out, "JPEG", quality=92)
        return out.getvalue()


def frames_of(source: Path, step_s: float, pitch_deg: float, max_frames: int | None):
    """[(seconds, jpeg bytes, pitch in rad)] at about one every step_s."""
    fallback = math.radians(pitch_deg)
    out: list[tuple[float, bytes, float]] = []
    if source.is_file() and source.suffix.lower() in VIDEO:
        import cv2

        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        every, i = max(1, round(step_s * fps)), 0
        while cap.isOpened():
            ok, bgr = cap.read()
            if not ok:
                break
            if i % every == 0:
                out.append((i / fps, cv2.imencode(".jpg", bgr)[1].tobytes(), fallback))
            i += 1
        cap.release()
    elif (source / "session.jsonl").exists():
        from demo import recording

        gravity, last = None, -1e9
        for line in recording.read(source):
            msg = line.get("msg")
            if msg and msg.get("type") == "motion" and "az" in msg:
                gravity = (msg["ax"], msg["ay"], msg["az"])
            if "frame" in line and line["t"] - last >= step_s:
                last = line["t"]
                pitch = None if gravity is None else dz.camera_pitch(*gravity)
                out.append((line["t"], (source / line["frame"]).read_bytes(), pitch or fallback))
    else:
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        out = [(i * step_s, jpeg_of(p), fallback) for i, p in enumerate(files)]
    return out[:max_frames] if max_frames else out


# ---------------------------------------------------------------- backends


def rgb_of(jpeg: bytes, long_side: int = 640) -> np.ndarray:
    import io

    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as im:
        im = im.convert("RGB")
        scale = long_side / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)))
        return np.asarray(im)


def dav2_depths(jpegs, size: int, **_):
    model = dz.DepthModel.load(size=size)
    if model is None:
        raise RuntimeError("Depth Anything V2 did not load (see the line above)")
    return (model.estimate(j) for j in jpegs)


def moge2_depths(jpegs, moge_name: str, **_):
    import torch
    from moge.model.v2 import MoGeModel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoGeModel.from_pretrained(moge_name).to(dev).eval()

    def run():
        for j in jpegs:
            x = torch.tensor(rgb_of(j) / 255, dtype=torch.float32, device=dev).permute(2, 0, 1)
            with torch.inference_mode():
                out = model.infer(x)
            depth = out["depth"].float().cpu().numpy()
            yield np.where(out["mask"].cpu().numpy() > 0, depth, np.nan)

    return run()


def vda_depths(jpegs, vda_repo: str, vda_ckpt: str | None, chunk: int = 32, **_):
    """Video Depth Anything small, metric. Chunks of `chunk` frames go through together (it keeps
    its own memory inside a chunk); the model starts again at each chunk."""
    import torch

    repo = Path(vda_repo).expanduser()
    default = repo / "checkpoints" / "metric_video_depth_anything_vits.pth"
    ckpt = Path(vda_ckpt).expanduser() if vda_ckpt else default
    if not ckpt.exists():
        raise RuntimeError(f"no checkpoint at {ckpt}")
    sys.path.insert(0, str(repo))
    from video_depth_anything.video_depth import VideoDepthAnything

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
    model = VideoDepthAnything(**cfg, metric=True)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    model = model.to(dev).eval()

    def run():
        batch = []
        for j in [*jpegs, None]:
            if j is not None:
                batch.append(rgb_of(j))
            if batch and (j is None or len(batch) == chunk):
                frames = np.stack(batch)
                depths, _fps = model.infer_video_depth(frames, 5, input_size=518, device=dev)
                yield from depths
                batch = []

    return run()


BACKENDS = {"dav2": dav2_depths, "vda": vda_depths, "moge2": moge2_depths}


# ---------------------------------------------------------------- reading


def drop_flags(depths, frames, label: str, check: td.DropConfirmer | None = None):
    """Today's rule: the demo's reader on each depth image, in order. A frame is a drop when the
    ground read is a drop or stairs down. With a DropConfirmer, the same frames go through it too
    (the maps are not kept: they are large). Returns (flags, confirmed or None)."""
    reader = dz.Reader(dz.Mount())
    flags, confirmed = [], []
    for n, ((t, _, pitch), depth) in enumerate(zip(frames, depths, strict=True)):
        seen = reader.read(depth, pitch, int(t * STEPS_PER_S))
        flags.append(seen.reading is not None and seen.reading.ground in DROPS)
        if check is not None:
            confirmed.append(check.update(depth, flags[-1]))
        if n % 100 == 0:
            print(f"  {label}: frame {n}/{len(frames)}", file=sys.stderr, flush=True)
    return flags, (confirmed if check is not None else None)


# ---------------------------------------------------------------- scoring


def events(times, flags, merge_s: float = 1.0) -> list[tuple[float, float]]:
    """(start, end) of each run of flagged frames; runs less than merge_s apart are one."""
    out: list[list[float]] = []
    for t, f in zip(times, flags, strict=True):
        if not f:
            continue
        if out and t - out[-1][1] < merge_s:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


def score(evs, marks, minutes: float, early_s: float = sw.EARLY_S) -> dict:
    """Events per minute, and against the marks: recall, and the events that answer no mark."""
    res = {"events": len(evs), "per_min": round(len(evs) / minutes, 2) if minutes else None}
    if marks is None:
        return res

    def answers(ev, m):
        return ev[1] >= m.start_s - early_s and ev[0] <= m.end_s

    caught = [m for m in marks if any(answers(e, m) for e in evs)]
    false = [e for e in evs if not any(answers(e, m) for m in marks)]
    res.update(
        marks=len(marks),
        caught=len(caught),
        recall=round(len(caught) / len(marks), 2) if marks else None,
        false_events=len(false),
        false_per_min=round(len(false) / minutes, 2) if minutes else None,
    )
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source", type=Path, help="a recording, a folder of frames or a video")
    p.add_argument("--backend", default="dav2", choices=BACKENDS)
    p.add_argument("--second", choices=BACKENDS, help="the second, independent depth model")
    p.add_argument("--marks", type=Path, help="hand marks, as tools/score_walks.py reads them")
    p.add_argument("--recording", help="the marks' recording name (default: the source's name)")
    p.add_argument("--hazards", default="stairs_down,drop", help="mark kinds that count")
    p.add_argument("--step-s", type=float, default=0.2, help="seconds between frames used")
    p.add_argument("--pitch-deg", type=float, default=25.0, help="tilt when the input has none")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--size", type=int, default=518, help="the demo's depth input size")
    p.add_argument("--need", type=int, default=3, help="frames a drop must stay")
    p.add_argument("--tol", type=float, default=0.1, help="a depth change (log ratio) that counts")
    p.add_argument("--max-share", type=float, default=0.2, help="share of the region that may move")
    p.add_argument("--merge-s", type=float, default=1.0)
    p.add_argument("--vda-repo", default="~/models/Video-Depth-Anything")
    p.add_argument("--vda-ckpt")
    # 96 frames at once needed over 10 GB on the lab GPU (out of memory, 30 Nov); 32 fits
    p.add_argument("--chunk", type=int, default=32, help="Video Depth Anything: frames at once")
    # its temporal attention asked for 4.3 GB more on top of 7.3 GB (lab, 30 Nov): 10 GB is short
    p.add_argument("--gpu-gb", type=float, default=10.0, help="GPU memory this run may use")
    p.add_argument("--moge-name", default="Ruicheng/moge-2-vits-normal")
    p.add_argument("--out", type=Path, help="the numbers, as JSON")
    a = p.parse_args(argv)

    try:  # the GPU is shared: stay under --gpu-gb (Video Depth Anything needs about 12 GB)
        import torch

        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / total))
    except ImportError:
        pass
    frames = frames_of(a.source, a.step_s, a.pitch_deg, a.max_frames)
    if len(frames) < 2:
        print(f"no frames in {a.source}", file=sys.stderr)
        return 2
    times = [t for t, _, _ in frames]
    minutes = (times[-1] - times[0]) / 60
    print(f"{len(frames)} frames, {minutes:.1f} min, from {a.source}")
    jpegs = [j for _, j, _ in frames]
    opts = vars(a)

    flags: dict[str, list[bool]] = {}
    temporal = None
    for name in dict.fromkeys([a.backend, a.second] if a.second else [a.backend]):
        check = td.DropConfirmer(a.need, a.tol, a.max_share) if name == a.backend else None
        try:
            flags[name], got = drop_flags(BACKENDS[name](jpegs, **opts), frames, name, check)
        except Exception as e:  # not installed, no weights, out of memory: say so, go on
            print(f"backend {name} not available: {e}", file=sys.stderr)
            if name == a.backend:
                return 1
            continue
        temporal = got if check is not None else temporal

    first = flags[a.backend]
    modes = {f"perframe:{n}": f for n, f in flags.items()}
    modes["temporal"] = temporal
    if a.second in flags:
        both = [x and y for x, y in zip(first, flags[a.second], strict=True)]
        modes["agree"] = both
        modes["temporal+agree"] = [x and y for x, y in zip(temporal, both, strict=True)]
    marks = None
    if a.marks:
        name, kinds = a.recording or a.source.stem, a.hazards.split(",")
        marks = [m for m in sw.read_marks(a.marks) if m.recording == name and m.hazard in kinds]
        print(f"{len(marks)} marks of {a.hazards} for {name!r}")
    results = {m: score(events(times, f, a.merge_s), marks, minutes) for m, f in modes.items()}
    for m, r in results.items():
        print(f"{m:24s} {r}")
    if a.out:
        a.out.write_text(json.dumps({"minutes": round(minutes, 2), "modes": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
