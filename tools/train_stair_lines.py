"""Train the stair-lines model (mana_perception.stair_lines): step edges, from colour and depth.

    python3 tools/train_stair_lines.py prep --out CACHE --mendeley RGBD/train \\
        --sanpo datasets/sanpo --gazebo FRAMES[:RAISE_M] ...
    python3 tools/train_stair_lines.py train --cache CACHE --epochs 12 --out runs/stair_lines.pt

prep writes one npz per frame (rgb, dep: the depth plane as 0..255, tgt: 1 on a step edge) at
stair_lines.SIZE from three sources:
  --mendeley  the RGB-D stair set of Wang et al. (Mendeley Data 6kffmjt7g2, CC BY 4.0): images,
              depth (8-bit), labels with one line per step edge, "cls x1 y1 x2 y2" in 512 px
  --sanpo     SANPO's training walks: frames with no stairs in their mask, as frames with no edge
              (depth_npy where the walk has it, else depth_dav2)
  --gazebo    Gazebo frames of tools/mono_depth_collect.py (cam_rgb, cam_depth, dep_depth, meta):
              the edges of the campus stairwell's flights drawn from mana_sim.campus_world where the
              true depth shows them; the depth plane is the 3D camera's (dep_depth) moved into the
              colour camera's view, as the chair's classifier gets it. RAISE_M: the probe was raised
              this much (the rear cameras' mount).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

from mana_perception import stair_lines as sl  # noqa: E402

S = sl.SIZE
WIDTH = 3  # edge lines are drawn this many pixels thick at S
MOUNTS = {"cam": (1.25, 0.3), "dep": (1.20, 0.6)}  # tools/mono_depth_collect.py's probe
MOUNT_X, HFOV = 0.45, 1.2
DEPTH_CLIP = (0.3, 6.0)  # the chair's 3D camera (urdf/sahara_sensors.urdf.xacro)


def save(path: Path, rgb: np.ndarray, depth: np.ndarray | None, tgt: np.ndarray) -> None:
    rgb = np.asarray(Image.fromarray(rgb).resize((S, S)))
    plane = np.zeros((S, S), np.float32) if depth is None else sl.depth_plane(depth)
    dep = np.asarray(Image.fromarray(plane).resize((S, S), Image.NEAREST))
    np.savez_compressed(path, rgb=rgb, dep=np.round(dep * 255).astype(np.uint8), tgt=tgt)


def mendeley(folder: Path, out: Path) -> int:
    n = 0
    for ip in sorted((folder / "images").glob("*.jpg")):
        lp, dp = folder / "labels" / (ip.stem + ".txt"), folder / "depth" / (ip.stem + ".png")
        if not (lp.exists() and dp.exists()):
            continue
        rgb = np.asarray(Image.open(ip).convert("RGB"))
        k = S / rgb.shape[1]
        tgt = Image.new("L", (S, S), 0)
        draw = ImageDraw.Draw(tgt)
        for row in lp.read_text().split("\n"):
            v = row.split()
            if len(v) == 5:
                x1, y1, x2, y2 = (float(t) * k for t in v[1:])
                draw.line((x1, y1, x2, y2), fill=1, width=WIDTH)
        depth = np.asarray(Image.open(dp).convert("L"), dtype=np.float32)
        save(out / f"mend_{ip.stem}.npz", rgb, depth, np.asarray(tgt))
        n += 1
    return n


def sanpo(root: Path, out: Path, cap: int) -> int:
    frames = []
    for vf in sorted((root / "train").glob("*/*/video_frames")):
        for f in sorted(vf.glob("*.png")):
            m = vf.parent / "segmentation_masks" / f.name
            if m.exists():
                frames.append((f, m))
    rng = np.random.default_rng(0)
    n = 0
    for i in rng.permutation(len(frames)):
        f, m = frames[i]
        cam = f.parent.parent
        name = out / f"sanpo_{cam.parent.name[:8]}_{f.stem}.npz"
        if not name.exists():  # a larger cap adds to an earlier run's frames
            if (np.asarray(Image.open(m).convert("RGB"))[..., 0] == 15).any():
                continue  # stairs: they have no edge labels
            d = cam / "depth_npy" / (f.stem + ".npy")
            d = d if d.exists() else cam / "depth_dav2" / (f.stem + ".npy")
            depth = np.load(d).astype(np.float32) if d.exists() else None
            rgb = np.asarray(Image.open(f).convert("RGB"))
            save(name, rgb, depth, np.zeros((S, S), np.uint8))
        n += 1
        if n >= cap:
            break
    return n


def flight_edges(step_m: float = 0.01):
    """World points along every step edge of the stairwell: (x, y, z) arrays, each edge's top
    (nosing) and bottom corner."""
    from mana_sim import campus_world as cw

    run_end = cw.LANDING_Y - (cw.RISERS - 1) * cw.TREAD
    flights = (
        ((cw.STAIR[0], cw.STAIR_SPINE[0]), -1.0, cw.LANDING_Y, 0.0),  # A: south from the landing
        ((cw.STAIR_SPINE[1], cw.STAIR[1]), 1.0, run_end, cw.RISERS * cw.RISE),  # B: north
    )
    xs, ys, zs = [], [], []
    for k in range(cw.LEVELS):
        floor = cw.level_z(k)
        for (x0, x1), way, y0, base in flights:
            px = np.arange(x0 + 0.02, x1 - 0.02, step_m)
            for s in range(1, cw.RISERS + 1):
                y = y0 + way * (s - 1) * cw.TREAD
                for z in (floor + base + s * cw.RISE, floor + base + (s - 1) * cw.RISE):
                    xs.append(px)
                    ys.append(np.full_like(px, y))
                    zs.append(np.full_like(px, z))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)


def project(px, py, pz, meta: dict, height: float, pitch: float, rows: int, cols: int):
    """Pixel column, row and depth along the optical axis of world points, for the probe's camera
    (the inverse of tools/label_gazebo_stairs.points)."""
    c, s = math.cos(meta["yaw"]), math.sin(meta["yaw"])
    dx, dy = px - meta["x"], py - meta["y"]
    ahead = dx * c + dy * s - MOUNT_X
    left = -dx * s + dy * c
    rise = pz - meta["z"] - height
    d = ahead * math.cos(pitch) - rise * math.sin(pitch)
    up = ahead * math.sin(pitch) + rise * math.cos(pitch)
    f = (cols / 2.0) / math.tan(HFOV / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (cols - 1) / 2.0 - left / d * f
        v = (rows - 1) / 2.0 - up / d * f
    return u, v, d


def gazebo_target(z, meta: dict, raise_m: float, edges) -> np.ndarray:
    """1 on the step edges the colour camera sees (where its true depth agrees), at S."""
    depth = z["cam_depth"].astype(np.float32)
    rows, cols = depth.shape
    h, pitch = MOUNTS["cam"]
    u, v, d = project(*edges, meta, h + raise_m, pitch, rows, cols)
    u, v = np.round(np.nan_to_num(u, nan=-9)), np.round(np.nan_to_num(v, nan=-9))
    ok = (d > 0.2) & (d < 10.0) & (u >= 1) & (u <= cols - 2) & (v >= 1) & (v <= rows - 2)
    ui, vi, d = u[ok].astype(int), v[ok].astype(int), d[ok]
    near = np.min(
        [np.abs(depth[vi + a, ui + b] - d) for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0
    )
    seen = near < np.maximum(0.04, 0.03 * d)
    tgt = np.zeros((S, S), np.uint8)
    tgt[(vi[seen] * S) // rows, (ui[seen] * S) // cols] = 1
    pad = np.pad(tgt, 1)
    return np.max([pad[i : i + S, j : j + S] for i in range(3) for j in range(3)], axis=0)


def chair_depth(z, raise_m: float) -> np.ndarray:
    """The 3D camera's true depth (its clip range kept), moved into the colour camera's view."""
    dep = z["dep_depth"].astype(np.float32)[::2, ::2]  # the 3D camera's 320 x 240
    dep[~np.isfinite(dep) | (dep < DEPTH_CLIP[0]) | (dep > DEPTH_CLIP[1])] = 0.0
    (hc, pc), (hd, pd) = MOUNTS["cam"], MOUNTS["dep"]
    return sl.reproject(dep, HFOV, hd + raise_m, pd, (240, 320), HFOV, hc + raise_m, pc)


def gazebo(spec: str, out: Path, skip: tuple[str, ...]) -> int:
    folder, _, raise_m = spec.partition(":")
    raise_m = float(raise_m or 0.0)
    edges = flight_edges()
    n = 0
    for p in sorted(Path(folder).glob("*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        if any(meta["name"].startswith(s) for s in skip):
            continue
        tgt = gazebo_target(z, meta, raise_m, edges)
        save(out / f"gz_{meta['name']}.npz", z["cam_rgb"], chair_depth(z, raise_m), tgt)
        n += 1
    return n


def prep(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mendeley:
        print("mendeley", mendeley(a.mendeley, a.out), flush=True)
    if a.sanpo:
        print("sanpo", sanpo(a.sanpo, a.out, a.sanpo_cap), flush=True)
    for spec in a.gazebo:
        print("gazebo", spec, gazebo(spec, a.out, tuple(a.skip)), flush=True)
    return 0


# ---- training


def headlights(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A dim frame lit from the chair: dark overall, bright low in the middle (rgb 0..1)."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = rng.uniform(0.6, 1.0) * h, rng.uniform(0.35, 0.65) * w
    r = rng.uniform(0.3, 0.7) * w
    lamp = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))[..., None]
    out = rgb ** rng.uniform(1.0, 2.0) * (rng.uniform(0.1, 0.4) + rng.uniform(0.6, 1.4) * lamp)
    return np.clip(out + rng.normal(0, rng.uniform(0, 0.03), out.shape), 0, 1)


def sample(path: Path, rng: np.random.Generator, augment: bool):
    z = np.load(path)
    rgb = z["rgb"].astype(np.float32) / 255.0
    dep = z["dep"].astype(np.float32) / 255.0
    tgt = z["tgt"].astype(np.float32)
    if augment:
        if rng.random() < 0.5:
            rgb, dep, tgt = rgb[:, ::-1], dep[:, ::-1], tgt[:, ::-1]
        u = rng.random()
        if u < 0.3:
            rgb = headlights(rgb, rng)
        elif u < 0.6:
            rgb = np.clip(rgb ** rng.uniform(0.7, 2.0) * rng.uniform(0.3, 1.2), 0, 1)
        v = rng.random()
        if v < 0.1:
            dep = np.zeros_like(dep)  # no depth at all: still a colour model
        elif v < 0.5 and not path.name.startswith("gz_"):
            dep = dep.copy()  # the chair's 3D camera looks lower than its colour camera
            dep[: int(rng.uniform(0.1, 0.45) * S)] = 0
    x = np.concatenate([rgb.transpose(2, 0, 1), dep[None]])
    return np.ascontiguousarray(x, np.float32), np.ascontiguousarray(tgt[None])


def train(a) -> int:
    import torch
    import torch.nn.functional as F
    from mana_perception.stair_seg import Pretrained
    from torch.utils.data import DataLoader, Dataset

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    files = sorted(a.cache.glob("*.npz"))
    files = [f for f in files if not any(f.name.startswith(p) for p in a.hold)]
    print(f"{len(files)} frames", flush=True)

    class Frames(Dataset):
        def __len__(self):
            return len(files)

        def __getitem__(self, i):
            rng = np.random.default_rng((a.seed, i, torch.initial_seed() % 2**31))
            x, t = sample(files[i], rng, augment=True)
            return torch.from_numpy(x), torch.from_numpy(t)

    dl = DataLoader(
        Frames(), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True
    )
    dev = a.device
    if dev == "cuda" and a.gpu_gb:  # a shared GPU: fail rather than take others' memory
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / total))
    model = Pretrained(pretrained=True, in_ch=4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    pos = torch.tensor(a.pos_weight, device=dev)
    for ep in range(a.epochs):
        model.train()
        total = 0.0
        for x, t in dl:
            x, t = x.to(dev), t.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logit = model(x)
            logit = logit.float()
            p = torch.sigmoid(logit)
            dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logit, t, pos_weight=pos) + dice
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"epoch {ep + 1}/{a.epochs} loss {total / len(dl):.4f}", flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, a.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mendeley", type=Path)
    p.add_argument("--sanpo", type=Path)
    p.add_argument("--sanpo-cap", type=int, default=2500)
    p.add_argument("--gazebo", nargs="*", default=[], help="FOLDER or FOLDER:RAISE_M")
    p.add_argument("--skip", nargs="*", default=[], help="Gazebo frame names starting so")
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, required=True)
    t.add_argument("--hold", nargs="*", default=[], help="leave out frames starting so")
    t.add_argument("--out", type=Path, default=Path("runs/stair_lines.pt"))
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--pos-weight", type=float, default=5.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--device", default="cuda")
    t.add_argument("--gpu-gb", type=float, default=0.0, help="most GPU memory to take (0: no cap)")
    a = ap.parse_args(argv)
    return prep(a) if a.cmd == "prep" else train(a)


if __name__ == "__main__":
    raise SystemExit(main())
