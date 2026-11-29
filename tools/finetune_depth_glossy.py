"""Fine-tune the phone demo's depth model (Depth Anything V2, metric, small) on glossy floors and
glass.

    python3 tools/finetune_depth_glossy.py --booster ~/depth_glossy/data/booster \\
        --gsds datasets/gsds --frames ~/route/glossy_train --glossy ~/route/glossy_eval \\
        --out runs/depth_glossy --seed 0 --nll

LICENCE: the checkpoint this writes is derived from Booster (CC BY-NC 4.0) and GSD-S
(non-commercial), so it inherits a non-commercial restriction: research and demo use only, not
commercial use, whatever the licence of the base model (and the Depth Anything V2 base and large
models are CC-BY-NC themselves; only the small one is Apache-2.0). A LICENSE-NOTE.txt saying so is
written next to every saved checkpoint.

--frames and the folder that false drops are scored on (--glossy here, and in
tools/eval_depth_glossy.py) must be different walks: the tool refuses if the same recording is in
both. What --frames does: self-distillation. The target is the frozen teacher's own depth, so it
cannot fix the teacher's own glossy errors; any false-drop gain comes from Booster and the glass
pseudo-labels.

Why: on a real walk along a glossy corridor, ceiling-light reflections in the floor read as holes in
the floor, and the ground reader called them drops. Glass is the other weak spot. Three sources:

  Booster (CC BY-NC 4.0, Ramirez et al., "Booster: a Benchmark for Depth from Images of Specular and
      Transparent Surfaces", TPAMI 2023, arXiv 2301.08245): real depth, from stereo, on specular and
      transparent scenes. Depth = focal * baseline / disparity. Scenes held out for scoring never
      train.
  GSD-S (glass masks, bsd-3-clause-non-commercial): no depth, so pseudo-labels in the manner of
      Costanzino et al., "Learning Depth Estimation for Transparent and Mirror Surfaces", ICCV 2023
      (arXiv 2307.15052): the glass is inpainted out of the photo, the frozen original model reads
        the
      inpainted photo, and that depth is the target for the glass pixels of the original photo (the
      rest of the photo keeps the frozen model's own depth, so nothing else drifts). The paper
      inpaints with a diffusion model; here cv2.inpaint (Telea) stands in, cheap and CPU-only, and
      is
      poorer on large glass.
  --frames (optional, e.g. the project's own route frames, no labels, kept private): the target is
    the
      frozen model's depth averaged over two random tone mappings, so the student learns to read the
      same floor whatever the light does to it.

Random tone-mapping augmentation (Zhang et al., "Towards Robust Monocular Depth Estimation in
Non-Lambertian Surfaces", ECCV 2024 TRICKY workshop, arXiv 2408.06083) is applied to every student
input: strong light widens the dynamic range and swamps the texture cues. The authors report about
+33% on Booster; their code is not public, so this is a re-implementation from the description.

--nll adds a small head that reports a log-variance per pixel, trained with a Gaussian negative
log-likelihood in log-depth (as in Landgraf et al., 2025). It is saved as logvar_head.pt and is
not used by the demo yet.

The checkpoint is saved with save_pretrained in <out>/seed<N>/model, which the demo loads as it is:
    python3 -m demo.server --depth runs/depth_glossy/seed0/model
The backbone is frozen unless --train-backbone (then at a tenth of the head's learning rate).
The input size is 266 x 364: the processor of the demo makes 266 on the short side for a 4:3 frame.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import numpy as np

MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"  # as demo/depth.py
H, W = 266, 364  # multiples of 14
MAX_M = 20.0
MIN_M = 0.1

LICENSE_NOTE = """This checkpoint is fine-tuned on Booster (CC BY-NC 4.0) and GSD-S (non-commercial
licence), and so inherits a NON-COMMERCIAL restriction: research and demonstration use only.
Do not use it commercially. Base model: Depth Anything V2 Metric Indoor Small (Apache-2.0); the
base and large Depth Anything V2 models are CC-BY-NC.
"""


def recordings(folder: Path) -> set[str]:
    """Names of the recordings in a folder: the directories that hold a session.jsonl, or the
    folder itself when it has none (a folder of loose frames)."""
    found = {p.parent.name for p in folder.rglob("session.jsonl")}
    return found or {folder.resolve().name}


def check_disjoint(frames: Path, glossy: Path) -> None:
    """Refuse when the training frames and the false-drop test folder are the same walks: same
    folder, one inside the other, or a recording of the same name in both."""
    f, g = frames.resolve(), glossy.resolve()
    if f == g or f in g.parents or g in f.parents:
        raise SystemExit(f"--frames {frames} and --glossy {glossy} overlap: use different walks")
    both = recordings(frames) & recordings(glossy)
    if both:
        raise SystemExit(f"the same recording is in --frames and --glossy: {sorted(both)}")


# ---- pure pieces (tested on tiny tensors)


def random_tone_map(img, gen=None):
    """A random tone mapping of a batch of pictures (B, 3, H, W) in [0, 1]: exposure of 2^-1 to 2^1,
    a gamma of 0.6 to 1.6, then at random a Reinhard curve (compresses highlights), a smoothstep
    (contrast) or nothing. Each picture gets its own. Order of brightness is kept, range stays [0,
      1]."""
    import torch

    b = img.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(b, 1, 1, 1, generator=gen, device=img.device)  # noqa: E731
    x = img.clamp(0, 1) * torch.pow(2.0, u(-1.0, 1.0))
    x = torch.pow(x.clamp_min(1e-6), u(0.6, 1.6))
    which = torch.randint(0, 3, (b, 1, 1, 1), generator=gen, device=img.device)
    reinhard = x / (1.0 + x) * 2.0  # 2 maps x = 1 to 1
    smooth = x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
    x = torch.where(which == 0, reinhard, torch.where(which == 1, smooth, x))
    return x.clamp(0, 1)


def pseudo_target(d_orig, d_inpainted, glass, w_glass=1.0, w_rest=0.2):
    """The target and the weight of each pixel of a picture with glass: inside the glass mask the
    depth
    of the inpainted picture (the surface the glass hides or is), elsewhere the model's own depth
    of the
    original (so the rest does not drift). Pixels where the inpainted depth is not usable weigh 0.
    All (H, W) or (B, H, W); glass is bool."""
    import torch

    ok = torch.isfinite(d_inpainted) & (d_inpainted > MIN_M)
    use = glass & ok
    target = torch.where(use, d_inpainted, d_orig)
    weight = torch.where(use, torch.full_like(d_orig, w_glass), torch.full_like(d_orig, w_rest))
    weight = torch.where(glass & ~ok, torch.zeros_like(weight), weight)
    return target, weight


def depth_loss(pred, target, weight):
    """L1 in log-depth, weighted; 0 when nothing counts."""
    import torch

    w = weight.float()
    err = (torch.log(pred.clamp_min(1e-3)) - torch.log(target.clamp_min(1e-3))).abs()
    return (err * w).sum() / w.sum().clamp_min(1e-6)


def nll_loss(pred, target, logvar, weight):
    """Gaussian negative log-likelihood in log-depth: 0.5 * (exp(-s) * e^2 + s), s the predicted
    log-variance (clamped to +-6), e the log-depth error. Where the model is unsure it can say so
    (large s) and pay less for the error; s itself costs, so it cannot say that everywhere."""
    import torch

    s = logvar.clamp(-6.0, 6.0)
    e = torch.log(pred.clamp_min(1e-3)) - torch.log(target.clamp_min(1e-3))
    w = weight.float()
    return (0.5 * (torch.exp(-s) * e * e + s) * w).sum() / w.sum().clamp_min(1e-6)


def make_logvar_head():
    import torch
    import torch.nn as nn

    class LogVarHead(nn.Module):
        """Log-variance per pixel from the picture and the (detached) depth: two small
        convolutions."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 3, padding=1)
            )
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)

        def forward(self, img, depth):
            return self.net(torch.cat([img, depth.detach().unsqueeze(1)], 1))[:, 0]

    return LogVarHead()


# ---------------------------------------------------------------- Booster


def read_calib(path: Path) -> tuple[float, float]:
    """(focal length in pixels, baseline in metres) from a Booster calibration file (OpenCV
    XML/YAML).
    Tries explicit focal/baseline, then the rectified projection matrices P1 and P2, then Q. Raises
    ValueError with the start of the file when none fits, so the format can be read from the log."""
    import cv2

    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)

    def mat(k):
        n = fs.getNode(k)
        return None if n.empty() else (n.mat() if n.isMap() or n.isSeq() else n.real())

    f = b = None
    for fk in ("focal", "fx", "f"):
        for bk in ("baseline", "b"):
            fv, bv = mat(fk), mat(bk)
            if np.isscalar(fv) and np.isscalar(bv):
                f, b = float(fv), float(bv)
    p1, p2, q = mat("P1"), mat("P2"), mat("Q")
    if f is None and p1 is not None and p2 is not None and p1.shape == (3, 4):
        f = float(p1[0, 0])
        b = abs(float(p2[0, 3]) - float(p1[0, 3])) / f
    if f is None and q is not None and q.shape == (4, 4) and q[3, 2] != 0:
        f, b = float(q[2, 3]), abs(1.0 / float(q[3, 2]))
    fs.release()
    if f is None or not b:
        raise ValueError(
            f"cannot read focal and baseline from {path}:\n"
            + path.read_text(errors="replace")[:1500]
        )
    return f, (b / 1000.0 if b > 1.0 else b)  # a baseline over 1 is in millimetres


def find_booster(root: Path) -> list[dict]:
    """Every labelled Booster scene (balanced pairs, left camera) under root, with its split:
    'test' when a test folder is in the path, else 1 scene in 5 (by name) is 'val', the rest
    'train'."""
    out = []
    for disp in sorted(root.rglob("disp_00.npy")):
        scene = disp.parent
        if "unbalanced" in "/".join(scene.parts).lower():
            continue
        im = next(iter(sorted((scene / "camera_00").glob("im0.*"))), None)
        calib = next(
            iter(sorted(scene.glob("calib*.xml")) + sorted(scene.glob("calib*.yaml"))), None
        )
        if im is None or calib is None:
            continue
        rel = scene.relative_to(root).parts
        if "test" in rel:
            split = "test"
        else:
            split = (
                "val" if int(hashlib.md5(scene.name.encode()).hexdigest(), 16) % 5 == 0 else "train"
            )
        out.append(
            {
                "scene": scene,
                "image": im,
                "disp": disp,
                "calib": calib,
                "cat": scene / "mask_cat.png",
                "split": split,
            }
        )
    return out


def prepare_booster(root: Path, cache: Path) -> int:
    """Cache each scene at the training size: <cache>/<split>/<scene>.npz with image (uint8), depth
    (float16 metres, 0 = no label) and cat (uint8 material mask, 0 if there is none). Skips scenes
    done. Returns the number of scenes. Stops if the depths look in the wrong units."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    scenes = find_booster(root)
    meds = []
    for s in scenes:
        out = cache / s["split"] / f"{s['scene'].name}.npz"
        if out.exists():
            continue
        f, b = read_calib(s["calib"])
        disp = np.load(s["disp"]).astype(np.float32)
        ok = np.isfinite(disp) & (disp > 0)
        depth = np.where(ok, f * b / np.where(ok, disp, 1.0), 0.0)
        depth[(depth < MIN_M) | (depth > MAX_M)] = 0
        meds.append(float(np.median(depth[depth > 0])) if (depth > 0).any() else 0.0)
        with Image.open(s["image"]) as im:
            img = np.array(im.convert("RGB").resize((W, H), Image.BOX))
        dres = np.asarray(Image.fromarray(depth.astype(np.float32)).resize((W, H), Image.NEAREST))
        cat = np.zeros((H, W), np.uint8)
        if s["cat"].exists():
            with Image.open(s["cat"]) as c:
                cat = np.asarray(c.convert("L").resize((W, H), Image.NEAREST))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, image=img, depth=dres.astype(np.float16), cat=cat)
    if meds:
        m = float(np.median(meds))
        print(f"booster: {len(scenes)} scenes, median scene depth {m:.2f} m", flush=True)
        if not 0.3 < m < 12:
            raise SystemExit(
                f"booster: median depth {m:.2f} m is not indoor: calibration units are wrong?"
            )
    return len(scenes)


# ---------------------------------------------------------------- datasets


def load_rgb(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        return np.array(im.convert("RGB").resize((W, H), Image.BOX))


def make_dataset(
    booster_cache: Path | None,
    gsds: Path | None,
    frames: Path | None,
    repeat=1,
    max_glass_share=0.6,
):
    import cv2
    import torch

    class Data(torch.utils.data.Dataset):
        def __init__(self):
            self.items = []  # (kind, a, b): 0 booster npz, 1 glass (image, mask), 2 frame
            if booster_cache:
                scenes = sorted((booster_cache / "train").glob("*.npz"))
                self.items += [(0, p, None) for p in scenes] * repeat
            if gsds:
                for p in sorted((gsds / "train" / "images").glob("*.jpg")):
                    m = gsds / "train" / "masks" / f"{p.stem}.png"
                    if m.exists():
                        self.items.append((1, p, m))
            if frames:
                self.items += [
                    (2, p, None)
                    for p in sorted(frames.rglob("*.jpg")) + sorted(frames.rglob("*.png"))
                ]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            kind, a, b = self.items[i]
            z = torch.zeros(H, W)
            img = inp = z.new_zeros(3, H, W)
            depth, glass = z, z.bool()
            if kind == 0:
                d = np.load(a)
                img = torch.from_numpy(d["image"]).permute(2, 0, 1).float() / 255
                depth = torch.from_numpy(d["depth"].astype(np.float32))
            else:
                rgb = load_rgb(a)
                img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
                if kind == 1:
                    from PIL import Image

                    with Image.open(b) as m:
                        mk = np.asarray(m.convert("L").resize((W, H), Image.NEAREST)) > 127
                    if mk.mean() > max_glass_share or mk.mean() < 0.01:
                        mk = np.zeros_like(mk)  # nothing usable: counts as a photo with no glass
                    big = cv2.dilate(mk.astype(np.uint8), np.ones((5, 5), np.uint8))
                    inp = (
                        torch.from_numpy(cv2.inpaint(rgb, big, 5, cv2.INPAINT_TELEA))
                        .permute(2, 0, 1)
                        .float()
                        / 255
                    )
                    glass = torch.from_numpy(mk)
            return {"kind": kind, "image": img, "inpainted": inp, "depth": depth, "glass": glass}

    return Data()


# ---------------------------------------------------------------- training


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument(
        "--booster", type=Path, help="the labelled Booster set (booster_gt.zip, unpacked)"
    )
    ap.add_argument(
        "--booster-cache",
        type=Path,
        help="where the cached scenes go (default <out>/../booster_cache)",
    )
    ap.add_argument(
        "--booster-repeat", type=int, default=8, help="Booster is small: scenes per epoch"
    )
    ap.add_argument(
        "--prepare-only", action="store_true", help="only cache Booster at the training size"
    )
    ap.add_argument("--gsds", type=Path, help="GSD-S as tools/train_glass_seg.py lays it out")
    ap.add_argument(
        "--frames", type=Path, help="a folder of the project's own frames (no labels), private"
    )
    ap.add_argument(
        "--glossy",
        type=Path,
        help="the folder false drops are scored on (tools/eval_depth_glossy.py): never trained on; "
        "refused if it shares a recording with --frames",
    )
    ap.add_argument("--model", default=MODEL, help="the model to start from (name or folder)")
    ap.add_argument("--out", type=Path, default=Path("runs/depth_glossy"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5, help="the head's; the backbone's is a tenth")
    ap.add_argument("--train-backbone", action="store_true")
    ap.add_argument(
        "--nll", action="store_true", help="also train a log-variance head (Gaussian NLL)"
    )
    ap.add_argument(
        "--no-tonemap", action="store_true", help="switch the augmentation off (ablation)"
    )
    ap.add_argument("--max-gb", type=float, default=11.0, help="GPU memory cap for this process")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    if a.frames and a.glossy:
        check_disjoint(a.frames, a.glossy)

    import torch

    torch.set_num_threads(a.threads)
    cache = a.booster_cache or a.out.parent / "booster_cache"
    if a.booster:
        prepare_booster(a.booster, cache)
    if a.prepare_only:
        return 0
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gb / total))

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    proc = AutoImageProcessor.from_pretrained(a.model)
    model = AutoModelForDepthEstimation.from_pretrained(a.model).to(dev)
    teacher = AutoModelForDepthEstimation.from_pretrained(a.model).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    mean = torch.tensor(proc.image_mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=dev).view(1, 3, 1, 1)

    def run(net, img):
        return net(pixel_values=(img - mean) / std).predicted_depth

    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": head_params, "lr": a.lr}]
    if a.train_backbone:
        groups.append({"params": list(model.backbone.parameters()), "lr": a.lr / 10})
    else:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
    lv = make_logvar_head().to(dev) if a.nll else None
    if lv is not None:
        groups.append({"params": lv.parameters(), "lr": a.lr * 10})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    data = make_dataset(cache if a.booster else None, a.gsds, a.frames, a.booster_repeat)
    if len(data) == 0:
        raise SystemExit("no training data: give --booster, --gsds or --frames")
    kinds = [k for k, _, _ in data.items]
    print(
        f"training items: booster {kinds.count(0)}, glass {kinds.count(1)}, "
        f"frames {kinds.count(2)}",
        flush=True,
    )
    gen = torch.Generator().manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(
        data,
        batch_size=a.batch,
        shuffle=True,
        num_workers=2 if sys.platform == "linux" else 0,
        generator=gen,
        drop_last=True,
    )
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1
    )
    tone = (lambda x: x) if a.no_tonemap else random_tone_map
    model.train()
    if not a.train_backbone:
        model.backbone.eval()
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        for batch in dl:
            kind = batch["kind"].to(dev)
            img = batch["image"].to(dev)
            inp, gt, glass = (
                batch["inpainted"].to(dev),
                batch["depth"].to(dev),
                batch["glass"].to(dev),
            )
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                d_orig = run(teacher, img).float()
                d_inp = run(teacher, inp).float()
                d_tm = (
                    run(teacher, tone(img)).float().clamp_min(1e-3).log()
                    + d_orig.clamp_min(1e-3).log()
                ) / 2
            # targets by kind: 0 Booster labels, 1 glass pseudo-labels, 2 teacher under tone map
            tgt_g, w_g = pseudo_target(d_orig, d_inp, glass)
            valid = (gt > MIN_M) & (gt < MAX_M)
            k = kind.view(-1, 1, 1)
            target = torch.where(k == 0, gt, torch.where(k == 1, tgt_g, d_tm.exp()))
            weight = torch.where(
                k == 0, valid.float(), torch.where(k == 1, w_g, torch.full_like(w_g, 0.5))
            )
            student_in = tone(img)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                pred = run(model, student_in).float()
            if lv is not None:
                loss = nll_loss(pred, target, lv(student_in, pred), weight)
            else:
                loss = depth_loss(pred, target, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                print(
                    f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
    save = a.out / f"seed{a.seed}"
    model.eval().save_pretrained(save / "model")
    proc.save_pretrained(save / "model")
    (save / "model" / "LICENSE-NOTE.txt").write_text(LICENSE_NOTE)
    if lv is not None:
        torch.save(lv.state_dict(), save / "logvar_head.pt")
    print(f"saved {save / 'model'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
