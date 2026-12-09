"""tools/train_stair_seg.py: the dim-light version of a frame, the fixed dark validation copy,
and scoring saved weights on both, on a tiny SANPO-shaped folder. Needs torch."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# A mark, not pytest.importorskip at module level: in CI, ROS's launch_testing plugin imports each
# test module itself, and a skip raised there skipped the whole session (0 tests collected).
HAVE = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not HAVE, reason="needs torch")
if HAVE:
    import torch
    import torch.nn.functional as F

    from tools import train_stair_seg as tss


def test_a_dim_frame_is_darker_and_stays_an_image():
    rgb = np.full((8, 8, 3), 0.6)
    out = tss.dim(rgb, np.random.default_rng(0))
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.mean() < rgb.mean()


def test_the_dark_copy_is_the_same_every_time():
    rgb = np.random.default_rng(1).random((8, 8, 3))
    a = tss.dim(rgb, np.random.default_rng(5), **tss.DARK)
    b = tss.dim(rgb, np.random.default_rng(5), **tss.DARK)
    assert np.array_equal(a, b)
    assert a.mean() < 0.5 * rgb.mean()  # light 0.3 with gamma 2: well under half as bright


def sanpo_tree(root: Path, frames: int = 12) -> Path:
    """Frames and masks as tools/fetch_sanpo.py lays them out; stairs (red channel 15) in the
    lower half of every other frame."""
    cam = root / "train" / "s1" / "camera_chest"
    (cam / "video_frames").mkdir(parents=True)
    (cam / "segmentation_masks").mkdir(parents=True)
    for k in range(frames):
        Image.new("RGB", (64, 48), (90 + k, 120, 140)).save(cam / "video_frames" / f"{k:06}.png")
        mask = np.zeros((48, 64, 3), np.uint8)
        if k % 2 == 0:
            mask[24:, :, 0] = tss.STAIR_ID
        Image.fromarray(mask).save(cam / "segmentation_masks" / f"{k:06}.png")
    return root


def test_the_dark_validation_frames_are_darker_than_the_plain_ones(tmp_path):
    pairs = tss.list_pairs(sanpo_tree(tmp_path), "train")
    plain, _ = tss.StairSeg(pairs)[0]
    dark, _ = tss.StairSeg(pairs, dark=True)[0]
    assert dark.mean() < plain.mean()


def test_saved_weights_are_scored_plain_and_dark(tmp_path, capsys):
    root = sanpo_tree(tmp_path / "sanpo")
    weights = tmp_path / "seg.pt"
    torch.save(tss.UNet(3).state_dict(), weights)
    assert tss.main(["--root", str(root), "--cap", "6", "--eval", str(weights)]) == 0
    out = capsys.readouterr().out
    assert "seg.pt plain: precision" in out and "seg.pt dark: precision" in out


def with_depth(root: Path, every: int = 1) -> Path:
    """Depth (metres) for every `every`-th frame, as tools/fetch_sanpo_depth.py saves it."""
    cam = root / "train" / "s1" / "camera_chest"
    (cam / "depth_npy").mkdir(exist_ok=True)
    for k, f in enumerate(sorted((cam / "video_frames").glob("*.png"))):
        if k % every == 0:
            np.save(cam / "depth_npy" / f"{f.stem}.npy", np.full((48, 64), 2.5, np.float16))
    return root


def test_depth_is_a_fourth_channel_and_the_dark_copy_leaves_it_alone(tmp_path):
    pairs = tss.list_pairs(with_depth(sanpo_tree(tmp_path)), "train")
    x, _ = tss.StairSeg(pairs, depth="depth_npy")[0]
    xd, _ = tss.StairSeg(pairs, dark=True, depth="depth_npy")[0]
    assert x.shape[0] == 4
    assert torch.allclose(x[3], torch.full_like(x[3], 2.5 / tss.CLIP_M), atol=0.01)
    assert torch.equal(x[3], xd[3])  # a depth camera needs no light
    assert xd[:3].mean() < x[:3].mean()


def test_only_frames_with_depth_are_used_when_asked(tmp_path, capsys):
    root = with_depth(sanpo_tree(tmp_path / "sanpo"), every=2)  # stairs frames only
    weights = tmp_path / "seg.pt"
    torch.save(tss.UNet(3).state_dict(), weights)
    tss.main(["--root", str(root), "--eval", str(weights)])
    assert "stair 6  balanced 12" in capsys.readouterr().out  # all frames
    tss.main(["--root", str(root), "--only-with", "depth_npy", "--eval", str(weights)])
    assert "stair 6  balanced 6" in capsys.readouterr().out  # no level frame has depth


def test_a_sanpo_depth_file_decodes_to_metres():
    import gzip

    from tools.fetch_sanpo_depth import decode

    depth = np.arange(6, dtype=np.float16).reshape(2, 3)
    raw = gzip.compress(np.concatenate([np.array([2, 3], np.float16), depth.ravel()]).tobytes())
    assert np.array_equal(decode(raw), depth)


def test_frames_with_stereo_depth_and_none_estimated_are_the_ones_to_estimate(tmp_path):
    from tools.estimate_sanpo_depth import todo

    root = with_depth(sanpo_tree(tmp_path), every=2)  # 6 frames with stereo depth
    cam = root / "train" / "s1" / "camera_chest"
    (cam / "depth_dav2").mkdir()
    np.save(cam / "depth_dav2" / "000000.npy", np.zeros((2, 2), np.float16))  # one done already
    jobs = todo(root)
    assert len(jobs) == 5
    frame, out = jobs[0]
    assert frame.name == "000002.png" and out == cam / "depth_dav2" / "000002.npy"


def test_validation_can_hold_out_whole_walks(tmp_path, capsys):
    root = tmp_path / "sanpo"
    for walk in ("w1", "w2", "w3", "w4", "w5", "w6"):  # six walks of four frames each
        sanpo_tree(root / "x", frames=4)
        (root / "train").mkdir(parents=True, exist_ok=True)
        (root / "x" / "train" / "s1").rename(root / "train" / walk)
        (root / "x" / "train").rmdir()
    weights = tmp_path / "seg.pt"
    torch.save(tss.UNet(3).state_dict(), weights)
    tss.main(["--root", str(root), "--val-walks", "--eval", str(weights)])
    assert "train 20 val 4" in capsys.readouterr().out  # one walk of six, all its frames


def test_the_pretrained_model_gives_one_logit_per_pixel():
    pytest.importorskip("torchvision")  # in the test, not the module: torch alone is enough above
    model = tss.Pretrained(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.rand(2, 3, 64, 64)).shape == (2, 1, 64, 64)


def test_an_augmented_frame_keeps_its_mask_on_its_stairs_and_its_depth_uncoloured():
    x = torch.zeros(4, 32, 32)
    x[:3, 16:, :] = 0.8  # bright stairs in the lower half
    x[3] = 0.25  # flat depth
    seg = torch.zeros(32, 32)
    seg[16:, :] = 1.0
    rng = np.random.default_rng(3)
    for _ in range(10):
        xa, sa = tss.augment(x, seg, rng)
        assert xa.shape == x.shape and sa.shape == seg.shape
        assert set(sa.unique().tolist()) <= {0.0, 1.0}
        if sa.any() and (sa == 0).any():
            assert xa[:3, sa == 1].mean() > xa[:3, sa == 0].mean()  # mask still on the bright part
        assert torch.allclose(xa[3], torch.full_like(xa[3], 0.25))  # depth is not recoloured


def test_depth_channel_uses_the_datasets_depth_else_the_cached_estimate(tmp_path):
    root = with_depth(sanpo_tree(tmp_path), every=2)  # frames 0, 2, 4... have stereo depth
    cam = root / "train" / "s1" / "camera_chest"
    (cam / "depth_dav2").mkdir()
    np.save(cam / "depth_dav2" / "000001.npy", np.full((2, 2), 5.0, np.float16))
    pairs = tss.list_pairs(root, "train")
    own = tss.StairSeg(pairs, depth="auto")[0][0]
    est = tss.StairSeg(pairs, depth="auto")[1][0]
    assert own.shape == est.shape == (4, tss.IMG, tss.IMG)
    assert abs(float(own[3].mean()) - 2.5 / tss.CLIP_M) < 0.01
    assert abs(float(est[3].mean()) - 5.0 / tss.CLIP_M) < 0.01


def test_missing_depth_is_estimated_once_and_then_cached(tmp_path, monkeypatch):
    from tools import estimate_sanpo_depth as est

    calls = []

    def fake(jobs):
        calls.append(len(jobs))
        for _, out in jobs:
            out.parent.mkdir(exist_ok=True)
            np.save(out, np.full((2, 2), 3.0, np.float16))

    monkeypatch.setattr(est, "estimate", fake)
    frames = [p[0] for p in tss.list_pairs(sanpo_tree(tmp_path), "train")]
    assert tss.fill_depth(frames, "depth_dav2") == 12
    assert tss.fill_depth(frames, "depth_dav2") == 0
    assert calls == [12]


def test_four_channel_models_give_one_logit_per_pixel():
    assert tss.UNet(4)(torch.rand(2, 4, 32, 32)).shape == (2, 1, 32, 32)
    pytest.importorskip("torchvision")
    model = tss.Pretrained(pretrained=False, in_ch=4).eval()
    with torch.no_grad():
        assert model(torch.rand(2, 4, 64, 64)).shape == (2, 1, 64, 64)


def test_the_widened_first_conv_starts_its_depth_weights_as_the_mean_of_the_colour_ones():
    pytest.importorskip("torchvision")
    w = tss.Pretrained(pretrained=False, in_ch=4).net.backbone["0"][0].weight
    assert w.shape[1] == 4
    assert torch.allclose(w[:, 3], w[:, :3].mean(1))


def test_two_steps_on_four_images_lower_the_loss():
    torch.manual_seed(0)
    x = torch.rand(4, 4, 32, 32)
    y = (x[:, 3:] > 0.5).float()
    model = tss.UNet(4)
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[2] < losses[0]


def test_depth_source_defaults_to_dav2_what_a_phone_has(monkeypatch):
    seen = {}

    real = tss.DEPTH_SOURCES

    class Spy(dict):
        def __getitem__(self, k):  # main() looks the folder up from the parsed --depth-source
            seen["src"] = k
            raise SystemExit(0)

    monkeypatch.setattr(tss, "DEPTH_SOURCES", Spy(real))
    with pytest.raises(SystemExit):
        tss.main(["--root", "x", "--depth-channel"])
    assert seen["src"] == "dav2"


def test_depth_channel_runs_end_to_end_on_the_datasets_own_depth(tmp_path, capsys):
    root = with_depth(sanpo_tree(tmp_path / "sanpo"))
    weights = tmp_path / "seg.pt"
    torch.save(tss.UNet(4).state_dict(), weights)
    args = ["--root", str(root), "--depth-channel", "--depth-source", "dataset"]
    assert tss.main([*args, "--eval", str(weights)]) == 0
    assert "seg.pt plain: precision" in capsys.readouterr().out


def test_the_classes_learnt_are_an_argument_not_a_module_global(tmp_path):
    root = tmp_path / "t" / "s1" / "camera_chest"
    (root / "video_frames").mkdir(parents=True)
    (root / "segmentation_masks").mkdir(parents=True)
    Image.new("RGB", (64, 48)).save(root / "video_frames" / "000000.png")
    mask = np.full((48, 64, 3), 0, np.uint8)
    mask[..., 0] = 2  # all curb
    Image.fromarray(mask).save(root / "segmentation_masks" / "000000.png")
    pair = [(root / "video_frames" / "000000.png", root / "segmentation_masks" / "000000.png")]
    assert tss.TARGET_IDS == (tss.STAIR_ID,)
    assert float(tss.StairSeg(pair)[0][1].mean()) == 0.0  # the default still learns stairs
    ds = tss.StairSeg(pair, target_ids=(2,))
    tss.TARGET_IDS = (99,)  # a worker that re-imported the module would see something else
    try:
        assert float(ds[0][1].mean()) == 1.0
    finally:
        tss.TARGET_IDS = (tss.STAIR_ID,)


def test_a_fine_tune_starts_from_the_given_weights(tmp_path):
    root = sanpo_tree(tmp_path / "sanpo")
    torch.manual_seed(7)
    init = tmp_path / "init.pt"
    torch.save(tss.UNet(3).state_dict(), init)
    out = tmp_path / "ft.pt"
    args = ["--root", str(root), "--cap", "6", "--epochs", "1", "--workers", "0", "--batch", "2"]
    assert tss.main(args + ["--init", str(init), "--lr", "0", "--out", str(out)]) == 0
    start, got = torch.load(init), torch.load(out)
    weights = [k for k in start if k.endswith("weight")]  # batch-norm statistics move with lr 0
    assert all(torch.equal(start[k], got[k]) for k in weights)
    assert tss.main(args + ["--lr", "0", "--out", str(out)]) == 0  # no --init: fresh weights
    assert not all(torch.equal(start[k], torch.load(out)[k]) for k in weights)


def test_amp_is_a_no_op_without_a_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = sanpo_tree(tmp_path / "sanpo")
    args = ["--root", str(root), "--cap", "6", "--epochs", "1", "--workers", "0", "--batch", "2"]
    assert tss.main(args + ["--amp", "--out", str(tmp_path / "a.pt")]) == 0
    assert (tmp_path / "a.pt").exists()
