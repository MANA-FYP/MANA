"""Camera-only mode's pure parts (mana_perception.mono_depth): resizing a depth image, the floor
scale, the estimator wrapper, and choosing a model. numpy only: no torch, no model."""

import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import depth as dp  # noqa: E402
from mana_perception import mono_depth as md  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

# the SAHARA chair's 3D camera mount (config/sahara_mounts.yaml depth_link), its 1.2 rad lens
CAM = dp.Camera.from_fov(320, 240, 1.2, 1.20, 0.6)


def floor():
    return syn.render(syn.flat, CAM, rows=240, cols=320)


def test_resize_keeps_a_plane_a_plane():
    rows, cols = np.mgrid[0:48, 0:64].astype(np.float32)
    plane = 1.0 + 0.01 * rows + 0.02 * cols
    out = md.resize(plane, 24, 32)
    assert out.shape == (24, 32) and out.dtype == np.float32
    # pixel centres kept: output pixel (r, c) covers input rows 2r..2r+1, so its value is theirs
    want = 1.0 + 0.01 * (2 * np.arange(24) + 0.5)[:, None] + 0.02 * (2 * np.arange(32) + 0.5)
    assert np.allclose(out, want, atol=1e-5)
    assert md.resize(plane, 48, 64) is not None and np.array_equal(md.resize(plane, 48, 64), plane)


def test_resize_up_stays_within_the_input():
    d = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    out = md.resize(d, 5, 7)
    assert out.shape == (5, 7) and out.min() >= 1.0 and out.max() <= 4.0


@pytest.mark.parametrize("off", [0.8, 1.0, 1.25])
def test_floor_scale_puts_level_floor_at_the_camera_height(off):
    """A model that reads the floor 25 % too far (or near) is scaled back by the factor."""
    k = md.floor_scale(floor() * off, CAM)
    assert k == pytest.approx(1.0 / off, rel=0.01)


def test_no_floor_scale_from_a_wall():
    wall = np.full((240, 320), 1.5, np.float32)  # a wall 1.5 m ahead fills the image
    wall[200:, :160] = 3.0  # and is not one floor
    assert md.floor_scale(wall, CAM) is None


def test_a_frame_keeps_its_own_scale_only_near_the_held_one():
    assert md.gated(1.1, 1.0) == 1.1  # within 15 %: the frame's own
    assert md.gated(0.7, 1.0) == 1.0  # lower ground at the bottom (a drop): the held one
    assert md.gated(1.3, 1.0) == 1.0  # nearer (a step up, feet): the held one
    assert md.gated(None, 1.0) == 1.0  # no floor at the bottom: the held one


def test_held_scale_is_learned_from_floor_frames_in_a_row_and_then_gates():
    s = md.Scale(learn=3, follow=0.5)
    far = floor() * 1.25  # the model reads 25 % far
    assert s.factor(far, CAM) == pytest.approx(0.8, rel=0.01)  # its own, while learning
    wall = np.full((240, 320), 1.5, np.float32)
    wall[200:, :160] = 3.0
    assert s.factor(wall, CAM) == 1.0  # no floor: the model's own metres; learning starts again
    for _ in range(3):
        s.factor(far, CAM)
    assert s.held == pytest.approx(0.8, rel=0.01)
    drop = floor() * 1.25 / 0.6  # the bottom rows 40 % lower than the floor would be
    assert s.factor(drop, CAM) == pytest.approx(0.8, rel=0.01)  # held: the drop stays a drop
    assert s.factor(floor() * 1.2, CAM) == pytest.approx(1 / 1.2, rel=0.01)  # within: its own
    assert 0.8 < s.held < 1 / 1.2  # and the held one follows it


def test_held_scale_ignores_a_frame_scale_out_of_bounds():
    s = md.Scale(learn=1, bounds=(0.5, 2.0))
    s.factor(floor() * 4.0, CAM)  # 0.25: not the floor of this camera
    assert s.held is None


def test_estimator_gives_the_image_size_and_times_itself():
    est = md.Estimator("fake", lambda rgb, fx: np.full((10, 12), fx / 100.0), True, "cpu")
    out = est(np.zeros((48, 64, 3), np.uint8), 250.0)
    assert out.shape == (48, 64) and np.allclose(out, 2.5)
    assert est.last_s >= 0.0 and est.peak_mb == 0.0


def test_unknown_model_is_refused_before_loading_anything():
    with pytest.raises(ValueError, match="unknown depth model"):
        md.load("not-a-model")


def test_every_model_named_has_a_licence_we_may_use():
    """The non-commercial checkpoints (CC BY-NC: DA3 Large, Giant, Nested; UniDepth; Depth Pro)
    are not offered (docs/depth_models.md)."""
    for spec, (_kind, weights, _metric) in md.MODELS.items():
        assert not any(n in weights.upper() for n in ("DA3-LARGE", "GIANT", "NESTED", "UNIDEPTH"))
        assert "DepthPro" not in weights, spec


def test_da3_metric_focal_is_taken_at_the_size_the_network_sees():
    """metres = focal * output / 300, the focal for the network's image: a 640-wide image seen
    at 504 has its focal shrunk by 504/640."""
    out = np.ones((378, 504), np.float32)
    assert md.da3_metres(out, 466.0, 640) == pytest.approx(466.0 * 504 / 640 / 300.0)
    assert md.da3_metres(out * 2, 300.0, 504) == pytest.approx(2.0)


needs_pil = pytest.mark.skipif(importlib.util.find_spec("PIL") is None, reason="needs Pillow")


def test_the_phone_demo_loads_a_camera_only_model_by_its_name():
    from demo import depth as dz

    got = dz.load_depth("da3-metric-l", loaders={"mono": lambda spec: ("mono", spec)})
    assert got == ("mono", "da3-metric-l")
    assert dz.load_depth("vda", loaders={"vda": lambda: "vda"}) == "vda"  # the others as before


@needs_pil
def test_the_phone_demo_gives_the_model_the_phone_lens_focal():
    from PIL import Image

    from demo import depth as dz

    seen = []
    est = md.Estimator(
        "fake", lambda rgb, fx: seen.append(fx) or np.ones(rgb.shape[:2]), True, "cpu"
    )
    buf = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buf, "JPEG")
    out = dz.MonoModel(est).estimate(buf.getvalue())
    assert out.shape == (48, 64)
    assert seen[0] == pytest.approx(dz.Mount().camera(64, 48, 0.0).fx)
