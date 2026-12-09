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


def step_down(depth_m: float, at_m: float = 0.3):
    """A perfect model's depth of ground depth_m lower than the chair's, from at_m ahead of the
    camera's foot (nearer than the nearest ground the camera sees: it all is the lower ground)."""
    return syn.render(syn.step(at_m, -depth_m), CAM, rows=240, cols=320)


def read(depth, k):
    return dp.read_ground(np.nan_to_num(depth * k, nan=0.0, posinf=0.0), CAM).ground


def test_the_gate_is_one_sided():
    down = md.below_tol(1.2)
    assert down == pytest.approx(0.06 / 1.26)  # the reader's blind_m at the camera's height
    assert md.gated(1.1, 1.0, down) == 1.1  # above, within 15 %: the frame's own
    assert md.gated(0.97, 1.0, down) == 0.97  # below, within 5 %: the frame's own
    assert md.gated(0.92, 1.0, down) == 1.0  # lower ground under the camera: the held one
    assert md.gated(1.3, 1.0, down) == 1.0  # nearer still (a step up, feet): the held one
    assert md.gated(None, 1.0, down) == 1.0  # no floor at the bottom: the held one


@pytest.mark.parametrize("drop_m", [0.10, 0.15, 0.20])
def test_a_kerb_or_drop_just_under_the_camera_stays_a_step(drop_m):
    """Waqas's review of #412: with the gate 15 % both ways, a perfect model's 0.10 to 0.20 m step
    down 0.3 m ahead took its own scale (0.92 to 0.86) and read flat."""
    depth = step_down(drop_m)
    assert read(depth, 1.0) != dp.FLAT  # what the true depth reads
    s = md.Scale(1.2, held=1.0)
    k = s.factor(depth, CAM)
    assert k == 1.0
    assert read(depth, k) in (dp.CURB, dp.DROP, dp.STAIRS_DOWN)


def test_a_chair_waiting_at_a_kerb_does_not_pull_the_held_scale_down():
    """40 frames (8 s) at a 0.15 m kerb, then a 0.30 m drop under the camera: still a drop."""
    s = md.Scale(1.2, held=1.0)
    for _ in range(40):
        s.factor(step_down(0.15), CAM)
    assert s.held == 1.0
    drop = step_down(0.30)
    assert read(drop, s.factor(drop, CAM)) in (dp.DROP, dp.STAIRS_DOWN, dp.CURB)


def test_learned_from_floor_frames_in_a_row():
    s = md.Scale(1.2, learn=3)
    far = floor() * 1.25  # the model reads 25 % far
    assert s.factor(far, CAM) == pytest.approx(0.8, rel=0.01)  # its own, while learning
    wall = np.full((240, 320), 1.5, np.float32)
    wall[200:, :160] = 3.0
    assert s.factor(wall, CAM) == 1.0  # no floor: the model's own metres; learning starts again
    for _ in range(3):
        s.factor(far, CAM)
    assert s.held == pytest.approx(0.8, rel=0.01)
    assert s.factor(floor() * 1.2, CAM) == pytest.approx(1 / 1.2, rel=0.01)  # within: its own
    assert 0.8 < s.held < 1 / 1.2  # and the held one follows it


def test_a_model_that_turns_nearer_is_learned_again_only_while_the_chair_travels():
    near = floor() * 0.7  # the model now reads 30 % near: its own scale 1.43
    still = md.Scale(1.2, held=1.0, relearn=10, relearn_m=1.0)
    for _ in range(50):
        assert still.factor(near, CAM) == 1.0
    s = md.Scale(1.2, held=1.0, relearn=10, relearn_m=1.0)
    for _ in range(9):
        assert s.factor(near, CAM, travelled_m=0.11) == 1.0
    assert s.factor(near, CAM, travelled_m=0.11) == pytest.approx(1 / 0.7, rel=0.01)
    assert s.held == pytest.approx(1 / 0.7, rel=0.01)


def kerb_up(height_m: float, at_m: float = 0.3):
    """A perfect model's depth of ground height_m higher than the chair's from at_m ahead of the
    camera's foot: the bottom rows are all the kerb's top."""
    return syn.render(syn.step(at_m, height_m), CAM, rows=240, cols=320)


def test_a_chair_waiting_at_a_tall_kerb_does_not_learn_its_top_as_the_floor():
    """A kerb top too tall for the up gate gives frames above the held scale, as a model turning
    nearer does. Standing at it, they must not become the scale: the kerb would read as level
    floor, and the level floor after it as a drop."""
    s = md.Scale(1.2, held=1.0, relearn=10, relearn_m=1.0)
    kerb = kerb_up(0.18)
    for _ in range(30):
        assert read(kerb, s.factor(kerb, CAM)) == dp.CURB
    assert s.held == pytest.approx(1.0, abs=0.02)
    assert read(floor(), s.factor(floor(), CAM)) == dp.FLAT


def test_a_run_of_frames_starts_again_on_the_other_side():
    """Frames above the held scale and then below it are not one run: neither side is learned."""
    s = md.Scale(1.2, held=1.0, relearn=10, relearn_m=1.0)
    near, far = floor() * 0.7, floor() * 1.25
    for _ in range(5):
        s.factor(near, CAM, travelled_m=0.2)
    for _ in range(5):
        assert s.factor(far, CAM, travelled_m=0.2) == 1.0
    assert s.held == 1.0


def test_a_model_that_turns_farther_is_learned_again_only_while_the_chair_travels():
    """Lower ground and a model reading farther look the same in one frame. Standing still, the
    held scale stays (a drop stops the chair, which then does not travel); driven on for 1 m with
    every frame lower, it was the model."""
    far = floor() * 1.25  # own scale 0.8
    still = md.Scale(1.2, held=1.0, relearn=10, relearn_m=1.0)
    for _ in range(50):
        assert still.factor(far, CAM) == 1.0
    moving = md.Scale(1.2, held=1.0, relearn=10, relearn_m=1.0)
    ks = [moving.factor(far, CAM, travelled_m=0.11) for _ in range(10)]
    assert ks[:9] == [1.0] * 9 and ks[9] == pytest.approx(0.8, rel=0.01)


def test_a_model_without_metres_gives_nothing_until_its_scale_is_learned():
    s = md.Scale(1.2, metric=False, learn=3)
    rel = floor() * 3.0  # relative units: own scale 0.33, outside a metric model's bounds
    wall = np.full((240, 320), 1.5, np.float32)
    wall[200:, :160] = 3.0
    assert s.factor(wall, CAM) is None
    assert s.factor(rel, CAM) == pytest.approx(1 / 3.0, rel=0.01)  # its own: a scale it can use
    s.factor(rel, CAM)
    s.factor(rel, CAM)
    assert s.held == pytest.approx(1 / 3.0, rel=0.01)


def test_a_metric_model_ignores_a_frame_scale_out_of_bounds():
    s = md.Scale(1.2, learn=1, bounds=(0.5, 2.0))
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
