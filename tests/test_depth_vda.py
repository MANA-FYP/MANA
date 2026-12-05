"""Choosing the depth backend and the streaming Video Depth Anything wrapper, with fake models.
No torch or cv2 needed."""

import importlib.util
import io

import numpy as np
import pytest

from demo import depth as dz

needs_pil = pytest.mark.skipif(importlib.util.find_spec("PIL") is None, reason="needs Pillow")


class Fake:
    def __init__(self, name):
        self.name = name


def loaders(vda_ok=True, dav2_ok=True):
    return {
        "vda": lambda: Fake("vda") if vda_ok else None,
        "dav2": lambda: Fake("dav2") if dav2_ok else None,
    }


def test_vda_when_it_loads():
    assert dz.load_depth("vda", loaders=loaders()).name == "vda"


def test_vda_that_cannot_load_falls_back_to_dav2(capsys):
    assert dz.load_depth("vda", loaders=loaders(vda_ok=False)).name == "dav2"
    assert "falling back" in capsys.readouterr().err


def test_no_depth_when_nothing_loads():
    assert dz.load_depth("vda", loaders=loaders(False, False)) is None


def test_the_default_name_is_dav2():
    assert dz.load_depth(dz.MODEL, loaders=loaders()).name == "dav2"


def test_a_missing_vda_repo_is_none_not_an_error(tmp_path):
    assert dz.VdaModel.load(repo=str(tmp_path)) is None


class Net:
    """Stands in for video_depth_stream.VideoDepthAnything: metres at the frame's size."""

    def __init__(self):
        self.transform, self.id = "t", 0
        self.frame_id_list, self.frame_cache_list = [1], [1]
        self.calls = []

    def infer_video_depth_one(self, frame, input_size, device, fp32):
        self.calls.append((frame.shape, fp32))
        return np.full(frame.shape[:2], 2.0)


def jpeg(w, h):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


@needs_pil
def test_one_frame_in_metres_at_the_frame_size_in_fp16():
    net = Net()
    out = dz.VdaModel(net, long_side=64).estimate(jpeg(128, 96))
    assert out.shape == (48, 64) and out.dtype == np.float32 and float(out[0, 0]) == 2.0
    assert net.calls == [((48, 64, 3), False)]


@needs_pil
def test_a_turned_phone_starts_the_cache_again():
    net = Net()
    model = dz.VdaModel(net, long_side=64)
    model.estimate(jpeg(128, 96))
    net.transform = "kept"
    model.estimate(jpeg(128, 96))
    assert net.transform == "kept"  # same size: the cache stays
    model.estimate(jpeg(96, 128))
    assert net.transform is None and net.frame_cache_list == []


class Upstream:
    """Stands in for video_depth_stream.VideoDepthAnything as it keeps its state: the first frame
    sets `transform` before its run and fills the cache only after it; any later frame asserts the
    cache is there. `fail` first frames raise (out of memory on a shared GPU)."""

    def __init__(self, fail=0):
        self.transform, self.id, self.frame_id_list, self.frame_cache_list = None, -1, [], []
        self.fail, self.firsts = fail, 0

    def infer_video_depth_one(self, frame, input_size, device, fp32):
        if self.transform is None:
            self.transform = "t"
            self.firsts += 1
            if self.fail:
                self.fail -= 1
                raise RuntimeError("CUDA out of memory")
            self.frame_cache_list = [1]
        else:
            assert len(self.frame_cache_list) > 0
            self.frame_cache_list.append(1)
        return np.full(frame.shape[:2], 2.0)


@needs_pil
def test_one_failed_first_frame_does_not_switch_the_depth_off():
    """Review of #313 (komail0): a first frame that raised left upstream's transform set and its
    cache empty, so every later frame of the same size failed its assert."""
    net = Upstream(fail=1)
    model = dz.VdaModel(net, long_side=64)
    with pytest.raises(RuntimeError):
        model.estimate(jpeg(128, 96))
    for _ in range(3):
        assert float(model.estimate(jpeg(128, 96))[0, 0]) == 2.0
    assert net.firsts == 2  # the cache started again once, after the failed frame


@needs_pil
def test_after_a_gap_the_cache_starts_again():
    """Review of #313 (komail0): upstream keeps its first frame as context for good; after a
    pause of more than VDA_GAP_S (a new walk, a new phone) the cache starts again."""
    t = [0.0]
    net = Upstream()
    model = dz.VdaModel(net, long_side=64, clock=lambda: t[0])
    for step in (0.08, 0.08, dz.VDA_GAP_S - 0.1):
        t[0] += step
        model.estimate(jpeg(128, 96))
    assert net.firsts == 1
    t[0] += dz.VDA_GAP_S + 0.1
    model.estimate(jpeg(128, 96))
    assert net.firsts == 2


def test_the_blank_first_frame_is_run_and_the_cache_started_again():
    """Review of #313 (komail0): load tries one frame, so a model that cannot run where it was
    put falls back instead of looking started."""
    net = Upstream()
    assert dz.VdaModel(net, long_side=64).probed().shape is None
    assert net.firsts == 1 and net.transform is None and net.frame_cache_list == []
    with pytest.raises(RuntimeError):
        dz.VdaModel(Upstream(fail=1), long_side=64).probed()


def test_vda_falls_back_off_the_gpu(monkeypatch, capsys):
    """Review of #313 (komail0): on the CPU it loaded, too slow to stream."""
    monkeypatch.setattr(dz, "device", lambda: "cpu")
    assert dz.VdaModel.load() is None
    assert "needs a GPU" in capsys.readouterr().err
