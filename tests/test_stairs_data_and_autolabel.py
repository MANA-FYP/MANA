"""tools/prep_mendeley_stairs.py and tools/autolabel_curbs.py: the parts that need no download
and no model."""

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import autolabel_curbs as al  # noqa: E402
from tools import prep_mendeley_stairs as pm  # noqa: E402

HAVE_CV2 = importlib.util.find_spec("cv2") is not None


def entry(folder, name):
    return {"folder_id": folder, "filename": name}


def make_folders(tmp_path):
    """Three folders of one frame each, as the API lists them: colour, mask, depth."""
    files = {}
    for folder, name, im in (
        ("c", "color_0.png", Image.new("RGB", (8, 8), (10, 20, 30))),
        ("s", "color_0.png", Image.fromarray(np.array([[0, 128], [255, 0]], np.uint8))),
        ("d", "color_0.png", Image.fromarray(np.full((8, 8), 2500, np.uint16))),
        ("t", "color_0.txt", None),
    ):
        p = tmp_path / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if im:
            im.save(p)
        else:
            p.write_text("0 1 2 3 4")
        files[(folder, name)] = p
    listing = [entry(f, n) for f, n in files]
    return listing, lambda e: files[(e["folder_id"], e["filename"])]


def test_each_mendeley_folder_is_told_from_its_first_file_and_the_masks_are_matched(tmp_path):
    listing, fetch = make_folders(tmp_path)
    roles = pm.folder_roles(listing, fetch)
    assert roles == {"c": "image", "s": "seg", "d": "depth"}
    assert pm.match_folders(listing, roles) == [("s", "c", "d")]


def test_a_converted_pair_has_stairs_as_red_15_and_depth_in_metres(tmp_path):
    listing, fetch = make_folders(tmp_path / "dl")
    cam = tmp_path / "out" / "camera"
    got = pm.convert(fetch(listing[0]), fetch(listing[1]), fetch(listing[2]), cam, "f", None, 10.0)
    assert got
    red = np.array(Image.open(cam / "segmentation_masks" / "f.png"))[..., 0]
    assert red.tolist() == [[0, 15], [15, 0]]
    assert abs(float(np.load(cam / "depth_npy" / "f.npy").mean()) - 2.5) < 0.01  # 16-bit: mm


def test_a_colour_mapped_depth_is_not_taken_for_a_measurement(tmp_path):
    p = tmp_path / "d.png"
    Image.new("RGB", (4, 4)).save(p)
    assert pm.depth_metres(p, None, 10.0) is None


def test_phrases_map_to_the_two_classes():
    assert al.class_of("curb") == 0 and al.class_of("road edge") == 0
    assert al.class_of("stairs going down") == 1 and al.class_of("step down") == 1
    assert al.class_of("person") is None


def test_stairs_direction_comes_only_from_the_explicit_prompts():
    assert al.class_of("stairs going down") == 1 and al.class_of("step down") == 1
    for bare in ("stairs", "step", "stair", "stairs going", "stairs going up", "step up"):
        assert al.class_of(bare) == al.NAMES.index("stairs_unknown")
    assert al.class_of("curb") == 0


def test_depth_holes_are_nan_not_zero_metres(tmp_path):
    p = tmp_path / "d.png"
    Image.fromarray(np.array([[0, 100], [200, 0]], np.uint8)).save(p)
    m = pm.depth_metres(p, None, 10.0).astype(np.float32)
    assert np.isnan(m).tolist() == [[True, False], [False, True]]
    assert abs(float(m[0, 1]) - 100 * 10 / 255) < 0.01


@pytest.mark.skipif(not HAVE_CV2, reason="needs cv2")
def test_a_mask_becomes_a_normalised_polygon():
    mask = np.zeros((40, 80), bool)
    mask[10:30, 20:60] = True
    poly = al.polygon(mask)
    assert poly is not None and len(poly) >= 6 and all(0.0 <= v <= 1.0 for v in poly)
    assert al.polygon(np.zeros((8, 8), bool)) is None


def test_precision_of_a_checked_sample_has_an_interval_and_skips_unchecked_rows(tmp_path):
    p = tmp_path / "check.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "class", "frame", "verdict"])
        for k in range(10):
            w.writerow([k, "curb", f"{k}.png", "ok" if k < 8 else "bad"])
        w.writerow([10, "stairs_down", "x.png", ""])
    out = al.precision_from_check(p)
    assert "curb" in out and "precision 0.80" in out and "1 rows had no verdict" in out
    lo, hi = al.wilson(8, 10)
    assert lo < 0.8 < hi


def test_frames_are_a_seeded_random_cap_of_the_video_frames(tmp_path):
    for k in range(6):
        d = tmp_path / "s" / "cam" / "video_frames"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(d / f"{k}.png")
    (tmp_path / "s" / "cam" / "mask.png").parent.mkdir(exist_ok=True)
    Image.new("RGB", (4, 4)).save(tmp_path / "s" / "cam" / "mask.png")
    a = al.find_frames(tmp_path, 4, 0)
    assert len(a) == 4 and all("video_frames" in p.parts for p in a)
    assert a == al.find_frames(tmp_path, 4, 0)


def test_frames_with_the_same_number_in_two_sessions_keep_their_own_labels(tmp_path):
    root = tmp_path / "train"
    for session, shade in (("t1", 40), ("t2", 200)):
        d = root / session / "camera_chest" / "video_frames"
        d.mkdir(parents=True)
        Image.new("RGB", (8, 8), (shade, shade, shade)).save(d / "000000.png")
    frames = sorted(al.find_frames(root, 10, 0))
    assert [p.name for p in frames] == ["000000.png", "000000.png"]
    out = tmp_path / "out"
    (out / "labels").mkdir(parents=True)
    tri = [0.1, 0.1, 0.9, 0.1, 0.5, 0.9]
    labelled = [(frames[0], [(0, tri)]), (frames[1], [(1, tri)])]
    for fp, polys in labelled:
        al.save_labels(out, root, fp, polys)
    rows = [(frames[0], "curb", 0.5, "curb"), (frames[1], "stairs_down", 0.6, "step down")]
    al.write_tables(out, root, rows, labelled, 0)

    t1, t2 = "t1_camera_chest_video_frames_000000", "t2_camera_chest_video_frames_000000"
    labels = {p.stem: p.read_text().split()[0] for p in (out / "labels").glob("*.txt")}
    assert labels == {t1: "0", t2: "1"}  # neither overwrote the other
    table = list(csv.DictReader((out / "labels.csv").open()))
    assert {(r["frame"], r["class"]) for r in table} == {(t1, "curb"), (t2, "stairs_down")}
    check = list(csv.DictReader((out / "check.csv").open()))
    assert {(r["frame"], r["class"]) for r in check} == {(t1, "curb"), (t2, "stairs_down")}
