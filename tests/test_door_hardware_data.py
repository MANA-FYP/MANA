"""tools/door_hardware_data.py: class mapping, label conversion, split, on tiny synthetic files."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import door_hardware_data as dd  # noqa: E402


def test_names_map_by_their_words():
    assert dd.map_name("Push Plate") == "push_plate"
    assert dd.map_name("push-bar") == "push_plate"
    assert dd.map_name("pull handle") == "pull_handle"
    assert dd.map_name("D-handle") == "pull_handle"
    assert dd.map_name("door knob") == "knob_or_lever"
    assert dd.map_name("lever") == "knob_or_lever"
    assert dd.map_name("handle") == "handle"  # does not say pull from lever: kept as it is
    assert dd.map_name("door") == "door"
    assert dd.map_name("cabinet door") is None
    assert dd.map_name("refrigerator door") is None
    assert dd.map_name("person") is None


def test_parse_names_in_the_three_layouts_and_obj_names():
    assert dd.parse_names("nc: 2\nnames: ['door', 'push plate']\n") == ["door", "push plate"]
    assert dd.parse_names("names:\n  0: door\n  1: handle\nnc: 2\n") == ["door", "handle"]
    assert dd.parse_names("names:\n- door\n- knob\n") == ["door", "knob"]
    assert dd.parse_names("door\nhandle\ncabinet door\n") == ["door", "handle", "cabinet door"]


def test_labels_are_mapped_and_bad_rows_counted():
    mapping = dd.class_map(["door", "handle", "cabinet door"])
    text = "0 0.5 0.5 0.4 0.8\n2 0.1 0.1 0.1 0.1\n1 0.5 0.5 1.5 0.1\nx 1 2 3 4\n1 0.2 0.2 0.1 0.1\n"
    lines, count = dd.convert_label(text, mapping)
    assert lines == [
        "0 0.500000 0.500000 0.400000 0.800000",
        "1 0.200000 0.200000 0.100000 0.100000",
    ]
    assert (count["kept"], count["dropped"], count["bad"]) == (2, 1, 2)


def test_augmented_copies_share_a_group():
    a = dd.group_key("rf", "door1_jpg.rf.abc123")
    assert a == dd.group_key("rf", "door1_jpg.rf.zzz")
    assert a != dd.group_key("rf", "door2_jpg.rf.abc123")


def test_split_is_fixed_by_seed_and_has_every_part():
    keys = [f"k{i}" for i in range(50)]
    one = dd.split_groups(keys, seed=1)
    assert one == dd.split_groups(list(reversed(keys)), seed=1)
    assert one != dd.split_groups(keys, seed=2)
    sizes = {p: list(one.values()).count(p) for p in dd.PARTS}
    assert sizes == {"train": 40, "val": 5, "test": 5}
    assert set(dd.split_groups(["a", "b", "c"]).values()) == {"train", "val", "test"}


def test_build_writes_a_dataset_without_leaks(tmp_path):
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    (src / "obj.names").write_text("door\nhandle\ncabinet door\n")
    for i in range(10):
        (src / "images" / f"{i}.jpg").write_bytes(b"x")
        (src / "labels" / f"{i}.txt").write_text("0 0.5 0.5 0.4 0.8\n1 0.5 0.5 0.1 0.1\n")
    (src / "images" / "cab.jpg").write_bytes(b"x")  # only a dropped class: image dropped
    (src / "labels" / "cab.txt").write_text("2 0.5 0.5 0.4 0.4\n")
    out = tmp_path / "out"
    counts = dd.build([("doordetect", src)], out)
    assert sum(len(list((out / "images" / p).iterdir())) for p in dd.PARTS) == 10
    assert sum(counts[p][0] for p in dd.PARTS) == 10  # door boxes
    assert sum(counts[p][3] for p in dd.PARTS) == 0  # no push plates in this source
    text = (out / "README.md").read_text()
    assert "| push_plate | 0 | 0 | 0 | 0 |" in text and "images left with no box: 1" in text
    assert "names:\n  0: door\n  1: handle" in (out / "data.yaml").read_text()
