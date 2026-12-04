"""tools/fetch_city_assets.py (#377), without the network."""

import hashlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import fetch_city_assets as fc  # noqa: E402

MIT0 = """Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, and to permit persons to whom the Software is furnished to do so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND."""


def test_only_a_licence_without_the_notice_condition_passes_as_mit_0():
    assert fc.is_mit0(MIT0)
    notice = "\nThe above copyright notice and this permission notice shall be included in all"
    assert not fc.is_mit0(MIT0 + notice)  # that is MIT, not MIT-0
    assert not fc.is_mit0("GNU GENERAL PUBLIC LICENSE Version 3")


def test_a_file_is_checked_as_git_names_it():
    # git hash-object of a file holding "hello\n"
    assert fc.git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_no_name_leaves_the_folder(tmp_path):
    assert fc.inside(tmp_path, "models/a/model.sdf").is_relative_to(tmp_path.resolve())
    for bad in ("../x", "models/../../x", "/etc/passwd"):
        with pytest.raises(ValueError):
            fc.inside(tmp_path, bad)


def test_the_house_models_leave_out_the_ceiling_and_the_photographs():
    world = " ".join(
        f"<uri>model://aws_robomaker_residential_{n}</uri>"
        for n in ("Bed_01", "Bed_01", "PortraitA_01", "DeskPortraitD_04", "RoomCeiling_01")
    )
    assert fc.house_models(world) == {"aws_robomaker_residential_Bed_01"}


def test_the_stairwell_is_left_with_local_colour_textures_only():
    web = "https://fuel.ignitionrobotics.org/1.0/OpenRobotics/models/Urban Platform/tip/files"
    sdf = f"""<model><link><visual><material><pbr><metal>
      <albedo_map>{web}/materials/textures/Wall_Albedo.jpg</albedo_map>
      <normal_map>{web}/materials/textures/Wall_Normal.jpg</normal_map>
      <roughness_map>{web}/materials/textures/Wall_Roughness.jpg</roughness_map>
      </metal></pbr><script><uri>materials/scripts</uri></script></material></visual></link>
      <!-- <uri>http://in.a.comment</uri> -->
      <plugin filename="libignition-gazebo-performer-detector-system.so" name="x">
      <topic>/t</topic></plugin></model>"""
    out, names = fc.local_textures(sdf)
    assert names == ["Wall_Albedo.jpg"]
    assert "<albedo_map>materials/textures/Wall_Albedo.jpg</albedo_map>" in out
    assert "http" not in out and "plugin" not in out and "script" not in out
    with pytest.raises(ValueError):
        fc.local_textures("<uri>https://fuel.gazebosim.org/1.0/x/models/y</uri>")


class Reply(io.BytesIO):
    status = 206


def test_a_download_goes_on_where_it_stopped_and_is_checked(tmp_path, monkeypatch):
    data = bytes(range(256)) * 10
    asked = []

    def open_(url, headers=None):
        asked.append(headers)
        start = int(headers["Range"][6:-1]) if headers else 0
        # the first reply is cut off after 1000 bytes
        return Reply(data[start : start + 1000] if len(asked) == 1 else data[start:])

    monkeypatch.setattr(fc, "_open", open_)
    monkeypatch.setattr(fc.time, "sleep", lambda s: None)
    good = hashlib.sha256(data).hexdigest()
    check = lambda d: hashlib.sha256(d).hexdigest() == good  # noqa: E731
    dest = tmp_path / "a" / "file"
    assert fc.fetch("u", dest, check, len(data))
    assert dest.read_bytes() == data and asked == [None, {"Range": "bytes=1000-"}]
    assert not fc.fetch("u", dest, check, len(data))  # there already
    monkeypatch.setattr(fc, "_open", lambda url, headers=None: Reply(b"x" * len(data)))
    with pytest.raises(OSError):
        fc.fetch("u", tmp_path / "b", check, len(data))
    assert not (tmp_path / "b").exists()
