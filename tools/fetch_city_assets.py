"""Download the ready buildings the city world (#377) can show, from their owners. Nothing of
them is kept in this repository, and the city world loads without them.

    python3 tools/fetch_city_assets.py                      # both, into ~/.mana/city_assets
    python3 tools/fetch_city_assets.py --only house         # one of them
    python3 tools/fetch_city_assets.py --dest /data/city    # elsewhere (or MANA_CITY_ASSETS)

- house: the AWS RoboMaker Small House World, the models its world places, at a pinned commit
  (github.com/aws-robotics/aws-robomaker-small-house-world, MIT-0; the licence file is read and
  checked before anything else is fetched). The ceiling and the framed photographs of people are
  left out. About 70 MB.
- stairs: the Gazebo Fuel model "Urban Stairwell Straight" of OpenRobotics (CC BY 4.0, checked in
  Fuel's own record), with only the colour textures it uses from "Urban Platform" (CC BY 4.0),
  not that model's 205 MB. About 25 MB.

Every file is checked (the house against git's own hashes, the stairwell's mesh against a pinned
hash) and a download that stops is taken up where it left off: run it again.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

AGENT = {"User-Agent": "mana-fetch"}
TIMEOUT_S = 60  # of silence on a connection
TRIES = 8

HOUSE_REPO = "aws-robotics/aws-robomaker-small-house-world"
HOUSE_COMMIT = "ff9631ca6d1db9c1ba656498151464b5ab74aafe"  # branch ros2
HOUSE_PREFIX = "aws_robomaker_residential_"
# not placed: the ceiling (it shuts the sun out) and the framed photographs of people (real faces,
# which a person detector would count)
HOUSE_LEFT_OUT = re.compile(r"(Portrait|RoomCeiling)")

FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"
STAIRS_MODEL, STAIRS_VERSION = "Urban Stairwell Straight", 8
TEXTURE_MODEL, TEXTURE_VERSION = "Urban Platform", 3
STAIRS_MESH = "meshes/stairwell_straightup.dae"
STAIRS_MESH_SHA256 = "28b3f07f7442b5255ad0608cb750712dc92a6e33a138c576d0284c8c5462d4b2"
CC_BY = "Creative Commons Attribution 4.0 International"


def default_dest() -> Path:
    return Path(os.environ.get("MANA_CITY_ASSETS") or Path.home() / ".mana" / "city_assets")


def inside(folder: Path, name: str) -> Path:
    """folder/name; a ValueError for a name that would leave the folder."""
    dest = (folder / name).resolve()
    if folder.resolve() not in dest.parents:
        raise ValueError(f"{name!r} leaves {folder}")
    return dest


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def is_mit0(text: str) -> bool:
    """MIT No Attribution: the MIT grant without the condition to keep the notice."""
    flat = " ".join(text.split())
    return (
        "Permission is hereby granted, free of charge" in flat
        and "shall be included" not in flat
        and "GNU" not in flat
    )


def _open(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers={**AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=TIMEOUT_S)


def get(url: str) -> bytes:
    for attempt in range(TRIES):
        try:
            with _open(url) as r:
                return r.read()
        except (OSError, urllib.error.URLError) as e:
            if attempt == TRIES - 1:
                raise
            print(f"  again ({e}): {url}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise AssertionError


def fetch(url: str, dest: Path, check=None, size: int | None = None) -> bool:
    """url into dest, by way of dest.part, which a later try (or run) goes on from. check(bytes)
    says whether the whole file is the right one. False: it was there already."""
    if dest.exists() and (check is None or check(dest.read_bytes())):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(TRIES):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have > size:
            part.unlink()
            have = 0
        try:
            if size is None or have < size:
                with _open(url, {"Range": f"bytes={have}-"} if have else None) as r:
                    mode = "ab" if have and r.status == 206 else "wb"
                    with open(part, mode) as out:
                        while chunk := r.read(65536):
                            out.write(chunk)
            data = part.read_bytes()
            if size is not None and len(data) < size:
                raise OSError(f"stopped at {len(data)} of {size} bytes")
            if check is not None and not check(data):
                part.unlink()
                raise OSError("not the file that was pinned")
            os.replace(part, dest)
            return True
        except (OSError, urllib.error.URLError) as e:
            if attempt == TRIES - 1:
                raise
            print(f"  again ({e}): {url}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise AssertionError


# ---- the AWS small house


def house_models(world_text: str) -> set[str]:
    """The model folders the house's world places, less the ones left out."""
    found = set(re.findall(r"model://(" + HOUSE_PREFIX + r"\w+)", world_text))
    return {m for m in found if not HOUSE_LEFT_OUT.search(m)}


def house(dest: Path, jobs: int) -> None:
    folder = dest / "house"
    raw = f"https://raw.githubusercontent.com/{HOUSE_REPO}/{HOUSE_COMMIT}/"
    licence = get(raw + "LICENSE").decode("utf-8")
    if not is_mit0(licence):
        raise SystemExit(f"house: the licence of {HOUSE_REPO} is not MIT-0: not fetched")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "LICENSE").write_text(licence)
    tree = json.loads(
        get(f"https://api.github.com/repos/{HOUSE_REPO}/git/trees/{HOUSE_COMMIT}?recursive=1")
    )
    if tree.get("truncated"):
        raise SystemExit("house: GitHub cut the list of files short")
    blobs = {e["path"]: (e["size"], e["sha"]) for e in tree["tree"] if e["type"] == "blob"}

    def one(path: str) -> int:
        size, sha = blobs[path]
        url = raw + urllib.parse.quote(path)
        fetch(url, inside(folder, path), lambda d: git_blob_sha(d) == sha, size)
        return size

    one("worlds/small_house.world")
    wanted = house_models((folder / "worlds" / "small_house.world").read_text())
    paths = [p for p in blobs if p.startswith("models/") and p.split("/")[1] in wanted]
    total = sum(blobs[p][0] for p in paths)
    print(f"house: {len(paths)} files of {len(wanted)} models, {total / 1e6:.0f} MB")
    done = 0
    with cf.ThreadPoolExecutor(jobs) as pool:
        for i, size in enumerate(pool.map(one, sorted(paths, key=lambda p: blobs[p][0])), 1):
            done += size
            if i % 25 == 0 or i == len(paths):
                print(f"house: {i}/{len(paths)} files, {done / 1e6:.0f} MB", flush=True)
    (folder / "COMPLETE").write_text(HOUSE_COMMIT + "\n")


# ---- the Fuel stairwell


def fuel_record(model: str) -> str:
    return FUEL + urllib.parse.quote(model)


def fuel_file(model: str, version: int, path: str) -> str:
    return f"{fuel_record(model)}/{version}/files/{urllib.parse.quote(path)}"


def local_textures(sdf: str) -> tuple[str, list[str]]:
    """The stairwell's model with only its colour textures, from files beside it: no other maps
    (the other model's 205 MB), no material scripts, no SubT plugins. And the textures' names."""
    sdf = re.sub(r"<!--.*?-->", "", sdf, flags=re.S)
    sdf = re.sub(r"<plugin\b.*?</plugin>", "", sdf, flags=re.S)
    sdf = re.sub(r"<script>.*?</script>", "", sdf, flags=re.S)
    sdf = re.sub(r"<(normal|roughness|metalness)_map>.*?</\1_map>", "", sdf, flags=re.S)
    names: list[str] = []

    def here(m: re.Match) -> str:
        name = m.group(1)
        if name not in names:
            names.append(name)
        return f"<albedo_map>materials/textures/{name}</albedo_map>"

    sdf = re.sub(r"<albedo_map>[^<]*/materials/textures/([\w.-]+)</albedo_map>", here, sdf)
    if re.search(r"https?://", sdf):
        raise ValueError("the model still points out to the web")
    return sdf, names


def stairs(dest: Path, jobs: int) -> None:
    folder = dest / "stairs" / "mana_urban_stairwell"
    for model in (STAIRS_MODEL, TEXTURE_MODEL):
        info = json.loads(get(fuel_record(model)))
        if info.get("license_name") != CC_BY:
            raise SystemExit(f"stairs: {model} is not {CC_BY}: not fetched")
    for name in ("model.config", "model.sdf"):
        fetch(fuel_file(STAIRS_MODEL, STAIRS_VERSION, name), folder / f"fuel_{name}")
    sdf, textures = local_textures((folder / "fuel_model.sdf").read_text())
    print(f"stairs: the mesh (19 MB) and {len(textures)} textures", flush=True)
    fetch(
        fuel_file(STAIRS_MODEL, STAIRS_VERSION, STAIRS_MESH),
        folder / STAIRS_MESH,
        lambda d: hashlib.sha256(d).hexdigest() == STAIRS_MESH_SHA256,
    )

    def one(name: str) -> None:
        url = fuel_file(TEXTURE_MODEL, TEXTURE_VERSION, f"materials/textures/{name}")
        fetch(url, inside(folder, f"materials/textures/{name}"), lambda d: d[:2] == b"\xff\xd8")

    with cf.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, textures))
    (folder / "model.sdf").write_text(sdf)
    (folder / "model.config").write_text((folder / "fuel_model.config").read_text())
    (folder.parent / "COMPLETE").write_text(f"{STAIRS_MODEL} {STAIRS_VERSION}\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fetch the ready buildings of the city world (#377)")
    p.add_argument("--dest", type=Path, default=default_dest())
    p.add_argument("--only", choices=("house", "stairs"))
    p.add_argument("--jobs", type=int, default=6, help="files at a time")
    a = p.parse_args(argv)
    for name, run in (("stairs", stairs), ("house", house)):
        if a.only in (None, name):
            run(a.dest, a.jobs)
            print(f"{name}: done, in {a.dest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
