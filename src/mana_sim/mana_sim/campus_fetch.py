"""Download the open-licence models the 5-floor campus world uses (mana_sim.campus_world).

    python3 -m mana_sim.campus_fetch ~/sim/campus5_models     # about 130 MB, once

Every model comes from Gazebo Fuel (fuel.gazebosim.org, no account needed). Before a model is
downloaded its licence is read from Fuel's own record, and the model is skipped unless it is CC0
or CC BY 4.0. Each model goes into <dest>/<key> (the key the world uses in model://<key>), and
references inside its SDF to its own folder (model://<Fuel folder>/...) are rewritten to that key.
<dest>/SOURCES.json records, for each model, its Fuel owner, name, version, licence and URL; the
CC BY models need that attribution kept with the world (docs/campus5_world.md lists them).
Models already in <dest> (with a SOURCES.json entry) are not downloaded again.
"""

import argparse
import io
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

FUEL = "https://fuel.gazebosim.org/1.0"
OPEN_LICENCES = (
    "Creative Commons Zero v1.0 Universal",
    "Creative Commons Attribution 4.0 International",
)

# key: (Fuel owner, Fuel model name). The key is the folder name, so model://<key> in the world.
MODELS = {
    # street and campus
    "prius": ("OpenRobotics", "Prius Hybrid"),
    "hatchback": ("OpenRobotics", "Hatchback"),
    "hatchback_red": ("OpenRobotics", "Hatchback red"),
    "hatchback_blue": ("OpenRobotics", "Hatchback blue"),
    "suv": ("OpenRobotics", "SUV"),
    "pickup": ("OpenRobotics", "Pickup"),
    "bus": ("OpenRobotics", "Bus"),
    "bicycle": ("athackst", "bicycle"),
    "oak_tree": ("OpenRobotics", "Oak tree"),
    "pine_tree": ("OpenRobotics", "Pine Tree"),
    "lamp_post": ("OpenRobotics", "Lamp Post"),
    "stop_sign": ("OpenRobotics", "Stop Sign"),
    "stop_light": ("OpenRobotics", "Stop light"),
    "hydrant": ("OpenRobotics", "Fire hydrant"),
    "mailbox": ("OpenRobotics", "Mailbox"),
    "litter_bin": ("OpenRobotics", "LitterBin"),
    "trash_bin": ("OpenRobotics", "TrashBin"),
    "bench": ("OpenRobotics", "AirportBench"),
    "cone": ("OpenRobotics", "Construction Cone"),
    # ground textures
    "asphalt": ("OpenRobotics", "Asphalt Plane"),
    "grass": ("OpenRobotics", "Grass Plane"),
    # people: animated walkers (actors) and people standing or sitting
    "actor_walk": ("OpenRobotics", "actor - relative paths"),
    "female_walk": ("Luca", "FemaleVisitorWalk"),
    "kid_walk": ("Luca", "VisitorKidWalk"),
    "cane_walk": ("Luca", "PatientWalkingCane"),
    "male_visitor": ("OpenRobotics", "Male visitor"),
    "male_phone": ("OpenRobotics", "MaleVisitorPhone"),
    "female_visitor": ("OpenRobotics", "FemaleVisitor"),
    "male_sit": ("OpenRobotics", "MaleVisitorSit"),
    # inside the building
    "desk": ("OpenRobotics", "Desk"),
    "office_chair": ("OpenRobotics", "OfficeChairBlack"),
    "office_chair_grey": ("OpenRobotics", "OfficeChairGrey"),
    "wooden_chair": ("OpenRobotics", "WoodenChair"),
    "table": ("OpenRobotics", "Table"),
    "bookshelf": ("OpenRobotics", "Bookshelf"),
    "cabinet": ("OpenRobotics", "WhiteCabinet"),
    "vending": ("OpenRobotics", "VendingMachine"),
    "sofa": ("OpenRobotics", "Sofa"),
    "info_counter": ("OpenRobotics", "InformationCounter"),
    "kiosk": ("OpenRobotics", "DigitalKiosk"),
    "toilet": ("OpenRobotics", "Toilet"),
    "sink": ("OpenRobotics", "BathroomSink"),
    "exit_sign": ("OpenRobotics", "ExitSign"),
    "extinguisher": ("OpenRobotics", "Extinguisher cabinet"),
    "monitor": ("OpenRobotics", "MonitorAndKeyboard"),
    # floor clutter
    "backpack": ("OpenRobotics", "JanSport Backpack Red"),
    "backpack2": ("OpenRobotics", "Backpack"),
    "coke_can": ("OpenRobotics", "Coke Can"),
    "plastic_cup": ("OpenRobotics", "Plastic Cup"),
    "water_bottle": ("iche033", "Water Bottle"),
    "cardboard_box": ("OpenRobotics", "Cardboard box"),
}


def get(url: str, timeout: float = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mana-campus-fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (a fixed https host)
        return r.read()


def unzip_safely(data: bytes, dest: Path) -> None:
    """Unpack a zip into dest, refusing any member that would land outside it."""
    root = dest.resolve()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"unsafe path in zip: {m.filename}")
        z.extractall(dest)


def own_folder_refs(text: str, key: str) -> str:
    """model://<anything>/ (the Fuel model's own folder name) -> model://<key>/."""
    return re.sub(r"model://[^/<>\"]+/", f"model://{key}/", text)


def fetch(key: str, owner: str, name: str, dest: Path) -> dict:
    quoted = urllib.parse.quote(name)
    meta = json.loads(get(f"{FUEL}/{owner}/models/{quoted}", 60))
    licence = meta.get("license_name", "")
    if licence not in OPEN_LICENCES:
        raise ValueError(f"{owner}/{name}: licence {licence!r} is not CC0 or CC BY 4.0")
    folder = dest / key
    tmp = dest / f".tmp_{key}"
    shutil.rmtree(tmp, ignore_errors=True)  # left by an earlier failed try
    tmp.mkdir(parents=True)
    try:
        _unpack(get(f"{FUEL}/{owner}/models/{quoted}/tip/{quoted}.zip"), tmp, key)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(folder, ignore_errors=True)
    tmp.rename(folder)
    return {
        "owner": owner,
        "name": name,
        "version": meta.get("version"),
        "licence": licence,
        "licence_url": meta.get("license_url"),
        "url": f"{FUEL}/{owner}/models/{quoted}",
    }


def _unpack(data: bytes, tmp: Path, key: str) -> None:
    unzip_safely(data, tmp)
    for sdf in list(tmp.rglob("*.sdf")) + list(tmp.rglob("*.config")):
        sdf.write_text(own_folder_refs(sdf.read_text(errors="replace"), key))
    # textures beside the meshes too: an OBJ's material names its texture by file name only,
    # which is found next to the mesh when the world uses the mesh on its own
    for mesh_dir in {p.parent for p in tmp.rglob("*") if p.suffix.lower() in (".obj", ".dae")}:
        for tex in tmp.rglob("*"):
            if (
                tex.suffix.lower() in (".png", ".jpg", ".jpeg")
                and not (mesh_dir / tex.name).exists()
            ):
                (mesh_dir / tex.name).write_bytes(tex.read_bytes())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dest", type=Path)
    ap.add_argument("--only", nargs="*", help="these keys only")
    a = ap.parse_args(argv)
    a.dest.mkdir(parents=True, exist_ok=True)
    sources_file = a.dest / "SOURCES.json"
    sources = json.loads(sources_file.read_text()) if sources_file.exists() else {}
    failed = []
    for key, (owner, name) in MODELS.items():
        if a.only and key not in a.only:
            continue
        if key in sources and (a.dest / key).is_dir():
            continue
        try:
            sources[key] = fetch(key, owner, name, a.dest)
            print(f"OK      {key:18s} {owner}/{name} ({sources[key]['licence']})", flush=True)
        except Exception as e:  # noqa: BLE001 (report every model, then fail at the end)
            failed.append(key)
            print(f"MISSING {key:18s} {owner}/{name}: {e}", flush=True)
        sources_file.write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
    print(f"{len(sources)} models in {a.dest}, {len(failed)} missing {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
