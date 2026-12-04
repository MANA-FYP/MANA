#!/usr/bin/env python3
"""The geometry of the SAHARA wheelchair model, as data: links, joints, limits, masses, inertias,
origins, collision shapes and mesh files, read from the expanded xacro.

tests/test_sahara_geometry.py compares src/ with tests/fixtures/sahara_geometry.json, which was
written from the model as it was delivered. Write it again only when the model itself changes:

    source /opt/ros/jazzy/setup.bash
    python3 tools/sahara_geometry.py <model's src folder> tests/fixtures/sahara_geometry.json
"""

import argparse
import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = "sahara_description"


def expand(src: Path, sim_mode: str = "gazebo") -> str:
    """sahara.urdf.xacro under src/ expanded to URDF. Needs xacro (ROS), not a built workspace."""
    import xacro

    package = (Path(src) / PACKAGE).resolve()
    saved = os.environ.get("AMENT_PREFIX_PATH")
    with tempfile.TemporaryDirectory() as prefix:
        # $(find sahara_description) must give the source folder, not an installed copy
        index = Path(prefix, "share", "ament_index", "resource_index", "packages")
        index.mkdir(parents=True)
        (index / PACKAGE).touch()
        Path(prefix, "share", PACKAGE).symlink_to(package, target_is_directory=True)
        os.environ["AMENT_PREFIX_PATH"] = prefix + (os.pathsep + saved if saved else "")
        try:
            return xacro.process_file(
                str(package / "urdf" / "sahara.urdf.xacro"),
                mappings={"sim_mode": sim_mode, "controllers": "controllers.yaml"},
            ).toxml()
        finally:
            if saved is None:
                del os.environ["AMENT_PREFIX_PATH"]
            else:
                os.environ["AMENT_PREFIX_PATH"] = saved


def numbers(text: str) -> list[float]:
    return [float(v) for v in text.split()]


def origin(element: ET.Element) -> dict:
    found = element.find("origin")
    return {
        key: numbers(found.get(key, "0 0 0") if found is not None else "0 0 0")
        for key in ("xyz", "rpy")
    }


def shape(element: ET.Element) -> dict:
    """A visual or collision element: where it is and what it is."""
    kind = element.find("geometry")[0]
    out = {"origin": origin(element), "type": kind.tag}
    for key, value in sorted(kind.attrib.items()):
        out[key] = value if key == "filename" else numbers(value)
    return out


def link(element: ET.Element) -> dict:
    inertial = element.find("inertial")
    out = {"inertial": None}
    if inertial is not None:
        out["inertial"] = {
            "origin": origin(inertial),
            "mass": float(inertial.find("mass").get("value")),
            "inertia": {k: float(v) for k, v in sorted(inertial.find("inertia").attrib.items())},
        }
    for tag in ("visual", "collision"):
        out[tag] = [shape(s) for s in element.findall(tag)]
    return out


def joint(element: ET.Element) -> dict:
    out = {
        "type": element.get("type"),
        "parent": element.find("parent").get("link"),
        "child": element.find("child").get("link"),
        "origin": origin(element),
    }
    axis = element.find("axis")
    out["axis"] = numbers(axis.get("xyz")) if axis is not None else None
    for tag in ("limit", "dynamics", "mimic"):
        found = element.find(tag)
        out[tag] = None
        if found is not None:
            out[tag] = {k: v if k == "joint" else float(v) for k, v in sorted(found.attrib.items())}
    return out


def mesh_hash(path: Path) -> str:
    """SHA-256 of a mesh file, the same for Windows and Unix line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def geometry(src: Path) -> dict:
    robot = ET.fromstring(expand(src))
    links = {e.get("name"): link(e) for e in robot.findall("link")}
    joints = {e.get("name"): joint(e) for e in robot.findall("joint")}
    meshes = {}
    for entry in links.values():
        for found in entry["visual"] + entry["collision"]:
            if found["type"] == "mesh":
                relative = found["filename"].removeprefix(f"package://{PACKAGE}/")
                meshes[relative] = mesh_hash(Path(src) / PACKAGE / relative)
    return {
        "robot": robot.get("name"),
        "links": dict(sorted(links.items())),
        "joints": dict(sorted(joints.items())),
        "meshes": dict(sorted(meshes.items())),
    }


def total_mass(model: dict) -> float:
    return sum(e["inertial"]["mass"] for e in model["links"].values() if e["inertial"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the SAHARA geometry reference.")
    parser.add_argument("src", type=Path, help="the folder that holds sahara_description")
    parser.add_argument("out", type=Path, help="the JSON file to write")
    args = parser.parse_args()
    model = geometry(args.src)
    args.out.write_text(json.dumps(model, indent=1) + "\n", newline="\n")
    print(
        f"{args.out}: {len(model['links'])} links, {len(model['joints'])} joints, "
        f"{len(model['meshes'])} meshes, {total_mass(model):.3f} kg"
    )


if __name__ == "__main__":
    main()
