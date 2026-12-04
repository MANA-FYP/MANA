"""The SAHARA chair's sensors as mounted (urdf/sahara_mana.urdf.xacro) and as MANA is told they are
(config/sahara_mana.yaml), and the launch's bridged cameras: the three must agree."""

import ast
import math
import re
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[1]
XACRO = (PKG / "urdf" / "sahara_mana.urdf.xacro").read_text()
CONF = yaml.safe_load((PKG / "config" / "sahara_mana.yaml").read_text())
GATE = CONF["mana_gate"]["ros__parameters"]


def _num(v: str) -> float:
    return float(eval(v.replace("${", "").replace("}", ""), {"pi": math.pi}))  # noqa: S307


def mounts(tag: str) -> dict:
    out = {}
    for m in re.finditer(rf'<xacro:{tag} name="([^"]+)" xyz="([^"]+)" rpy="([^"]+)"/>', XACRO):
        name, xyz, rpy = m.groups()
        if "${" in name:
            continue  # inside a macro
        out[name] = [float(v) for v in xyz.split()] + [_num(v) for v in rpy.split()]
    return out


def test_the_all_round_cameras_are_where_the_gate_takes_them():
    ring = mounts("ring")
    assert sorted(ring) == sorted(GATE["surround_cameras"])
    for name, (x, y, z, _r, pitch, yaw) in ring.items():
        gx, gy, gz, gyaw, gpitch = GATE[f"surround_{name}_pose"]
        assert (x, y, z) == (gx, gy, gz), name
        assert abs(math.remainder(yaw - gyaw, 2 * math.pi)) < 1e-3 and abs(pitch - gpitch) < 1e-6


def test_every_sensor_is_inside_the_footprint_the_gate_drops_as_the_chair_itself():
    """Gazebo, stairs.sdf, 5 Dec: the lidar's mount 0.78 m ahead stuck out of a 0.75 m footprint
    and the all-round view reported it as something in the path, 0.03 m ahead: the core stopped
    the chair where it stood."""
    front, rear, half = GATE["front_m"], GATE["rear_m"], GATE["device_width_m"] / 2
    for name, (x, y, *_rest) in {**mounts("ring"), **mounts("rgbd"), **mounts("mount")}.items():
        assert -rear < x < front and abs(y) < half, name


def test_the_3d_camera_readers_know_the_mounts():
    rgbd = mounts("rgbd")
    for side, cam in (("front", "camera"), ("rear", "camera_rear")):
        x, _y, z, _r, pitch, _yaw = rgbd[cam]
        reader = CONF[f"mana_depth_ground_{side}"]["ros__parameters"]
        assert reader["camera_height_m"] == z and reader["camera_pitch_rad"] == pitch
        assert GATE[f"{side}_camera_xz"] == [abs(x) if side == "front" else x, z]
    lidar = mounts("mount")["lidar_link"]
    assert GATE["lidar_pose"][:3] == lidar[:3]


def test_the_launch_bridges_every_all_round_camera():
    tree = ast.parse((PKG / "launch" / "sahara_campus.launch.py").read_text())
    names = next(
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SURROUND"
    )
    assert sorted(names) == sorted(GATE["surround_cameras"])
