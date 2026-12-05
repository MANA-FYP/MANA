"""The SAHARA chair's all-round cameras as mounted (urdf/sahara_mana.urdf.xacro) and as the gate is
told they are (config/sahara_mana.yaml), and the launch's bridged cameras: the three must agree.
The other sensors are urdf/sahara_sensors.urdf.xacro's, from config/sahara_mounts.yaml."""

import ast
import math
import re
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[1]
XACRO = (PKG / "urdf" / "sahara_mana.urdf.xacro").read_text()
CONF = yaml.safe_load((PKG / "config" / "sahara_mana.yaml").read_text())
GATE = CONF["mana_gate"]["ros__parameters"]
MOUNTS = yaml.safe_load((PKG / "config" / "sahara_mounts.yaml").read_text())["sensors"]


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
    for name, (x, y, *_rest) in mounts("ring").items():  # sahara_mounts.yaml's have no shape
        assert -rear < x < front and abs(y) < half, name


def test_the_launch_bridges_every_all_round_camera():
    tree = ast.parse((PKG / "launch" / "sahara_campus.launch.py").read_text())
    names = next(
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SURROUND"
    )
    assert sorted(names) == sorted(GATE["surround_cameras"])


def test_every_camera_stays_above_the_floor_in_stair_mode():
    """Gazebo, stairs.sdf, 5 Dec: in stair mode the chassis leans back 0.80 rad and its rear goes
    down to the ground; the low rear 3D camera (0.30 m up at the back) was then 0.34 m under the
    floor, its points "edges" all round, and the gate held the chair on the landing's edge."""
    import numpy as np

    from mana_sim import sahara_view as sv

    cams = {**mounts("ring"), **{n: m["xyz"] for n, m in MOUNTS.items()}}
    pts = np.array([[x, y, z] for x, y, z, *_r in cams.values()])
    g = sv.posture(pts, GATE["stair_pitch_rad"], GATE["stair_origin_m"])
    low = {n: round(float(h), 2) for n, h in zip(cams, g[:, 2], strict=True) if h < 0.15}
    assert not low


def test_the_core_brakes_as_sahara_does():
    """b14n (campus5, 5 Dec): with decel_mps2 1.0 the core stopped the chair for things 1.8 m off
    at full speed; SAHARA on its wheels stands still within 0.04 m from 1 m/s (Gazebo, measured).
    The stop distance at top speed is the reaction's travel and the braking: well under a metre."""
    core = yaml.safe_load((PKG / "config" / "sahara_core.yaml").read_text())["mana_core"]
    p = core["ros__parameters"]
    v = p["top_mps"]
    assert v * p["reaction_s"] + v * v / (2.0 * p["decel_mps2"]) < 0.6
