"""The SAHARA chair's all-round cameras as mounted (urdf/sahara_campus.urdf.xacro) and as the gate
is told they are (config/sahara_mana.yaml), and the launch's bridged cameras: the three must agree.
The other sensors are urdf/sahara_sensors.urdf.xacro's, from config/sahara_mounts.yaml."""

import ast
import math
import re
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[1]
XACRO = (PKG / "urdf" / "sahara_campus.urdf.xacro").read_text()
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


def test_the_core_brakes_as_the_simulated_chair_does():
    """The core's braking is the chair's: the controller's limit in the launch (a powered
    wheelchair with a rider, 1.5 m/s2), not a guess and not Gazebo's instant stop."""
    import ast

    core = yaml.safe_load((PKG / "config" / "sahara_core.yaml").read_text())["mana_core"]
    tree = ast.parse((PKG / "launch" / "sahara_campus.launch.py").read_text())
    braking = next(
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BRAKING"
    )
    assert core["ros__parameters"]["decel_mps2"] == braking["max_linear_decel"]
    assert 0.8 <= braking["max_linear_decel"] <= 2.5


def test_the_controller_ramps_its_speed_to_the_limits():
    """sahara_controller's ramp (max_linear_accel / max_linear_decel; 0 is none)."""
    from types import SimpleNamespace

    import pytest

    ctrl = pytest.importorskip("sahara_bringup.sahara_controller").SaharaController
    c = SimpleNamespace(accel=1.0, decel=1.5, v_out=1.0)
    vs = [ctrl.ramp(c, 0.0, 0.02) for _ in range(40)]
    assert vs[0] == pytest.approx(0.97) and vs[-1] == 0.0  # 1.5 m/s2: 0.67 s from 1 m/s
    c.v_out = 0.0
    assert ctrl.ramp(c, 1.0, 0.02) == pytest.approx(0.02)
    free = SimpleNamespace(accel=0.0, decel=0.0, v_out=1.0)
    assert ctrl.ramp(free, 0.0, 0.02) == 0.0


def stair_mounts() -> dict:
    out = {}
    for m in re.finditer(
        r'<xacro:mount name="(stair_rear_\w+)" xyz="([^"]+)" rpy="([^"]+)"/>', XACRO
    ):
        name, xyz, rpy = m.groups()
        out[name] = [float(v) for v in xyz.split()] + [_num(v) for v in rpy.split()]
    return out


def test_the_stair_mode_rear_sensors_look_behind_in_the_stair_posture():
    """The coordinator's gap (5 Dec): at the top of a climb nothing watched behind (the rear
    cameras look at the floor with the chassis back 0.80 rad). The backrest's 3D camera is 0.51 m
    above the landing looking 0.2 rad down, the lidar scans level about 0.35 m up; both are where
    the gate takes them."""
    import numpy as np

    from mana_sim import sahara_view as sv

    lean, h0 = -GATE["stair_pitch_rad"], GATE["stair_origin_m"]
    m = stair_mounts()
    cam, lidar = m["stair_rear_camera_link"], m["stair_rear_lidar_link"]
    assert GATE["stair_rear_camera_xz"] == [cam[0], cam[2]]
    assert GATE["stair_rear_lidar_xz"] == [lidar[0], lidar[2]]
    for (x, _y, z, _r, pitch, yaw), height, down in ((cam, 0.51, 0.2), (lidar, 0.35, 0.0)):
        g = sv.posture(np.array([[x, 0.0, z]]), -lean, h0)[0]
        assert abs(g[2] - height) < 0.03 and g[0] < -1.1  # up there, and behind the chair
        assert abs(math.cos(yaw) + 1.0) < 1e-6  # looking back
        assert abs((pitch + lean) - down) < 1e-6  # the lean tilts a back-looking sensor down
        assert -GATE["rear_m"] < x < GATE["front_m"]  # inside the footprint on the wheels


def test_the_launch_bridges_the_stair_mode_rear_sensors():
    text = (PKG / "launch" / "sahara_campus.launch.py").read_text()
    for topic in ("/stair_rear/depth@", "/stair_rear/camera_info@", "/stair_rear/scan@"):
        assert topic in text


def test_the_rear_reader_is_sahara_depth_node_with_stair_mode_s_settings():
    """#401: the rear 3D camera's reader has Stair mode's settings and the landing rule, and the
    SAHARA node passes its reports on in Stair mode; the gate sets no height on it."""
    text = (PKG / "launch" / "sahara_campus.launch.py").read_text()
    rear = text[text.index('name="mana_depth_ground_rear"') - 200 :]
    rear = rear[: rear.index("remappings")]
    assert 'executable="sahara_depth_node"' in rear
    assert "rear_stair_settings(config)" in rear and '"climb_reverse": climbs' in rear
    assert '"rear_stair_settings": True' in text
    gate = (PKG / "mana_sim" / "sahara_gate_node.py").read_text()
    assert "mana_depth_ground_rear" not in gate


def test_the_core_reads_sahara_s_odometry_and_the_detector_s_frames_directly():
    """#398: the close approach needs how far the chair really went (core_node's odom) and the
    detector's frames (detector_frame), which go to the core as they are, not through the gate."""
    text = (PKG / "launch" / "sahara_campus.launch.py").read_text()
    core = text[text.index('executable="core_node"') :]
    core = core[: core.index("return [")]
    assert '("odom", "/sahara/odom")' in core
    assert "detector_frame" not in text  # not remapped: the detector's and the core's own name
    gate = (PKG / "mana_sim" / "sahara_gate_node.py").read_text()
    assert "detector_frame" not in gate
