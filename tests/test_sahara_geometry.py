"""The SAHARA wheelchair in src/ against the model as it was delivered: links, joints, limits,
masses, inertias, origins, collision shapes, meshes and the joystick mode equations.

The geometry tests expand the xacro, so they need ROS (CI has it); no built workspace is needed."""

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src" / "sahara_bringup"))

from sahara_geometry import geometry, total_mass  # noqa: E402

REFERENCE = json.loads((ROOT / "tests" / "fixtures" / "sahara_geometry.json").read_text())


@pytest.fixture(scope="module")
def model():
    if importlib.util.find_spec("xacro") is None:
        # on a machine with ROS this must never pass by being skipped
        assert "ROS_DISTRO" not in os.environ, "ROS is set up but xacro is missing"
        pytest.skip("xacro comes with ROS")
    return geometry(ROOT / "src")


def differences(expected, actual, where="model"):
    """Every place where two JSON values differ; numbers may differ by rounding only."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = [f"{where}.{k}: missing" for k in expected.keys() - actual.keys()]
        out += [f"{where}.{k}: not in the reference" for k in actual.keys() - expected.keys()]
        for key in sorted(expected.keys() & actual.keys()):
            out += differences(expected[key], actual[key], f"{where}.{key}")
        return out
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        out = []
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            out += differences(e, a, f"{where}[{i}]")
        return out
    if isinstance(expected, float) and isinstance(actual, float):
        if math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-12):
            return []
    elif expected == actual:
        return []
    return [f"{where}: {expected!r} in the reference, {actual!r} now"]


def test_differences_finds_a_changed_value_and_a_missing_one():
    assert differences({"a": [1.0, 2.0], "b": "x"}, {"a": [1.0, 2.0], "b": "x"}) == []
    assert differences({"a": [1.0, 2.0]}, {"a": [1.0, 2.001]})
    assert differences({"a": 1.0}, {})
    assert differences({}, {"a": 1.0})


@pytest.mark.parametrize("part", ["robot", "links", "joints", "meshes"])
def test_the_model_is_as_delivered(model, part):
    assert differences(REFERENCE[part], model[part], part) == []


def test_the_reference_is_the_whole_chair():
    assert len(REFERENCE["links"]) >= 25 and len(REFERENCE["joints"]) >= 24
    # 162.03 kg of SOLIDWORKS masses (the total in the model's sahara_meta.json), plus the four
    # 0.4 kg track sprockets the model adds for the simulation
    meta = ROOT / "src" / "sahara_description" / "urdf" / "sahara_meta.json"
    cad = json.loads(meta.read_text())["total_mass"]
    assert cad == pytest.approx(162.03, abs=0.01)
    sprockets = [e for n, e in REFERENCE["links"].items() if n.endswith("_sprocket_link")]
    assert [e["inertial"]["mass"] for e in sprockets] == [0.4] * 4
    assert total_mass(REFERENCE) == pytest.approx(cad + 1.6, abs=0.001)


# Joystick_Forward / Joystick_Side at full travel, as in the SOLIDWORKS design equations:
# joint -> angle in degrees, or travel in metres for the two sliding joints. All others are 0.
MODE_POSES = {
    "drive": {},
    "stand": {"seat_lift_joint": 0.050, "armrest_joint": 0.060},
    "recline": {"backrest_joint": 30, "legrest_joint": 30},
    "stair": {
        "rear_arm_left_joint": 87,
        "rear_arm_right_joint": 87,
        "front_arm_left_joint": 48,
        "front_arm_right_joint": 48,
        "legrest_joint": 40,
    },
    "fold": {"backrest_joint": -80, "armrest_joint": 0.025},
}
MECHANISM = [
    "rear_arm_left_joint",
    "rear_arm_right_joint",
    "front_arm_left_joint",
    "front_arm_right_joint",
    "seat_lift_joint",
    "backrest_joint",
    "legrest_joint",
    "armrest_joint",
]
SLIDING = {"seat_lift_joint", "armrest_joint"}


@pytest.mark.parametrize("mode", MODE_POSES)
def test_each_mode_puts_the_joints_where_the_cad_equations_do(mode):
    pytest.importorskip("numpy")
    from sahara_bringup.kinematics import MODES, joint_targets

    assert set(MODES) == set(MODE_POSES)
    targets = joint_targets(*MODES[mode])
    half = joint_targets(*(0.5 * v for v in MODES[mode]))
    for name in MECHANISM:
        value = MODE_POSES[mode].get(name, 0)
        expected = value if name in SLIDING else math.radians(value)
        assert targets[name] == pytest.approx(expected, abs=1e-9), name
        # half the joystick travel gives half the movement
        assert half[name] == pytest.approx(0.5 * expected, abs=1e-9), name


@pytest.mark.parametrize("mode", MODE_POSES)
def test_each_mode_stays_inside_the_joint_limits(mode):
    pytest.importorskip("numpy")
    from sahara_bringup.kinematics import MODES, joint_targets

    for name, value in joint_targets(*MODES[mode]).items():
        limit = REFERENCE["joints"][name]["limit"]
        # the passive linkages follow fitted curves, so allow 0.1 degree or 0.1 mm
        margin = 0.0018 if REFERENCE["joints"][name]["type"] == "revolute" else 0.0001
        assert limit["lower"] - margin <= value <= limit["upper"] + margin, name
