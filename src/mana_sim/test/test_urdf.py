"""The chair's Xacro against frames.py and model.sdf. No ROS, no Gazebo: the properties are read
from the text, the macros are not expanded."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from mana_sim.frames import SENSORS

ROOT = Path(__file__).parents[1]
XACRO = (ROOT / "urdf" / "mana_chair.urdf.xacro").read_text()
SDF = (ROOT / "models" / "mana_chair" / "model.sdf").read_text()
CONTROLLERS = (ROOT / "config" / "chair_controllers.yaml").read_text()


def prop(name: str) -> list[float]:
    value = re.search(rf'<xacro:property name="{name}" value="([^"]+)"', XACRO).group(1)
    return [float(v) for v in value.split()]


def test_the_xacro_is_well_formed_xml():
    ET.fromstring(XACRO)


@pytest.mark.parametrize("frame", SENSORS)
def test_each_sensor_frame_is_where_frames_py_puts_it(frame):
    name = frame.removesuffix("_link")
    x, y, z, roll, pitch, yaw = SENSORS[frame]
    assert prop(f"{name}_xyz") == pytest.approx([x, y, z])
    assert prop(f"{name}_rpy") == pytest.approx([roll, pitch, yaw])
    assert f'<xacro:sensor_frame name="{frame}"' in XACRO


def test_the_dimensions_and_masses_are_those_of_the_sdf():
    assert prop("wheel_radius") == [0.15]
    assert prop("wheel_mass") == [1.5]
    assert prop("track_mass") == [20.0]
    assert prop("chassis_mass") == [25.0]
    assert prop("chassis_size") == [0.9, 0.34, 0.2]
    assert prop("wheel_lift_upper") == [0.35] and prop("track_lift_upper") == [0.15]
    assert "<size>0.9 0.34 0.2</size>" in SDF


def test_the_drive_controller_has_the_wheels_of_the_sdf():
    separation = 2 * prop("wheel_y")[0]
    assert f"<wheel_separation>{separation}</wheel_separation>" in SDF
    assert f"wheel_separation: {separation}" in CONTROLLERS
    assert f"wheel_radius: {prop('wheel_radius')[0]}" in CONTROLLERS


def test_the_lift_gains_are_those_of_the_sdf():
    assert "<p_gain>20000</p_gain><i_gain>0</i_gain><d_gain>800</d_gain>" in SDF
    assert "p: 20000.0, i: 0.0, d: 800.0" in CONTROLLERS


def test_the_diff_drive_turns_for_the_skid_steer_scrub():
    # measured in Gazebo: the chair turned 0.66 of the commanded rate with the multiplier at 1
    assert re.search(r"wheel_separation_multiplier: 1\.5", CONTROLLERS)
