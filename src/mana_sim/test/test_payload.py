"""The chair with a rider: the world variant and the core's parameters. No ROS, no Gazebo."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from mana_sim.payload import MODEL, chair_mass_and_com, core_params, params_yaml, with_rider

ROUTE = (Path(__file__).parents[1] / "worlds" / "mana_route.sdf").read_text()
MODEL_SDF = MODEL.read_text()


def test_no_payload_changes_nothing():
    assert with_rider(ROUTE, MODEL_SDF, 0) == ROUTE
    assert core_params(0) == {}


def test_a_rider_is_added_to_the_chair_with_its_pose_and_mass():
    out = with_rider(ROUTE, MODEL_SDF, 100)
    assert "model://mana_chair" not in out
    root = ET.fromstring(out)
    chair = [m for m in root.iter("model") if m.get("name") == "mana_chair"]
    assert len(chair) == 1
    assert chair[0].findtext("pose") == "1 0 0.38 0 0 0"
    rider = [lk for lk in chair[0].findall("link") if lk.get("name") == "rider"]
    assert float(rider[0].findtext("inertial/mass")) == 100
    assert any(j.get("name") == "rider_joint" for j in chair[0].findall("joint"))
    assert out.count("<plugin") == ROUTE.count("<plugin") + MODEL_SDF.count("<plugin")


def test_the_chairs_own_mass_comes_from_the_model_file():
    mass, (x, y, z) = chair_mass_and_com(MODEL_SDF)
    assert mass == pytest.approx(25 + 2 + 4 * 1.5 + 2 * 20)
    assert x == pytest.approx(0) and y == pytest.approx(0) and -0.15 < z < 0


def test_a_heavier_rider_raises_the_centre_of_mass_and_moves_it_back():
    light, heavy = core_params(50), core_params(150)
    assert heavy["com_height_m"] > light["com_height_m"] > 0.3
    assert heavy["com_fore_m"] < light["com_fore_m"] < 0
    assert heavy["track_spacing_m"] == 0.48
    assert "com_height_m:" in params_yaml(100)
