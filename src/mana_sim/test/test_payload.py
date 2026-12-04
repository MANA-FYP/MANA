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


def test_the_model_is_found_in_the_share_folder_when_installed(tmp_path):
    from mana_sim.payload import find_model

    share_model = tmp_path / "share" / "models" / "mana_chair" / "model.sdf"
    share_model.parent.mkdir(parents=True)
    share_model.write_text(MODEL_SDF)
    gone = tmp_path / "site-packages" / "models" / "mana_chair" / "model.sdf"  # not installed there
    assert find_model(gone, tmp_path / "share") == share_model
    assert find_model(MODEL, tmp_path / "share") == MODEL  # the source tree first


def test_every_core_parameter_in_the_yaml_is_a_float_as_core_node_declares_them():
    """A centre of mass with no sideways offset was written as `com_left_m: 0`, an integer, and
    core_node refused it (InvalidParameterTypeException) when started with payload_kg:=100."""
    import yaml

    params = yaml.safe_load(params_yaml(100))["mana_core"]["ros__parameters"]
    assert params["com_left_m"] == 0.0 and set(params) == set(core_params(100))
    assert all(type(v) is float for v in params.values()), params


def test_the_lifts_stiffen_with_the_rider_so_the_chair_does_not_sag_under_it():
    """A 100 kg rider sat 5 cm lower on the soft P-only lifts, and the depth reader read the floor
    as a 5 cm step (Gazebo, 1 Dec). The gains grow with the load; with no rider nothing changes."""
    import re

    def gains(sdf):
        return [float(g) for g in re.findall(r"<p_gain>([\d.e+]+)</p_gain>", sdf)]

    base = gains(MODEL_SDF)
    assert base == [20000.0] * 3
    out = with_rider(ROUTE, MODEL_SDF, 130)
    assert gains(out) == pytest.approx([20000.0 * 3] * 3)  # (65 + 130) / 65
    assert [float(g) for g in re.findall(r"<d_gain>([\d.e+]+)</d_gain>", out)] == pytest.approx(
        [2400.0] * 3
    )
    assert gains(with_rider(ROUTE, MODEL_SDF, 0)) == []  # the include stays as it is
