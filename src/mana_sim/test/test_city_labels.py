"""The labelled capture world for the segmentation and bounding-box cameras (#382), no Gazebo."""

import re
import xml.etree.ElementTree as ET

import pytest

from mana_sim import city, city_labels


@pytest.fixture(scope="module")
def built():
    c = city.build()
    return c, city_labels.with_labels(city.to_sdf(c), c)


def test_every_object_gets_one_id_in_its_class_range():
    c = city.build()
    ids = city_labels.instances(c)
    assert len(set(ids.values())) == len(ids)
    for name, n in ids.items():
        cls = city_labels.class_of(n)
        assert cls is not None, (name, n)
        if not name.startswith("person_"):
            assert city_labels.class_name(name) == cls, name
    # the parts of one chair share its id
    assert ids["cafe_chair_0"] == ids[city_labels.object_of("cafe_chair_0_seat")]
    assert city_labels.class_of(ids["person_hall"]) == "person"


def test_the_capture_world_is_sound(built):
    c, text = built
    ET.fromstring(text)  # parses
    assert "label_rig" in text
    assert text.count("gz-sim-label-system") >= len(city_labels.instances(c))
    # the baked furniture meshes are gone, their boxes drawn one by one
    for material in city_labels.UNBAKED:
        assert f'<visual name="mesh_{material}">' not in text
    assert re.search(r'<visual name="cafe_chair_0_seat">.*?gz-sim-label-system', text)
    # the other baked meshes stay, and so do the committed world's models
    assert '<visual name="mesh_concrete">' in text
    assert "mana_chair" in text


def test_the_views_stand_on_ground():
    seen = city_labels.views()
    assert len(seen) == len(city_labels.VIEWS) * len(city_labels.NUDGES)
    for name, _x, _y, z, pitch, _yaw in seen:
        assert z > 1.0, name  # the camera's height above real ground
        assert pitch == city_labels.CAMERA_PITCH
