"""What the SAHARA chair needs of the campus5 world's floors and stairs (mana_sim.campus_world),
found in Gazebo on 5 Dec: without either, the chair did not get up the stairwell's first riser,
and stood still in the corridor before the lift with its wheels turning. No ROS, no Gazebo."""

import xml.etree.ElementTree as ET

import pytest
from mana_sim.campus_world import LEVELS, Z0, build, level_z, to_sdf


@pytest.fixture(scope="module")
def site():
    return build()


def boxes_under(site, x, y, top, within=0.02):
    """The building's collision boxes over (x, y) whose top is within `within` of `top`."""
    out = []
    for c in site.cols["building"]:
        (cx, cy, cz), (sx, sy, sz) = c.c, c.s
        if abs(x - cx) <= sx / 2 and abs(y - cy) <= sy / 2 and abs(cz + sz / 2 - top) <= within:
            out.append(c)
    return out


def test_every_static_collision_grips_as_the_chairs_own_stairs(site):
    """The chair's tracks are made for stairs with a friction of 2.0 (sahara_bringup's
    stairs.sdf); two surfaces slide at the lower of their two. With Gazebo's default of 1.0 the
    track ends slipped on the first riser."""
    world = ET.fromstring(to_sdf(site)).find("world")
    cols = world.find("model[@name='campus_static']/link").findall("collision")
    plain = [c.get("name") for c in cols if c.get("name")[0] == "c" and c.get("name")[1:].isdigit()]
    assert len(plain) > 500
    for c in cols:
        if c.get("name") in plain:
            assert c.findtext("surface/friction/ode/mu") == "2.0", c.get("name")
            assert c.findtext("surface/friction/ode/mu2") == "2.0", c.get("name")


@pytest.mark.parametrize(
    "x, y",
    [(10.0, 16.1), (20.5, 10.0), (5.2, 13.4), (46.0, 16.5), (2.0, 13.9), (42.2, 19.6)],
)
def test_the_ground_floor_is_one_thick_box_under_the_chair(site, x, y):
    """Before the lift, in the lobby, in a classroom, at the corridor's end, on the stairwell's
    landing: one box carries the chair, and it is thick. As a 1 cm box lying on the plinth's
    box 2 mm lower, the wheels sank through it and jammed."""
    under = boxes_under(site, x, y, Z0)
    assert len(under) == 1
    assert under[0].s[2] >= 0.5
    assert under[0].c[2] + under[0].s[2] / 2 == pytest.approx(Z0, abs=1e-9)


def test_no_floor_anywhere_is_a_thin_box(site):
    """Every box whose top is a level's floor is at least 0.15 m thick (the upper floors'
    slabs are 0.2 m)."""
    tops = [level_z(k) for k in range(LEVELS + 1)]
    for c in site.cols["building"]:
        top = c.c[2] + c.s[2] / 2
        if any(abs(top - z) < 1e-6 for z in tops) and min(c.s[0], c.s[1]) > 1.0:
            assert c.s[2] >= 0.15, (c.c, c.s)
