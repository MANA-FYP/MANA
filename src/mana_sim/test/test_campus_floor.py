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


def test_the_notice_board_hangs_on_a_wall_on_every_floor(site):
    """On the ground floor the corridor's south side is open to the lobby from x 12 to 28, and
    the notice board (x 15 to 17.2, a metre above the floor, drawn only) hung in that opening,
    in mid-air. MANA's 3D camera read it as an overhang 1.2 m ahead and held the chair there;
    Nav2 does not see it (not in the map, above the lidar) and stood for good (Gazebo, 5 Dec,
    run t9)."""
    for k in range(LEVELS):
        cork = site.meshes.groups[f"level{k}"]["cork"]  # the board: 2.5 cm off the corridor's wall
        quads = [q for q in cork if all(15.05 < p[1] < 15.12 for p in q)]
        assert quads
        xs = [p[0] for q in quads for p in q]
        ys = [p[1] for q in quads for p in q]
        zs = [p[2] for q in quads for p in q]
        behind = [
            c
            for c in site.cols["building"]
            if c.c[0] - c.s[0] / 2 <= min(xs) + 1e-6
            and c.c[0] + c.s[0] / 2 >= max(xs) - 1e-6
            and c.c[2] - c.s[2] / 2 <= min(zs) + 1e-6
            and c.c[2] + c.s[2] / 2 >= max(zs) - 1e-6
            and (
                abs(c.c[1] + c.s[1] / 2 - min(ys)) < 0.03
                or abs(c.c[1] - c.s[1] / 2 - max(ys)) < 0.03
            )
        ]
        assert behind, f"level {k}: no wall behind the notice board at x {min(xs)}..{max(xs)}"


def test_nothing_is_drawn_across_the_lifts_doorway(site):
    """The lift door's steel surround was drawn as one plate over the whole doorway (17.91 m,
    behind the sliding door, no collision). With the door open the lidar and the cameras still
    saw a steel wall there: go_to's look through the doorway never found it clear, MANA would
    stop for it, and the lift was given up (Gazebo, 5 Dec, runs t10 and t11)."""
    from mana_sim.campus_world import CABIN, CORR, DOOR_H, LIFT_DOOR

    for k in range(LEVELS):
        z0 = level_z(k)
        for mat, quads in site.meshes.groups[f"level{k}"].items():
            for q in quads:
                xs, ys, zs = ([p[i] for p in q] for i in range(3))
                across = max(ys) - min(ys) < 0.02 and CORR[1] - 0.3 < min(ys) < CABIN[2] + 0.05
                in_x = min(xs) < LIFT_DOOR[1] - 0.1 and max(xs) > LIFT_DOOR[0] + 0.1
                in_z = min(zs) < z0 + DOOR_H - 0.1 and max(zs) > z0 + 0.1
                assert not (across and in_x and in_z), (k, mat, min(xs), max(xs), min(ys))
