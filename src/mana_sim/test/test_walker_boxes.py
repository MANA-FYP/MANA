"""The boxes that walk with the people (#378)."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from mana_sim.campus import HIP_M, waypoints
from mana_sim.city import build, to_sdf
from mana_sim.walker_boxes import (
    BOX,
    STEP_S,
    at,
    box_pose,
    dense,
    moves,
    runs_into,
    tracks,
    velocity,
    with_walkers,
)
from mana_sim.world_variants import without_rendering_sensors

SIM = Path(__file__).resolve().parents[1]
CITY = build()
WORLD = (SIM / "worlds" / "mana_city.sdf").read_text()
PEOPLE = with_walkers(WORLD)


def test_a_walk_is_straight_between_its_points_and_starts_again():
    walker = next(w for w in CITY.walkers if w.name == "walker_crossing")
    track = waypoints(CITY, walker)  # 8 m at 1 m/s, 1 s to turn, and back: 18 s
    assert track[-1][0] == pytest.approx(18.0)
    for t, x, yaw in ((0, -6, 0), (4, -2, 0), (8, 2, 0), (13, -2, math.pi), (22, -2, 0)):
        pose = at(track, t)
        assert (pose[0], pose[1]) == pytest.approx((x, 5.5)), t
        assert math.cos(pose[5]) == pytest.approx(math.cos(yaw)), t
    assert abs(math.sin(at(track, 8.5)[5])) == pytest.approx(1.0)  # half way round


def test_the_speed_is_forward_along_the_walk_and_nothing_while_turning():
    walker = next(w for w in CITY.walkers if w.name == "walker_crossing")
    track = waypoints(CITY, walker)
    for t in (4.0, 13.0):  # there and back
        assert velocity(track, t) == pytest.approx((1.0, 0.0), abs=1e-9), t
    assert velocity(track, 8.5) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_a_box_waits_while_its_walk_would_take_it_into_the_chair():
    walker = next(w for w in CITY.walkers if w.name == "walker_crossing")
    walks = {walker.name: waypoints(CITY, walker)}  # east along y 5.5, at x = -6 + t
    north = math.pi / 2
    standing = (-2.0, 4.05, north)  # the chair as it stopped for them: its tracks end at y 5.15
    assert not any(runs_into(at(walks[walker.name], t / 10), standing) for t in range(181))
    # across the walk: its side is 0.41 m from its centre, the box's front 0.2 m from the person's
    in_the_way = (-2.0, 5.5, north)
    waits = [n for n in range(80) if moves(walks, n / 10, in_the_way)[walker.name][0] is None]
    assert waits == list(range(34, 47))  # while the person is within 0.63 m of its middle
    pose, speed = moves(walks, 3.5, in_the_way)[walker.name]
    assert pose is None and speed == (0.0, 0.0)
    pose, speed = moves(walks, 6.0, in_the_way)[walker.name]  # past the chair: on the walk again
    assert pose[:2] == pytest.approx((0.0, 5.5)) and speed == pytest.approx((1.0, 0.0))
    assert moves(walks, 3.5, None)[walker.name][0][0] == pytest.approx(-2.5)  # no chair known


def test_the_points_are_close_and_on_the_same_walk():
    for walker in CITY.walkers:
        track = waypoints(CITY, walker)
        fine = dense(track)
        assert max(b[0] - a[0] for a, b in zip(fine, fine[1:], strict=False)) <= STEP_S + 1e-6
        assert fine[0] == track[0] and fine[-1] == track[-1]
        for t, pose in fine:
            assert pose[:3] == pytest.approx(at(track, t)[:3], abs=1e-9)


def test_the_city_gets_its_people_each_with_a_box_that_only_collides():
    world = ET.fromstring(PEOPLE).find("world")
    names = [a.get("name") for a in world.findall("actor")]
    assert names == [w.name for w in CITY.walkers] and "walker_crossing" in names
    for name in names:
        box = world.find(f"model[@name='{name}_box']")
        assert box.find("static") is None and box.findtext("link/gravity") == "false"
        assert box.find("link/collision") is not None and box.find("link/visual") is None
        assert "velocity-control" in box.find("plugin").get("filename")
        size = [float(v) for v in box.findtext("link/collision/geometry/box/size").split()]
        assert size == list(BOX)
        walk = tracks(PEOPLE)[name]
        x, y, z, _ = box_pose(walk[0][1])
        assert [float(v) for v in box.findtext("pose").split()[:3]] == pytest.approx([x, y, z])
        assert z - BOX[2] / 2 == pytest.approx(walk[0][1][2] - HIP_M + 0.01)  # on its ground


def test_a_city_made_with_people_keeps_them_and_another_world_is_refused():
    made = with_walkers(to_sdf(CITY, walkers=True))
    assert made.count("<actor ") == len(CITY.walkers)
    with pytest.raises(ValueError, match="takes the city world"):
        with_walkers((SIM / "worlds" / "mana_route.sdf").read_text())
    assert "<actor" in without_rendering_sensors(PEOPLE)  # sensors:=false still takes it
