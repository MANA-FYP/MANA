"""The building as a graph and the routes through it (mana_sim.floor_graph), on campus5's own
files and on the two-floor test building. No ROS, no Gazebo."""

from pathlib import Path

import pytest
import yaml
from mana_sim.campus_world import CORR, LANDING_Y, LIFT_DOOR, STAIR, STAIR_SPINE, occupancy
from mana_sim.floor_graph import FloorGraph, Node, NoRoute

from mana_sim import campus_small, campus_world

CONFIG = Path(__file__).parents[1] / "config" / "campus5"
LOBBY = (0, 22.5, 9.0)


@pytest.fixture(scope="module")
def graph():
    return FloorGraph.load(CONFIG)


def kinds(legs):
    return [(leg.kind, leg.level, leg.to_level, leg.goal.name) for leg in legs]


def test_a_room_on_the_same_floor_is_one_drive(graph):
    assert kinds(graph.route(*LOBBY, "room_101")) == [("drive", 0, 0, "room_101")]


def test_another_floor_goes_by_the_lift(graph):
    assert kinds(graph.route(*LOBBY, "room_305")) == [
        ("drive", 0, 0, "lift@0"),
        ("lift", 0, 2, "lift@2"),
        ("drive", 2, 2, "room_305"),
    ]


def test_with_the_lift_blocked_it_takes_the_stairs_a_storey_at_a_time(graph):
    legs = graph.route(*LOBBY, "room_305", blocked={"lift"})
    assert kinds(legs) == [
        ("drive", 0, 0, "stairs@0"),
        ("stairs", 0, 1, "stairs@1"),
        ("stairs", 1, 2, "stairs@2"),
        ("drive", 2, 2, "room_305"),
    ]
    assert [leg.connector for leg in legs] == ["", "stairs", "stairs", ""]


def test_stairs_only_when_asked_and_down_costs_more_than_up(graph):
    up = graph.route(*LOBBY, "room_205", use=("stairs",))
    assert [leg.kind for leg in up] == ["drive", "stairs", "drive"]
    down = graph.route(1, 37.2, 13.4, "lobby", use=("stairs",))
    assert down[1].kind == "stairs" and (down[1].level, down[1].to_level) == (1, 0)
    assert down[1].cost_s > up[1].cost_s


def test_a_robot_on_wheels_only_has_no_way_without_the_lift(graph):
    with pytest.raises(NoRoute):
        graph.route(*LOBBY, "room_305", blocked={"lift"}, use=("lift",))


def test_a_blocked_corridor_piece_is_passed_through_the_two_classrooms(graph):
    # floor 2: the cable lies across the corridor between B's door and F's (c13-c21)
    legs = graph.route(1, 10.0, 16.3, "room_205", blocked={"c13@1-c21@1"})
    names = [n.name for n in legs[0].nodes]
    assert len(legs) == 1 and names[-1] == "room_205"
    assert names.index("room_202") < names.index("room_203") < names.index("c27@1")
    assert "c13@1-c21@1" not in legs[0].edges
    # a place in the corridor is one straight drive when nothing is blocked
    assert [n.name for n in graph.route(1, 10.0, 16.3, "corridor_east_2")[0].nodes] == [
        "corridor_east_2"
    ]


def test_a_room_is_entered_and_left_through_the_point_before_its_door(graph):
    leg = graph.route(1, 10.0, 16.3, "room_205")[0]
    door, room = leg.nodes[-2], leg.nodes[-1]
    assert (door.name, room.name) == ("door:room_205", "room_205")
    assert (door.x, door.y) == pytest.approx((room.x, 16.5), abs=0.01)  # before the door
    assert leg.hops[-1] == "door" and set(leg.hops[:-1]) == {"drive"}
    # from the room: out through the same point, whatever comes next
    out = graph.route(1, room.x, room.y, "lift_2")[0]
    assert [n.name for n in out.nodes[:2]] == ["room_205", "door:room_205"]
    assert out.hops[1] == "door" and out.start.name == "here"
    # the stairwell's landing lies behind its door too, straight on from its junction
    up = graph.route(0, 10.0, 16.3, "room_205", use=("stairs",))[0]
    assert [n.name for n in up.nodes[-2:]] == ["c02@0", "stairs@0"] and up.hops[-1] == "door"
    assert graph.nodes["stairs@0"].x == graph.nodes["c02@0"].x
    # anywhere on that landing the chair is at the stairs: not out to the corridor and in again
    legs = graph.route(0, 1.2, 13.4, "room_205", use=("stairs",))
    assert [n.name for n in legs[0].nodes] == ["stairs@0"] and legs[1].kind == "stairs"


def test_a_blocked_dead_end_has_no_way(graph):
    # floor 4: the cable across the corridor east of H's door; nothing goes round it
    with pytest.raises(NoRoute):
        graph.route(3, 10.0, 16.3, "corridor_east_4", blocked={"c42@3-c46@3"})
    assert graph.route(3, 10.0, 16.3, "room_410", blocked={"c42@3-c46@3"})


def test_the_roof_and_the_street_are_reached(graph):
    assert kinds(graph.route(2, 37.2, 13.4, "roof"))[1] == ("lift", 2, 5, "lift@5")
    legs = graph.route(3, 37.2, 13.4, "bus_stop")
    assert kinds(legs)[1] == ("lift", 3, 0, "lift@0") and legs[-1].goal.name == "bus_stop"


def test_what_a_user_says_finds_the_place(graph):
    assert graph.find("Room 305") == "room_305"
    assert graph.find("305") == "room_305"
    assert graph.find("the roof") == "roof"
    assert graph.find("lift 3") == "lift_3"
    assert graph.find("nowhere") is None
    assert graph.find("stairs_top_3") is None  # a hazard is not a destination
    assert len(graph.places) >= 80


def test_every_place_can_be_reached_from_the_lobby(graph):
    for name in graph.places:
        assert graph.route(*LOBBY, name), name


def test_the_connectors_match_the_world(graph):
    """The lift's stop faces its door from the corridor, and the flights are where the generator
    builds them; every stop is a free cell of its level's map."""
    lift, stairs = graph.connectors["lift"], graph.connectors["stairs"]
    assert lift["stop"]["x"] == pytest.approx(sum(LIFT_DOOR) / 2)
    assert CORR[0] + 0.6 < lift["stop"]["y"] < CORR[1] - 0.6
    assert lift["stop"]["y"] + lift["door_m"] == pytest.approx(CORR[1] - 0.125, abs=0.01)
    assert lift["width_m"] == pytest.approx(LIFT_DOOR[1] - LIFT_DOOR[0])
    assert stairs["box"] == list(STAIR)
    assert stairs["width_m"] == pytest.approx(STAIR_SPINE[0] - STAIR[0])
    a, b = stairs["flights"]
    assert a["foot"] == [pytest.approx((STAIR[0] + STAIR_SPINE[0]) / 2), LANDING_Y]
    assert b["top"] == [pytest.approx((STAIR_SPINE[1] + STAIR[1]) / 2, abs=0.01), LANDING_Y]
    assert a["top"][1] == b["foot"][1] == pytest.approx(LANDING_Y - 9 * campus_world.TREAD)
    site = campus_world.build()
    for k in graph.levels:
        grid = occupancy(site, k)
        x0, _x1, _y0, y1 = campus_world.level_bounds(k)
        for name in (f"lift@{k}", f"stairs@{k}"):
            if name not in graph.nodes:
                assert name == "stairs@5"  # the roof: by the lift only
                continue
            n = graph.nodes[name]
            row, col = int((y1 - n.y) / campus_world.RES), int((n.x - x0) / campus_world.RES)
            assert grid[row, col] == 254, name


def test_the_two_floor_building_uses_the_same_graph(tmp_path):
    campus_small.write(tmp_path)
    assert (tmp_path / "campus2.sdf").read_text().count('<world name="campus2">') == 1
    assert campus_world.LEVELS == 5 and campus_world.WORLD == "campus5"  # put back
    places = yaml.safe_load((tmp_path / "maps" / "destinations.yaml").read_text())
    assert sorted(places["levels"]) == [0, 1, 2]
    g = FloorGraph.load(tmp_path / "maps")
    assert kinds(g.route(*LOBBY, "room_205")) == [
        ("drive", 0, 0, "lift@0"),
        ("lift", 0, 1, "lift@1"),
        ("drive", 1, 1, "room_205"),
    ]
    assert kinds(g.route(*LOBBY, "room_205", blocked={"lift"}))[1] == ("stairs", 0, 1, "stairs@1")
    with pytest.raises(NoRoute):  # the roof is the lift's: the stairs stop a floor below it
        g.route(*LOBBY, "roof", blocked={"lift"})
    assert "<actor" not in (tmp_path / "campus2.sdf").read_text()  # no walking people


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [2, 0, 4, 1, 3]])
def test_a_connectors_levels_in_any_order_join_the_same_storeys(order):
    """A connector's levels given in another order than ascending: the stairs still join each
    storey to the next (they were dropped), and no lift ride costs less than nothing."""
    places = yaml.safe_load((CONFIG / "destinations.yaml").read_text())
    spec = yaml.safe_load((CONFIG / "floor_graph.yaml").read_text())
    spec["connectors"]["stairs"]["levels"] = order
    spec["connectors"]["lift"]["levels"] = order + [5]
    g = FloorGraph.from_dicts(places, spec)
    edges = [e for out in g.adj.values() for e in out]
    stairs = {(e.a, e.b) for e in edges if e.kind == "stairs"}
    assert stairs == {(f"stairs@{k + d}", f"stairs@{k + 1 - d}") for k in range(4) for d in (0, 1)}
    assert all(e.cost_s > 0 for e in edges if e.kind == "lift")
    assert kinds(g.route(*LOBBY, "room_205", blocked={"lift"}))[1] == ("stairs", 0, 1, "stairs@1")


def test_a_point_of_the_users_own_in_the_stairwell_is_reached_by_the_stairs():
    graph = FloorGraph.load(CONFIG)
    graph.set_point("map_point", 2, 2.0, 13.6)  # floor 3's landing
    legs = graph.route(1, 2.0, 13.6, "map_point", use=("stairs",))  # from floor 2's landing
    assert [leg.kind for leg in legs][-2:] == ["stairs", "drive"]
    assert all(n.name != "c02@2" for n in legs[-1].nodes)  # not out into the corridor and back
    graph.set_point("map_point", 2, 30.0, 16.5)  # moved: the old one's edges are gone
    assert graph.route(2, 8.0, 16.5, "map_point")[-1].goal.x == 30.0


def test_the_road_is_crossed_on_a_zebra_straight_across_never_straight_over_elsewhere():
    graph = FloorGraph.load(CONFIG)
    graph.set_point("map_point", 0, 12.0, -16.5)  # south of the road, at the x 12 zebra
    legs = graph.route(0, 12.0, -3.0, "map_point")
    hops = [h for leg in legs for h in leg.hops]
    names = [n.name for leg in legs for n in leg.nodes]
    assert "zebra12_s@0" in names and "door" in hops  # over the zebra, straight
    graph.set_point("map_point", 0, 40.0, -16.5)  # far from a zebra: not straight over the road
    names = [n.name for leg in graph.route(0, 40.0, 1.5, "map_point") for n in leg.nodes]
    assert any(n.startswith("zebra") for n in names)
    graph.set_point("map_point", 0, 30.0, 0.0)  # the same side: straight there
    assert len(graph.route(0, 40.0, 1.5, "map_point")[0].nodes) == 1


def test_the_entrance_ramp_is_driven_straight_along_its_middle_not_by_nav2():
    # Gazebo, 9 Dec: Nav2's lidar, level at the ramp's foot, met its slope and the platform's
    # floor as a wall across it, and had no plan from the foot to the entrance
    graph = FloorGraph.load(CONFIG)
    legs = graph.route(0, 40.0, 1.5, "room_305")
    leg = legs[0]
    names = [n.name for n in leg.nodes]
    i = names.index("entrance@0")
    assert names[i - 1] == "ramp_foot@0" and leg.hops[i] == "door"
    foot, top = leg.nodes[i - 1], leg.nodes[i]
    assert foot.y == top.y == 4.5  # the ramp's middle (y 3.6 to 5.4), its open side 0.9 m off


@pytest.mark.parametrize("x, y", [(30.4, 4.5), (31.0, 4.0)])
def test_from_the_ramps_foot_the_way_up_is_over_the_ramp_never_straight_past_its_side(x, y):
    """At the ramp's foot the two nearest junctions were the foot's and the lobby's (9.5 m,
    behind the ramp's side wall and the platform's edge): the lobby's was joined straight, and
    the way to the lobby or the lift went past the ramp's side. A junction whose straight way
    from the chair goes over the ramp (its box) is not joined."""
    graph = FloorGraph.load(CONFIG)
    for goal in ("lobby", "room_305"):
        legs = graph.route(0, x, y, goal)
        names = [n.name for n in legs[0].nodes]
        assert names[:2] == ["ramp_foot@0", "entrance@0"] or names[0] == "entrance@0"
        assert "entrance@0" in names and legs[0].hops[names.index("entrance@0")] == "door"


def test_from_the_platform_or_the_ramp_itself_the_lobby_is_not_reached_down_the_ramp():
    """Review of #533: with the near junctions kept to the nearest one's side, from the
    platform 0.4 m before the ramp's top (the foot nearest) the way to the lobby went down the
    ramp to its foot and back up by the ramp hop. The foot's straight way from there goes over
    the ramp: not joined; from on the ramp, up to its top as on main."""
    graph = FloorGraph.load(CONFIG)
    names = [n.name for n in graph.route(0, 25.6, 4.5, "lobby")[0].nodes]
    assert "ramp_foot@0" not in names
    on_ramp = [n.name for n in graph.route(0, 26.5, 4.5, "lobby")[0].nodes]
    assert on_ramp[0] == "entrance@0" and "ramp_foot@0" not in on_ramp


@pytest.mark.parametrize(
    "x, y, goal, first, never",
    [
        (-10.5, 3.25, "plaza", "plaza_west@0", ("lift@0", "c02@0", "c10@0")),  # car_park_ramp
        (55.0, 8.0, "bus_stop", "zebra60_n@0", ("c46@0", "lobby@0")),  # east of the building
    ],
)
def test_outside_the_buildings_ends_the_way_stays_outside(x, y, goal, first, never):
    """Review of #533: outside the building's west and east ends the nearest junction is a
    corridor's, inside; kept to its side, the way to the plaza (from the car park's ramp) and to
    the bus stop went through the ground floor and out over the ramp. Only the ramp drops a
    junction now: the outdoor one is joined, as on main."""
    graph = FloorGraph.load(CONFIG)
    legs = graph.route(0, x, y, goal)
    names = [n.name for leg in legs for n in leg.nodes]
    assert names[0] == first and not set(never) & set(names)
    assert all(leg.level == 0 for leg in legs)


def test_over_ramp_is_the_straight_way_over_the_ramps_box():
    graph = FloorGraph.load(CONFIG)
    n = graph.nodes
    foot = Node("here", 0, 30.4, 4.5)
    assert graph.over_ramp(0, foot, n["lobby@0"])  # over its side, at x 29.6, y 4.9
    assert not graph.over_ramp(0, Node("here", 0, 25.6, 4.5), n["entrance@0"])
    assert graph.over_ramp(0, Node("here", 0, 25.6, 4.5), n["ramp_foot@0"])
    assert not graph.over_ramp(0, Node("here", 0, 27.0, 4.5), n["ramp_foot@0"])  # on it
    assert not graph.over_ramp(1, foot, n["lobby@0"])  # another level


def test_in_a_corridor_the_chair_still_joins_both_junctions_it_is_between():
    """The ordinary case: between c13 and c21 on floor 2, both are joined (the way west to room
    201 does not go east to c21 first, nor the way east to room 205 west to c13 first)."""
    graph = FloorGraph.load(CONFIG)
    west = [n.name for n in graph.route(1, 17.0, 16.5, "room_201")[0].nodes]
    assert west[0] == "c13@1" and "c21@1" not in west
    east = [n.name for n in graph.route(1, 17.0, 16.5, "room_205")[0].nodes]
    assert east[0] == "c21@1" and "c13@1" not in east


def test_the_lifts_door_time_is_the_worlds():
    graph = FloorGraph.load(CONFIG)
    assert graph.connectors["lift"]["open_s"] == campus_world.LIFT_OPEN_S >= 20.0
    assert f"<open_door_wait_duration>{campus_world.LIFT_OPEN_S:g}<" in campus_world.elevator()
