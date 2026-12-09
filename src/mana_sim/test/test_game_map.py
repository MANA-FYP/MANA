"""The game map's places, routes and hints (mana_sim.game_map): no ROS, no Gazebo."""

import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from mana_sim.floor_graph import FloorGraph, NoRoute

from mana_sim import game_map as gm

MAPS = Path(__file__).resolve().parents[1] / "config" / "campus5"
DEST = yaml.safe_load((MAPS / "destinations.yaml").read_text())
LEVELS = {int(k): v for k, v in DEST["levels"].items()}
GRAPH = FloorGraph.load(MAPS)
PLACES = gm.places(DEST["destinations"], LEVELS)


def straight(level, a, b):  # a planner with no walls: a straight line
    return [tuple(a), tuple(b)]


def nowhere(level, a, b):  # a planner that finds nothing
    return []


def by_name(name):
    return next(p for p in PLACES if p["name"] == name)


def test_places_have_labels_icons_and_floors_and_leave_the_hazards_out():
    assert by_name("room_305")["label"] == "Room 305"
    assert by_name("room_305")["sub"] == "classroom, floor 3"
    assert by_name("room_309")["sub"] == "staff room, floor 3"
    assert by_name("lift_3")["kind"] == "lift" and by_name("lift_roof")["level"] == 5
    assert by_name("stairs_2")["label"] == "Stairs" and by_name("stairs_2")["kind"] == "stairs"
    assert by_name("toilets_w_1")["label"] == "Women's toilets"
    assert by_name("crossing_x12")["label"] == "Crossing (west)"
    assert by_name("entrance_main")["label"] == "Main entrance"
    names = {p["name"] for p in PLACES}
    assert not names & {
        "cable_floor2_across",
        "east_glass_door",
        "stairs_top_2",
        "entrance_steps_top",
    }


def test_map_meta_and_pixels_round_trip():
    info = {k: {"resolution": 0.05, "origin": [-1.0, 5.0, 0.0]} for k in LEVELS}
    meta = gm.map_meta(LEVELS, info, {k: (460, 1000) for k in LEVELS})[2]
    assert meta == {"name": "floor 3", "z": 7.65, "res": 0.05, "origin": [-1.0, 5.0],
                    "w": 1000, "h": 460}  # fmt: skip
    col, row = gm.to_px(meta, 37.2, 13.4)
    assert col == pytest.approx(764.0) and row == pytest.approx(460 - 168.0)
    assert gm.from_px(meta, col, row) == pytest.approx((37.2, 13.4))


def test_simplify_keeps_the_corners_and_drops_the_staircase():
    pts = [(i * 0.1, 0.05 * (i % 2)) for i in range(101)] + [(10.0, j * 0.1) for j in range(1, 51)]
    s = gm.simplify(pts)
    assert len(s) == 3 and s[1] == pytest.approx((10.0, 0.0), abs=0.11)
    assert gm.length(s) == pytest.approx(15.0, abs=0.2)


def test_a_route_across_floors_is_drive_lift_drive_with_eta():
    route = gm.plan_route(GRAPH, straight, 0, 40.0, 1.5, "room_305", levels=LEVELS)
    assert [leg["kind"] for leg in route] == ["drive", "lift", "drive"]
    assert route[0]["pts"][0] == [40.0, 1.5] and route[0]["to"] == "the lift"
    assert route[1]["to_level"] == 2 and route[1]["to"] == "floor 3"
    assert route[2]["level"] == 2 and route[2]["to"] == "Room 305"
    assert route[2]["pts"][-1] == [37.2, 13.4]
    s = gm.nav_status(route, 0, 40.0, 1.5, math.pi)
    drive = route[0]["dist_m"] + route[2]["dist_m"]
    assert s["leg_i"] == 0 and s["dist_m"] == pytest.approx(drive, abs=0.2)
    assert s["eta_s"] == pytest.approx(drive / 0.4 + route[1]["cost_s"], abs=1)


def test_at_the_lift_the_hint_is_the_lift_and_on_arrival_floor_the_last_leg():
    route = gm.plan_route(GRAPH, straight, 0, 40.0, 1.5, "room_305", levels=LEVELS)
    stop = route[1]["pts"][0]
    s = gm.nav_status(route, 0, stop[0], stop[1] - 0.3)
    assert s["leg_i"] == 1 and s["turn"] == "lift"
    assert s["next"] == "Take the lift to floor 3"
    s = gm.nav_status(route, 2, stop[0], stop[1])
    assert s["leg_i"] == 2 and s["leg"] == "drive to Room 305"


def test_the_stairs_up_say_mana_climbs_backwards_and_down_asks_first():
    up = gm.plan_route(GRAPH, straight, 0, 6.0, 16.5, "room_305", use=("stairs",), levels=LEVELS)
    assert [leg["kind"] for leg in up] == ["drive", "stairs", "stairs", "drive"]
    assert gm.connector_words(up[1]) == "stairs up to floor 2: MANA will climb backwards"
    down = gm.plan_route(GRAPH, straight, 1, 6.0, 16.5, "room_101", use=("stairs",))
    assert "MANA will ask you first" in gm.connector_words(down[1])
    two = gm.plan_route(GRAPH, straight, 2, 6.0, 16.5, "room_101", use=("stairs",), levels=LEVELS)
    assert "ask you first" in gm.nav_status(two, 2, 2.0, 13.9)["next"]
    assert gm.nav_status(two, 1, 2.0, 13.9)["next"] == "Stairs down to floor 1"  # asked once
    # between the flights (on floor 2, which this route only climbs past): the next flight
    s = gm.nav_status(up, 1, 2.0, 13.9)
    assert s["leg_i"] == 2 and s["turn"] == "stairs_up"


def test_turn_hints_count_the_metres_to_the_bend():
    route = [{"kind": "drive", "level": 0, "to_level": 0, "pts": [[0, 0], [10, 0], [10, 10]],
              "dist_m": 20.0, "to": "Room 1"}]  # fmt: skip
    assert gm.nav_status(route, 0, 2.0, 0.0, 0.0)["next"] == "In 8 m turn left"
    assert gm.nav_status(route, 0, 9.2, 0.0, 0.0)["next"] == "Turn left now"
    assert gm.nav_status(route, 0, 10.0, 3.0, math.pi / 2)["next"] == "Room 1 in 7 m"
    assert gm.nav_status(route, 0, 2.0, 0.0, math.pi)["next"] == "Turn around"
    right = [dict(route[0], pts=[[0, 0], [10, 0], [10, -10]])]
    assert gm.nav_status(right, 0, 0.0, 0.0, 0.0)["turn"] == "right"
    assert gm.nav_status(route, 0, 10.0, 9.5, math.pi / 2)["next"] == "Arrived at Room 1"
    s = gm.nav_status(route, 0, 5.0, 2.0, 0.0)
    assert s["off_m"] == pytest.approx(2.0) and s["dist_m"] == pytest.approx(15.0)
    # a sidestep round a bin (0.5 m over 1 m) is not a turn; the corner after it is
    jog = [
        dict(route[0], pts=[[0, 0], [8, 0], [8.5, -0.5], [9.5, -0.5], [10, 0], [20, 0], [20, 10]])
    ]
    assert gm.nav_status(jog, 0, 1.0, 0.0, 0.0)["next"] == "In 19 m turn left"
    # a 0.5 m nudge onto the goal at the leg's end is not a turn either (review of #410)
    stub = [dict(route[0], pts=[[0, 0], [10, 0], [10, 0.5]])]
    assert gm.nav_status(stub, 0, 1.0, 0.0, 0.0)["next"] == "Room 1 in 10 m"


def test_a_click_on_another_floor_is_a_point_goal():
    route = gm.plan_route(GRAPH, straight, 0, 40.0, 1.5, (3, 30.0, 16.5), levels=LEVELS)
    assert [leg["kind"] for leg in route] == ["drive", "lift", "drive"]
    assert route[-1]["pts"][-1] == [30.0, 16.5] and route[-1]["to"] == "the point on floor 4"
    roof = gm.plan_route(GRAPH, straight, 2, 20.0, 16.5, (5, 24.0, 21.0), levels=LEVELS)
    assert roof[-1]["level"] == 5 and roof[-1]["pts"][-1] == [24.0, 21.0]
    with pytest.raises(NoRoute):
        gm.plan_route(GRAPH, straight, 0, 40.0, 1.5, (9, 0.0, 0.0))


def test_the_planner_path_is_used_and_simplified():
    def plan(level, a, b):
        return [(a[0] + (b[0] - a[0]) * t / 50, a[1] + (b[1] - a[1]) * t / 50) for t in range(51)]

    route = gm.plan_route(GRAPH, plan, 2, 8.0, 16.5, "corridor_east_3")
    assert len(route) == 1 and len(route[0]["pts"]) == 2 and route[0]["planned"]
    assert len(route[0]["_follow"]) == 18  # every third cell of the grid path, and its end
    assert "_follow" not in gm.public(route)[0]


def test_a_leg_the_planner_cannot_do_whole_is_planned_hop_by_hop():
    nodes = [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (9.0, 5.0)]

    def short(level, a, b):  # finds only paths up to 6 m, as plan_path's 12 m window
        if math.dist(a, b) > 6:
            return []
        return [(a[0] + (b[0] - a[0]) * t / 10, a[1] + (b[1] - a[1]) * t / 10) for t in range(11)]

    dense, follow, planned = gm.leg_path(short, 0, nodes)
    assert planned and all(n in follow for n in nodes)  # no corner dropped
    assert len(dense) == 31 and gm.length(dense) == pytest.approx(14.0)
    hop_fails = lambda level, a, b: [] if a == (5.0, 0.0) else short(level, a, b)  # noqa: E731
    dense, follow, planned = gm.leg_path(hop_fails, 0, nodes)
    assert not planned and follow[-1] == (9.0, 5.0) and (5.0, 5.0) in follow


def test_the_autopilot_does_not_drive_a_leg_with_no_planned_path():
    notes = []
    nav = gm.Navigator(GRAPH, nowhere, PLACES, LEVELS, note=notes.append)
    nav.set_goal((2, 8.0, 16.5), "room 305", auto=True)
    assert wait_for(lambda: nav.state == "driving")
    assert nav.route[0]["planned"] is False  # drawn from the graph's nodes
    assert nav.command(2, 8.0, 16.5, 0.0) == (0.0, 0.0) and not nav.auto
    assert "No planned path" in notes[-1]


def test_typed_places_resolve_to_the_chairs_floor_first():
    assert gm.resolve("room 305", PLACES, 0, GRAPH) == "room_305"
    assert gm.resolve("305", PLACES, 0, GRAPH) == "room_305"
    assert gm.resolve("Lobby", PLACES, 2) == "lobby"
    assert gm.resolve("lift", PLACES, 2) == "lift_3"
    assert gm.resolve("women's toilets", PLACES, 3) == "toilets_w_4"
    assert gm.resolve("toilets", PLACES, 1)[-1] == "2"
    assert gm.resolve("nowhere at all", PLACES, 0) is None
    assert gm.resolve("  ", PLACES, 0) is None


def test_page_messages_in_both_forms():
    pm = gm.page_message
    assert pm({"t": "goto", "goto": {"place": "room_305"}}) == (
        "goto",
        {"place": "room_305", "auto": False},
    )
    assert pm({"goto": {"level": 2, "x": 1, "y": 2.5}}) == (
        "goto",
        {"level": 2, "x": 1.0, "y": 2.5, "auto": False},
    )
    assert pm({"goto": "cancel"}) == ("goto", "cancel")
    assert pm({"t": "goto", "name": "room 305"}) == ("goto", {"place": "room 305", "auto": True})
    assert pm({"t": "auto", "auto": True}) == ("auto", True)
    assert pm({"answer": "yes"}) == ("answer", "yes")
    for bad in ({"t": "keys"}, {"goto": {"level": 1, "x": "nan", "y": 0}}, {"auto": "yes"},
                {"answer": "maybe"}, {"goto": {"x": 1}}, {}):  # fmt: skip
        assert pm(bad) is None


def test_free_near_snaps_a_click_off_a_wall():
    grid = np.zeros((100, 100), bool)
    grid[:, 50:60] = True  # a thick wall, x 2.5 to 3.0 m
    info = {"resolution": 0.05, "origin": [0.0, 0.0]}
    assert gm.free_near(grid, info, 1.0, 2.0) == pytest.approx((1.025, 2.025), abs=0.03)
    at = gm.free_near(grid, info, 2.6, 2.0)
    assert at is not None and (at[0] < 2.5 or at[0] > 3.0)
    full = np.ones((100, 100), bool)
    assert gm.free_near(full, info, 1.0, 1.0) is None


def wait_for(cond, s=5.0):
    t = time.time()
    while time.time() - t < s:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_navigator_plans_drives_and_arrives():
    notes = []
    nav = gm.Navigator(GRAPH, straight, PLACES, LEVELS, note=notes.append)
    assert nav.set_goal((2, 8.0, 16.5), "room 305", auto=True) == ""
    assert wait_for(lambda: nav.state == "driving")
    s = nav.update(2, 8.0, 16.5, 0.0)
    assert s["goal"] == "Room 305" and s["auto"] and s["dist_m"] > 25
    v, w = nav.command(2, 8.0, 16.5, 0.0)
    assert v > 0.3 and abs(w) < 0.3
    nav.set_auto(False, "Manual driving")
    assert nav.command(2, 8.0, 16.5, 0.0) is None and nav.route  # the keys keep the route
    s = nav.update(2, 37.2, 13.0, -math.pi / 2)
    assert s["state"] == "arrived" and not nav.auto
    assert any("Arrived" in n for n in notes)
    assert nav.cancel() and nav.update(2, 0, 0, 0)["goal"] is None


def test_navigator_waits_at_the_lift_and_says_why_it_failed():
    nav = gm.Navigator(GRAPH, straight, PLACES, LEVELS)
    nav.set_goal((0, 40.0, 1.5), "room 305", auto=True)
    assert wait_for(lambda: nav.state == "driving")
    stop = nav.route[1]["pts"][0]
    assert nav.command(0, stop[0], stop[1], 0.0) == (0.0, 0.0)
    assert nav.update(0, stop[0], stop[1], 0.0)["state"] == "lift"
    notes = []
    nav = gm.Navigator(GRAPH, straight, PLACES, LEVELS, note=notes.append)
    assert nav.set_goal((0, 0, 0), "the moon") == "No place called 'the moon'"
    nav.set_goal((0, 40.0, 1.5), (9, 1.0, 1.0))
    assert nav.set_goal((0, 40.0, 1.5), (9, 1.0, 1.0)) == "No such floor"


def test_navigator_plans_again_once_the_chair_strays():
    calls = []

    def plan(level, a, b):
        calls.append(a)
        return []

    nav = gm.Navigator(GRAPH, plan, PLACES, LEVELS)
    nav.set_goal((2, 8.0, 16.5), "corridor_east_3")
    assert wait_for(lambda: nav.state == "driving")
    nav.planned_at -= gm.REPLAN_S + 1
    nav.update(2, 20.0, 12.0, 0.0)  # 4.5 m off the corridor
    assert wait_for(lambda: (20.0, 12.0) in calls)  # the way from where the chair is


def test_the_planner_process_runs_plan_path():
    grid = np.zeros((200, 200), bool)
    grid[50:200, 100:104] = True  # a wall with a gap at the top
    p = gm.Planner({0: grid}, {0: {"resolution": 0.05, "origin": [0.0, 0.0]}})
    try:
        pts = p(0, (2.0, 1.0), (8.0, 1.0))
    finally:
        p.pool.shutdown()
    assert pts and max(y for _, y in pts) > 7.4  # round the wall's end


def crosses(grid, info, a, b) -> bool:
    """The segment a-b passes over an occupied cell of the map (sampled every 2 cm)."""
    res, (ox, oy) = info["resolution"], info["origin"]
    n = max(1, int(math.dist(a, b) / 0.02))
    for t in range(n + 1):
        x, y = a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n
        if grid[grid.shape[0] - 1 - int((y - oy) / res), int((x - ox) / res)]:
            return True
    return False


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs OpenCV")
def test_the_plaza_to_room_105_keeps_off_the_walls_drawn_and_driven():
    # review of #410: plan_path's 12 m window found no path for the whole leg, the route fell
    # back to the graph's nodes and the autopilot drove through the building
    import cv2

    info = yaml.safe_load((MAPS / "level0.yaml").read_text())
    grid = cv2.imread(str(MAPS / info["image"]), cv2.IMREAD_GRAYSCALE) < 128
    ginfo = {"resolution": info["resolution"], "origin": info["origin"][:2]}

    def plan(level, a, b):
        return gm.plan_on(grid, ginfo, a, b)

    route = gm.plan_route(GRAPH, plan, 0, 40.0, 1.5, "room_105", levels=LEVELS)
    assert [leg["kind"] for leg in route] == ["drive"] and route[0]["planned"]
    drawn, followed = route[0]["pts"], route[0]["_follow"]
    assert not [s for s in zip(drawn, drawn[1:], strict=False) if crosses(grid, ginfo, *s)]
    assert not [s for s in zip(followed, followed[1:], strict=False) if crosses(grid, ginfo, *s)]


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs OpenCV")
def test_the_plaza_to_room_305_on_the_real_maps():
    import cv2

    from mana_sim import game as g

    grids, ginfo = {}, {}
    for k in (0, 2):
        info = yaml.safe_load((MAPS / f"level{k}.yaml").read_text())
        grids[k] = cv2.imread(str(MAPS / info["image"]), cv2.IMREAD_GRAYSCALE) < 128
        ginfo[k] = {"resolution": info["resolution"], "origin": info["origin"][:2]}

    def plan(level, a, b):
        return g.plan_path(grids[level], ginfo[level], a, b)

    route = gm.plan_route(GRAPH, plan, 0, 40.0, 1.5, "room_305", levels=LEVELS)
    first, last = route[0], route[2]
    # the plaza to the lift goes up the entrance ramp and through the lobby: longer than straight
    assert 40 < first["dist_m"] < 70 and len(first["pts"]) < 40
    assert 25 < last["dist_m"] < 40
    s = gm.nav_status(route, 2, 10.0, 16.1, 0.0)
    assert s["leg_i"] == 2 and ("turn right" in s["next"] or "Room 305" in s["next"])


def test_the_page_may_ask_for_the_stairs_and_mana_climbs_them():
    m = {"t": "goto", "goto": {"place": "room_305", "via": "stairs"}}
    assert gm.page_message(m) == ("goto", {"place": "room_305", "auto": False, "via": "stairs"})
    assert "via" not in gm.page_message({"goto": {"place": "lobby", "via": "rope"}})[1]
    nav = gm.Navigator(GRAPH, straight, PLACES, LEVELS)
    nav.set_goal((0, 6.0, 16.5), "room_305", via="stairs")
    assert wait_for(lambda: nav.state == "driving")
    assert [leg["kind"] for leg in nav.route] == ["drive", "stairs", "stairs", "drive"]
    s = nav.update(0, 2.0, 13.9, -math.pi / 2)
    assert s["state"] == "stairs" and s["via"] == "stairs"
    assert s["next"] == "Stairs up to floor 2: MANA will climb backwards"


def test_go_tos_plan_and_state_become_the_maps():
    from types import SimpleNamespace as NS

    legs = GRAPH.route(0, 40.0, 1.5, "room_305")
    go = NS(state="running", goal="room_305", legs=legs, text="")
    view = gm.GoToView(straight, PLACES, LEVELS)
    n = view.update(go, 0, 40.0, 1.5, math.pi)
    assert n["goal"] == "Room 305" and n["state"] == "driving" and n["auto"]
    assert [leg["kind"] for leg in view.state_fields()["route"]] == ["drive", "lift", "drive"]
    first = view.route
    stop = first[1]["pts"][0]
    assert view.update(go, 0, stop[0], stop[1], 0.0)["state"] == "lift"
    assert view.route is first  # the same legs: not planned again
    go.state, go.text = "asking", "The stairs go down. Shall I take them?"
    n = view.update(go, 1, 2.0, 13.9, 0.0)
    assert n["state"] == "asking" and n["question"].startswith("The stairs")
    go.state = "arrived"
    assert view.update(go, 2, 37.2, 13.4, 0.0)["next"] == "Arrived at Room 305"
    go.state = "cancelled"
    assert view.update(go, 2, 37.2, 13.4, 0.0)["goal"] is None and view.route == []
