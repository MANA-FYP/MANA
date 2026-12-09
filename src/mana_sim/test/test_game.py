"""The browser game's rules (mana_sim.game): no ROS, no Gazebo."""

import math

import numpy as np
import pytest

from mana_sim import game as g


def test_keys_give_bounded_speeds():
    assert g.drive_command(1, 0) == (g.WALK_MPS, 0.0)
    assert g.drive_command(1, 0, fast=True) == (g.FAST_MPS, 0.0)
    assert g.drive_command(-1, 1) == (-g.REVERSE_MPS, g.TURN_RPS)
    assert g.drive_command(5, -5) == (g.WALK_MPS, -g.TURN_RPS)
    assert g.drive_command(float("nan"), float("inf")) == (0.0, 0.0)


def test_mana_on_sends_the_gate_output_and_off_the_driver():
    driver, gate = (0.6, 0.2), (0.0, 0.2)
    assert g.chair_command(True, driver, gate) == gate
    assert g.chair_command(True, driver, None) == (0.0, 0.0)  # the gate silent: stand still
    assert g.chair_command(False, driver, gate) == driver


@pytest.mark.parametrize(
    "request_, state, pct",
    [
        (None, "WAIT", 0),
        ((True, 0.0, "Person ahead", 0), "STOP", 0),
        ((False, 0.3, "Narrow passage", 0), "SLOW", 30),
        ((False, 1.0, "Level ground", 0), "GO", 100),
        ((False, 1.0, "Stairs up", 1), "STOP", 0),  # tracks asked for: the gate holds
    ],
)
def test_the_hud_reads_the_drive_request(request_, state, pct):
    d = g.decision(request_)
    assert (d.state, d.percent) == (state, pct)


def test_posture_changes_only_where_mana_allows():
    level = (False, 1.0, "Level ground", 0)
    assert g.mode_allowed("drive", 0.8, 0.3, None) == (True, "")
    assert g.mode_allowed("stand", 0.5, 0.0, level) == (False, "stop first")
    assert g.mode_allowed("recline", 0.0, math.radians(8), level) == (False, "not on a slope")
    assert g.mode_allowed("stand", 0.0, 0.0, level)[0]
    assert g.mode_allowed("stair", 0.0, 0.0, level) == (False, "no stairs or step in front")
    assert g.mode_allowed("stair", 0.0, 0.0, (True, 0.0, "Drop ahead, stop", 0))[0]
    assert g.mode_allowed("stair", 0.0, 0.0, (False, 0.3, "Stairs up", 1))[0]
    assert not g.mode_allowed("fly", 0.0, 0.0, level)[0]
    for want in ("stand", "recline", "stair"):  # no drive request: MANA is not there
        assert g.mode_allowed(want, 0.0, 0.0, None) == (False, "MANA is not answering")


def test_a_speed_or_slope_not_known_allows_no_posture_change():
    """#516: `abs(x) > limit` is False for NaN, so a speed or pitch that was not known passed as
    a standstill on level ground: stand, recline and stair mode allowed."""
    level = (False, 1.0, "Level ground", 0)
    stairs = (True, 0.0, "Step ahead, stopping", 0)
    for bad in (math.nan, math.inf):
        assert g.mode_allowed("stand", bad, 0.0, level) == (False, "stop first")
        assert g.mode_allowed("stair", bad, 0.0, stairs) == (False, "stop first")
        assert g.mode_allowed("recline", 0.0, bad, level) == (False, "not on a slope")
        assert g.mode_allowed("stand", 0.0, bad, level) == (False, "not on a slope")
    assert g.mode_allowed("drive", math.nan, math.nan, level) == (True, "")


def test_a_speed_limit_that_is_not_a_number_is_not_go():
    """#516: min(1.0, nan) is 1.0: a NaN speed limit from MANA showed GO 100 % "clear"."""
    d = g.decision((False, math.nan, "", 0))
    assert (d.state, d.percent) == ("STOP", 0)
    assert g.decision((True, math.nan, "Person ahead", 0)).why == "Person ahead"


def test_the_chase_camera_sits_behind_and_above_looking_at_the_chair():
    o = g.Orbit(yaw=0.0, pitch=0.5, dist=4.0)
    x, y, z, pitch, yaw = g.chase_pose(10.0, 5.0, 0.0, math.pi / 2, o)
    assert x == pytest.approx(10.0) and y == pytest.approx(5.0 - 4.0 * math.cos(0.5))
    assert z == pytest.approx(g.TARGET_UP + 4.0 * math.sin(0.5))
    assert (pitch, yaw) == (pytest.approx(0.5), math.pi / 2)
    # a wall 0.8 m behind and a ceiling 2 m up: it goes up and looks down more steeply
    x, y, z, pitch, _ = g.chase_pose(0.0, 0.0, 0.0, 0.0, o, back_max=0.8, up_max=2.0)
    assert x == pytest.approx(-0.8) and z - g.TARGET_UP <= 2.0
    assert math.hypot(0.8, z - g.TARGET_UP) >= g.MIN_VIEW_M - 1e-9 and pitch > 0.5
    o.pitch, o.dist = 3.0, 100.0
    assert o.clamp().pitch == g.ORBIT_PITCH[1] and o.dist == g.ORBIT_DIST[1]
    o.pitch, o.dist = -1.0, 0.1
    assert o.clamp().pitch == g.ORBIT_PITCH[0] and o.dist == g.ORBIT_DIST[0]


def test_the_default_chase_view_is_further_out_than_the_chair():
    o = g.Orbit()
    assert o.dist >= 6.0 and g.ORBIT_DIST[0] <= o.dist <= g.ORBIT_DIST[1]
    assert g.ORBIT_PITCH[0] <= o.pitch <= g.ORBIT_PITCH[1]


def test_the_top_view_looks_straight_down_and_under_a_ceiling_keeps_its_angle():
    top = g.TOP_ORBIT
    _, _, z, pitch, _ = g.chase_pose(0.0, 0.0, 0.0, 0.0, top)
    assert pitch > 1.4 and z > 10.0  # outdoors: high over the chair
    x, _, z, pitch, _ = g.chase_pose(0.0, 0.0, 0.0, 0.0, top, up_max=2.0)
    assert z - g.TARGET_UP == pytest.approx(2.0) and pitch == pytest.approx(top.pitch)
    assert abs(x) < 0.2  # straight over the chair, not off to one side


def test_view_names_and_which_cameras_the_page_gets():
    assert g.view_of("rear") == "rear"
    for bad in ("sky", None, 3, ["front"]):
        assert g.view_of(bad) is None
    assert g.facing("front", backwards=True) == "front"
    assert g.facing("rear", backwards=False) == "rear"
    for v in ("chase", "depth", "top"):  # the way the chair goes
        assert g.facing(v, False) == "front" and g.facing(v, True) == "rear"


def test_the_top_view_keeps_the_chase_orbit_aside():
    mine = g.Orbit(1.0, 0.3, 9.0)
    o, saved = g.orbit_after_view(mine, None, "chase", "top")
    assert (o.pitch, o.dist) == (g.TOP_ORBIT.pitch, g.TOP_ORBIT.dist) and saved is mine
    assert o is not g.TOP_ORBIT  # dragging in the top view does not change the preset
    o2, saved2 = g.orbit_after_view(o, saved, "top", "front")
    assert o2 is mine and saved2 is None
    assert g.orbit_after_view(mine, None, "chase", "depth") == (mine, None)
    o3, _ = g.orbit_after_view(o, None, "top", "chase")  # nothing kept: the default
    assert o3 == g.Orbit()


ASK_DOWN = "Stairs down ahead. Say yes to go down on tracks"  # mana_core.decision.ASK_DOWN


@pytest.mark.parametrize(
    ("flight", "reason", "ask", "seq", "i", "title"),
    [
        ("drive", "Stairs ahead. Turn the chair round to climb them backwards", None, "up", 0,
         "Stairs detected"),
        ("drive", "Curb ahead, changing to tracks", None, "up", 0, "Curb detected"),
        ("turn", "", None, "up", 1, "Turning round"),
        ("back", "", None, "up", 2, "Backing to the step"),
        ("deploy", "", None, "up", 3, "Changing to tracks"),
        ("climb", "", None, "up", 4, "Climbing up"),
        ("top", "", None, "up", 5, "At the top"),
        ("face", "", None, "up", 6, "On wheels again"),
        ("drive", ASK_DOWN, ASK_DOWN, "down", 0, "Stairs down ahead: say yes"),
        ("drive", "Going down the stairs on tracks", None, "down", 1, "Lining up"),
        ("approach", "Going down the stairs on tracks", None, "down", 1, "Lining up"),
        ("deploy down", "", None, "down", 2, "Tracks down"),
        ("descend", "", None, "down", 3, "Going down"),
        ("foot", "", None, "down", 4, "At the foot"),
        ("manual tracks", "Manual mode", None, "tracks", -1, "On its tracks"),
    ],
)  # fmt: skip
def test_the_stairs_banner_from_the_flight_phase_and_mana(flight, reason, ask, seq, i, title):
    s = g.stage_of(flight, reason, ask)
    assert (s.seq, s.index, s.title) == (seq, i, title)
    steps = {"up": g.UP_STAGES, "down": g.DOWN_STAGES}.get(seq, ())
    assert s.as_dict()["steps"] == list(steps)


def test_no_banner_on_plain_driving_and_mana_s_words_for_a_phase_it_does_not_know():
    assert g.stage_of("drive", "clear", None) is None
    assert g.stage_of("drive", "Person ahead, stopping", None) is None
    s = g.stage_of("hop", "Step ahead, stopping", None)
    assert (s.seq, s.title, s.line) == ("mana", "Step ahead, stopping", "SAHARA: hop")


def test_the_banner_counts_the_steps_and_says_when_a_climb_is_done():
    b = g.StageBanner()
    go = (False, 1.0, "", 0)
    assert b.update("deploy", go, None, 4.05, 0.0)["title"] == "Changing to tracks"
    assert b.update("climb", go, None, 4.05, 1.0)["title"] == "Climbing up · step 1"
    assert b.update("climb", go, None, 4.05 + 3 * 0.18, 9.0)["title"] == "Climbing up · step 3"
    assert b.update("climb", go, None, 4.05 + 2.1, 19.0)["title"] == "Climbing up · step 10"
    assert b.update("top", go, None, 5.9, 20.0)["i"] == 5
    assert b.update("face", go, None, 5.9, 22.0)["title"] == "On wheels again"
    done = b.update("drive", go, None, 5.9, 25.0)
    assert (done["seq"], done["i"], done["tone"]) == ("up", 6, "done")
    assert b.update("drive", go, None, 5.9, 25.0 + g.DONE_S + 0.1) is None
    # going down: the steps counted from the top
    b.update("descend", go, None, 4.05, 40.0)
    assert b.update("descend", go, None, 4.05 - 0.36, 45.0)["title"] == "Going down · step 2"
    b.update("foot", go, None, 2.25, 60.0)
    assert b.update("drive", go, None, 2.25, 61.0)["seq"] == "down"


def test_the_banner_is_only_for_the_stairs():
    b = g.StageBanner()
    stop = (True, 0.0, "Person ahead, stopping", 0)
    assert b.update("drive", stop, None, 0.0, 1.0) is None  # the status pill says STOP
    assert b.update("drive", None, None, 0.0, 2.0) is None  # MANA not answering


def test_the_camera_comes_in_front_of_a_wall():
    grid = np.zeros((100, 100), bool)  # 5 cm cells, origin (0, 0); rows run from the north
    grid[:, 20] = True  # a wall along x = 1.0 m
    info = {"resolution": 0.05, "origin": (0.0, 0.0)}
    d = g.clear_dist(grid, info, 3.0, 2.5, 0.0, 4.0)  # chair at x 3 facing east, camera behind
    assert d == pytest.approx(1.7, abs=0.06)  # 2 m to the wall, less 0.3
    assert g.clear_dist(grid, info, 3.0, 2.5, math.pi, 1.5) == 1.5  # open behind


def test_contacts_and_the_path_ahead():
    fp = g.Footprint(front=0.3, rear=0.8, half_width=0.4)
    pose = (0.0, 0.0, 0.0)
    assert g.touches(pose, fp, 0.5, 0.0, 0.25)  # 0.2 m from the front
    assert not g.touches(pose, fp, 0.6, 0.0, 0.25)
    assert g.touches(pose, fp, -0.9, 0.0, 0.25)  # behind
    assert not g.touches(pose, fp, 0.0, 0.7, 0.25)
    assert g.in_path(pose, 2.0, 0.3) and not g.in_path(pose, -1.0, 0.0)
    assert not g.in_path(pose, 2.0, 1.5)


def test_counters():
    c = g.Counters()
    me, person = (0.0, 0.0, 0.0), {"p0": (3.0, 0.0)}
    c.update(False, False, me, person, {})
    c.update(True, False, me, person, {})  # MANA stops for a person
    c.update(True, False, me, person, {})
    c.update(False, False, (3.2, -1.0, 0.0), person, {})  # gone round them: avoided
    assert c.as_dict() == {"stops": 1, "people_avoided": 1, "people_hit": 0, "things_hit": 0}
    c.update(True, False, me, {}, {})
    c.update(False, False, me, {}, {"p1": "person"})  # driven into anyway (MANA off)
    c.update(False, False, me, {}, {"p1": "person"})  # still touching: counted once
    c.update(False, False, me, {}, {"b1": "box"})
    c.update(False, False, me, {}, {"w1": "walked into"})
    c.update(False, False, me, {}, {})
    assert c.as_dict() == {"stops": 2, "people_avoided": 1, "people_hit": 1, "things_hit": 1}


def test_a_person_counts_as_avoided_only_once_the_chair_has_passed_them():
    c = g.Counters()
    person = {"p": (3.0, 0.0)}
    c.update(True, False, (0.5, 0.0, 0.0), person, {})  # MANA stops 2.5 m short
    c.update(False, False, (0.5, 0.0, -0.6), person, {})  # turned right: GO, out of the path
    c.update(False, False, (2.0, -1.0, -0.6), person, {})  # going round, still short of them
    assert c.people_avoided == 0
    c.update(False, False, (3.1, -1.0, 0.0), person, {})  # level with them and beyond
    c.update(False, False, (4.0, -1.0, 0.0), person, {})
    assert c.people_avoided == 1


def test_turning_away_on_the_spot_is_not_passing_a_person():
    c = g.Counters()
    person = {"p": (2.0, 0.0)}
    c.update(True, False, (0.0, 0.0, 0.0), person, {})
    c.update(False, False, (0.0, 0.0, math.pi), person, {})  # turned round: they are behind
    c.update(False, False, (-3.0, 0.0, math.pi), person, {})  # and driven away
    assert c.people_avoided == 0


def test_a_person_stopped_for_and_then_hit_is_not_avoided():
    c = g.Counters()
    person = {"p": (1.0, 0.0)}
    c.update(True, False, (0.0, 0.0, 0.0), person, {})
    c.update(False, False, (0.3, 0.0, 0.0), person, {"p": "person"})
    c.update(False, False, (1.5, 0.0, 0.0), person, {})
    assert (c.people_hit, c.people_avoided) == (1, 0)


def test_a_person_walking_round_a_chair_that_never_moved_is_not_avoided():
    c = g.Counters()  # review #396, 1: the chair stands, the person walks round behind it
    c.update(True, False, (0.0, 0.0, 0.0), {"p": (2.0, 0.0)}, {})
    c.update(False, False, (0.0, 0.0, 0.0), {"p": (-1.0, 1.5)}, {})
    assert c.people_avoided == 0
    c.update(False, False, (0.5, 0.0, 0.0), {"p": (-1.0, 1.5)}, {})  # moved, but not to x 2
    assert c.people_avoided == 0


def test_anyone_touched_is_never_avoided():
    c = g.Counters()  # review #396, 2: touch, back off, stop again, drive past
    p = {"p": (1.0, 0.0)}
    c.update(True, False, (0.0, 0.0, 0.0), p, {})
    c.update(False, False, (0.3, 0.0, 0.0), p, {"p": "person"})
    c.update(False, False, (-0.5, 0.0, 0.0), p, {})
    c.update(True, False, (-0.5, 0.0, 0.0), p, {})
    c.update(False, False, (1.5, -1.0, 0.0), p, {})
    assert (c.people_hit, c.people_avoided) == (1, 0)
    c = g.Counters()  # a walker who walked into the standing chair, then the chair drives on
    w = {"w": (0.6, 0.0)}
    c.update(True, False, (0.0, 0.0, 0.0), {"w": (1.0, 0.0)}, {})
    c.update(True, False, (0.0, 0.0, 0.0), w, {"w": "walked into"})
    c.update(False, False, (0.0, 0.0, 0.0), w, {})
    c.update(False, False, (1.5, -1.0, 0.0), w, {})
    assert (c.people_hit, c.people_avoided) == (0, 0)


def test_a_stop_already_going_on_when_counting_starts_is_not_counted():
    c = g.Counters()  # a new drive while MANA still holds the chair for something in the set-up
    c.update(True, False, (0.0, 0.0, 0.0), {}, {})
    assert c.stops == 0
    c.update(False, False, (0.0, 0.0, 0.0), {}, {})
    c.update(True, False, (0.0, 0.0, 0.0), {}, {})
    assert c.stops == 1


def test_the_drive_line_says_what_the_player_asks_and_what_mana_lets_through():
    assert g.drive_line((0.6, 0.0), (0.0, 0.0), True) == (
        "You: forward 0.60 m/s · MANA lets: 0.00 m/s",
        True,
    )
    assert g.drive_line((0.6, 0.8), (0.3, 0.8), True) == (
        "You: forward 0.60 m/s, turn left · MANA lets: forward 0.30 m/s, turn left",
        True,
    )
    assert g.drive_line((0.6, 0.0), (0.6, 0.0), True)[1] is False
    assert g.drive_line((0.0, 0.0), (0.0, 0.0), True) == (
        "You: stand still · MANA lets: 0.00 m/s",
        False,
    )
    assert g.drive_line((-0.3, -0.8), (0.0, -0.8), True) == (
        "You: back 0.30 m/s, turn right · MANA lets: 0.00 m/s, turn right",
        True,
    )
    assert g.drive_line((0.6, 0.0), (0.6, 0.0), False) == (
        "You: forward 0.60 m/s · MANA off: it all goes to the chair",
        False,
    )


def test_a_turn_mana_holds_back_counts_as_holding():
    # review #396, 4: only a turn asked for, MANA lets none of it through
    assert g.drive_line((0.0, 0.8), (0.0, 0.0), True) == (
        "You: 0.00 m/s, turn left \u00b7 MANA lets: 0.00 m/s",
        True,
    )
    assert g.drive_line((0.0, 0.8), (0.0, 0.8), True)[1] is False


def test_keys_and_the_chair_mode_in_plain_words():
    assert g.key_letters(1.0, 0.0, False) == "W"
    assert g.key_letters(-1.0, -1.0, True) == "S+D+Shift"
    assert g.key_letters(0.0, 1.0, False) == "A" and g.key_letters(0.0, 0.0, False) == ""
    # sahara_controller's status: the mode, then the seat joystick's tilt (not the drive command)
    assert g.chair_mode_text("DRIVE  forward=+0.0 side=+0.0") == "on wheels"
    assert g.chair_mode_text("STAIR  forward=+0.0 side=+0.0") == "on its tracks (stair mode)"
    assert g.chair_mode_text("") == ""


def test_levels_missions_and_names():
    levels = {0: {"z": 0.45}, 1: {"z": 4.05}, 2: {"z": 7.65}}
    assert g.level_of(0.15, levels) == 0 and g.level_of(4.1, levels) == 1
    assert g.level_of(3.8, levels) == 1  # on the last steps up
    m = g.MISSIONS["room305"]
    assert g.mission_done(m, 2, 37.0, 13.6) and not g.mission_done(m, 1, 37.0, 13.6)
    assert all(m.start in g.STARTS for m in g.MISSIONS.values())
    st = g.MISSIONS["stairs"]  # down to floor 1's landing: SAHARA goes down after the yes
    assert not g.mission_done(st, 1, 2.0, 13.6) and g.mission_done(st, 0, 2.0, 13.6)
    held = g.Mission("Stop at the top", "stairwell", (1, 3.04, 13.3), 1.2, "", ("stairs", "drop"))
    assert not g.mission_done(held, 1, 3.0, 13.6)  # at the top, but not stopped there
    assert not g.mission_done(held, 1, 3.0, 13.6, "Drop ahead, stopping")  # not driving on
    assert g.mission_done(held, 1, 3.0, 13.6, "Stairs down ahead, stopping", pushing=True)
    names = {"room_305": 1, "room_306": 1, "lobby": 1, "lift_3": 1}
    assert g.destination_key("Room 305", names) == "room_305"
    assert g.destination_key("305", names) == "room_305"
    assert g.destination_key("lob", names) == "lobby"
    assert g.destination_key("room 30", names) is None  # two rooms start so
    assert g.destination_key("lift-3", names) == "lift_3"


def test_a_path_round_a_wall_and_following_it():
    occ = np.zeros((40, 40), bool)
    occ[0:30, 20] = True  # a wall with a gap at the bottom (rows 30 to 39)
    blocked = g.blocked_grid(occ, 1)
    assert blocked[10, 19] and blocked[10, 21] and not blocked[35, 20]
    path = g.astar(blocked, (5, 5), (5, 35))
    assert path and path[0] == (5, 5) and path[-1] == (5, 35)
    assert max(r for r, _ in path) >= 31  # through the gap
    assert all(not blocked[c] for c in path)
    assert g.astar(blocked, (5, 5), (10, 20)) is None  # in the wall
    pts = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    v, w, rest = g.pursue(pts, (0.0, 0.0, 0.0))
    assert v > 0 and w == pytest.approx(0.0) and rest
    v, w, _ = g.pursue(pts, (0.0, 0.0, math.pi / 2))  # facing away: turn on the spot
    assert v == 0.0 and w < 0
    assert g.pursue([(0.1, 0.0)], (0.0, 0.0, 0.0))[2] == []  # arrived


def test_the_access_key():
    assert g.key_ok("abc", given="abc")
    assert g.key_ok("abc", cookie="abc")
    assert not g.key_ok("abc", given="abd", cookie="")
    assert not g.key_ok(None, given="", cookie="")
    assert not g.key_ok("", given="", cookie="")
    assert not g.key_ok("abc", given="äbc") and not g.key_ok("abc", cookie="\udcff")
    assert g.key_ok("kéy", given="kéy")


def test_numbers_from_the_page():
    assert g.finite(1.5) == 1.5 and g.finite("2") == 2.0
    for bad in (float("nan"), float("inf"), "x", None, [1]):
        assert g.finite(bad, -1.0) == -1.0


def test_a_path_through_a_door_on_a_map():
    occ = np.zeros((100, 200), bool)  # 5 cm cells: 10 m x 5 m, origin (0, 0)
    occ[:, 100] = True  # a wall along x = 5 m
    occ[45:63, 100] = False  # a 0.9 m door, y 1.85 to 2.75 m
    info = {"resolution": 0.05, "origin": (0.0, 0.0)}
    pts = g.plan_path(occ, info, (2.0, 4.0), (8.0, 4.0))
    assert pts and math.dist(pts[0], (2.0, 4.0)) < 0.2 and math.dist(pts[-1], (8.0, 4.0)) < 0.2
    through = [y for x, y in pts if abs(x - 5.0) < 0.06]
    assert through and all(1.85 + 0.2 <= y <= 2.75 - 0.2 for y in through)
    occ[45:63, 100] = True  # the door shut
    assert g.plan_path(occ, info, (2.0, 4.0), (8.0, 4.0)) == []


def test_a_person_counts_as_hit_only_when_the_chair_moves_towards_them():
    pose = (0.0, 0.0, 0.0)  # facing +x
    assert g.contact_kind(pose, 0.6, 0.9, 0.2) == "person"  # driving into them
    assert g.contact_kind(pose, 0.0, 0.9, 0.2) == "walked into"  # standing still
    assert g.contact_kind(pose, 0.3, -0.9, 0.1) == "walked into"  # came up from behind
    assert g.contact_kind(pose, -0.3, -0.9, 0.1) == "person"  # reversing into them


WELL, SPLIT, Z0, STOREY = (0.3, 3.925, 6.3, 14.925), 2.11, 0.45, 3.6  # campus_world's stairwell


def test_the_stairwell_camera_looks_along_the_flight_from_over_the_mid_landing():
    # floor 2's landing, at the foot of the flight up (the stairs_up start point)
    x, y, z, pitch, yaw = g.stairwell_pose(1.2, 13.9, 4.05, WELL, SPLIT, Z0, STOREY)
    assert (x, y) == (pytest.approx((0.3 + SPLIT) / 2), pytest.approx(6.8))
    assert z == pytest.approx(4.05 + 1.8 + g.STAIRWELL_UP_M)  # over this flight's mid landing
    assert yaw == pytest.approx(math.pi / 2, abs=0.1) and pitch > 0.2  # north, looking down
    # half way up the same flight: the same place
    assert g.stairwell_pose(1.2, 11.0, 4.95, WELL, SPLIT, Z0, STOREY)[:3] == (x, y, z)
    # the flight on from the mid landing (east half) to floor 3: the same mid landing
    e = g.stairwell_pose(3.0, 11.0, 4.05 + 2.7, WELL, SPLIT, Z0, STOREY)
    assert e[0] > SPLIT and e[2] == pytest.approx(z)
    # at the top of floor 3's landing, east: going down that flight, the same mid landing
    assert g.stairwell_pose(3.0, 14.1, 4.05 + 3.6, WELL, SPLIT, Z0, STOREY)[2] == pytest.approx(z)
    # on the mid landing: from the north end, over the west flight, under the landing above
    x, y, z, pitch, yaw = g.stairwell_pose(1.2, 8.0, 5.85, WELL, SPLIT, Z0, STOREY)
    assert x < SPLIT and y == pytest.approx(14.425) and z == pytest.approx(5.85 + 1.3)
    assert z < 4.05 + STOREY - 0.2 and yaw == pytest.approx(-math.pi / 2, abs=0.1)
    # outside the well: the chase camera
    assert g.stairwell_pose(20.0, 16.5, 4.05, WELL, SPLIT, Z0, STOREY) is None


def test_the_headline_is_red_stop_only_for_a_chair_mana_holds_still():
    stop = g.decision((True, 0.0, "Curb behind, changing to tracks", 1))
    # climbing: the core's stop, the gate moving the chair back up the flight at 0.15 m/s
    h = g.headline(stop, "climb", (-0.15, 0.0), holds=True)
    assert (h["text"], h["tone"]) == ("CLIMBING", "SLOW") and "holding" not in h["hold"]
    assert g.headline(stop, "descend", (0.12, 0.0), True)["text"] == "GOING DOWN"
    assert g.headline(stop, "turn", (0.0, 0.4), True)["tone"] == "SLOW"  # turning round
    # on a flight and not moving: STOP, held
    h = g.headline(stop, "climb", (0.0, 0.0), holds=True)
    assert (h["text"], h["tone"], h["hold"]) == ("STOP", "STOP", "MANA is holding the chair")
    # a person ahead or a kerb on level ground: red STOP, as before
    person = g.decision((True, 0.0, "Person ahead, stopping", 0))
    h = g.headline(person, "drive", (0.0, 0.0), holds=True)
    assert (h["text"], h["tone"], h["hold"]) == ("STOP", "STOP", "MANA is holding the chair")
    kerb = g.decision((True, 0.0, "Step ahead, stopping", 0))
    assert g.headline(kerb, "drive", (0.0, 0.3), holds=True)["tone"] == "STOP"
    assert g.headline(kerb, "drive", (0.0, 0.3), True)["hold"] == "MANA is holding the chair back"
    # MANA off: what it would do, as before
    assert g.headline(stop, "climb", (-0.15, 0.0), True, mana_on=False)["text"] == "STOP"
    slow = g.decision((False, 0.4, "Narrow passage, slowing down", 0))
    assert g.headline(slow, "drive", (0.2, 0.0), False) == {"text": "SLOW 40%", "tone": "SLOW",
                                                            "hold": ""}  # fmt: skip


def test_the_chase_camera_keeps_under_a_tree_s_leaves():
    from mana_sim import campus_world as cw

    trees = [(x, y) for _, k, x, y, *_ in cw.build().statics if k.endswith("_tree")]
    assert trees
    # the plaza start, the camera behind it as it starts: under the oak at (48, -1.8)
    x, y, z, *_ = g.chase_pose(40.0, 1.5, 0.15, math.pi, g.Orbit())
    assert g.under_tree((x, y), trees)
    _, _, z, pitch, _ = g.chase_pose(40.0, 1.5, 0.15, math.pi, g.Orbit(),
                                     up_max=g.CANOPY_UNDER_M - g.TARGET_UP)  # fmt: skip
    assert z == pytest.approx(0.15 + g.CANOPY_UNDER_M) and pitch > 0.1
    assert not g.under_tree((20.0, 16.5), trees)  # the building


# ---- the access key never in a log line (9 Dec: a CR in the Cookie header, game.log)

FAKE = "Zq9FAKEKEYabcdef1234"


def test_a_malformed_cookie_header_logged_by_the_web_server_never_shows_the_key():
    import io
    import logging

    log = logging.getLogger("aiohttp.server")
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    log.addHandler(handler)
    g.redact_logs()
    try:
        raw = "b'Cookie: mana_k=" + FAKE + "\\r'"  # as aiohttp's BadHttpMessage shows it
        try:
            raise ValueError("400, message: Missing expected LF after header value:\n    " + raw)
        except ValueError:
            log.exception("Error handling request")
        log.error("GET /?k=%s HTTP/1.1", FAKE)
        log.error("Authorization: Bearer %s", FAKE)
    finally:
        log.removeHandler(handler)
    text = out.getvalue()
    assert FAKE not in text
    assert "Error handling request" in text and "Cookie" in text and "<removed>" in text


def test_redact_keeps_what_is_not_secret():
    assert g.redact("GET /api/state?view=map&k=" + FAKE) == "GET /api/state?view=map&k=<removed>"
    assert g.redact("mana_k=" + FAKE + "; theme=dark") == "mana_k=<removed>; theme=dark"
    assert g.redact("nothing secret here") == "nothing secret here"


def test_with_the_stairs_card_up_a_stop_for_anything_but_the_stairs_still_shows_its_reason():
    """Review of #529: the card hid MANA's reason for a drop on the tracks, a person on the way."""
    cases = [  # (flight, MANA's request, shown)
        ("manual tracks", (True, 0.0, "Drop ahead, stopping", 1), True),
        ("manual tracks", (False, 0.3, "Person ahead, slowing down", 1), True),
        ("approach", (True, 0.0, "Person ahead, stopping", 0), True),
        ("drive", (True, 0.0, "Person ahead, stopping", 0), True),
        ("climb", (True, 0.0, "Curb behind, changing to tracks", 1), False),
        ("descend", (True, 0.0, "Going down the stairs on tracks", 1), False),
        ("manual tracks", (False, 1.0, "", 1), False),  # GO: the card says it
    ]
    for flight, req, shown in cases:
        d = g.decision(req)
        stage = g.stage_of(flight, req[2], None) or g.Stage(
            "up", 5, "On wheels again", "", "", "done"
        )
        assert g.reason_shown(stage, d) is shown, (flight, req[2])
    assert g.reason_shown(None, g.decision((True, 0.0, "Curb behind, changing to tracks", 1)))
