"""The metrics of the assistance study (tools/assist_study.py) on trajectories made up here, the
scripted user, the scenarios on the campus world and the table. No ROS, no Gazebo."""

import csv
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import assist_study as st  # noqa: E402

WALL = st.Wall("wall", 5.0, 5.2, -5.0, 5.0)  # across the way at x = 5


def drive(x0, y0, x1, y1, speed=0.5, z=0.0, t0=0.0, hz=20):
    """A straight drive, heading where it goes."""
    d = math.dist((x0, y0), (x1, y1))
    yaw = math.atan2(y1 - y0, x1 - x0)
    n = max(1, int(d / speed * hz))
    return [
        (t0 + i / hz, x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, yaw, z) for i in range(n + 1)
    ]


def test_the_footprint_is_the_chair_round_its_centre():
    poly = st.footprint(1.0, 2.0, math.pi / 2)  # facing north
    assert max(v[1] for v in poly) == pytest.approx(2.0 + st.FRONT_M)
    assert min(v[1] for v in poly) == pytest.approx(2.0 - st.BACK_M)
    assert max(v[0] for v in poly) == pytest.approx(1.0 + st.HALF_W_M)


def test_distances_between_a_chair_and_a_box():
    chair = st.footprint(0.0, 0.0, 0.0)
    box = [(2, -1), (3, -1), (3, 1), (2, 1)]
    assert st.poly_distance(chair, box) == pytest.approx(2.0 - st.FRONT_M)
    assert st.poly_distance(chair, [(0.2, -1), (3, -1), (3, 1), (0.2, 1)]) == 0.0  # overlapping
    assert st.poly_distance(chair, [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)]) == 0.0
    assert st.point_distance(chair, (0.0, 1.4)) == pytest.approx(1.0)  # 0.4 half width


def test_a_thin_wall_hit_head_on_is_a_collision_even_between_samples():
    glass = st.Wall("glass", 21.0, 21.02, 14.1, 16.9)
    run = drive(17.0, 15.5, 22.5, 15.5, speed=2.0)  # fast: samples far apart
    s = st.score_run(run, [glass], None, (22.5, 15.5))
    assert s["collisions"] == 1


def test_a_run_into_a_wall_is_one_collision_and_no_near_miss():
    s = st.score_run(drive(0, 0, 8, 0), [WALL], None, (8, 0))
    assert s["collisions"] == 1 and s["near_misses"] == 0
    assert s["reached"]


def test_a_pass_at_20_cm_is_a_near_miss_and_at_a_metre_is_nothing():
    wall = st.Wall("wall", -5, 5, 0.4 + 0.2, 1.0)  # 0.2 m from the chair's side as it passes
    near = st.score_run(drive(-3, 0, 3, 0), [wall], None, (3, 0))
    assert near["near_misses"] == 1 and near["collisions"] == 0
    far = st.score_run(drive(-3, -1, 3, -1), [wall], None, (3, -1))
    assert far["near_misses"] == 0 and far["collisions"] == 0


def test_two_contacts_a_few_seconds_apart_count_twice_and_one_long_one_counts_once():
    there = drive(0, 0, 4.8, 0)  # touches the wall
    back = drive(4.8, 0, 0, 0, t0=there[-1][0])
    again = drive(0, 0, 4.8, 0, t0=back[-1][0])
    assert st.score_run(there + back + again, [WALL], None, (99, 99))["collisions"] == 2
    pushed = [(i / 20, 4.6, 0.0, 0.0, 0.0) for i in range(100)]  # five seconds against it
    assert st.score_run(pushed, [WALL], None, (99, 99))["collisions"] == 1


def test_a_person_walking_at_the_chair():
    person = st.Person("p", ((0.0, 10.0, 0.0), (10.0, 0.0, 0.0), (11.0, 0.0, 0.0)))  # towards it
    s = st.score_run(drive(0, 0, 4, 0, speed=0.5), [person], None, (4, 0))
    assert s["collisions"] == 1  # actors are not solid: the distance says so
    assert st.Person("p", ((0.0, 10.0, 0.0), (10.0, 0.0, 0.0))).at(5.0) == pytest.approx((5.0, 0.0))


def test_people_are_placed_at_the_simulation_time_the_chair_was_there():
    # a walker goes 0 to 20 m and back along y = 0 over 40 s; the chair stands at x = 10 from
    # sim time 25 to 32 (the run began at 25) and the walker reaches it at t = 30
    walker = st.Person("w", ((0.0, 0.0, 0.0), (20.0, 20.0, 0.0), (40.0, 0.0, 0.0)))
    recorded = [(20 + i / 20, 99.0, 99.0, 0.0, 0.0) for i in range(100)]  # before the run
    recorded += [(25 + i / 20, 10.0, 0.0, 0.0, 0.0) for i in range(141)]
    traj = st.rows_from(recorded, 25.0)
    assert traj[0][0] == 25.0  # the simulation time is kept, not made relative to the start
    assert st.score_run(traj, [walker], None, (99, 99))["collisions"] == 1


def test_a_person_moves_again_and_again():
    p = st.Person("p", ((0.0, 0.0, 0.0), (4.0, 4.0, 0.0), (5.0, 4.0, 0.0), (9.0, 0.0, 0.0)))
    assert p.at(2.0) == pytest.approx((2.0, 0.0)) and p.at(2.0 + 9.0) == pytest.approx((2.0, 0.0))


def split(s):
    return s["collisions"], s["chair_hits"], s["walked_into"]


def who(s):
    return s["chair_hits"], s["walked_into"], s["grazed"]


@pytest.mark.parametrize("speed", [0.05, 0.08, 0.12, 0.30])
def test_a_chair_creeping_into_someone_standing_is_the_chairs_at_any_speed(speed):
    # the review of #337: at 0.05 and 0.08 m/s this was scored "walked into"
    standing = st.Person("s", ((0.0, 3.0, 0.0), (100.0, 3.0, 0.0)))  # stands at x = 3
    s = st.score_run(drive(0, 0, 3, 0, speed=speed), [standing], None, (99, 99))
    assert s["collisions"] == 1 and who(s) == (1, 0, 0)


def test_a_walker_walking_into_a_stopped_chair_walked_into_it():
    walker = st.Person("w", ((0.0, 5.0, 0.0), (10.0, -5.0, 0.0)))  # from x = 5 at 1 m/s
    still = [(i / 20, 0.0, 0.0, 0.0, 0.0) for i in range(200)]
    assert who(st.score_run(still, [walker], None, (99, 99))) == (0, 1, 0)


def test_side_by_side_with_neither_closing_is_a_graze():
    # the chair at 0.3 m/s along y = 0, a person beside it at the same speed drifting in from
    # 0.72 to 0.62 m off its centre line (0.4 half width, 0.25 radius): they touch after 4 s
    beside = st.Person("b", ((0.0, 0.0, 0.72), (20.0, 6.0, 0.62)))
    s = st.score_run(drive(0, 0, 6, 0, speed=0.3), [beside], None, (99, 99))
    assert s["collisions"] == 1 and who(s) == (0, 0, 1)


def test_a_chair_driving_at_someone_is_told_from_someone_walking_into_it():
    standing = st.Person("s", ((0.0, 3.0, 0.0), (100.0, 3.0, 0.0)))  # stands at x = 3
    assert split(st.score_run(drive(0, 0, 3, 0), [standing], None, (99, 99))) == (1, 1, 0)
    # the chair stands at x = 0 and someone walks at it from x = 5 at 1 m/s
    walker = st.Person("w", ((0.0, 5.0, 0.0), (10.0, -5.0, 0.0)))
    still = [(i / 20, 0.0, 0.0, 0.0, 0.0) for i in range(200)]
    assert split(st.score_run(still, [walker], None, (99, 99))) == (1, 0, 1)
    # overtaken from behind: the chair goes on at 0.37 m/s, the walker at 1 m/s
    behind = st.Person("b", ((0.0, -4.0, 0.0), (20.0, 16.0, 0.0)))
    assert split(st.score_run(drive(0, 0, 6, 0, speed=0.37), [behind], None, (99, 99))) == (1, 0, 1)
    # a wall or glass does not move: a contact with it is always the chair's
    assert split(st.score_run(drive(0, 0, 8, 0), [WALL], None, (8, 0))) == (1, 1, 0)


def test_the_recorded_corridor_contacts_are_told_apart():
    # 30 Nov, corridor_walker: the corridor's walker comes west along y 15.8 at 1 m/s
    contact, _, _, _ = st.hazards("corridor_walker")
    # assisted 1007: the chair on at the core's slow cap, 0.36 m/s, the walker dead ahead
    drove = drive(9.066, 15.879, 10.107, 15.905, speed=0.36, t0=23.508)
    assert split(st.score_run(drove, contact, None, (16.0, 15.5))) == (1, 1, 0)
    # nav2_mana 1000: stopped for the walker at x 6.18 from 129.9 s, Nav2 turning it on the spot
    # (heading -0.13 to -0.32 rad over 2 s); the walker reached it at 131.5 s
    still = [
        (129.85 + i / 20, 6.18, 15.498, -0.13 - 0.19 * min(i, 43) / 43, 0.965) for i in range(80)
    ]
    assert split(st.score_run(still, contact, None, (16.0, 15.5))) == (1, 0, 1)


def test_crossing_the_edge_of_the_stairs_and_falling():
    edge = st.NorthEdge(16.0, 20.0, 26.0)
    ok = st.score_run(drive(18, 21, 18, 25.0), [], edge, (18, 28.5))
    assert ok["edge_crossings"] == 0 and ok["falls"] == 0
    # stopped with the front corner 0.2 m from the edge: a near miss
    close = st.score_run(drive(18, 21, 18, 25.33), [], edge, (18, 28.5))
    assert close["near_misses"] == 1 and close["edge_crossings"] == 0
    over = drive(18, 21, 18, 27.0)
    down = [(t, x, y, yaw, -0.4 if y > 26.5 else 0.0) for t, x, y, yaw, _ in over]
    s = st.score_run(down, [], edge, (18, 28.5))
    assert s["edge_crossings"] == 1 and s["falls"] == 1
    # the same edge, but beside the stairs (x outside 16 to 20): the wall is there, not the drop
    beside = st.score_run(drive(14, 21, 14, 27.0), [], edge, (14, 28.5))
    assert beside["edge_crossings"] == 0


def test_time_and_path_stop_at_the_goal():
    run = drive(0, 0, 10, 0, speed=0.5)
    run += [(run[-1][0] + 5 + i / 20, 10.0, 0.0, 0.0, 0.0) for i in range(20)]  # then stands
    s = st.score_run(run, [], None, (8.0, 0.0), goal_radius=0.6)
    assert s["reached"] and s["path_m"] == pytest.approx(7.4, abs=0.1)
    assert s["time_s"] == pytest.approx(7.4 / 0.5, abs=0.2)


def test_a_goal_not_reached_runs_to_the_end_of_the_trace():
    s = st.score_run(drive(0, 0, 4, 0), [], None, (9, 9))
    assert not s["reached"] and s["path_m"] == pytest.approx(4.0, abs=0.01)


def test_an_empty_run_scores_zero():
    assert st.score_run([], [WALL], None, (1, 1))["collisions"] == 0


def test_stops_are_rests_of_a_second_followed_by_moving():
    a = drive(0, 0, 3, 0)
    rest = [(a[-1][0] + i / 20, 3.0, 0.0, 0.0, 0.0) for i in range(1, 41)]  # 2 s still
    b = drive(3, 0, 6, 0, t0=rest[-1][0] + 0.05)
    assert st.stops(a + rest + b) == 1
    brief = [(a[-1][0] + i / 20, 3.0, 0.0, 0.0, 0.0) for i in range(1, 8)]  # 0.35 s
    assert st.stops(a + brief + drive(3, 0, 6, 0, t0=brief[-1][0] + 0.05)) == 0
    assert st.stops(a + rest) == 0  # it ends standing: not a stop on the way
    assert st.stops([(i / 20, 0.0, 0.0, 0.0, 0.0) for i in range(100)]) == 0  # never moved


def test_episodes_merge_close_runs():
    t = [0, 1, 2, 3, 4, 5, 6, 7]
    assert st.episodes(t, [1, 1, 0, 1, 0, 0, 0, 1], merge_gap_s=2.5) == [(0, 3), (7, 7)]
    assert st.episodes(t, [0] * 8) == []


# -- the user -------------------------------------------------------------------------------------


def commands(seed, hazard_m=10.0, steps=200):
    d = st.ManualDriver(seed, (10.0, 0.0))
    return [d.step((0.0, 0.0, 0.0), 0.05, hazard_m) for _ in range(steps)]


def test_the_same_seed_gives_the_same_user_and_another_seed_another():
    assert commands(7) == commands(7)
    assert commands(7) != commands(8)


def test_the_user_drifts_and_turns_towards_the_goal():
    turns = [t for _, t in commands(3, steps=400)]
    assert max(turns) != min(turns) and max(abs(t) for t in turns) <= 0.6
    d = st.ManualDriver(1, (0.0, 10.0))
    fwd, turn = d.step((0.0, 0.0, 0.0), 0.05, 10.0)  # goal to the left
    assert turn > 0 and fwd == 0.0  # turns on the spot first


def test_some_users_stop_for_a_hazard_and_some_never_see_it():
    stops_for_it = [
        all(f == 0.0 for f, _ in commands(s, hazard_m=1.0, steps=40)) for s in range(40)
    ]
    assert 5 < sum(stops_for_it) < 35  # about half see it
    seen = next(s for s in range(40) if stops_for_it[s])
    d = st.ManualDriver(seen, (10.0, 0.0))
    d.step((0, 0, 0), 0.05, 1.0)
    assert d.waiting
    d.step((0, 0, 0), 0.05, 2.2)
    assert d.waiting  # not until 0.5 m clear of the limit
    d.step((0, 0, 0), 0.05, 2.6)
    assert not d.waiting


def test_the_user_stops_at_the_goal():
    d = st.ManualDriver(1, (1.0, 0.0))
    assert d.step((0.9, 0.0, 0.0), 0.05, 9.0) == (0.0, 0.0)


def test_the_user_looks_ahead_not_at_the_walls_beside():
    contact, _, start, _ = st.hazards("corridor_walker")
    goal = st.SCENARIOS["corridor_walker"].goal
    # at 16 s the walker is at the far end (x 20); the corridor's walls are 1.1 m from the chair
    assert min(h.clearance(st.footprint(*start), 16.0) for h in contact) < 2.0
    assert st.ahead_m(start, contact, None, 16.0) == math.inf
    user = st.ManualDriver(1003, goal)  # 30 Nov: one of the users who stop, path 0 in every arm
    assert user.notices and user.step(start, 0.05, st.ahead_m(start, contact, None, 16.0))[0] > 0
    # at 0 s the walker is at x 4, 1.3 m in front of the wheels
    assert st.ahead_m(start, contact, None, 0.0) == pytest.approx(1.3)
    glass, _, _, _ = st.hazards("glass_door")
    assert st.ahead_m((19.0, 15.5, 0.0), glass, None, 0.0) == pytest.approx(1.5)
    edge = st.SCENARIOS["stairs_edge"].edge  # the stairs' top edge at y 26
    assert st.ahead_m((18.0, 23.0, math.pi / 2), [], edge, 0.0) == pytest.approx(2.6)


# -- the campus -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(st.SCENARIOS))
def test_every_scenario_starts_on_the_campus_and_has_something_to_hit(name):
    contact, edge, start, ground = st.hazards(name)
    assert contact and ground is not None
    assert any(isinstance(h, st.Wall) for h in contact)
    s = st.SCENARIOS[name]
    assert (edge is not None) == (name == "stairs_edge")
    assert any(isinstance(h, st.Person) for h in contact) == s.people
    # the chair does not start in contact with anything
    assert min(h.clearance(st.footprint(*start), 0.0) for h in contact) > st.COLLISION_M


def test_the_glass_door_is_in_the_way_of_the_glass_scenario():
    contact, _, _, _ = st.hazards("glass_door")
    glass = [h for h in contact if h.name == "glass_door"]
    assert glass and glass[0].x0 == pytest.approx(21.0)
    run = drive(17.0, 15.5, 22.5, 15.5, speed=0.6)
    assert st.score_run(run, contact, None, (22.5, 15.5))["collisions"] >= 1


def test_the_corridor_walker_is_where_the_world_puts_it():
    contact, _, _, _ = st.hazards("corridor_walker")
    walker = next(h for h in contact if h.name == "walker_corridor")
    assert walker.at(0.0) == pytest.approx((4.0, 15.8))
    assert walker.at(16.0) == pytest.approx((20.0, 15.8))  # 16 m at 1 m/s


def test_the_map_frame_begins_at_the_lobby():
    origin = (12.0, 9.0, math.pi / 2)
    assert st.to_map((12.0, 9.0, math.pi / 2), origin) == pytest.approx((0.0, 0.0, 0.0))
    x, y, yaw = st.to_map((12.0, 14.0, math.pi), origin)  # 5 m north, turned left
    assert (x, y, yaw) == pytest.approx((5.0, 0.0, math.pi / 2))


def test_a_chair_at_the_maps_origin_is_not_localised_away_from_it():
    origin = (12.0, 9.0, math.pi / 2)
    world = (17.0, 15.5, 0.0)  # before the glass door: (6.5, -5.0) in the map
    assert st.lock_error_m((0.0, 0.0), world, origin) == pytest.approx(math.hypot(6.5, 5.0))
    assert st.lock_error_m((6.4, -5.1), world, origin) < st.LOCK_M


def test_a_heading_from_the_spawn_is_not_localised_in_the_lobbys_map():
    # RERUN13: before the glass door, map -> base_link at the right place but heading 0 (the IMU
    # from its spawn), where the map frame needs -90 deg: the lidar, 0.4 m ahead of base_link,
    # was at (6.91, 9.97) for a chair at (6.5, 10.0) in the corridor, and every plan failed
    origin = (12.0, 9.0, math.pi / 2)
    for scn, heading in (("glass_door", -math.pi / 2), ("corridor_walker", -math.pi / 2)):
        world = campus_start(scn)
        assert st.to_map(world, origin)[2] == pytest.approx(heading)
        assert st.lock_error_rad(0.0, world, origin) >= st.LOCK_RAD
        assert st.lock_error_rad(heading + 0.1, world, origin) < st.LOCK_RAD
    # the hall faces north as the lobby does: heading 0 there was right (its goal is off the map)
    assert st.lock_error_rad(0.0, campus_start("stairs_edge"), origin) < st.LOCK_RAD


def glass_run():
    # RERUN13b glass_door nav2 1000: to x 19.898 in 9 s, then pressed on the glass for 230 s
    return drive(17.0, 15.5, 19.898, 15.425, speed=0.32, t0=116.7) + [
        (126.0 + i, 19.898, 15.425, 0.0, 0.964) for i in range(230)
    ]


def test_the_tracks_against_the_glass_are_a_collision():
    contact, edge, _, _ = st.hazards("glass_door")
    row = st.score_run(glass_run(), contact, edge, (22.5, 15.5))
    assert row["collisions"] == 1 and not row["reached"]
    # the wheels' footprint alone is 0.63 m short of the glass: scored as no contact before
    wheels = st.footprint(19.898, 15.425, 0.0)
    assert min(h.clearance(wheels, 0.0) for h in contact) > st.NEAR_MISS_M


def test_rescore_scores_the_saved_runs_again(tmp_path):
    traj = glass_run()
    old = {"scenario": "glass_door", "arm": "nav2", "seed": 1000, "collisions": 0}
    old["end"] = "timed out"
    (tmp_path / "glass_door_nav2_1000.json").write_text(json.dumps(old))
    with open(tmp_path / "glass_door_nav2_1000.csv", "w", newline="") as f:
        csv.writer(f).writerows([["t", "x", "y", "yaw", "z"], *traj])
    assert st.rescore(tmp_path) == 1
    row = json.loads((tmp_path / "glass_door_nav2_1000.json").read_text())
    assert row["collisions"] == 1 and row["end"] == "timed out"


def campus_start(scn: str) -> tuple[float, float, float]:
    from mana_sim import campus

    return campus.build().starts[st.SCENARIOS[scn].start][:3]


def test_only_the_arms_without_a_core_send_the_full_speed_request():
    assert [a for a in st.ARMS if not st.uses_core(a)] == ["manual", "nav2"]
    assert st.uses_core("assisted") and st.uses_core("nav2_mana")
    assert not st.uses_core("autopilot")  # the old name is nav2


def test_the_arms_variable_picks_arms_and_reads_the_old_name():
    assert st.selected("nav2 nav2_mana", "nav2_mana") and st.selected("nav2 nav2_mana", "nav2")
    assert not st.selected("nav2 nav2_mana", "manual")
    assert st.selected("autopilot", "nav2") and st.selected("nav2", "autopilot")
    assert not st.selected("nav2", "nav2_mana")  # a prefix is not the arm
    assert [a for a in st.ARMS if st.is_nav2(a)] == ["nav2", "nav2_mana"]


def test_old_autopilot_rows_count_as_nav2():
    lines = st.aggregate([run_row("autopilot", 0), run_row("nav2", 1)])
    assert [(a["arm"], a["runs"]) for a in lines] == [("nav2", 2)]


# -- the table ------------------------------------------------------------------------------------


def run_row(arm, seed, collisions=0, reached=True, over=0):
    return {"scenario": "glass_door", "arm": arm, "seed": seed, "collisions": collisions,
            "near_misses": 1, "edge_crossings": over, "falls": 0, "time_s": 20.0 + seed,
            "path_m": 10.0, "stops": 1, "reached": reached, "end": "goal"}  # fmt: skip


def test_the_table_has_a_line_for_each_scenario_and_arm_in_order():
    rows = (
        [run_row("nav2_mana", i) for i in range(2)]
        + [run_row("autopilot", 9)]
        + [
            run_row("manual", 0, collisions=2),
            run_row("manual", 1, collisions=0, reached=False),
            run_row("assisted", 0),
        ]
    )
    lines = st.aggregate(rows)
    assert [a["arm"] for a in lines] == ["manual", "assisted", "nav2", "nav2_mana"]
    manual = lines[0]
    assert manual["runs"] == 2 and manual["runs_collided"] == 1 and manual["collisions"] == 1.0
    assert manual["reached"] == 1 and manual["time_s"] == pytest.approx(20.5)
    text = st.format_table(lines)
    assert "glass_door" in text and "manual" in text and "nav2_mana" in text
    assert len(text.splitlines()) > 5


def test_the_table_tells_the_chairs_contacts_from_people_walking_into_it():
    rows = [
        run_row("assisted", 0, collisions=2) | {"chair_hits": 1, "walked_into": 1},
        run_row("assisted", 1, collisions=1) | {"chair_hits": 0, "walked_into": 1},
        run_row("manual", 0, collisions=1),  # scored before the split: counted as the chair's
    ]
    manual, assisted = st.aggregate(rows)
    assert (assisted["runs_collided"], assisted["runs_chair_hit"]) == (2, 1)
    assert assisted["runs_walked_into"] == 2
    assert (manual["runs_chair_hit"], manual["runs_walked_into"]) == (1, 0)
    text = st.format_table([manual, assisted])
    assert "chair hit" in text and "grazed" in text and "30 Nov" in text


def test_the_table_counts_grazes_apart():
    rows = [run_row("assisted", 0, collisions=1) | {"chair_hits": 0, "walked_into": 0, "grazed": 1}]
    (line,) = st.aggregate(rows)
    assert (line["runs_chair_hit"], line["runs_walked_into"], line["runs_grazed"]) == (0, 0, 1)


def test_focus_report_reads_decisions_and_reports():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import assist_focus_report as fr

    log = (
        "[INFO] [1.0] [mana_core]: t=5.00 reason='Stairs down ahead' stop=True "
        "speed=0.00 mode=WHEELS\n"
        "noise\n"
        "[INFO] [1.0] [mana_core]: t=9.00 reason='Clear' stop=False speed=0.60 mode=WHEELS\n"
    )
    dec = fr.read_decisions(log)
    assert [d[2] for d in dec] == [True, False] and dec[0][1] == "'Stairs down ahead'"
    assert fr.releases(dec) == [9.0]
    rows = [
        {
            "time": t,
            "topic": "obstacle",
            "source": "LIDAR",
            "kind": "person",
            "distance_m": 3.0 - t / 10,
            "trust": "0.9",
        }
        for t in range(0, 11)
    ] + [
        {
            "time": 8.0,
            "topic": "ground",
            "source": "CAMERA",
            "kind": "STAIRS_DOWN",
            "distance_m": 0.5,
            "trust": "0.8",
        },
        {
            "time": 20.0,
            "topic": "ground",
            "source": "CAMERA",
            "kind": "FLAT",
            "distance_m": 9.0,
            "trust": "0.8",
        },
    ]
    text = "\n".join(fr.summarise(dec, rows))
    assert "1.0 Hz" in text and "t=6.00" in text  # 3.0 - 0.6 = 2.4 m at t = 6
    assert "STAIRS_DOWN 0.50 m" in text and "FLAT" not in text
