"""The host's and the scripted person's way round (steer_drive.Sidestep), and the steer scenarios'
world and marks (steer_scenarios.py). Pure Python."""

import math

import pytest
from mana_sim.steer_drive import MAX_ANGLE_RAD, SHIFT_M, TURN_MAX, Sidestep, yaw_of

from mana_sim import steer_scenarios as ss

LEFT, RIGHT = 1, -1


def drive(step: Sidestep, sides, v=0.36, dt=0.05, pose=(0.0, 0.0, 0.0)):
    """A chair that turns as told and goes at v: its poses, side by side with the sides told."""
    x, y, yaw = pose
    out = []
    for side in sides:
        yaw += step.turn(side, x, y, yaw) * dt
        x, y = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt
        out.append((x, y, yaw))
    return out


def test_a_side_turns_until_the_way_is_clear_then_the_chair_goes_onto_the_new_line():
    """Told left for 1.5 s (the corridor ahead clears as it turns), then nothing: one corridor
    over, and on along the route, never turned more sharply than when the way cleared."""
    poses = drive(Sidestep(), [LEFT] * 30 + [0] * 600)
    turned = poses[29][2]
    assert 0.3 < turned <= 0.5
    assert max(p[2] for p in poses) <= turned + 0.02
    x, y, yaw = poses[-1]
    assert y == pytest.approx(SHIFT_M, abs=0.05) and abs(yaw) < 0.05
    x, y, _ = drive(Sidestep(), [RIGHT] * 30 + [0] * 600)[-1]
    assert y == pytest.approx(-SHIFT_M, abs=0.05)


def test_while_the_side_is_told_it_keeps_turning_up_to_the_most_allowed():
    poses = drive(Sidestep(), [LEFT] * 200)
    assert max(p[2] for p in poses) == pytest.approx(MAX_ANGLE_RAD, abs=0.01)
    assert drive(Sidestep(), [LEFT] * 3)[-1][2] <= 3 * 0.05 * TURN_MAX + 1e-9  # turned gently


def test_a_way_clear_at_once_still_gets_onto_the_line():
    poses = drive(Sidestep(), [LEFT] * 2 + [0] * 1200)
    assert poses[-1][1] == pytest.approx(SHIFT_M, abs=0.05)


def test_the_same_side_again_after_the_way_was_clear_moves_one_corridor_more():
    poses = drive(Sidestep(), [LEFT] * 30 + [0] * 600 + [LEFT] * 30 + [0] * 600)
    assert poses[-1][1] == pytest.approx(2 * SHIFT_M, abs=0.05)
    held = drive(Sidestep(), [LEFT] * 30 + [0] * 600)  # one telling, kept: one corridor
    assert held[-1][1] == pytest.approx(SHIFT_M, abs=0.05)


def test_a_change_of_side_moves_the_line_from_where_the_chair_is():
    step = Sidestep()
    poses = drive(step, [LEFT] * 10 + [RIGHT] * 30 + [0] * 800)
    assert step.line == pytest.approx(poses[9][1] - SHIFT_M, abs=0.01)
    assert poses[-1][1] == pytest.approx(step.line, abs=0.05)


def test_the_route_is_the_heading_at_the_start():
    poses = drive(Sidestep(), [LEFT] * 30 + [0] * 600, pose=(2.0, 1.0, math.pi / 2))
    x, y, yaw = poses[-1]
    assert x == pytest.approx(2.0 - SHIFT_M, abs=0.05)
    assert yaw == pytest.approx(math.pi / 2, abs=0.05)


def test_yaw_of_a_quaternion():
    assert yaw_of(0, 0, math.sin(0.3), math.cos(0.3)) == pytest.approx(0.6)


# ---- the scenarios


def test_the_world_has_flat_wide_ground_the_chair_at_the_start_and_the_boxes():
    sdf = (
        '<world name="mana_route"><model name="route"><link name="terrain">ramp</link></model>'
        "<include><pose>1 0 0.38 0 0 0</pose></include>\n  </world>"
    )
    out = ss.world_for(sdf, ss.RUNS["steer_gap"])
    assert "ramp" not in out and "20 10 0.1" in out
    assert "<pose>0 0 0.38 0 0 0</pose>" in out
    assert '<model name="chair2">' in out and "<pose>8 1.9 0.45 0 0 0</pose>" in out


def clear(things, centre, half=0.45):
    return all(abs(b.y - centre) >= half + b.size[1] / 2 for b in things)


def test_the_gaps_against_the_corridors_of_the_3d_camera():
    """The corridors are 0.9 m wide (the chair's 0.8 m and 0.05 m each side), the side ones
    centred 0.9 m out: in #359's scenarios only the right side's corridor is clear of every box."""
    for name in ss.ORIGINAL:
        run = ss.RUNS[name]
        assert not clear(run.boxes, 0.0), run.name  # something in the way ahead
        open_sides = tuple(s for s, c in ((LEFT, 0.9), (RIGHT, -0.9)) if clear(run.boxes, c))
        assert set(open_sides) == set(run.sides), run.name


def test_a_move_of_less_than_a_corridor_opens_only_the_right_sides():
    """With moves of 0.1 m up to one corridor (structure.lanes): each run that stands still has a
    move to the sides it may be told and none to the others; the partial gap needs less than a
    full corridor, and its full left corridor is blocked."""
    for run in ss.RUNS.values():
        if run.walkers:
            continue
        things = run.obstacles
        assert not clear(things, 0.0), run.name
        moves = {s: [k / 10 for k in range(1, 10) if clear(things, s * k / 10)] for s in (1, -1)}
        assert {s for s, m in moves.items() if m} == set(run.sides), run.name
    part = ss.RUNS["steer_gap_part"].obstacles
    assert not clear(part, 0.9) and clear(part, 0.4) and not clear(part, -0.9)


def test_the_people_walk_and_the_floor_items_are_in_the_world():
    sdf = (
        '<world name="mana_route"><model name="route"><link name="terrain">ramp</link></model>'
        "<include><pose>1 0 0.38 0 0 0</pose></include>\n  </world>"
    )
    out = ss.world_for(sdf, ss.RUNS["side_blocked"])
    assert "gz::sim::systems::VelocityControl" in out and "/model/people/odometry" in out
    assert ss.walker_topics(ss.RUNS["side_blocked"])[0].startswith("/model/people/cmd_vel@")
    out = ss.world_for(sdf, ss.RUNS["floor_cable_across"])
    assert '<model name="cable">' in out and "<length>8</length>" in out
    w = ss.RUNS["walk_toward"].walkers[0]
    assert w.moved(1.0).x == pytest.approx(13.0) and w.moved(9.0).x == pytest.approx(11.0)


def test_clearance_between_the_footprint_and_a_box():
    box = ss.Box("chair", 5.0, ss.CHAIR)  # as a run's chairs, at 5 m
    assert ss.clearance_m(0.0, 0.0, 0.0, box) == pytest.approx(5.0 - 0.3 - 1.1)
    assert ss.clearance_m(3.6, 0.0, 0.0, box) == 0.0  # the tip at the face
    assert ss.clearance_m(5.0, 0.9, 0.0, box) == pytest.approx(0.9 - 0.4 - 0.3)
    assert ss.clearance_m(5.0, 0.6, 0.0, box) == 0.0


def sample(t, x, y=0.0):
    return [t, x, y, 0.0, False, 0.3, 0, ""]


def test_the_marks_of_a_run_that_goes_round():
    run = ss.RUNS["steer_right"]
    heard = [(3.0, "Obstacle ahead, move left a little."), (8.0, "Way clear, go ahead.")]
    trace = {"heard": heard, "samples": [sample(0, 0), sample(30, 11.1, 0.9)], "min_clear_m": 0.2}
    assert all(ok for _, ok, _ in ss.score(run, trace))
    flip = heard[:1] + [(5.0, "Obstacle ahead, move right a little.")] + heard[1:]
    marks = {t: ok for t, ok, _ in ss.score(ss.RUNS["steer_centre"], {**trace, "heard": flip})}
    assert not marks["changes side at most 0 time(s)"]
    assert marks["tells the open side first"]  # either side is right for the middle
    wrong = {t: ok for t, ok, _ in ss.score(ss.RUNS["steer_left"], trace)}
    assert not wrong["tells the open side first"]
    touched = {t: ok for t, ok, _ in ss.score(run, {**trace, "min_clear_m": 0.0})}
    assert not any(ok for t, ok in touched.items() if t.startswith("no contact"))
    # someone steps into the side told: one change is right, and it must pass on the left
    blocked = ss.RUNS["side_blocked"]
    once = [(3.0, "Chair ahead, move right a little."), (5.0, "Chair ahead, move left a little.")]
    left = {**trace, "heard": [*once, heard[1]], "samples": [sample(0, 0), sample(20, 8.0, 0.8)]}
    left["samples"].append(sample(30, 11.1, 0.8))
    assert all(ok for _, ok, _ in ss.score(blocked, left))
    right = {**left, "samples": [sample(0, 0), sample(20, 8.0, -0.8), sample(30, 11.1)]}
    assert not all(ok for _, ok, _ in ss.score(blocked, right))
    # a person who crosses before any side is told: no side and no go-ahead are right
    crossed = {**trace, "heard": [], "samples": [sample(0, 0), sample(30, 11.1)]}
    assert all(ok for _, ok, _ in ss.score(ss.RUNS["walk_across"], crossed))


def test_the_marks_of_a_run_with_no_way_through():
    run = ss.RUNS["steer_narrow"]
    heard = [(4.0, "Way ahead blocked, and to both sides.")]
    trace = {"heard": heard, "samples": [sample(0, 0), sample(30, 5.5)], "min_clear_m": 1.1}
    assert all(ok for _, ok, _ in ss.score(run, trace))
    told = {**trace, "heard": [(3.0, "Obstacle ahead, move left a little."), *heard]}
    assert not all(ok for _, ok, _ in ss.score(run, told))
    cable = ss.RUNS["floor_cable_across"]  # the cable's near side is 7.99 m ahead
    said = [(4.0, "Stop. Something low across the path ahead, less than a metre.")]
    stopped = {"heard": said, "samples": [sample(0, 0), sample(30, 6.5)], "min_clear_m": 0.3}
    assert all(ok for _, ok, _ in ss.score(cable, stopped))
    over = {**stopped, "samples": [sample(0, 0), sample(30, 7.0)], "min_clear_m": 0.0}
    marks = {t.split(":")[0]: ok for t, ok, _ in ss.score(cable, over)}
    assert not marks["no contact"] and not marks["stops before them"]


def test_a_move_of_less_than_a_corridor_sets_the_line_that_far_over():
    s = Sidestep()
    s.turn(LEFT, 0.0, 0.0, 0.0, 0.4)
    assert s.line == pytest.approx(0.4)
    s = Sidestep()
    s.turn(RIGHT, 0.0, 0.0, 0.0)  # not known: one corridor
    assert s.line == pytest.approx(-SHIFT_M)
    s = Sidestep()  # a gap of less than a corridor: no sharper than its line over LOOK_M
    s.turn(LEFT, 0.0, 0.0, 0.0, 0.6)
    assert s.limit == pytest.approx(math.atan2(0.6, 2.0))


def test_a_safe_stop_meets_the_marks_of_a_run_that_allows_it():
    run = ss.RUNS["side_blocked"]
    heard = [
        (3.0, "Chair ahead, move right a little."),
        (5.0, "Way ahead blocked, and to both sides."),
    ]
    stop = {"heard": heard, "samples": [sample(0, 0), sample(30, 6.0, -0.3)], "min_clear_m": 0.3}
    assert all(ok for _, ok, _ in ss.score(run, stop))
    silent = {**stop, "heard": heard[:1]}  # stopped but never told the way is blocked
    assert not all(ok for _, ok, _ in ss.score(run, silent))


def _nearest_ahead(x, y, yaw, box, half=0.45):
    """The nearest point of a box in the chair's corridor (half wide, along its heading), from
    the chair's front; inf: none."""
    c, s = math.cos(yaw), math.sin(yaw)
    fx, fy = x + ss.HALF_LENGTH_M * c, y + ss.HALF_LENGTH_M * s
    hx, hy = box.size[0] / 2, box.size[1] / 2
    best = math.inf
    for k in range(13):
        f = -1.0 + k / 6
        for px, py in (
            (box.x - hx, box.y + f * hy),
            (box.x + hx, box.y + f * hy),
            (box.x + f * hx, box.y - hy),
            (box.x + f * hx, box.y + hy),
        ):
            ahead = (px - fx) * c + (py - fy) * s
            if ahead >= 0.0 and abs(-(px - fx) * s + (py - fy) * c) <= half:
                best = min(best, ahead)
    return best


@pytest.mark.parametrize("name", ["steer_gap_part", "steer_gap_tight"])
@pytest.mark.parametrize("v", [0.3, 0.15])
def test_a_gap_of_less_than_a_corridor_is_lined_up_before_the_obstacle_stop(name, v):
    """The two gap runs of less than a corridor (Gazebo, 1 Dec): told left, with the core's move
    (the middle of the gap), once the chair's front is 1.8 m from the chairs, and told until the
    way along the route is clear. No chair is ever in the corridor ahead (0.45 m each side of
    the heading) within 0.95 m of the front, the obstacle stop at the slow speed as measured at
    the stops of those runs, and the footprint never touches. Held at its first angle until the
    way was clear, the turn swung that corridor onto the gap's far chair: 12 of 12 runs stopped."""
    near, far = ss.RUNS[name].boxes
    lo, hi = near.y + near.size[1] / 2, far.y - far.size[1] / 2  # the gap
    step, dt = Sidestep(), 0.05
    x, y, yaw = near.face_x - ss.HALF_LENGTH_M - 1.8, 0.0, 0.0
    while x < far.x + 2 * ss.HALF_LENGTH_M:
        side = LEFT if y < lo + 0.45 else 0  # the corridor along the route still holds the chair
        yaw += step.turn(side, x, y, yaw, (lo + hi) / 2) * dt
        x, y = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt
        for box in (near, far):
            assert _nearest_ahead(x, y, yaw, box) > 0.95, (box.name, x, y, yaw)
            assert ss.clearance_m(x, y, yaw, box) > 0.0, (box.name, x, y, yaw)
    assert lo + 0.4 < y < hi - 0.4  # through the gap


def test_nav2_params_put_the_global_costmap_on_the_flat_ground():
    """The steer runs have no saved map: the global costmap is the 20 x 10 m ground of world_for
    (centred at x 6), its edges out of bounds, the rest of the autopilot's parameters kept."""
    from pathlib import Path

    import yaml

    nav2 = Path(__file__).resolve().parents[1] / "config" / "nav2.yaml"
    p = yaml.safe_load(ss.nav2_params(nav2.read_text()))
    g = p["global_costmap"]["global_costmap"]["ros__parameters"]
    assert "static_layer" not in g["plugins"] and "static_layer" not in g
    assert (g["origin_x"], g["origin_x"] + g["width"]) == (-4.0, 16.0)
    assert (g["origin_y"], g["origin_y"] + g["height"]) == (-5.0, 5.0)
    assert g["rolling_window"] is False and g["track_unknown_space"] is False
    assert p["local_costmap"] == yaml.safe_load(nav2.read_text())["local_costmap"]


def test_nav2_marks_count_contacts_and_the_end():
    run = ss.RUNS["floor_bottle"]
    went = {"min_clear_m": 0.3, "end": "reached the end", "samples": [[9.0, 11.0]]}
    assert all(ok for _, ok, _ in ss.nav2_score(run, went))
    held = {"min_clear_m": 0.4, "end": "Nav2 goal aborted", "samples": [[70.0, 5.6]]}
    assert [ok for _, ok, _ in ss.nav2_score(run, held)] == [True, False]
    hit = {"min_clear_m": 0.0, "end": "contact at 9.1 s", "samples": [[9.1, 6.5]]}
    assert not ss.nav2_score(run, hit)[0][1]
    across = ss.RUNS["floor_cable_across"]  # no way round in the corridors: no contact is the mark
    assert [ok for _, ok, _ in ss.nav2_score(across, held)] == [True]


def test_a_nan_pose_asks_for_no_turn_and_leaves_nothing_behind():
    """#511: _clamp(NaN) is -limit, so a NaN yaw asked for a full right turn when told left, a
    NaN first pose made the origin NaN for good, and a NaN x on the tick a new side was told
    made the line NaN until the next side."""
    nan = math.nan
    s = Sidestep()
    assert s.turn(LEFT, 0.0, 0.0, 0.0) == TURN_MAX
    for pose in ((0.0, 0.0, nan), (nan, 0.0, 0.0), (0.0, math.inf, 0.0)):
        assert s.turn(LEFT, *pose) == 0.0
    s = Sidestep()
    assert s.turn(LEFT, nan, nan, nan) == 0.0 and s.origin is None
    assert s.turn(LEFT, 0.0, 0.0, 0.0) == TURN_MAX
    s = Sidestep()
    s.turn(0, 0.0, 0.0, 0.0)
    assert s.turn(LEFT, nan, 0.0, 0.0) == 0.0
    assert s.line == 0.0
    assert s.turn(LEFT, 0.5, 0.0, 0.0) > 0.0  # the side taken from the next good pose
    assert s.line == pytest.approx(SHIFT_M)
    assert s.turn(0, 3.0, 0.0, 0.0) > 0.0  # the way clear: onto the line on the left
