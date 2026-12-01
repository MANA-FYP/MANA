"""The host's and the scripted person's way round (steer_drive.Sidestep), and the steer scenarios'
world and marks (steer_scenarios.py). Pure Python."""

import math

import pytest
from mana_sim.steer_drive import MAX_ANGLE_RAD, SHIFT_M, Sidestep, yaw_of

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


def test_a_side_moves_the_chair_one_corridor_over_and_on_along_the_route():
    poses = drive(Sidestep(), [LEFT] * 600)  # 30 s
    x, y, yaw = poses[-1]
    assert y == pytest.approx(SHIFT_M, abs=0.05) and abs(yaw) < 0.05
    assert max(abs(p[2]) for p in poses) <= MAX_ANGLE_RAD + 1e-6  # never further off the route
    x, y, _ = drive(Sidestep(), [RIGHT] * 400)[-1]
    assert y == pytest.approx(-SHIFT_M, abs=0.05)


def test_go_ahead_keeps_the_line_and_the_same_side_again_does_not_move_it_further():
    poses = drive(Sidestep(), [LEFT] * 40 + [0] * 360)
    assert poses[-1][1] == pytest.approx(SHIFT_M, abs=0.05)
    poses = drive(Sidestep(), [LEFT] * 400 + [0] * 20 + [LEFT] * 400)
    assert poses[-1][1] == pytest.approx(2 * SHIFT_M, abs=0.05)  # a new told side: once more
    poses = drive(Sidestep(), [LEFT] * 800)
    assert poses[-1][1] == pytest.approx(SHIFT_M, abs=0.05)


def test_a_change_of_side_moves_the_line_from_where_the_chair_is():
    step = Sidestep()
    poses = drive(step, [LEFT] * 20 + [RIGHT] * 600)
    assert poses[-1][1] == pytest.approx(poses[19][1] - SHIFT_M, abs=0.05)


def test_the_route_is_the_heading_at_the_start():
    poses = drive(Sidestep(), [LEFT] * 600, pose=(2.0, 1.0, math.pi / 2))
    x, y, yaw = poses[-1]
    assert x == pytest.approx(2.0 - SHIFT_M, abs=0.05) and yaw == pytest.approx(
        math.pi / 2, abs=0.05
    )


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
    assert '<model name="chair2">' in out and "<pose>8 1.75 0.45 0 0 0</pose>" in out


def test_the_gaps_against_the_corridors_of_the_3d_camera():
    """The corridors are 0.9 m wide (the chair's 0.8 m and 0.05 m each side), the side ones
    centred 0.9 m out: in each scenario only the right side's corridor is clear of every box."""
    half = 0.45

    def clear(run, centre):
        return all(abs(b.y - centre) >= half + b.size[1] / 2 for b in run.boxes)

    for run in ss.RUNS.values():
        assert not clear(run, 0.0), run.name  # something in the way ahead
        open_sides = tuple(s for s, c in ((LEFT, 0.9), (RIGHT, -0.9)) if clear(run, c))
        assert set(open_sides) == set(run.sides), run.name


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
    heard = [(3.0, "Obstacle ahead, move a little to your left."), (8.0, "Way clear, go ahead.")]
    trace = {"heard": heard, "samples": [sample(0, 0), sample(30, 11.1, 0.9)], "min_clear_m": 0.2}
    assert all(ok for _, ok, _ in ss.score(run, trace))
    flip = heard[:1] + [(5.0, "Obstacle ahead, move a little to your right.")] + heard[1:]
    marks = {t: ok for t, ok, _ in ss.score(ss.RUNS["steer_centre"], {**trace, "heard": flip})}
    assert not marks["never changes side (no flip-flop)"]
    assert marks["tells the open side first"]  # either side is right for the middle
    wrong = {t: ok for t, ok, _ in ss.score(ss.RUNS["steer_left"], trace)}
    assert not wrong["tells the open side first"]
    touched = {t: ok for t, ok, _ in ss.score(run, {**trace, "min_clear_m": 0.0})}
    assert not any(ok for t, ok in touched.items() if t.startswith("no contact"))


def test_the_marks_of_a_run_with_no_way_through():
    run = ss.RUNS["steer_narrow"]
    heard = [(4.0, "Way ahead blocked, and to both sides.")]
    trace = {"heard": heard, "samples": [sample(0, 0), sample(30, 5.5)], "min_clear_m": 1.1}
    assert all(ok for _, ok, _ in ss.score(run, trace))
    told = {**trace, "heard": [(3.0, "Obstacle ahead, move a little to your left."), *heard]}
    assert not all(ok for _, ok, _ in ss.score(run, told))
