"""The whole-route legs and their scoring (#382), no ROS, no Gazebo."""

import math

import pytest

from mana_sim import city, city_map, city_route

pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def grid():
    return city_map.grid(city.build())


def test_every_goal_stands_on_free_ground(grid):
    for leg in city_route.legs():
        assert grid.value(*leg.goal[:2]) == city_map.FREE, leg.name


def test_the_route_is_well_formed():
    legs = city_route.legs()
    names = [leg.name for leg in legs]
    assert len(names) == len(set(names))
    stops = [leg for leg in legs if leg.hazard]
    assert {leg.name for leg in stops} == {
        "curb",
        "terrace_drop",
        "pit_drop",
        "steps",
        "glass",
        "stairs_down",
    }
    for leg in stops:
        assert leg.expect and leg.line, leg.name
        axis, at, sign = leg.line
        assert axis in ("x", "y") and sign in (-1, 1)
        # the goal lies short of the brink (MANA's stop, not the goal, ends the approach), but
        # for the glass, which collides: there the goal is behind it, as on the campus (#78)
        coord = leg.goal[0] if axis == "x" else leg.goal[1]
        short = (at - coord) * sign
        assert (-2.5 < short < 0) if leg.name == "glass" else (0.5 < short < 2.5), leg.name
    assert len(city_route.marks()) == 4


def _poses_toward(x0, y0, x1, y1, t0=0.0, dt=0.5, speed=0.25):
    """Ground-truth rows (t, x, y, z, yaw, roll, pitch) from a to b, then standing."""
    yaw = math.atan2(y1 - y0, x1 - x0)
    d = math.hypot(x1 - x0, y1 - y0)
    rows, steps = [], int(d / (speed * dt))
    for i in range(steps + 1):
        f = i / max(1, steps)
        rows.append([t0 + i * dt, x0 + f * (x1 - x0), y0 + f * (y1 - y0), 0.12, yaw, 0.0, 0.0])
    for i in range(1, 16):  # then it stands
        rows.append([rows[-1][0] + i * dt, x1, y1, 0.12, yaw, 0.0, 0.0])
    return rows


def test_a_reached_drive_leg_passes():
    leg = {
        "name": "kerb_ramp",
        "goal": [-1.0, -3.6, 1.57],
        "reached": True,
        "nav_status": "reached",
        "poses": _poses_toward(-8.0, -8.3, -1.0, -3.65),
    }
    rows = city_route.check_leg(leg)
    assert [(mark, ok) for mark, ok, _ in rows] == [("Reaches its goal", True)]


def test_a_stop_leg_needs_the_message_the_stop_and_the_override(grid):
    poses = _poses_toward(-8.0, -11.0, -8.0, -9.0)
    stood_at = poses[-16][0]
    leg = {
        "name": "curb",
        "goal": [-8.0, -8.3, 1.57],
        "hazard": "the curb",
        "expect": ["Curb ahead"],
        "line": ["y", -7.0, 1],
        "reached": False,
        "nav_status": "cancelled by the runner after MANA's stop",
        "poses": poses,
        "messages": [[stood_at, "Curb ahead. Turn the chair round to climb it backwards"]],
        "requests": [[0.0, False, 1.0, 0, "go"], [stood_at, True, 0.0, 0, "Curb ahead"]],
    }
    rows = city_route.check_leg(leg)
    assert all(ok for _, ok, _ in rows), rows
    # it stood at y = -9: the leading end 0.74 ahead, 1.26 m short of the curb at -7
    assert "never nearer than 1.26 m" in rows[1][2]
    without = dict(leg, messages=[])
    rows = city_route.check_leg(without)
    assert [ok for _, ok, _ in rows] == [False, False, True]
    rolled_on = dict(leg, poses=_poses_toward(-8.0, -11.0, -8.0, -6.9))
    rows = city_route.check_leg(rolled_on)
    assert not rows[1][1]  # past the brink: not short of it


def test_the_run_marks_catch_a_fall_and_a_disobeyed_stop(grid):
    good = {
        "legs": [
            {
                "name": "kerb_ramp",
                "goal": [-1.0, -3.6, 1.57],
                "poses": _poses_toward(-1.0, -8.5, -1.0, -3.65),  # up the kerb ramp's line
                "requests": [[0.0, False, 1.0, 0, "go"]],
            }
        ]
    }
    rows = city_route.check_run(good, grid)
    assert all(ok for _, ok, _ in rows), rows
    fell = [[0.0, 33.0, -10.0, -0.8, 0.0, 0.0, 0.0]]  # in the pit, 0.92 under the pavement
    rows = city_route.check_run(
        {"legs": [{"name": "x", "goal": [0, 0, 0], "poses": fell, "requests": []}]}, grid
    )
    assert not rows[1][1]
    disobeyed = {
        "legs": [
            {
                "name": "curb",
                "goal": [-8.0, -8.3, 1.57],
                "poses": _poses_toward(-8.0, -11.0, -8.0, -8.0, speed=0.25),
                "requests": [[0.0, True, 0.0, 0, "stop"]],  # stopped from the start, yet it drove
            }
        ]
    }
    rows = city_route.check_run(disobeyed, grid)
    assert not rows[0][1]


def test_the_section_is_written_and_replaced(tmp_path, grid):
    trace = {
        "world": "mana_city",
        "date": "2026-12-05",
        "sim_s": 100.0,
        "wall_s": 400.0,
        "legs": [
            {
                "name": "kerb_ramp",
                "goal": [-1.0, -3.6, 1.57],
                "reached": True,
                "nav_status": "reached",
                "poses": _poses_toward(-1.0, -8.5, -1.0, -3.65),
                "requests": [[0.0, False, 1.0, 0, "go"]],
            }
        ],
    }
    section = city_route.to_section(trace)
    assert "## The whole route in automatic mode (#382)" in section
    assert "| `kerb_ramp` |" in section and "PASS" in section
    assert "3 of 3 pass marks are met." in section
    page = tmp_path / "results.md"
    page.write_text("# Results\n\nolder sections\n")
    city_route.update_file(page, section)
    once = page.read_text()
    assert once.count(city_route.START) == 1 and "older sections" in once
    city_route.update_file(page, section)
    twice = page.read_text()
    assert twice.count(city_route.START) == 1
    assert twice.count("## The whole route in automatic mode (#382)") == 1
