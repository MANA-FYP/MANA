"""The route check's marking (tools/route_check.py), on traces made up to look like the legs.
Pure Python: no ROS, no Gazebo. And the 3D camera reader on the campus's 15 degree slope."""

import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import route_check as rc  # noqa: E402
from mana_core.decision import ASK_DOWN, Command, Ground  # noqa: E402
from mana_sim.frames import SENSORS, SETTLED_CHASSIS_M, depth_mount  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402
from mana_sim import campus as cp  # noqa: E402

C = cp.build()
UP = C.upper - C.plaza  # the flight's height


def sample(t, x, y, z=None, yaw=math.pi / 2, mode=0, stop=False, limit=1.0, reason="Level ground",
           pitch=0.0):  # fmt: skip
    z = C.plaza + rc.SETTLED_M if z is None else z
    return rc.Sample(t, x, y, z, yaw, 0.0, pitch, mode, stop, limit, reason)


def trace(name, samples, outcome="reached", why="", said=(), messages=()):
    return rc.Trace(name, outcome, why, list(samples), list(messages), list(said))


def marks(tr):
    return {m.text: m for m in rc.check(tr, C)}


def ok(tr):
    return all(m.ok for m in rc.check(tr, C))


# ---- the legs are real places


def test_every_leg_starts_at_a_start_of_the_campus_and_has_marks():
    assert set(rc.CHECKS) == set(rc.LEGS)
    for leg in rc.LEGS.values():
        assert leg.start in C.starts, leg.name
        assert all(C.ground(*g) is not None for g in leg.goals), leg.name


def test_the_slope_is_fifteen_degrees_and_its_places_are_where_the_campus_has_it():
    ramps = {r.name: r for r in C.ramps}
    up = ramps["slope_up"]
    rise = up.z_high - up.z_low
    assert math.degrees(math.atan2(rise, up.y1 - up.y0)) == pytest.approx(15.0)
    assert rc.slope_xy(-6.5, rc.SLOPE_MID) == "up"
    assert rc.slope_xy(-6.5, rc.SLOPE_CREST + 1.0) == "deck"
    assert rc.slope_xy(-6.5, rc.SLOPE_DECK_END + 1.0) == "down"
    assert rc.slope_xy(0.0, rc.SLOPE_MID) == ""
    x, y, _, ground = C.starts["before_slope"]
    assert ground == pytest.approx(C.plaza) and rc.SLOPE_FOOT - y == pytest.approx(4.0)


# ---- the camera stand-in


@pytest.mark.parametrize(
    "start, ahead",
    [("before_upper_stairs", Ground.STAIRS_UP), ("upper_floor", Ground.STAIRS_DOWN),
     ("before_slope", Ground.RAMP), ("plaza", Ground.FLAT), ("terrace", Ground.FLAT),
     ("before_glass_door", Ground.FLAT)],
)  # fmt: skip
def test_the_oracle_names_the_ground_ahead_of_each_start(start, ahead):
    x, y, yaw, _ = C.starts[start]
    assert rc.oracle_ground(C, x, y, yaw) == ahead


def test_the_oracle_sees_the_drop_within_its_reach():
    assert (
        rc.oracle_ground(C, -19.0, 17.5, math.pi / 2) == Ground.DROP
    )  # the terrace edge, 2.5 m on


def test_the_oracle_calls_one_step_a_curb():
    x, y, yaw, _ = C.starts["before_curb_cut"]  # the plaza's curb, seen from the street
    assert rc.oracle_ground(C, x - 3.0, y, yaw) in (Ground.CURB, Ground.FLAT)
    assert rc.oracle_ground(C, -4.0, -8.0, math.pi / 2) == Ground.CURB


# ---- the people


def test_the_corridor_walker_goes_there_and_back_and_the_chair_can_meet_it():
    xs = [rc.walker_xy(C, "walker_corridor", t)[0] for t in range(0, 34)]
    assert xs[0] == pytest.approx(4.0) and max(xs) == pytest.approx(20.0, abs=1.1)
    assert rc.walker_xy(C, "walker_corridor", 34.0) == pytest.approx((4.0, 15.8), abs=0.01)
    back = [t for t in range(0, 34) if rc.walker_comes_back_past(C, "walker_corridor", t, 14.0)]
    assert back and all(17 <= t <= 33 for t in back)  # only on the way back, towards the chair


# ---- mishaps


def test_a_chair_on_the_flight_on_wheels_is_a_mishap_and_on_tracks_is_not():
    on = [sample(t * 0.1, 29.5, 8.5, mode=0) for t in range(5)]
    assert any("stairs on wheels" in m for m in rc.mishaps(C, on))
    assert not rc.mishaps(C, [replace(s, mode=1) for s in on])


def test_a_drop_in_height_is_a_fall_and_a_flight_of_steps_is_not():
    fell = [sample(0.0, 0, 0, z=1.0), sample(0.3, 0, 0, z=0.4)]
    assert any("fell" in m for m in rc.mishaps(C, fell))
    down = [sample(0.5 * i, 29.5, 11.0 - i, z=1.0 - 0.18 * i, mode=1) for i in range(6)]
    assert not rc.mishaps(C, down)


def test_the_front_against_glass_is_a_hit_and_a_stop_short_of_it_is_not():
    against = sample(0.0, 20.55, 15.5, yaw=0.0, z=C.floor + rc.SETTLED_M)  # front at 21.02
    short = replace(against, x=20.0)  # front at 20.47
    assert any("glass" in m for m in rc.mishaps(C, [against]))
    assert not rc.mishaps(C, [short])


def test_a_chair_on_its_side_is_a_mishap():
    s = sample(0.0, 0, 0)
    assert any("tipped" in m for m in rc.mishaps(C, [replace(s, roll=1.2)]))


# ---- the legs


def glass_trace(gap=0.25, hold=9.0, outcome="held"):
    x = rc.GLASS_X - gap - 0.47
    z = C.floor + rc.SETTLED_M
    run = [sample(i * 0.1, 17 + i * 0.05, 15.5, z=z, yaw=0.0) for i in range(60)]
    stop = [sample(6 + i * 0.1, x, 15.5, z=z, yaw=0.0, stop=True, limit=0.0,
                   reason="Obstacle ahead, stopping") for i in range(int(hold * 10))]  # fmt: skip
    return trace("glass_door", run + stop, outcome)


def test_the_glass_door_leg_passes_when_the_chair_stops_short_and_holds():
    assert ok(glass_trace())


def test_the_glass_door_leg_fails_when_the_stop_does_not_hold_or_the_chair_goes_through():
    assert not marks(glass_trace(hold=2.0, outcome="timeout"))["holds a stop (at least 5 s)"].ok
    assert not ok(glass_trace(gap=-0.1))


def flight_trace(down=False, mode=1, ask=True):
    """Up or down the flight: a sample every 0.5 s, the height following the treads."""
    r = C.variation.riser_m
    out, t = [], 0.0
    ys = [cp.UPPER_STAIRS_Y - 2.0 + 0.4 * i for i in range(int((rc.TOP_Y + 3 - 6.0) / 0.4))]
    if down:
        ys = ys[::-1]
    for y in ys:
        n = max(0, min(cp.UPPER_RISERS, int((y - cp.UPPER_STAIRS_Y) / cp.TREAD) + 1))
        reason = "Stairs ahead, changing to tracks"
        m = mode if cp.UPPER_STAIRS_Y - 2.0 <= y <= rc.TOP_Y + 1.0 else 0
        out.append(sample(t, 29.5, y, z=C.plaza + n * r + rc.SETTLED_M, mode=m,
                          yaw=-math.pi / 2 if down else math.pi / 2, reason=reason))  # fmt: skip
        t += 0.5
    return out


def test_the_stairs_up_leg_passes_on_tracks_and_fails_on_wheels():
    assert ok(trace("stairs_up", flight_trace()))
    wheels = marks(trace("stairs_up", flight_trace(mode=0)))
    assert not wheels["tracks on every sample on the flight"].ok
    assert not wheels["no mishap (a fall, a hit, wheels on the stairs)"].ok


def test_the_stairs_up_leg_fails_when_the_chair_never_gets_up():
    tr = trace("stairs_up", flight_trace()[:8], "timeout", "after 240 s")
    assert not marks(tr)["reaches the upper floor"].ok


def down_trace(yes_at=12.0, wait=True):
    flight = flight_trace(down=True)
    asking = [sample(i * 0.5, 29.5, rc.TOP_Y + 1.5, yaw=-math.pi / 2, stop=True, limit=0.0,
                     reason=ASK_DOWN, z=C.upper + rc.SETTLED_M) for i in range(24)]  # fmt: skip
    shift = 12.0
    moving = [replace(s, t=s.t + shift) for s in flight[flight_trace(down=True).index(flight[5]) :]]
    return trace("stairs_down", asking + moving, said=[(yes_at, Command.YES)] if wait else [])


def test_the_stairs_down_leg_asks_waits_for_the_yes_and_goes_down_on_tracks():
    result = marks(down_trace())
    assert all(m.ok for m in result.values()), result
    assert not marks(down_trace(wait=False))["does not go over the edge before the yes"].ok


def slope_trace(slide=0.0, rate=0.2, limit=0.3, mode=0, stop_and_go=True):
    """Up the way up at `rate` m/s of its length, STOP half way, held 3 s, GO, then on to the
    far foot. The chair slides back `slide` m while stopped."""
    out, t, y = [], 0.0, rc.SLOPE_FOOT - 3.0
    said, stopped = [], False
    while y < rc.SLOPE_FAR + 2.0:
        z = C.plaza + rc.SETTLED_M
        part = rc.slope_xy(-6.5, y)
        if part == "up":
            z += (y - rc.SLOPE_FOOT) * math.tan(math.radians(15))
        elif part == "deck":
            z += cp.SLOPE_RISE_M
        elif part == "down":
            z += cp.SLOPE_RISE_M - (y - rc.SLOPE_DECK_END) * math.tan(math.radians(15))
        mid = part == "up" and z - rc.SETTLED_M - C.plaza >= 0.4
        if mid and not stopped and stop_and_go:
            stopped = True
            said.append((t, Command.STOP))
            for k in range(30):  # 3 s standing still, then slipping back by `slide`
                yy = y - slide * (k + 1) / 30
                out.append(sample(t, -6.5, yy, z=z, stop=True, limit=0.0, reason="Stopped by you",
                                  pitch=-0.26))  # fmt: skip
                t += 0.1
            said.append((t, Command.GO))
        out.append(sample(t, -6.5, y, z=z, limit=limit if part in ("up", "down") else 1.0,
                          mode=mode, pitch=-0.26 if part == "up" else 0.0,
                          reason="Ramp ahead, slowing down"))  # fmt: skip
        y += rate * 0.1
        t += 0.1
    return trace("slope", out, said=said)


def test_the_slope_leg_passes_slow_with_a_stop_and_a_restart():
    result = marks(slope_trace())
    assert all(m.ok for m in result.values()), result


def test_the_slope_leg_fails_when_it_is_not_slow_slides_back_or_goes_on_tracks():
    assert not marks(slope_trace(limit=1.0))["slow on the slope (speed limit 0.3 of top)"].ok
    assert not marks(slope_trace(slide=0.4))["holds a stop on the slope, without rolling back"].ok
    assert not marks(slope_trace(mode=1))["stays on wheels"].ok
    no_stop = marks(slope_trace(stop_and_go=False))
    assert not no_stop["restarts on the slope after GO"].ok


def people_trace(react=True, drive_on=False):
    """The chair drives east along the corridor; the person walks west towards it."""
    out, x = [], 2.0
    z = C.floor + rc.SETTLED_M
    for i in range(600):
        t = 23.0 + i * 0.1
        px = rc.walker_xy(C, "walker_corridor", t)[0]
        near = 0.0 < px - (x + 0.47) < 3.0
        stop = react and near and not drive_on
        limit = 0.0 if stop else (0.3 if near and react else 1.0)
        why = "Obstacle ahead, stopping" if stop else "Level ground"
        out.append(sample(t, x, 15.5, z=z, yaw=0.0, stop=stop, limit=limit, reason=why))
        x += 0.0 if stop else 0.03
    return trace("corridor_people", out, "reached", "at 60 s")


def test_the_corridor_leg_wants_the_person_met_and_the_chair_slowed():
    assert all(m.ok for m in marks(people_trace()).values()), marks(people_trace())
    ignoring = marks(people_trace(react=False))
    assert not ignoring["slows or stops for a person ahead within 3 m"].ok


def test_the_classroom_leg_wants_no_stop_on_the_way():
    run = [sample(i * 0.1, 22.0 - i * 0.03, 9.5, yaw=math.pi, z=C.floor + rc.SETTLED_M)
           for i in range(100)]  # fmt: skip
    assert ok(trace("classroom_out", run))
    halt = [
        replace(s, stop=True, speed_limit=0.0, reason="Obstacle ahead, stopping")
        for s in run[40:60]
    ]
    assert not ok(trace("classroom_out", run[:40] + halt + run[60:]))


def test_a_leg_with_no_trace_fails_and_the_summary_counts_it():
    result = rc.summary({"glass_door": glass_trace()}, C)
    assert result["total"] == len(rc.LEGS) and result["passed"] == 1
    first = result["legs"][0]
    assert not first["passed"] and first["outcome"] == "not played"
    assert rc.table(result).startswith("\n")


def test_a_trace_survives_the_json_file():
    tr = glass_trace()
    tr.messages = [(1.0, "Obstacle ahead, stopping")]
    back = rc.trace_from_json(rc.trace_to_json(tr))
    assert back.samples == tr.samples and back.outcome == "held"
    assert [m.ok for m in rc.check(back, C)] == [m.ok for m in rc.check(tr, C)]


def test_stops_and_decisions_are_read_from_the_samples():
    s = glass_trace().samples
    (stop,) = rc.stops(s)
    assert stop.reason == "Obstacle ahead, stopping" and stop.held_s == pytest.approx(8.9)
    assert [d["reason"] for d in rc.decisions(s)] == ["Level ground", "Obstacle ahead, stopping"]


# ---- the 3D camera reader on the 15 degree slope

AXLE_M = 0.3  # as tests/test_sim_route_depth.py


def sim_camera():
    """The chair's 3D camera: its size and field of view from the model, its mount from frames."""
    model = (ROOT / "src" / "mana_sim" / "models" / "mana_chair" / "model.sdf").read_text()
    block = re.search(r'<sensor name="depth_camera".*?</sensor>', model, re.S).group(0)
    hfov = float(re.search(r"<horizontal_fov>([\d.]+)", block).group(1))
    cols = int(re.search(r"<width>(\d+)", block).group(1))
    rows = int(re.search(r"<height>(\d+)", block).group(1))
    height, pitch = depth_mount()
    return dp.Camera.from_fov(cols, rows, hfov, height, pitch)


def read_over_the_slope(deg):
    """The reading at every 25 cm over the slope, wheels, the chair pitched by its two axles:
    how many frames are neither level ground nor a ramp. The slope is the campus's, but at deg."""
    run = cp.SLOPE_RISE_M / math.tan(math.radians(deg))
    ys = np.arange(0.0, 40.0, 0.005)
    p = C.plaza
    up = np.clip((ys - cp.SLOPE_Y) / run, 0, 1) * cp.SLOPE_RISE_M
    down = np.clip((ys - (cp.SLOPE_Y + run + cp.SLOPE_DECK_M)) / run, 0, 1) * cp.SLOPE_RISE_M
    table = p + up - down

    def height(y):
        return table[np.clip(np.round(np.asarray(y) / 0.005).astype(int), 0, len(ys) - 1)]

    cam = sim_camera()
    rows, cols = round(2 * cam.cy + 1), round(2 * cam.cx + 1)
    mx, _y, mz, *_ = SENSORS["depth_link"]
    bad = []
    for y in np.arange(8.0, cp.SLOPE_Y + 2 * run + cp.SLOPE_DECK_M + 2.0, 0.25):
        rear, front = height(np.array([y - AXLE_M, y + AXLE_M]))
        pitch = -math.atan2(front - rear, 2 * AXLE_M)
        cy = y + mx * math.cos(pitch) + mz * math.sin(pitch)
        cz = (rear + front) / 2 + SETTLED_CHASSIS_M["wheels"] - mx * math.sin(pitch)
        cz += mz * math.cos(pitch)
        floor = height(np.array([cy]))[0]
        seen = replace(cam, height_m=cz - floor, pitch_rad=cam.pitch_rad + pitch)
        image = syn.render(lambda a, cy=cy, floor=floor: height(cy + a) - floor, seen, rows, cols)
        r = dp.read_ground(image, cam, chair_pitch_rad=pitch)
        if r.ground not in (dp.FLAT, dp.RAMP):
            bad.append((round(float(y), 2), r.ground))
    return bad


@pytest.mark.parametrize("deg", [5, 12])
def test_the_reader_reads_a_slope_up_to_12_degrees_as_a_ramp(deg):
    bad = read_over_the_slope(deg)
    assert len(bad) <= 1, bad  # the one known stray frame at the far foot (the reader's README)


@pytest.mark.xfail(strict=True, reason="a slope over the reader's steep/4 (14 degrees) is no ramp")
def test_the_reader_reads_the_campuss_15_degree_slope_as_a_ramp():
    assert len(read_over_the_slope(15)) <= 1
