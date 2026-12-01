"""The stopping-distance speed cap: the speed it allows always fits a stop before the hazard, it
only ever lowers the tree's speed, and it never changes which branch fires."""

import math
import re
from dataclasses import replace
from pathlib import Path

import pytest
from mana_core.decision import (
    NARROW_PASSAGE,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
    stopping_cap_mps,
)
from mana_core.evaluate import run
from mana_core.scenarios import SCENARIOS

A, M = 0.5, 0.3
DISTANCES = [0.0, 0.2, 0.3, 0.31, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
LATENCIES = [0.0, 0.05, 0.2, 0.5, 1.0]
NOW = 100.0
TOP = 2.0
MOUNT = Mount(top_mps=TOP, reaction_s=0.2, decel_mps2=3.0)


def fits(v, d, t):
    return v * t + v * v / (2 * A) + M <= d + 1e-9


def test_the_stop_always_fits_and_the_cap_is_the_fastest_that_does():
    for d in DISTANCES:
        for t in LATENCIES:
            v = stopping_cap_mps(d, t, A, M)
            assert v >= 0.0
            if v > 0.0:
                assert fits(v, d, t)
                assert not fits(v * 1.001 + 1e-6, d, t)  # not slower than it has to be
            else:
                assert d <= M


def test_more_distance_never_lowers_the_cap_and_more_latency_never_raises_it():
    for t in LATENCIES:
        caps = [stopping_cap_mps(d, t, A, M) for d in DISTANCES]
        assert caps == sorted(caps)
    for d in DISTANCES:
        caps = [stopping_cap_mps(d, t, A, M) for t in LATENCIES]
        assert caps == sorted(caps, reverse=True)


def test_a_weaker_brake_or_a_bigger_margin_never_raises_the_cap():
    assert stopping_cap_mps(3.0, 0.2, 0.3, M) <= stopping_cap_mps(3.0, 0.2, 0.5, M)
    assert stopping_cap_mps(3.0, 0.2, A, 0.6) <= stopping_cap_mps(3.0, 0.2, A, 0.3)
    assert stopping_cap_mps(3.0, 0.2, 0.0, M) == 0.0 and stopping_cap_mps(math.nan, 0, A, M) == 0.0


def flat(c):
    for src in (Source.CAMERA, Source.DEPTH_CAMERA):
        c.on_ground(GroundReport(NOW, 0.9, src, Ground.FLAT, math.nan))
    c.on_motion(MotionReport(NOW, 0.9))


def decide(limits, distance, age=0.0, drop=False, mount=MOUNT):
    c = DecisionCore(limits, mount)
    flat(c)
    if drop:
        c.on_ground(GroundReport(NOW - age, 0.9, Source.DEPTH_CAMERA, Ground.DROP, distance))
    else:
        c.on_obstacle(ObstacleReport(NOW - age, 0.9, Source.LIDAR, distance))
    return c.tick(NOW)


@pytest.mark.parametrize("drop", [False, True])
def test_the_core_only_lowers_the_speed_and_keeps_the_branch_and_what_it_allows_fits(drop):
    off = Limits(brake_mps2=0.0)
    on = Limits(brake_mps2=A, margin_m=M)
    capped = 0
    for d in [0.5, 0.9, 1.2, 1.5, 2.0, 2.1, 2.5, 3.0, 4.0, 6.0]:
        for age in (0.0, 0.1, 0.3, 0.45):
            before, after = decide(off, d, age, drop), decide(on, d, age, drop)
            assert (after.mode, after.stop, after.reason) == (
                before.mode,
                before.stop,
                before.reason,
            )
            assert after.speed_limit <= before.speed_limit
            if after.stop:
                assert after.speed_limit == 0.0
            if after.speed_limit < before.speed_limit:
                capped += 1
                assert fits(after.speed_limit * TOP, d, MOUNT.reaction_s + age)
    assert capped > 0


def test_a_stop_stays_a_stop_and_no_top_speed_means_no_cap():
    assert decide(Limits(), 0.5).stop
    plain = decide(Limits(), 2.1, mount=Mount())
    assert plain == decide(Limits(brake_mps2=0.0), 2.1, mount=Mount())


def test_a_narrow_passage_is_beside_the_path_and_not_capped_for():
    # a doorway's walls beside the path (#308) slow the chair through the tree, not the cap
    for d in (0.5, 1.0, 2.1):
        ticks = []
        for limits in (Limits(), Limits(brake_mps2=0.0)):
            c = DecisionCore(limits, MOUNT)
            flat(c)
            c.on_obstacle(ObstacleReport(NOW, 0.9, Source.LIDAR, d, NARROW_PASSAGE))
            ticks.append(c.tick(NOW))
        assert ticks[0] == ticks[1]


def test_an_old_report_lowers_the_cap():
    fresh, stale = decide(Limits(), 2.1, 0.0), decide(Limits(), 2.1, 0.45)
    assert stale.speed_limit < fresh.speed_limit < 1.0


@pytest.mark.parametrize("name", SCENARIOS)
def test_scripted_scenarios_give_the_same_branches_and_speeds(name):
    # the scripted world has no top speed, so the cap is off in it: nothing there changes
    cap, none = (run(SCENARIOS[name], replace(Limits(), brake_mps2=b)) for b in (A, 0.0))
    assert [(s.mode, s.stop, s.speed_limit, s.reason) for s in cap.samples] == [
        (s.mode, s.stop, s.speed_limit, s.reason) for s in none.samples
    ]


@pytest.mark.parametrize("name", SCENARIOS)
def test_with_a_top_speed_the_cap_only_slows_and_the_stops_still_come(name):
    def drive(brake):
        return run(
            SCENARIOS[name],
            Limits(brake_mps2=brake),
            controller=lambda lim: DecisionCore(lim, MOUNT),
        )

    cap, none = drive(A), drive(0.0)
    assert {s.reason for s in cap.samples if s.stop} == {s.reason for s in none.samples if s.stop}
    assert not cap.mishaps or none.mishaps


def core_yaml_mount():
    """The chair's mount, read from the Gazebo config the core runs with."""
    path = Path(__file__).resolve().parents[1] / "src" / "mana_sim" / "config" / "core.yaml"
    keys = ("front_wheels_m", "front_tracks_m", "camera_m", "depth_camera_m", "lidar_m")
    keys += ("top_mps", "reaction_s", "decel_mps2")
    found = {k: float(re.search(rf"^\s*{k}:\s*([\d.]+)", path.read_text(), re.M)[1]) for k in keys}
    return Mount(**found)


def test_on_the_real_chair_mount_the_cap_binds_only_for_a_lidar_obstacle_about_3_m_away():
    """Said plainly in the PR and in Limits.brake_mps2: with the core.yaml mount (top 1.2 m/s,
    reaction 0.5 s, 3 m/s2) the cap is inert except for a lidar obstacle in a narrow band of
    distances (the tree has already slowed or stopped nearer); with no top speed (phone,
    scripted world) it is off."""
    mount = core_yaml_mount()
    assert (mount.top_mps, mount.reaction_s, mount.decel_mps2) == (1.2, 0.5, 3.0)
    off, on = Limits(brake_mps2=0.0), Limits()
    binds = []
    for age in (0.0, 0.1, 0.3):
        for k in range(0, 240):
            d = round(0.3 + 0.05 * k, 2)
            a, b = decide(off, d, age, mount=mount), decide(on, d, age, mount=mount)
            if a.speed_limit != b.speed_limit:
                binds.append(d)
            if a.speed_limit == 0.0 or d < 2.5:  # stopped or inside the tree's own slow zone
                assert b.speed_limit == a.speed_limit
    print(f"the cap differs for lidar obstacles at {min(binds):.2f} to {max(binds):.2f} m")
    assert binds and 2.5 <= min(binds) and max(binds) <= 3.6
    assert decide(on, 3.0, mount=Mount()) == decide(off, 3.0, mount=Mount())  # no top_mps: off


def test_on_a_faster_device_the_cap_binds_over_metres_so_it_stays():
    """Why the cap is kept although it is nearly inert on the chair: it plans for a fixed gentle
    brake, so its reach grows with the top speed while the tree's slow zone does not. The same
    mount at 2 m/s (a faster device) is capped from about 3.2 to 6 m, by up to 0.75 m/s; at the
    chair's 1.2 m/s only about 0.3 m, by 0.1 m/s (measured on main, 1 Dec)."""
    fast = replace(core_yaml_mount(), top_mps=2.0)
    off, on = Limits(brake_mps2=0.0), Limits()
    binds, cut = [], 0.0
    for k in range(0, 240):
        d = round(0.3 + 0.05 * k, 2)
        a, b = decide(off, d, mount=fast), decide(on, d, mount=fast)
        if a.speed_limit != b.speed_limit:
            binds.append(d)
            assert b.speed_limit < a.speed_limit and not b.stop
            cut = max(cut, (a.speed_limit - b.speed_limit) * fast.top_mps)
    assert max(binds) - min(binds) >= 2.0 and cut >= 0.5
