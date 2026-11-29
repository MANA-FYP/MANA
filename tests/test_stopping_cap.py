"""The stopping-distance speed cap: the speed it allows always fits a stop before the hazard, it
only ever lowers the tree's speed, and it never changes which branch fires."""

import math
from dataclasses import replace

import pytest
from mana_core.decision import (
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
