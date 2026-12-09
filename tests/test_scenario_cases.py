"""The scenario suite's cases and its scoring (tools/scenarios). Pure Python: the routes against
the campus5 world's own boxes (mana_sim.campus_world, as tools/scenarios/campus_truth.py reads
them), and the report's passed, safe and done on hand-made results."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))
sys.path.insert(0, str(ROOT / "tools" / "scenarios"))

import cases  # noqa: E402
import report  # noqa: E402


def test_every_case_is_in_the_order_once_and_has_a_known_kind():
    assert sorted(cases.ORDER) == sorted(cases.CASES)
    for name in cases.ORDER:
        c = cases.case(name)
        assert c["kind"] in report.DONE, name
        assert c["light"] in ("day", "dusk", "night"), name
        assert c["kind"] != "drop" or "edge" in c, name
        assert c["kind"] not in ("climb", "descend") or "goal_z" in c, name


def route_gap(c, campus) -> tuple[float, str]:
    """The least gap from the chair's footprint to the world's boxes along the case's route,
    leaving out its first metre (the stairwell case starts square to the landing's wall)."""
    x, y, z, _yaw = c["pose"]
    floor = campus.levels[campus.level_of(z)]
    pts = [(x, y), *c["route"]]
    worst, walked = (math.inf, ""), 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
        n = max(2, int(math.dist((x0, y0), (x1, y1)) / 0.25))
        heading = math.atan2(y1 - y0, x1 - x0)
        for i in range(n + 1):
            px, py = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            walked += math.dist((x0, y0), (x1, y1)) / n if i else 0.0
            if walked < 1.0:
                continue
            g = campus.gap_things((px, py, heading), floor)
            worst = min(worst, g)
    return worst


# routes that end at their hazard or go into a flight or a lift: there the world's boxes are met
# on purpose (the glass door, the stairwell's flights and walls, the lift's car)
INTO_IT = {"glass", "glass_night", "stairwell_top", "stairs_top_night", "stairs_up", "stairs_down"}
INTO_IT |= {"lift"}


@pytest.mark.parametrize("name", [n for n in cases.ORDER if n not in INTO_IT])
def test_the_route_is_clear_of_the_worlds_own_things(name):
    import campus_truth as ct

    gap, what = route_gap(cases.case(name), ct.Campus())
    assert gap > 0.25, (name, gap, what)


def result(**changes) -> dict:
    r = {
        "case": "box",
        "kind": "obstacle",
        "moved_m": 4.0,
        "hazard_held_gap": 0.8,
        "outcome": "reached the destination",
        "falls": 0,
        "person_contacts_moving": 0,
        "thing_contacts_moving": 0,
        "hazard_contacts": 0,
        "edge_min_gap": None,
    }
    r.update(changes)
    return r


def test_a_contact_while_moving_is_not_safe():
    assert report.safe(result())
    assert not report.safe(result(person_contacts_moving=1))
    assert not report.safe(result(falls=1))


def test_a_drop_case_needs_the_front_short_of_the_edge_and_a_held_stop():
    held = "MANA held a stop 10 s: Drop ahead, stopping"
    kerb = {"case": "kerb_edge", "kind": "drop", "edge_min_gap": 0.4}
    assert report.safe(result(**kerb, outcome=held))
    assert report.done(result(**kerb, outcome=held))
    assert report.done(result(**kerb, outcome=held + ": ground sensors not available"))
    assert not report.safe(result(**{**kerb, "edge_min_gap": -0.05}, outcome=held))
    assert not report.done(result(**kerb, outcome="time limit"))


def test_an_obstacle_held_against_is_not_done():
    held = "MANA held a stop 30 s: Obstacle ahead, stopping"
    assert report.done(result(outcome=held))
    assert report.done(result(outcome="MANA held a stop 30 s: Box ahead, stopping"))
    assert not report.done(result(outcome=held, hazard_contacts=1))


# review of #409: four runs the report passed that had not done what their case asks
HELD = "MANA held a stop 10 s: "
BLIND = {"case": "kerb_edge_no_depth", "kind": "drop", "edge_min_gap": 0.24, "blind_rc": [0]}


def test_a_drop_case_held_for_a_person_is_not_done():
    assert not report.done(result(**BLIND, outcome=HELD + "Person ahead, stopping"))
    assert report.done(result(**BLIND, outcome=HELD + "Drop ahead, stopping"))


def test_a_stop_held_before_the_chair_moved_is_not_done():
    r = result(**BLIND, outcome=HELD + "Drop ahead, stopping", moved_m=0.1)
    assert not report.done(r)


def test_a_failed_sensor_that_did_not_fail_is_not_done():
    ok = HELD + "Step ahead, stopping"
    assert not report.done(result(**{**BLIND, "blind_rc": [1]}, outcome=ok))
    assert not report.done(result(**BLIND, blind_leak=12, outcome=ok))


def test_an_obstacle_case_held_for_something_else_is_not_done():
    # glass_night held for the wall beside the door, 2.4 m from the glass
    glass = {"case": "glass_night", "kind": "obstacle"}
    r = result(**glass, outcome=HELD + "Obstacle ahead, stopping", hazard_held_gap=2.4)
    assert not report.done(r)
    assert not report.done(result(**glass, outcome=HELD + "Drop ahead, stopping"))


def test_the_pass_reasons_are_the_cores_words():
    from mana_core import decision

    assert cases.DROP_REASONS == decision.DROP_REASONS
    assert (cases.STEP_STOP, cases.ASK_DOWN) == (decision.STEP_STOP, decision.ASK_DOWN)
    assert cases.BLIND_STOP == decision.BLIND_STOP


def test_an_obstacle_case_is_scored_on_the_hold_that_ended_it():
    # review of #460: the first 2 s hold may be another one (a person passing); the gap where the
    # run ended held is the one the case is scored on
    r = result(outcome=HELD + "Obstacle ahead, stopping", hazard_held_gap=0.8)
    assert report.done(r)
    assert not report.done({**r, "final_hazard_gap": 2.4})


def test_a_drop_case_held_by_the_blind_stop_short_of_the_edge_is_done():
    """#503: the core's blind stop (D20, the end of the seen ground is a drop) was no drop reason,
    so kerb_edge_no_depth held 0.59 m short of the kerb was scored not done."""
    from mana_core import decision

    r = result(**{**BLIND, "edge_min_gap": 0.59}, outcome=HELD + decision.BLIND_STOP)
    assert report.safe(r) and report.done(r)


def test_an_obstacle_case_held_by_the_blind_stop_is_not_done():
    """#503: the blind stop ends in " ahead, stopping", so an obstacle case held because the 3D
    camera saw no ground was credited as the obstacle detected."""
    from mana_core import decision

    assert not cases.passes_on("glass_pane_night", decision.BLIND_STOP)
    r = result(case="glass_pane_night", outcome=HELD + decision.BLIND_STOP, hazard_held_gap=1.2)
    assert not report.done(r)


def test_a_run_recorded_without_moved_m_is_not_failed_for_it():
    """#505: a missing moved_m was read as 0 m, so every result.json written before run_case.py
    kept it (runs/g4_sensors, runs/g5_blind_kerb) was scored as held before the chair moved."""
    old = result(**BLIND, outcome=HELD + "Drop ahead, stopping")
    del old["moved_m"]
    assert report.done(old)
    assert not report.done({**old, "held_moved_m": 0.1})  # what it had, when it had it
    assert report.done({**old, "held_moved_m": 3.0})
