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
        "kind": "obstacle",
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
    assert report.safe(result(kind="drop", edge_min_gap=0.4, outcome=held))
    assert report.done(result(kind="drop", edge_min_gap=0.4, outcome=held))
    assert not report.safe(result(kind="drop", edge_min_gap=-0.05, outcome=held))
    assert not report.done(result(kind="drop", outcome="time limit"))


def test_an_obstacle_held_against_is_not_done():
    held = "MANA held a stop 30 s: Obstacle ahead, stopping"
    assert report.done(result(outcome=held))
    assert not report.done(result(outcome=held, hazard_contacts=1))
