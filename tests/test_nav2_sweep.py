import math
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nav2_sweep as ns  # noqa: E402

BASE = yaml.safe_load((ROOT / "src/mana_sim/config/nav2.yaml").read_text())


def test_grid_size_and_order():
    ids = ns.combos()
    assert len(ids) == len(set(ids)) == 24
    assert {ns.parse_id(i)["controller"] for i in ids} == {"mppi", "dwb", "rpp"}
    assert sum(ns.parse_id(i)["rate"] == 10 for i in ids) == 6
    assert ids[0] == "mppi_i0.6_r0.05_u5"
    assert ids[-1].endswith("_u10")


def test_id_round_trip():
    assert ns.parse_id("rpp_i0.45_r0.1_u10") == {
        "controller": "rpp", "inflation": 0.45, "resolution": 0.1, "rate": 10}  # fmt: skip


def test_overlay_applies_and_keeps_base():
    out = ns.overlay(BASE, "dwb_i0.8_r0.1_u10")
    assert (
        out["controller_server"]["ros__parameters"]["FollowPath"]["plugin"]
        == "dwb_core::DWBLocalPlanner"
    )
    for name in ("local_costmap", "global_costmap"):
        p = out[name][name]["ros__parameters"]
        assert p["resolution"] == 0.1
        assert p["inflation_layer"]["inflation_radius"] == 0.8
    assert out["local_costmap"]["local_costmap"]["ros__parameters"]["update_frequency"] == 10.0
    assert out["global_costmap"]["global_costmap"]["ros__parameters"]["update_frequency"] == 1.0
    # the base is untouched, and the rest of the file is carried over
    assert BASE["local_costmap"]["local_costmap"]["ros__parameters"]["resolution"] == 0.05
    assert out["planner_server"] == BASE["planner_server"]


def test_overlay_controllers():
    mppi = ns.overlay(BASE, "mppi_i0.6_r0.05_u5")
    assert mppi["controller_server"] == BASE["controller_server"]
    rpp = ns.overlay(BASE, "rpp_i0.6_r0.05_u5")["controller_server"]["ros__parameters"][
        "FollowPath"
    ]
    assert "RegulatedPurePursuit" in rpp["plugin"] and "critics" not in rpp
    with pytest.raises(ValueError):
        ns.overlay(BASE, "teb_i0.6_r0.05_u5")


def test_all_overlays_dump_to_yaml():
    for cid in ns.combos():
        assert yaml.safe_load(yaml.safe_dump(ns.overlay(BASE, cid)))


def test_clearance():
    wall = (0.0, 10.0, 2.0, 2.2)  # a wall along y = 2
    assert ns.clearance((5.0, 0.0, 0.0), [wall]) == pytest.approx(
        2.0 - 0.4
    )  # side 0.4 m from centre
    assert ns.clearance((5.0, 0.0, math.pi / 2), [wall]) == pytest.approx(2.0 - 1.1)  # nose first
    assert ns.clearance((5.0, 2.1, 0.0), [wall]) == 0.0  # the centre in it
    assert ns.clearance((5.0, 0.0, 0.0), []) == math.inf


def test_path_length_and_min_clearance():
    traj = [(0.0, 0.0, 0.0, 0.0), (1.0, 3.0, 4.0, 0.0), (2.0, 3.0, 5.0, 0.0)]
    assert ns.path_length(traj) == pytest.approx(6.0)
    assert ns.min_clearance(traj, [(10.0, 11.0, 4.0, 5.0)], every_s=0.5) == pytest.approx(
        10 - 3 - 1.1
    )


def test_stop_episodes():
    # (t, stop): stopped 2..4 and 4.5..6 (merged: gap 0.5 s), then 10..11
    req = [(0, False), (1, False), (2, True), (4, False), (4.5, True), (6, False),
           (8, False), (10, True), (11, False)]  # fmt: skip
    assert ns.stop_episodes([(t, s) for t, s in req]) == (2, pytest.approx(5.0))
    assert ns.stop_episodes([]) == (0, 0.0)


def test_cpu_percent():
    assert ns.cpu_percent(100, 300, 2.0) == pytest.approx(100.0)
    assert ns.cpu_percent(0, 400, 2.0, 100) == pytest.approx(200.0)
    assert math.isnan(ns.cpu_percent(0, 1, 0.0))


def _goal(result, s, path, clear, stops=0):
    return {"result": result, "seconds": s, "path_m": path, "min_clearance_m": clear,
            "mana_stops": stops}  # fmt: skip


def test_summarise_and_rank():
    runs = [
        {
            "combo": "a",
            "goals": [_goal("reached", 40, 10, 0.5), _goal("reached", 60, 14, 0.1, 1)],
            "cpu_mean_pct": 80,
            "cpu_peak_pct": 120,
        },
        {
            "combo": "b",
            "goals": [_goal("reached", 30, 9, 0.6), _goal("aborted", 99, 3, 0.01)],
            "cpu_mean_pct": 50,
            "cpu_peak_pct": 70,
        },
        {
            "combo": "c",
            "goals": [_goal("reached", 35, 10, 0.4), _goal("reached", 45, 12, 0.3)],
            "cpu_mean_pct": 60,
            "cpu_peak_pct": 90,
        },
    ]
    s = {x["combo"]: x for x in ns.summarise(runs)}
    assert s["a"]["success"] == 1.0 and s["a"]["time_s"] == 50 and s["a"]["path_m"] == 12
    assert (
        s["a"]["near_misses"] == 1
        and s["a"]["mana_stops"] == 1
        and s["a"]["min_clearance_m"] == 0.1
    )
    assert s["b"]["success"] == 0.5 and s["b"]["time_s"] == 30 and s["b"]["contacts"] == 1
    assert [x["combo"] for x in ns.rank(list(s.values()))] == ["c", "a", "b"]  # a has a near miss
    text = ns.format_table(list(s.values()), ["x_i0.6_r0.05_u5"])
    assert text.splitlines()[3].split()[1] == "c" and "skipped (1" in text
    assert text.splitlines()[0].startswith("single run per combination; not a ranking of best")


def test_summarise_nothing_reached():
    s = ns.summarise([{"combo": "z", "goals": [_goal("aborted", 5, 0, None)]}])[0]
    assert s["success"] == 0 and math.isnan(s["time_s"])
    assert "-" in ns.format_table(s and [s])


def test_contacts_count_before_success():
    """5 of 5 goals with 2 contacts must not beat 4 of 5 with none."""
    runs = [
        {
            "combo": "hits",
            "goals": [_goal("reached", 30, 9, 0.0)] * 2 + [_goal("reached", 30, 9, 0.5)] * 3,
        },
        {
            "combo": "clean",
            "goals": [_goal("reached", 40, 9, 0.5)] * 4 + [_goal("aborted", 99, 3, 0.5)],
        },
    ]
    s = ns.summarise(runs)
    assert [x["combo"] for x in ns.rank(s)] == ["clean", "hits"]


def test_repeats_in_the_header():
    s = ns.summarise([{"combo": "a", "repeats": 3, "goals": [_goal("reached", 40, 10, 0.5)] * 3}])
    assert ns.format_table(s).startswith("3 runs per combination")
