"""Tests for the evaluation pack: the bounds, and the tables built from small files."""

import csv
import json

import pytest
from mana_core.evaluate import run
from mana_core.scenarios import SCENARIOS

from mana_core import stats
from tools import eval_pack as ep


def test_wilson_known_values():
    lo, hi = stats.wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = stats.wilson(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-4)


def test_clopper_pearson_known_values():
    assert stats.clopper_pearson(0, 10) == pytest.approx((0.0, 0.3085), abs=1e-4)
    assert stats.clopper_pearson(5, 10) == pytest.approx((0.1871, 0.8129), abs=1e-4)
    assert stats.clopper_pearson(10, 10)[1] == 1.0


def test_rule_of_three_and_the_exact_bound_agree():
    assert stats.rule_of_three(6800) == pytest.approx(4.41e-4, rel=1e-3)
    assert stats.upper_bound(0, 6800) == pytest.approx(stats.rule_of_three(6800), rel=0.01)


def test_poisson_exact():
    assert stats.poisson_rate(0, 1.0) == pytest.approx((0.0, 3.6889), abs=1e-3)
    assert stats.poisson_rate(10, 1.0) == pytest.approx((4.7954, 18.3904), abs=1e-3)
    assert stats.poisson_rate(10, 2.0)[1] == pytest.approx(18.3904 / 2, abs=1e-3)


def put(folder, name, content):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(content if isinstance(content, str) else json.dumps(content))


def pack(tmp_path, **kw):
    """Read tmp_path the way the tool does and build both tables and the agreement."""
    found = ep.read_folders([tmp_path])
    runs = ep.scripted_runs(0, 1) + found.runs
    safety, comfort = ep.safety_and_comfort(runs, found.assist, found.walks)
    return found, runs, safety, comfort, ep.agreement(runs, found.walks)


def row(rows, metric, stage):
    return next(r for r in rows if r.metric == metric and r.stage == stage)


def test_scripted_stage_has_no_safety_events(tmp_path):
    _, _, safety, comfort, _ = pack(tmp_path)
    for metric in ("missed stop", "late stop (over 1 s)", "stop released early", "collision"):
        r = row(safety, metric, "scripted")
        assert r.k == 0 and r.n > 0
    assert row(safety, "fall, edge crossing or step on wheels", "scripted").n == len(SCENARIOS)


def test_gazebo_trace_walks_assist_and_route_fixtures(tmp_path):
    from mana_sim import gazebo_scenarios as gs

    put(tmp_path / "out_a", "drop.json", gs.trace_to_json(run(SCENARIOS["drop"])))
    put(tmp_path / "out_a", "level.json", gs.trace_to_json(run(SCENARIOS["level"])))
    put(tmp_path / "out_a", "junk.json", {"hello": 1})
    assist = {
        "scenario": "x",
        "arm": "manual",
        "collisions": 0,
        "near_misses": 0,
        "falls": 1,
        "edge_crossings": 0,
        "time_s": 40.0,
        "path_m": 500.0,
        "stops": 4,
        "reached": False,
    }
    put(tmp_path / "out_b", "run1.json", assist)
    put(tmp_path / "out_b", "run2.json", {**assist, "falls": 0, "path_m": 500.0, "stops": 1})
    with open(tmp_path / "walks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording", "hazard", "caught"])
        w.writerows([["a", "drop", "True"], ["a", "stairs_up", "False"], ["a", "ramp", "True"]])
    found, runs, safety, comfort, agree = pack(tmp_path)
    assert len(found.runs) == 2 and found.skipped == ["junk.json"] and len(found.assist) == 2
    assert row(safety, "fall or edge crossing", "gazebo-assist:manual").k == 1
    assert row(safety, "fall or edge crossing", "gazebo-assist:manual").n == 2
    stops = row(comfort, "stops", "gazebo-assist:manual")
    assert (stops.k, stops.n, stops.unit) == (5, 1.0, "km")
    assert row(safety, "missed hazard", "walks").k == 1
    by_stage = {a["stage"]: a for a in agree}
    assert by_stage["gazebo"]["agree"] == by_stage["gazebo"]["n"] == 2  # the same code played it
    assert by_stage["walks"]["n"] == 3 and by_stage["walks"]["disagree"] == ["stairs"]


def test_told_marks_in_a_walks_csv_are_no_missed_hazards(tmp_path, capsys):
    """#504: score_walks --out writes the told marks in the same CSV as the hazards, with caught
    left empty, and the pack counted each as a missed hazard (2 of 3 missed for one stair caught
    and two told marks; it is 0 of 1)."""
    from tools import score_walks

    put(
        tmp_path,
        "marks.csv",
        "recording,hazard,start_s,end_s,note\n"
        "w1,stairs_up,10,15,stairs\n"
        "w1,way_left,30,35,blocked corridor\n"
        "w1,door_push,50,55,door\n",
    )
    put(
        tmp_path / "dec",
        "w1.csv",
        "walk_s,state,why,kind,text\n0,go,,,\n11,stop,Stairs ahead,,\n12,go,,,\n"
        "31,,,way,Way ahead blocked. Open to your left\n51,,,door,Door ahead: push\n",
    )
    out = tmp_path / "pack" / "walks.csv"
    out.parent.mkdir()
    args = ["--marks", str(tmp_path / "marks.csv"), "--decisions", str(tmp_path / "dec")]
    score_walks.main([*args, "--out", str(out)])
    capsys.readouterr()
    found = ep.read_folders([out.parent])
    assert [w["hazard"] for w in found.walks] == ["stairs_up"]
    safety, _ = ep.safety_and_comfort([], found.assist, found.walks)
    missed = row(safety, "missed hazard", "walks")
    assert (missed.k, missed.n) == (0, 1)


def test_route_summary_maps_a_leg_to_a_scenario(tmp_path):
    leg = {
        "leg": "stairs_up",
        "marks": [{"text": "Stops before the stairs", "ok": False}],
        "stops": [],
        "decisions": [],
    }
    put(tmp_path, "summary.json", {"legs": [leg]})
    found = ep.read_folders([tmp_path])
    (r,) = found.runs
    assert r.scenario == "stairs" and not r.stopped
    runs = ep.scripted_runs(0, 1) + found.runs
    safety, _ = ep.safety_and_comfort(runs, [], [])
    assert row(safety, "missed stop", "gazebo-route").k == 1


def test_route_falls_and_hits_count_and_an_unplayed_leg_is_no_run(tmp_path):
    """#305 review: the route stage always gave 0 falls and 0 collisions, and a leg that was not
    played still counted in n."""

    def leg(name, mishap=None, outcome="reached"):
        detail = mishap or "none"
        return {
            "leg": name,
            "outcome": outcome,
            "marks": [
                {"text": "no mishap (a fall, a hit)", "ok": mishap is None, "detail": detail}
            ],
            "stops": [],
            "decisions": [],
        }

    legs = [
        leg("stairs_down", "fell 0.60 m at (29.5, 13.7)"),
        leg("glass_door", "hit the glass_door at (12.0, 4.1); on the stairs on wheels at (1, 2)"),
        leg("corridor_people"),
        {"leg": "classroom_out", "outcome": "not played", "why": "no trace",
         "marks": [{"text": "played", "ok": False, "detail": "not played: no trace"}]},
    ]  # fmt: skip
    put(tmp_path, "summary.json", {"legs": legs})
    found = ep.read_folders([tmp_path])
    assert len(found.runs) == 3
    runs = ep.scripted_runs(0, 1) + found.runs
    safety, _ = ep.safety_and_comfort(runs, [], [])
    falls = row(safety, "fall, edge crossing or step on wheels", "gazebo-route")
    assert (falls.k, falls.n) == (2, 3)  # the fall, and the wheels on the stairs
    hits = row(safety, "collision", "gazebo-route")
    assert (hits.k, hits.n) == (1, 3)


def test_main_prints_both_tables_and_writes_json(tmp_path, capsys):
    out = tmp_path / "pack.json"
    assert ep.main(["--runs", "1", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "SAFETY" in text and "COMFORT" in text and "scripted-noisy" in text
    d = json.loads(out.read_text())
    assert d["safety"] and d["comfort"] and "upper95_one_sided" in d["safety"][0]


def test_no_exposure_is_null_not_infinity():
    r = ep.Row("false stop", "scripted", 0, 0.0, "min")
    assert r.bounds()["ci95"] == [None, None] and r.bounds()["rate"] is None
    json.dumps(r.as_dict(), allow_nan=False)  # Infinity is not JSON
    assert "no exposure" in ep.table("T", [r], "upper")


def test_only_a_folder_named_logs_is_skipped(tmp_path):
    from mana_sim import gazebo_scenarios as gs

    trace = gs.trace_to_json(run(SCENARIOS["level"]))
    put(tmp_path / "my_logs_2", "level.json", trace)  # merely contains "_logs"
    assert len(ep.read_folders([tmp_path]).runs) == 1
    put(tmp_path / "_logs", "level.json", trace)
    assert len(ep.read_folders([tmp_path]).runs) == 1  # the _logs folder is still left out
    log_root = tmp_path.parent / (tmp_path.name + "_logs")  # a root that contains "_logs"
    put(log_root, "level.json", trace)
    assert len(ep.read_folders([log_root]).runs) == 1
