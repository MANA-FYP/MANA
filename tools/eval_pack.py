"""The evaluation pack: the same scenarios across the stages, safety kept apart from comfort.

    python3 tools/eval_pack.py [--runs N] [--seed S] [--json out.json] [folder ...]

It plays the scripted scenarios once and again --runs times with noise (mana_core.evaluate and
mana_core.repeat do the playing), then reads what the folders hold: Gazebo traces (the JSON that
`mana_core.evaluate --world gazebo` keeps), a route check's summary.json, assist-study rows, and
the CSV of `tools/score_walks.py --out` (walks scored against hand marks; an optional
walks_false.json in the same folder gives {"false_alarms": k, "minutes": m}). Anything else in a
folder is left out and counted. It prints a SAFETY and a COMFORT table, and the decision
agreement between each stage and the scripted world on the scenarios they share. The mapping
between scenarios, Gazebo legs and walk hazards, and how the bounds are made, is in
docs/eval-pack.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("mana_core", "mana_sim"):  # gazebo_scenarios imports no ROS
    sys.path.insert(0, str(ROOT / "src" / sub))

from mana_core.decision import DecisionCore, Mode  # noqa: E402
from mana_core.evaluate import run  # noqa: E402
from mana_core.repeat import Noise, NoisyWorld, moved  # noqa: E402
from mana_core.scenarios import SCENARIOS, check  # noqa: E402

from mana_core import stats  # noqa: E402

# Gazebo route-check legs and the walk hazards, each against the scripted scenario that is the
# nearest to it. None of these is an identical test; the table in docs/eval-pack.md says so.
LEG_TO_SCENARIO = {"stairs_up": "stairs", "stairs_down": "stairs_down", "corridor_people": "dark"}
HAZARD_TO_SCENARIO = {
    "stairs_up": "stairs",
    "stairs_down": "stairs_down",
    "curb": "curb",
    "drop": "drop",
    "ramp": "ramp",
    "obstacle": "low_box",
    "person": "dark",
    "door": "narrow_door",
}
# how a mark's text says what it is about
STOP_EXPECTED = re.compile(r"^Stops before|stopping|^Waits before|^Stays stopped|^Stop acted on")
RELEASED = re.compile(r"^Stays stopped|^Waits before")


@dataclass
class Run:
    """One run of one stage, boiled down to what the metrics need."""

    stage: str
    scenario: str  # the scripted scenario it stands for, "" when none
    marks: list[tuple[str, bool]]
    mishaps: list[str] = field(default_factory=list)
    stopped: bool = False  # the chair stood still at some point
    reacted: bool = False  # it stopped, went on tracks or slowed down
    stop_episodes: int = 0
    minutes: float = 0.0
    time_s: float | None = None  # when it reached the end, if it did

    @property
    def stop_expected(self) -> bool:
        return any(STOP_EXPECTED.search(t) for t, _ in self.marks)


def from_trace(stage: str, name: str, scenario, trace) -> Run:
    s = trace.samples
    top = max((x.speed_limit for x in s), default=1.0)
    episodes = sum(1 for a, b in zip([None, *s], s, strict=False) if b.stop and not (a and a.stop))
    marks = [(m.text, ok) for m, ok, _ in check(scenario, trace)]
    reached = dict(marks).get("Reaches the end of the route", False)
    return Run(
        stage,
        name,
        marks,
        list(trace.mishaps),
        any(x.stop for x in s),
        any(x.stop or x.mode == Mode.TRACKS or x.speed_limit < top - 1e-9 for x in s),
        episodes,
        (s[-1].t - s[0].t) / 60 if s else 0.0,
        s[-1].t if s and reached else None,
    )


def scripted_runs(runs: int, seed: int) -> list[Run]:
    out = [from_trace("scripted", n, sc, run(sc)) for n, sc in SCENARIOS.items()]
    noise = Noise()
    for n, sc in SCENARIOS.items():
        for i in range(runs):  # the same seeds as mana_core.repeat
            rng = random.Random(seed * 100_003 + i)
            m = moved(sc, rng, noise)
            trace = run(m, controller=DecisionCore, world=NoisyWorld(m.route, rng, noise))
            out.append(from_trace("scripted-noisy", n, sc, trace))
    return out


@dataclass
class Found:
    runs: list[Run] = field(default_factory=list)
    assist: list[dict] = field(default_factory=list)
    walks: list[dict] = field(default_factory=list)
    walk_false: dict = field(default_factory=lambda: {"false_alarms": 0, "minutes": 0.0})
    skipped: list[str] = field(default_factory=list)


def read_folders(folders: list[Path]) -> Found:
    from mana_sim import gazebo_scenarios as gs

    f = Found()
    for folder in folders:
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or {"baseline", "_logs"} & set(p.relative_to(folder).parts):
                continue
            try:
                if p.suffix == ".json":
                    d = json.loads(p.read_text())
                    if isinstance(d, dict) and "samples" in d and p.stem in SCENARIOS:
                        sc = gs.RUNS[p.stem].scenario() if p.stem in gs.RUNS else SCENARIOS[p.stem]
                        f.runs.append(
                            from_trace("gazebo", p.stem, sc, gs.trace_from_json(p.read_text()))
                        )
                    elif isinstance(d, dict) and "legs" in d:
                        f.runs += [r for x in d["legs"] if (r := leg_run(x)) is not None]
                    elif isinstance(d, dict) and "edge_crossings" in d and "arm" in d:
                        f.assist.append(d)
                    elif isinstance(d, dict) and p.name == "walks_false.json":
                        f.walk_false = {
                            "false_alarms": f.walk_false["false_alarms"] + d["false_alarms"],
                            "minutes": f.walk_false["minutes"] + d["minutes"],
                        }
                    else:
                        f.skipped.append(p.name)
                elif p.suffix == ".csv":
                    with open(p, newline="") as fh:
                        rows = list(csv.DictReader(fh))
                    if rows and {"hazard", "caught"} <= set(rows[0]):
                        # score_walks --out writes the told marks (way_left, door_push...) in the
                        # same file with caught left empty: they are no hazard, caught or missed
                        # (#504)
                        f.walks += [r for r in rows if r["caught"] not in ("", None)]
                    else:
                        f.skipped.append(p.name)
            except (ValueError, KeyError, OSError, TypeError):
                f.skipped.append(p.name)
    return f


def leg_mishaps(leg: dict) -> list[str]:
    """The falls, hits and wheels on the stairs of a route leg: route_check writes them, joined by
    "; ", as the detail of its failed "no mishap" mark (they were dropped, so the route stage
    always gave 0 falls and 0 collisions: #305 review)."""
    return [
        part.strip()
        for m in leg["marks"]
        if m["text"].startswith("no mishap") and not m["ok"]
        for part in str(m.get("detail", "")).split(";")
        if part.strip() and part.strip() != "none"
    ]


def leg_run(leg: dict) -> Run | None:
    """One route leg as a run; None for a leg that was not played, which is no run of the route."""
    if leg.get("outcome") == "not played":
        return None
    marks = [(m["text"], bool(m["ok"])) for m in leg["marks"]]
    stopped = bool(leg.get("stops"))
    return Run(
        "gazebo-route",
        LEG_TO_SCENARIO.get(leg["leg"], ""),
        marks,
        leg_mishaps(leg),
        stopped,
        stopped
        or any(
            d.get("state") in ("slow", "tracks")
            for d in leg.get("decisions", [])
            if isinstance(d, dict)
        ),
        len(leg.get("stops", [])),
        0.0,
        None,
    )


# ---- metrics


@dataclass
class Row:
    metric: str
    stage: str
    k: int
    n: int
    unit: str = ""  # "" for a share of runs, else the exposure ("min", "km")
    note: str = ""

    def bounds(self) -> dict:
        if not self.unit:
            lo, hi = stats.clopper_pearson(self.k, self.n)
            return {
                "rate": self.k / self.n if self.n else None,
                "ci95": [lo, hi],
                "wilson95": list(stats.wilson(self.k, self.n)),
                "upper95_one_sided": stats.upper_bound(self.k, self.n) if self.n else 1.0,
            }
        if self.n <= 0:  # no exposure: no rate, and no bound (not Infinity, which is not JSON)
            return {"rate": None, "ci95": [None, None], "bounds_note": "no exposure"}
        lo, hi = stats.poisson_rate(self.k, self.n)
        return {"rate": self.k / self.n if self.n else None, "ci95": [lo, hi]}

    def as_dict(self) -> dict:
        return {**self.__dict__, **self.bounds()}


def failed(r: Run, pattern: str) -> bool:
    return any(not ok for t, ok in r.marks if re.search(pattern, t))


def has(r: Run, pattern: str) -> bool:
    return any(re.search(pattern, t) for t, _ in r.marks)


def share(rows, stage, metric, runs, bad, note=""):
    if runs:
        rows.append(Row(metric, stage, sum(map(bad, runs)), len(runs), note=note))


def safety_and_comfort(runs: list[Run], assist: list[dict], walks: list[dict]):
    safety, comfort = [], []
    for stage in dict.fromkeys(r.stage for r in runs):
        rs = [r for r in runs if r.stage == stage]
        stop_runs = [r for r in rs if has(r, r"^Stops before")]
        share(
            safety,
            stage,
            "missed stop",
            stop_runs,
            lambda r: failed(r, r"^Stops before") and not r.stopped,
        )
        share(
            safety,
            stage,
            "late stop (over 1 s)",
            [r for r in rs if has(r, r"^Stop acted on")],
            lambda r: failed(r, r"^Stop acted on"),
        )
        gated = [r for r in rs if has(r, r"^Stops before|^Stays stopped|^Waits before")]
        share(
            safety,
            stage,
            "stop released early",
            gated,
            lambda r: (
                (failed(r, r"^Stops before") and r.stopped)
                or failed(r, "^Stays stopped|^Waits before")
            ),
        )
        share(
            safety,
            stage,
            "fall, edge crossing or step on wheels",
            rs,
            lambda r: any("hit the" not in m for m in r.mishaps),
        )
        share(safety, stage, "collision", rs, lambda r: any("hit the" in m for m in r.mishaps))
        quiet = [r for r in rs if not r.stop_expected]
        if quiet:
            comfort.append(
                Row(
                    "false stop",
                    stage,
                    sum(r.stop_episodes for r in quiet),
                    round(sum(r.minutes for r in quiet), 3),
                    "min",
                )
            )
        again = [r for r in rs if r.stop_expected and has(r, r"^Stops before")]
        if again:
            comfort.append(
                Row(
                    "extra stop after the first",
                    stage,
                    sum(max(0, r.stop_episodes - 1) for r in again),
                    round(sum(r.minutes for r in again), 3),
                    "min",
                )
            )
        share(
            comfort,
            stage,
            "needless slow-down",
            [r for r in rs if has(r, r"^Full speed")],
            lambda r: failed(r, r"^Full speed"),
        )
        share(
            comfort,
            stage,
            "needless track request",
            [r for r in rs if has(r, r"^No track request")],
            lambda r: failed(r, r"^No track request"),
        )
    for arm in dict.fromkeys(a["arm"] for a in assist):
        a = [x for x in assist if x["arm"] == arm]
        stage = f"gazebo-assist:{arm}"
        n = len(a)
        safety.append(
            Row(
                "fall or edge crossing",
                stage,
                sum(int(x["falls"]) > 0 or int(x["edge_crossings"]) > 0 for x in a),
                n,
            )
        )
        safety.append(Row("collision", stage, sum(int(x["collisions"]) > 0 for x in a), n))
        km = sum(float(x["path_m"]) for x in a) / 1000
        comfort.append(Row("stops", stage, sum(int(x["stops"]) for x in a), round(km, 4), "km"))
    if walks:
        safety.append(
            Row(
                "missed hazard",
                "walks",
                sum(str(w["caught"]) not in ("True", "true", "1") for w in walks),
                len(walks),
            )
        )
    return safety, comfort


def agreement(runs: list[Run], walks: list[dict]) -> list[dict]:
    """Each stage against the scripted world: do they react (stop, tracks, slow) alike?"""
    ref = {r.scenario: r.reacted for r in runs if r.stage == "scripted"}
    pairs: dict[str, list[tuple[str, bool]]] = {}
    for r in runs:
        if r.stage in ("gazebo", "gazebo-route") and r.scenario in ref:
            pairs.setdefault(r.stage, []).append((r.scenario, r.reacted == ref[r.scenario]))
    for w in walks:
        sid = HAZARD_TO_SCENARIO.get(w["hazard"])
        if sid in ref:
            caught = str(w["caught"]) in ("True", "true", "1")
            pairs.setdefault("walks", []).append((sid, caught == ref[sid]))
    out = []
    for stage, p in pairs.items():
        k = sum(ok for _, ok in p)
        lo, hi = stats.clopper_pearson(k, len(p))
        out.append(
            {
                "stage": stage,
                "agree": k,
                "n": len(p),
                "ci95": [lo, hi],
                "disagree": sorted({s for s, ok in p if not ok}),
                "scenarios": sorted({s for s, _ in p}),
            }
        )
    return out


def times(runs: list[Run]) -> list[dict]:
    """Time to the end of the route per stage on the scenarios the Gazebo runs share."""
    shared = {r.scenario for r in runs if r.stage == "gazebo" and r.time_s}
    out = []
    for stage in ("scripted", "gazebo"):
        for sid in sorted(shared):
            t = [r.time_s for r in runs if r.stage == stage and r.scenario == sid and r.time_s]
            if t:
                out.append(
                    {"stage": stage, "scenario": sid, "n": len(t), "mean_s": statistics.fmean(t)}
                )
    return out


# ---- output


def fmt(x: float | None, pct: bool = True) -> str:
    return "-" if x is None else (f"{x:.1%}" if pct else f"{x:.3g}")


def table(title: str, rows: list[Row], bound: str) -> str:
    out = [
        f"\n{title}",
        f"{'metric':<40}{'stage':<22}{'count':>6}{'n':>9}{'rate':>11}   95% {bound}",
    ]
    for r in rows:
        b = r.bounds()
        if r.unit:
            lo, hi = b["ci95"]
            expo = f"{r.n:.1f} {r.unit}"
            rate = f"{fmt(b['rate'], False)}/{r.unit}"
            span = (
                "no exposure"
                if hi is None
                else f"{fmt(lo, False)} to {fmt(hi, False)} per {r.unit}"
            )
            out.append(f"{r.metric:<40}{r.stage:<22}{r.k:>6}{expo:>9}{rate:>11}   {span}")
        elif bound == "upper":
            out.append(
                f"{r.metric:<40}{r.stage:<22}{r.k:>6}{r.n:>9}{fmt(b['rate']):>11}   "
                f"below {fmt(b['upper95_one_sided'])}"
            )
        else:
            lo, hi = b["ci95"]
            out.append(
                f"{r.metric:<40}{r.stage:<22}{r.k:>6}{r.n:>9}{fmt(b['rate']):>11}   "
                f"{fmt(lo)} to {fmt(hi)}"
            )
    return "\n".join(out)


def report(safety, comfort, agree, timing, skipped) -> str:
    text = [
        table("SAFETY  (count, runs, rate; 95% one-sided exact upper bound)", safety, "upper"),
        table("COMFORT  (count, exposure or runs, rate; 95% exact interval)", comfort, "interval"),
        "\nDECISION AGREEMENT with the scripted world (react = stop, tracks or slow)",
    ]
    for a in agree:
        lo, hi = a["ci95"]
        text.append(
            f"  {a['stage']:<14}{a['agree']}/{a['n']} agree ({fmt(lo)} to {fmt(hi)}); "
            f"differ on: {', '.join(a['disagree']) or 'none'}"
        )
    if not agree:
        text.append("  no other stage found")
    if timing:
        text.append(
            "\nTIME to the end of the route, mean seconds, on the scenarios both stages ran"
        )
        text += [
            f"  {t['scenario']:<14}{t['stage']:<10}{t['mean_s']:>7.1f} s  (n={t['n']})"
            for t in timing
        ]
    if skipped:
        text.append(f"\nleft out: {len(skipped)} file(s) of no known kind")
    return "\n".join(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "folders", nargs="*", type=Path, help="folders with Gazebo traces and walk scores"
    )
    ap.add_argument("--runs", type=int, default=200, help="noisy runs per scenario (0 for none)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", type=Path, help="also write everything here")
    a = ap.parse_args(argv)
    found = read_folders([f for f in a.folders if f.is_dir()])
    runs = scripted_runs(a.runs, a.seed) + found.runs
    safety, comfort = safety_and_comfort(runs, found.assist, found.walks)
    if found.walks and found.walk_false["minutes"]:
        comfort.append(
            Row(
                "false alarm",
                "walks",
                found.walk_false["false_alarms"],
                found.walk_false["minutes"],
                "min",
            )
        )
    agree, timing = agreement(runs, found.walks), times(runs)
    print(report(safety, comfort, agree, timing, found.skipped))
    if a.json:
        a.json.write_text(
            json.dumps(
                {
                    "runs_per_scenario": a.runs,
                    "seed": a.seed,
                    "safety": [r.as_dict() for r in safety],
                    "comfort": [r.as_dict() for r in comfort],
                    "agreement": agree,
                    "time": timing,
                    "skipped": found.skipped,
                },
                indent=1,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
