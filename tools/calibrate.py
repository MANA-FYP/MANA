"""Calibrated distance margins and trust from logged reports (roadmap items 7 and 8).

    python3 tools/calibrate.py [--runs 20] [--seed 1] [folder ...]

Prints, for each sensor and hazard kind with a true distance: the conformal margin at alpha 0.05
and 0.01 (reported - true, so the margin is for a hazard reported too far) with its coverage on
runs held out of the calibration (the last third), then each sensor's reliability table and
expected calibration error, raw and after isotonic calibration, also on held-out runs.

Where the truth is:
- The scripted world, with the noise of docs/results.md (mana_core.repeat.Noise), is run here
  unless --no-scripted, and has its own tables: never pooled with the folders' (its noise is
  assumed, theirs is measured), and each folder has its own tables too. Every report is paired
  with the exact report the world made before the noise. The noise is an assumption, so these
  numbers show the method, not our sensors. A report with no clean twin is a false report and
  counts as wrong for the trust table.
- A log with a single run id (one drive) is cut in time order: the first two thirds calibrate,
  the rest are held out. Where the margin is infinite (too few errors for the alpha) no coverage
  is printed.
- Folders: a CSV with the columns sensor,kind,reported_m,true_m and optionally trust (and run)
  is a log with ground truth, for example from a Gazebo probe that logs the world's pose of the
  hazard. Other files are looked at and skipped, with the reason:
    * Gazebo traces (*.json from mana_core.evaluate --world gazebo): the decision at each tick,
      not the reports, so there is no distance to compare. Skipped.
    * Phone recordings (session.jsonl) and the decisions CSVs of demo.replay: the walks have only
      hand marks (tools/score_walks.py: when a hazard is in view), no distance. Skipped.
"""

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from mana_core.calibration import (
    TrustCalibrator,
    conformal_margin,
    expected_calibration_error,
    reliability_table,
)
from mana_core.decision import DecisionCore, GroundReport, ObstacleReport
from mana_core.evaluate import run
from mana_core.repeat import Noise, NoisyWorld, moved
from mana_core.scenarios import SCENARIOS
from mana_core.world import World

ALPHAS = (0.05, 0.01)
RIGHT_M = 0.25  # a distance within this of the truth counts as a right report for the trust table


@dataclass(frozen=True)
class Row:
    run: int  # which walk or run: held-out rows are whole runs
    sensor: str
    kind: str  # DROP, STAIRS_UP, ..., or OBSTACLE
    trust: float
    error_m: float  # reported - true; NaN when the report has no distance
    right: bool
    origin: str = ""  # where it came from: "scripted", or the folder; each origin has its own table


def _key(r):
    return type(r), r.source, getattr(r, "ground", None), getattr(r, "label", None)


class PairWorld(NoisyWorld):
    """NoisyWorld that keeps, for each noisy report, the clean one it came from."""

    def __init__(self, route, rng, noise, run_id: int, rows: list[Row]):
        super().__init__(route, rng, noise)
        self.run_id, self.rows = run_id, rows

    def sense(self, t):
        # exact; sensing does not change the world
        clean = [c for c in World.sense(self, t) if isinstance(c, GroundReport | ObstacleReport)]
        noisy = super().sense(t)
        for r in noisy:
            if not isinstance(r, GroundReport | ObstacleReport):
                continue
            twin = next((c for c in clean if _key(c) == _key(r)), None)
            kind = "OBSTACLE" if isinstance(r, ObstacleReport) else r.ground.name
            if twin is None:  # a false report: nothing was there
                self.rows.append(Row(self.run_id, r.source.name, kind, r.trust, math.nan, False))
                continue
            err = r.distance_m - twin.distance_m
            ok = math.isnan(err) or abs(err) <= RIGHT_M
            self.rows.append(Row(self.run_id, r.source.name, kind, r.trust, err, ok))
        return noisy


def scripted_rows(runs: int, seed: int) -> list[Row]:
    rows, noise, i = [], Noise(), 0
    for name in sorted(SCENARIOS):
        for k in range(runs):
            rng = random.Random(seed * 100003 + i)
            s = moved(SCENARIOS[name], rng, noise)
            run(s, controller=DecisionCore, world=PairWorld(s.route, rng, noise, k, rows))
            i += 1
    return [replace(r, origin="scripted") for r in rows]


def csv_rows(path: Path, origin: str = "") -> list[Row] | None:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        need = {"sensor", "kind", "reported_m", "true_m"}
        if not need <= set(reader.fieldnames or ()):
            return None
        data = list(reader)
    if "t" in (reader.fieldnames or ()):  # a drive is cut in time order (split)
        try:
            data.sort(key=lambda d: float(d["t"]))
        except ValueError:
            pass  # a blank or odd time: keep the file's order
    rows = []
    for i, d in enumerate(data):
        # an empty true_m is a false report (no hazard there): no error, wrong for the trust table
        err = float(d["reported_m"]) - float(d["true_m"]) if d["true_m"] else math.nan
        trust = float(d["trust"]) if d.get("trust") else math.nan
        run_id = int(d["run"]) if d.get("run") else i * 12 // max(len(data), 1)
        right = bool(d["true_m"]) and abs(err) <= RIGHT_M
        rows.append(Row(run_id, d["sensor"], d["kind"], trust, err, right, origin))
    return rows


def folder_rows(folder: Path) -> tuple[list[Row], list[str]]:
    rows, skipped = [], []
    for p in sorted(folder.rglob("*")):
        if p.suffix == ".csv":
            got = csv_rows(p, str(folder))
            if got is None:
                skipped.append(f"{p}: no true distance (not a sensor,kind,reported_m,true_m log)")
            else:
                rows += got
        elif p.suffix == ".json" and "samples" in _head(p):
            skipped.append(f"{p}: Gazebo trace, decisions only, no reported distances")
        elif p.name == "session.jsonl":
            skipped.append(f"{p}: phone recording, no true distance (hand marks only)")
    return rows, skipped


def _head(p: Path) -> str:
    try:
        return p.read_text(errors="ignore")[:2000] if p.stat().st_size < 50e6 else ""
    except OSError:
        return ""


def split(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """The first two thirds of the runs to calibrate on, the rest held out. One run id alone (a
    single drive's log) is cut in time order instead: the first two thirds of its rows, then the
    rest."""
    if len({r.run for r in rows}) < 2:
        cut = len(rows) * 2 // 3
        return rows[:cut], rows[cut:]
    last = max((r.run for r in rows), default=0) + 1
    cut = last * 2 // 3
    return [r for r in rows if r.run < cut], [r for r in rows if r.run >= cut]


def margin_report(rows: list[Row]) -> None:
    print("Conformal margin (m) for a hazard reported too far, calibrated on the first two thirds")
    print(f"{'sensor':14}{'kind':13}{'n cal':>6}{'n held':>7}", end="")
    for a in ALPHAS:
        print(f"  {'a=' + str(a):>7}{'covered':>9}", end="")
    print()
    groups = defaultdict(list)
    for r in rows:
        if not math.isnan(r.error_m):
            groups[r.sensor, r.kind].append(r)
    for (sensor, kind), g in sorted(groups.items()):
        cal, held = split(g)
        print(f"{sensor:14}{kind:13}{len(cal):6}{len(held):7}", end="")
        for a in ALPHAS:
            m = conformal_margin([r.error_m for r in cal], a)
            if held and math.isfinite(m):
                print(f"  {m:7.3f}{sum(r.error_m <= m for r in held) / len(held):9.4f}", end="")
            else:  # too few errors for this alpha, or nothing held out: no coverage to quote
                print(f"  {m:7.3f}{'-':>9}", end="")
        print()
    print(f"(target coverage {', '.join(f'{1 - a:.2f}' for a in ALPHAS)})")


def trust_report(rows: list[Row]) -> None:
    print(f"\nTrust against being right (distance within {RIGHT_M} m, or a real report)")
    by_sensor = defaultdict(list)
    for r in rows:
        if not math.isnan(r.trust):
            by_sensor[r.sensor].append(r)
    for sensor, g in sorted(by_sensor.items()):
        cal, held = split(g)
        if not cal or not held:
            print(f"{sensor}: too few reports")
            continue
        cal_t, cal_ok = [r.trust for r in cal], [r.right for r in cal]
        held_t, held_ok = [r.trust for r in held], [r.right for r in held]
        cal_model = TrustCalibrator().fit(cal_t, cal_ok)
        after = [cal_model.calibrate(t) for t in held_t]
        raw_ece = expected_calibration_error(held_t, held_ok)
        fixed_ece = expected_calibration_error(after, held_ok)
        print(
            f"{sensor}: {len(g)} reports, {sum(not r.right for r in g)} wrong; "
            f"ECE held out: raw {raw_ece:.4f}, calibrated {fixed_ece:.4f}"
        )
        print("   trust bin     n   mean trust   share right")
        for lo, hi, n, conf, acc in reliability_table(held_t, held_ok):
            print(f"   {lo:.1f}-{hi:.1f}  {n:6}   {conf:9.3f}   {acc:10.3f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folders", nargs="*", type=Path, help="folders of logs (Gazebo outputs, walks)")
    p.add_argument("--runs", type=int, default=20, help="noisy runs per scripted scenario")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-scripted", action="store_true")
    a = p.parse_args(argv)

    rows: list[Row] = []
    if not a.no_scripted:
        rows += scripted_rows(a.runs, a.seed)
        print(
            f"scripted world: {len(rows)} reports from {a.runs} noisy runs of each scenario "
            f"(noise levels assumed, see mana_core.repeat)"
        )
    for f in a.folders:
        got, skipped = folder_rows(f) if f.is_dir() else ([], [f"{f}: not a folder"])
        print(f"{f}: {len(got)} reports with a true distance")
        for s in skipped:
            print("   skipped", s)
        rows += got
    if not rows:
        print("nothing with ground truth")
        return 1
    # the scripted world's assumed noise is not pooled with real logs, nor one folder with another:
    # a table for each origin
    for origin in dict.fromkeys(r.origin for r in rows):
        print(f"\n== {origin}")
        mine = [r for r in rows if r.origin == origin]
        margin_report(mine)
        trust_report(mine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
