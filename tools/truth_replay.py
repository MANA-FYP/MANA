"""Recompute true_m of the truth probe's CSVs from the logged poses, without a new Gazebo run.

    python3 tools/truth_replay.py LOGS OUT [--keep classroom_out] [--seed -1]

LOGS holds, per leg, <leg>.json (a tools/route_check.py trace; its samples start t, x, y, z, yaw)
and truth_<leg>.csv (the probe's log: run,t,sensor,kind,reported_m,true_m,trust). The pose at each
report's time is interpolated from the trace, true_m is matched again with mana_sim.truth_geometry
(the campus table, the sensor's own origin) and OUT gets truth_<leg>.csv with the new true_m. A leg
named in --keep (the indoor world: no table) or without a trace is copied unchanged. Obstacle
bearing is taken as 0, as the CSV does not carry it. Prints right (within calibrate.RIGHT_M of the
truth), wrong and no-truth reports per sensor. Then OUT is what calibrate.py reads:

    PYTHONPATH=src/mana_sim:src/mana_core:tools python3 tools/truth_replay.py LOGS OUT
    python3 tools/calibrate.py --no-scripted OUT
"""

import argparse
import bisect
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from calibrate import RIGHT_M

from mana_sim import campus as cp
from mana_sim import truth_geometry as tg


def interp(ts: list[float], vs: list[float], t: float) -> float:
    i = bisect.bisect_left(ts, t)
    if i <= 0:
        return vs[0]
    if i >= len(ts):
        return vs[-1]
    w = (t - ts[i - 1]) / (ts[i] - ts[i - 1]) if ts[i] > ts[i - 1] else 0.0
    return vs[i - 1] + w * (vs[i] - vs[i - 1])


def unwrap(yaws: list[float]) -> list[float]:
    out = [yaws[0]]
    for y in yaws[1:]:
        out.append(y - 2 * math.pi * round((y - out[-1]) / (2 * math.pi)))
    return out


def replay(samples, rows, hazards, campus) -> list[dict]:
    """rows with true_m matched again; samples are [t, x, y, z, yaw, ...]."""
    ts = [s[0] for s in samples]
    xs, ys, zs = ([s[k] for s in samples] for k in (1, 2, 3))
    yaws = unwrap([s[4] for s in samples])
    out = []
    for r in rows:
        t = float(r["t"])
        x, y, z, yaw = interp(ts, xs, t), interp(ts, ys, t), interp(ts, zs, t), interp(ts, yaws, t)
        fx, fy = tg.sensor_xy(x, y, yaw, r["sensor"])
        reported = float(r["reported_m"])
        if r["kind"] == "OBSTACLE":
            rects = tg.obstacle_rects(campus, z - tg.SETTLED_M, r["sensor"])
            hit = tg.match_obstacle(rects, fx, fy, yaw, 0.0, reported)
        else:
            hit = tg.match_ground(hazards, fx, fy, yaw, r["kind"], reported)
        out.append({**r, "true_m": "" if hit is None else f"{hit[1]:.3f}"})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--keep", nargs="*", default=["classroom_out"], help="legs copied unchanged")
    ap.add_argument("--seed", type=int, default=-1, help="campus variation, as the probe's seed")
    a = ap.parse_args(argv)
    campus = cp.build(cp.Variation.from_seed(a.seed) if a.seed >= 0 else None)
    hazards = tg.world_hazards("campus", campus)
    a.out.mkdir(parents=True, exist_ok=True)
    count = defaultdict(lambda: [0, 0, 0])  # sensor: right, wrong, no truth
    for path in sorted(a.logs.glob("truth_*.csv")):
        leg = path.stem[len("truth_") :]
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            fields, rows = rd.fieldnames, list(rd)
        trace = a.logs / f"{leg}.json"
        if leg not in a.keep and trace.exists():
            rows = replay(json.loads(trace.read_text())["samples"], rows, hazards, campus)
        with open(a.out / path.name, "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            c = count[r["sensor"]]
            if not r["true_m"]:
                c[2] += 1
            else:
                c[abs(float(r["reported_m"]) - float(r["true_m"])) > RIGHT_M] += 1
    print(f"{'sensor':14}{'right':>7}{'wrong':>7}{'no truth':>10}")
    for sensor, (ok, bad, none) in sorted(count.items()):
        print(f"{sensor:14}{ok:7}{bad:7}{none:10}")


if __name__ == "__main__":
    main()
