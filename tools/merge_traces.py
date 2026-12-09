"""Merge route traces: for each leg of the route, take its record from the named run.

Usage: python3 tools/merge_traces.py OUT leg=rundir...
where each rundir names runs/<rundir>/trace.json. Legs come out in route order (the order
of the first full run's trace, route4). The merged trace names per leg the run it came
from (record["run"]), and its sim_s and wall_s are summed over the runs used.
"""

import json
import sys
from pathlib import Path

RUNS = Path("runs")

out = sys.argv[1]
picks = dict(p.split("=", 1) for p in sys.argv[2:])

full = json.load(open(RUNS / "route4" / "trace.json"))
order = [leg["name"] for leg in full["legs"]]
assert set(picks) == set(order), sorted(set(picks) ^ set(order))

traces = {}
legs = []
sim = wall = 0.0
for name in order:
    run = picks[name]
    if run not in traces:
        traces[run] = json.load(open(RUNS / run / "trace.json"))
    (rec,) = [x for x in traces[run]["legs"] if x["name"] == name]
    rec["run"] = run
    legs.append(rec)
for t in traces.values():
    sim += t.get("sim_s", 0.0)
    wall += t.get("wall_s", 0.0)

merged = {
    "world": full["world"],
    "date": full["date"],
    "runs": sorted(traces),
    "legs": legs,
    "sim_s": round(sim, 1),
    "wall_s": round(wall, 1),
}
(RUNS / out).mkdir(exist_ok=True)
json.dump(merged, open(RUNS / out / "trace.json", "w"), indent=1)
print(f"{out}: {len(legs)} legs from {sorted(traces)}")
for rec in legs:
    print(" ", rec["name"], "<-", rec["run"], "|", rec.get("nav_status"))
