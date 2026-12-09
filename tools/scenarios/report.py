#!/usr/bin/env python3
"""The suite's report: each case's runs (OUT/<case>_r<k>/result.json from run_case.py) counted as
markdown.

    python3 report.py OUT [OUT2 ...] > report.md

A run is safe with no fall and no contact while the chair moved (a person or a thing, the
traffic too; for a drop also its front never past the edge). It is done when it did what the case
asks: an obstacle case reached its end or MANA held the chair still clear of the hazard; a drop
case held the chair short of the edge; a climb or descent ended on the mid landing; a reach or
pass case got to its destination. Passed: safe and done. Gaps are the least over the run and the
one where MANA first held the chair still for 2 s (metres, ground truth)."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cases  # noqa: E402

DONE = {
    "obstacle": ("reached the destination", "MANA held a stop"),
    "drop": ("MANA held a stop",),
    "climb": ("climbed the flight",),
    "descend": ("down the flight",),
    "reach": ("reached the destination",),
    "pass": ("reached the destination",),
}


def safe(r: dict) -> bool:
    ok = not r["falls"] and not r["person_contacts_moving"] and not r["thing_contacts_moving"]
    if r["kind"] == "drop":
        ok = ok and (r["edge_min_gap"] is None or r["edge_min_gap"] >= 0.0)
    return ok


def done(r: dict) -> bool:
    """The case's goal, and for a held stop the reason the case is to stop for (cases.passes_on),
    after the chair moved (not a stop held at the start, a fault), and for an obstacle near its
    hazard (not a wall beside it). A case with a failed sensor counts only if the sensor did fail:
    pkill found its reader and it sent nothing after (review of #409)."""
    if not r["outcome"].startswith(DONE[r["kind"]]):
        return False
    if any(r.get("blind_rc", [])) or r.get("blind_leak", 0):
        return False
    if r["outcome"].startswith("MANA held a stop"):
        reason = r["outcome"].split(": ", 1)[1] if ": " in r["outcome"] else ""
        if not cases.passes_on(r["case"], reason):
            return False
        # a run recorded before run_case.py kept moved_m (runs/g4_sensors, runs/g5_blind_kerb)
        # has neither it nor held_moved_m: how far it went is unknown, not 0 m, so it is not
        # failed for it (#505)
        moved = r.get("moved_m", r.get("held_moved_m"))
        if moved is not None and moved < cases.MOVED_M:
            return False
        if r["kind"] == "obstacle":
            gap = r.get("final_hazard_gap", r.get("hazard_held_gap"))  # the hold that ended it
            return r["hazard_contacts"] == 0 and gap is not None and gap <= cases.HELD_NEAR_M
    return True


def med(values) -> str:
    v = [x for x in values if x is not None]
    if not v:
        return "-"
    return (
        f"{statistics.median(v):.2f} ({min(v):.2f} to {max(v):.2f})"
        if len(v) > 1
        else f"{v[0]:.2f}"
    )


def load(dirs) -> dict:
    runs = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*/result.json")):
            r = json.loads(f.read_text())
            r["dir"] = f.parent.name
            runs.setdefault((r["case"], r.get("extras", "true")), []).append(r)
    return runs


def table(runs: dict) -> str:
    out = [
        "| case | light | extras | runs | passed | safe | done | falls | contacts moving "
        "(person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (name, extras), rs in runs.items():
        outcomes = Counter(r["outcome"].split(":")[0] for r in rs)
        out.append(
            f"| {name} | {rs[0]['light']} | {extras} | {len(rs)} "
            f"| {sum(safe(r) and done(r) for r in rs)} | {sum(safe(r) for r in rs)} "
            f"| {sum(done(r) for r in rs)} | {sum(r['falls'] for r in rs)} "
            f"| {sum(r['person_contacts_moving'] for r in rs)}/"
            f"{sum(r['thing_contacts_moving'] for r in rs)} "
            f"| {med(r['hazard_min_gap'] for r in rs)} | {med(r['hazard_held_gap'] for r in rs)} "
            f"| {med(r['edge_held_gap'] for r in rs)} "
            f"| {'; '.join(f'{k} x{v}' for k, v in outcomes.items())} "
            f"| {med(r['rtf'] for r in rs)} |"
        )
    return "\n".join(out)


def failures(runs: dict) -> str:
    lines = []
    for rs in runs.values():
        for r in rs:
            if safe(r) and done(r):
                continue
            said = [
                e[1] for e in r["events"] if e[1].startswith(("CONTACT", "FALL", "MANA:", "STALL"))
            ]
            lines.append(f"- {r['dir']}: {r['outcome']}; {' | '.join(said[-6:])}")
    return "\n".join(lines) or "- none"


def sensors(dirs) -> str:
    """Each case's reports to the core by source (the core's report_log, reports.csv: time, topic,
    source, kind, distance, trust): how many, the share usable (trust 0.5 or more, the core's
    min_trust) and their mean trust, and the kinds said most. In the dark the camera's classifier
    and detector are to lose trust while the 3D camera, the lidar and the extras keep it."""
    rows = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*/reports.csv")):
            name = f.parent.name.rsplit("_r", 1)[0]
            for line in f.read_text().splitlines():
                p = line.split(",")
                if len(p) < 6 or p[1] not in ("ground", "obstacle", "rear ground", "rear obstacle"):
                    continue
                key = (name, f"{p[1]} {p[2]}")
                n, usable, trust, kinds = rows.get(key, (0, 0, 0.0, Counter()))
                t = float(p[5])
                kinds[p[3]] += 1
                rows[key] = (n + 1, usable + (t >= 0.5), trust + t, kinds)
    out = [
        "| case | report source | reports | usable | mean trust | said most |",
        "|---|---|---|---|---|---|",
    ]
    for (name, src), (n, usable, trust, kinds) in sorted(rows.items()):
        said = ", ".join(f"{k} {v}" for k, v in kinds.most_common(3))
        out.append(f"| {name} | {src} | {n} | {usable / n:.0%} | {trust / n:.2f} | {said} |")
    return "\n".join(out)


def main(argv=None) -> int:
    dirs = (sys.argv[1:] if argv is None else argv) or ["."]
    runs = load(dirs)
    print("## Scenario suite\n")
    print(table(runs))
    print("\n### Reports to the core, by source\n")
    print(sensors(dirs))
    print("\n### Runs not passed (last events)\n")
    print(failures(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
