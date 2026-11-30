"""Score what MANA decided on real phone walks against hazards marked by hand (#89).

    python3 -m demo.replay recordings/2026-11-20_stairs --server http://localhost:8001 \\
        --decisions out/2026-11-20_stairs.csv
    python3 tools/score_walks.py --marks recordings/marks.csv --decisions out/

The marks are a CSV with one row per hazard, marked by hand while watching the recording:

    recording,hazard,start_s,end_s,note
    2026-11-20_stairs,stairs_up,12.4,17.0,library stairs from the lawn

- recording: the recording's folder name; its decisions are <decisions>/<recording>.csv, as
  `demo.replay --decisions` writes them.
- hazard: one of HAZARDS (stairs_up, stairs_down, curb, drop, ramp, obstacle, person, door,
  glass, wall), or one of TOLD below.
- start_s: seconds into the walk when the hazard is first in the camera's view and clear enough to
  call by eye: the earliest a reaction could fairly be asked for.
- end_s: when the walker reaches it (the first step, the edge, the person). A reaction after this
  is too late and counts as a miss.

A hazard is caught when MANA slows down or stops for a reason that fits it (REASONS) between
start_s and end_s, or when such a stop or slow-down began up to --early seconds (3) before start_s
and still held at start_s: the demo writes a decision only when it changes, and MANA may see a
hazard a moment before the person marking it does. That one counts with a reaction of 0 s.
The reaction time is from start_s to the first such decision, and the lead is what was left
until end_s. A stop or slow-down for a hazard's reason that answers no mark is a
false alarm, given per minute of walking over every walk in --decisions, marked or not (each
walk's length from its session.jsonl when --recordings is given, else its last decision). A walk
with nothing to mark is replayed and scored too. Slow-downs that report MANA's own
state (a sensor not ready, position unknown, no alert link, wheel slip, on tracks) are neither:
they are not about the ground ahead.

Some marks are about what MANA says rather than a stop (TOLD): which way is open when the way
ahead is blocked (way_left, way_right, way_both, way_none), and a door's sign (door_push,
door_pull). Mark start_s when the answer is plain by eye and end_s when the walker reaches it. Such
a mark is told right when a line with its answer comes in the window (or up to --early seconds
before it), and told wrong when a line of the same kind gives another answer there: "open to your
left" with only the right open sends the person into the wall, so it is counted on its own. A
told mark is a place where something stands in the way (a blocked way, a door), so an obstacle
stop or slow-down in its window answers it and is no false alarm. Two told marks closer than
--early seconds share the lines between them: mark them apart.

The phone has no 3D camera or lidar, so these walks test the camera path and the one-sensor rules;
the two-sensor confirmation is tested in Gazebo (#89).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path

# the core's reasons (mana_core.decision) that count as reacting to each hazard: a reason is
# matched by how it starts, as the core adds details after a comma ("Drop ahead, stopping")
STEP = ("Step ahead", "Possible step ahead")
UNSURE = "Uncertain ground ahead"  # a drop that only the depth says, slowed for (two-cue)
REASONS = {
    "stairs_up": ("Stairs ahead", "Curb ahead", *STEP),
    "stairs_down": ("Stairs down ahead", "Drop ahead", UNSURE, *STEP),
    "curb": ("Curb ahead", "Drop ahead", UNSURE, *STEP),
    "drop": ("Drop ahead", UNSURE, *STEP),
    "ramp": ("Ramp ahead",),
    "obstacle": ("Obstacle ahead",),
    "person": ("Obstacle ahead", "Someone may be near"),
    "door": ("Obstacle ahead",),
    "glass": ("Obstacle ahead",),  # a glass door or wall: the glass segmenter's obstacle
    "wall": ("Obstacle ahead",),
}
HAZARDS = tuple(REASONS)
# what MANA says for marks that are not about a stop: (the decision's kind, the answer's words);
# a way line starts "Way ahead blocked", a door line holds "push" or "pull" (demo/middleware.py)
TOLD = {
    "way_left": ("way", "Open to your left"),
    "way_right": ("way", "Open to your right"),
    "way_both": ("way", "Open on both sides"),
    "way_none": ("way", "and to both sides"),
    "door_push": ("door", "push"),
    "door_pull": ("door", "pull"),
}
# reasons that report MANA's own state, not the ground ahead
STATE = (
    "Ground sensors not available",
    "Waiting for the ground sensors",
    "Position unknown",
    "No alert link",
    "Wheel slip",
    "On tracks until the ground is level",
    "Going down the stairs on tracks",
    "You stopped it",
)


@dataclass
class Mark:
    recording: str
    hazard: str
    start_s: float
    end_s: float
    note: str = ""


@dataclass
class Decision:
    walk_s: float
    state: str  # stop, slow or go
    why: str


def fits(why: str, hazard: str) -> bool:
    return why.startswith(REASONS[hazard])


def about_ground(why: str) -> bool:
    """Whether a reason is about the way ahead, not about MANA's own state."""
    return not why.startswith(STATE) and any(fits(why, h) for h in HAZARDS)


def read_marks(path: Path) -> list[Mark]:
    marks = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            hazard = row["hazard"].strip()
            if hazard not in REASONS and hazard not in TOLD:
                kinds = ", ".join((*HAZARDS, *TOLD))
                raise ValueError(f"{path}:{i}: hazard {hazard!r} is not one of {kinds}")
            start, end = float(row["start_s"]), float(row["end_s"])
            if end < start:
                raise ValueError(f"{path}:{i}: end_s {end} is before start_s {start}")
            marks.append(Mark(row["recording"].strip(), hazard, start, end, row.get("note", "")))
    return marks


def read_decisions(path: Path) -> list[Decision]:
    """The decisions `demo.replay --decisions` writes; only those with a state (stop, slow, go)."""
    with open(path, newline="", encoding="utf-8") as f:
        return [
            Decision(float(r["walk_s"]), r["state"], r.get("why") or "")
            for r in csv.DictReader(f)
            if r.get("state")
        ]


def walk_minutes(recording: Path | None, decisions: list[Decision]) -> float:
    """The walk's length: the last message of its session.jsonl, else its last decision."""
    if recording is not None and (recording / "session.jsonl").exists():
        last = 0.0
        for line in (recording / "session.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                last = max(last, float(json.loads(line).get("t", 0.0)))
        return last / 60
    return max((d.walk_s for d in decisions), default=0.0) / 60


def held(decisions: list[Decision]) -> list[tuple[Decision, float]]:
    """Each stop or slow-down with the time it held until: the demo writes a decision only when it
    changes, so one row stands until the next one (or the end of the walk)."""
    ordered = sorted(decisions, key=lambda d: d.walk_s)
    if not ordered:  # a walk with no decision written (#266 review)
        return []
    ends = [d.walk_s for d in ordered[1:]] + [math.inf]
    return [(d, end) for d, end in zip(ordered, ends, strict=True) if d.state in ("stop", "slow")]


EARLY_S = 3.0  # how long before a mark's start_s a reaction may begin and still answer it


def explains(d: Decision, until: float, m: Mark, early_s: float = EARLY_S) -> bool:
    """Whether a stop or slow-down answers a mark: it fits the hazard and starts in its window,
    or it began at most early_s before start_s and still held then (MANA saw the hazard a moment
    before the person marking did; start_s is a judgement by eye)."""
    if not fits(d.why, m.hazard):
        return False
    began_early = m.start_s - early_s <= d.walk_s < m.start_s < until
    return m.start_s <= d.walk_s <= m.end_s or began_early


def score(
    marks: list[Mark], decisions: list[Decision], early_s: float = EARLY_S, told=()
) -> tuple[list[dict], list[Decision]]:
    """One row per mark (caught or not, the reaction time and the lead), and the false alarms,
    for one recording. A reaction already in force at start_s counts with a reaction of 0 s."""
    acting = held(decisions)
    rows = []
    for m in marks:
        answers = [d for d, until in acting if explains(d, until, m, early_s)]
        hit = min(answers, key=lambda d: max(d.walk_s, m.start_s)) if answers else None
        at = max(hit.walk_s, m.start_s) if hit else None
        rows.append(
            {
                "recording": m.recording,
                "hazard": m.hazard,
                "start_s": m.start_s,
                "end_s": m.end_s,
                "caught": hit is not None,
                "reaction_s": round(at - m.start_s, 2) if hit else None,
                "lead_s": round(m.end_s - at, 2) if hit else None,
                "decision": f"{hit.state}: {hit.why}" if hit else "",
                "note": m.note,
            }
        )
    false = [
        d
        for d, until in acting
        if about_ground(d.why)
        and not any(explains(d, until, m, early_s) for m in marks)
        # a told mark (a blocked way, a door) is something in the way: its obstacle stop is right
        and not any(explains(d, until, replace(m, hazard="obstacle"), early_s) for m in told)
    ]
    return rows, false


@dataclass
class Told:
    walk_s: float
    kind: str  # way or door
    text: str


def read_told(path: Path) -> list[Told]:
    """The way and door lines among the decisions `demo.replay --decisions` writes."""
    kinds = {k for k, _ in TOLD.values()}
    with open(path, newline="", encoding="utf-8") as f:
        return [
            Told(float(r["walk_s"]), r["kind"], r.get("text") or "")
            for r in csv.DictReader(f)
            if r.get("kind") in kinds
        ]


def answer(t: Told) -> str | None:
    """Which TOLD mark a line answers, or None when it is no answer (a way line about the
    destination, say)."""
    if t.kind == "way" and not t.text.startswith("Way ahead blocked"):
        return None
    found = [m for m, (k, w) in TOLD.items() if k == t.kind and w.lower() in t.text.lower()]
    return found[0] if len(found) == 1 else None


def score_told(marks: list[Mark], told: list[Told], early_s: float = EARLY_S) -> list[dict]:
    """One row per TOLD mark: told right (and how soon), and told wrong, for one recording."""
    rows = []
    for m in marks:
        kind = TOLD[m.hazard][0]
        said = [
            (t, answer(t))
            for t in told
            if t.kind == kind and m.start_s - early_s <= t.walk_s <= m.end_s
        ]
        right = [t for t, a in said if a == m.hazard]
        wrong = [t for t, a in said if a is not None and a != m.hazard]
        first = min(right, key=lambda t: t.walk_s) if right else None
        rows.append(
            {
                "recording": m.recording,
                "hazard": m.hazard,
                "start_s": m.start_s,
                "end_s": m.end_s,
                "right": first is not None,
                "wrong": len(wrong),
                "reaction_s": round(max(0.0, first.walk_s - m.start_s), 2) if first else None,
                "said": " | ".join(t.text for t in wrong) or (first.text if first else ""),
                "note": m.note,
            }
        )
    return rows


def told_table(rows: list[dict]) -> str:
    lines = [
        "| Told | Marked | Right | Wrong lines | Reaction (median) |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind in TOLD:
        mine = [r for r in rows if r["hazard"] == kind]
        if mine:
            hit = [r for r in mine if r["right"]]
            wrong = sum(r["wrong"] for r in mine)
            lines.append(
                f"| {kind} | {len(mine)} | {len(hit)} | {wrong} | {median(hit, 'reaction_s')} |"
            )
    return "\n".join(lines)


def median(rows: list[dict], key: str) -> str:
    return f"{statistics.median(r[key] for r in rows):.1f} s" if rows else "-"


def table(rows: list[dict], false: int, minutes: float) -> str:
    """The results table, one line per hazard kind, as docs/results.md takes it."""
    lines = [
        "| Hazard | Marked | Caught | Reaction (median) | Lead left (median) |",
        "|---|---:|---:|---:|---:|",
    ]
    for hazard in HAZARDS:
        mine = [r for r in rows if r["hazard"] == hazard]
        if not mine:
            continue
        hit = [r for r in mine if r["caught"]]
        lines.append(
            f"| {hazard} | {len(mine)} | {len(hit)} | {median(hit, 'reaction_s')} "
            f"| {median(hit, 'lead_s')} |"
        )
    hit = sum(r["caught"] for r in rows)
    lines.append(f"| all | {len(rows)} | {hit} | | |")
    rate = f"{false / minutes:.2f} a minute" if minutes > 0 else "n/a"
    lines += ["", f"False alarms: {false} in {minutes:.1f} minutes of walking ({rate})."]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--marks", type=Path, required=True, help="the hand marks, a CSV")
    ap.add_argument("--decisions", type=Path, required=True, help="the folder of <recording>.csv")
    ap.add_argument(
        "--recordings", type=Path, help="the recordings' folder, for each walk's length"
    )
    ap.add_argument("--out", type=Path, help="also write one row per mark here (CSV)")
    ap.add_argument(
        "--early", type=float, default=EARLY_S,
        help="seconds before a mark a held reaction may begin and still count (3)",
    )  # fmt: skip
    a = ap.parse_args(argv)

    marks = read_marks(a.marks)
    for name in dict.fromkeys(m.recording for m in marks):
        if not (a.decisions / f"{name}.csv").exists():
            print(f"no decisions for {name}: replay it with --decisions", file=sys.stderr)
            return 2
    # every walk replayed, marked or not: a walk with nothing to mark still counts its minutes
    # and its false alarms, and those are the walks that show false alarms most plainly
    names = sorted(p.stem for p in a.decisions.glob("*.csv"))
    rows, told_rows, false, minutes = [], [], 0, 0.0
    for name in names:
        decided = read_decisions(a.decisions / f"{name}.csv")
        here = [m for m in marks if m.recording == name]
        said = [m for m in here if m.hazard in TOLD]
        mine, wrong = score([m for m in here if m.hazard in REASONS], decided, a.early, said)
        told_rows += score_told(said, read_told(a.decisions / f"{name}.csv"), a.early)
        rows += mine
        false += len(wrong)
        minutes += walk_minutes(a.recordings / name if a.recordings else None, decided)
        for d in wrong:
            print(f"false alarm in {name} at {d.walk_s:.1f} s: {d.state}: {d.why}")
    unmarked = [n for n in names if n not in {m.recording for m in marks}]
    print(f"{len(names)} walks scored, {len(unmarked)} of them with no hazard marked")
    print(table(rows, false, minutes))
    if told_rows:
        print()
        print(told_table(told_rows))
        for r in told_rows:
            if r["wrong"]:
                print(f"told wrong in {r['recording']} at {r['start_s']} s: {r['said']}")
    if a.out and (rows or told_rows):  # one row per mark, hazards and told marks alike
        fields = list(dict.fromkeys(k for r in rows + told_rows for k in r))
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields, restval="", lineterminator="\n")
            w.writeheader()
            w.writerows(rows + told_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
