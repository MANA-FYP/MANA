"""Round-trip time, jitter and loss of the board link, from the bridge's log (docs/hil-plan.md).

    python3 tools/hil_link.py hil_bridge.jsonl [--min-duration 1800]

The log is the JSON-lines file hil_bridge writes (mana_sim/hil_logic.py, log_line). The stage 1
pass criterion 1 is checked line by line: median round trip at most 20 ms, 99th percentile at
most 50 ms, jitter (99th percentile minus median) at most 30 ms, loss under 1 %, no gap of more
than 3 commands in a row, no false trip, over at least 30 minutes. Each prints PASS or FAIL.
Exit 0 when all pass, 1 otherwise. The limits are proposals from the plan, not results.
"""

import argparse
import json
import sys
from dataclasses import dataclass

LIMITS = {
    "median_ms": 20.0,
    "p99_ms": 50.0,
    "jitter_ms": 30.0,
    "loss_pct": 1.0,
    "max_gap": 3,
    "min_duration_s": 1800.0,
}
FAULT_WINDOW_S = 5.0  # a trip this soon after an injected fault is the fault's, not a false trip
TAIL_S = 0.5  # commands this close to the end of the log may still have an echo on the way
ON = 3  # the board's status when the motors are on


def percentile(values: list[float], p: float) -> float:
    """The p-th percentile (0 to 100) by linear interpolation, as numpy does."""
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def load(lines) -> list[dict]:
    return [json.loads(line) for line in lines if line.strip()]


@dataclass
class Link:
    duration_s: float
    sent: int
    answered: int
    rtt_ms: list[float]
    max_gap: int
    false_trips: int
    armed: bool

    @property
    def loss_pct(self) -> float:
        return 100.0 * (self.sent - self.answered) / self.sent if self.sent else 100.0


def analyse(events: list[dict]) -> Link:
    if not events:
        return Link(0.0, 0, 0, [], 0, 0, False)
    end = max(e["t"] for e in events)
    cmds: dict[str, list[int]] = {}
    for e in events:
        if e["ev"] == "cmd" and e["t"] <= end - TAIL_S:
            cmds.setdefault(e["stream"], []).append(e["seq"])
    echoed = {(e["stream"], e["seq"]) for e in events if e["ev"] == "echo"}
    sent = sum(len(v) for v in cmds.values())
    answered = sum((s, q) in echoed for s, v in cmds.items() for q in v)
    max_gap = 0
    for s, seqs in cmds.items():
        run = 0
        for q in seqs:
            run = 0 if (s, q) in echoed else run + 1
            max_gap = max(max_gap, run)
    faults = [e["t"] for e in events if e["ev"] == "fault"]
    on, trips, armed = False, 0, False
    for e in (e for e in events if e["ev"] == "status"):
        if e["v"] == ON:
            on = armed = True
        elif on:
            on = False
            trips += not any(0.0 <= e["t"] - f <= FAULT_WINDOW_S for f in faults)
    return Link(
        duration_s=end - min(e["t"] for e in events),
        sent=sent,
        answered=answered,
        rtt_ms=[e["rtt_s"] * 1000.0 for e in events if e["ev"] == "echo"],
        max_gap=max_gap,
        false_trips=trips,
        armed=armed,
    )


def check(link: Link, limits: dict) -> list[tuple[str, bool, str]]:
    """(name, passed, what was measured) per criterion."""
    if link.rtt_ms:
        med, p99 = percentile(link.rtt_ms, 50), percentile(link.rtt_ms, 99)
    else:
        med = p99 = float("inf")
    return [
        ("duration", link.duration_s >= limits["min_duration_s"], f"{link.duration_s:.0f} s"),
        ("armed", link.armed, "the board reached status 3" if link.armed else "never status 3"),
        ("median round trip", med <= limits["median_ms"], f"{med:.1f} ms"),
        ("99th percentile", p99 <= limits["p99_ms"], f"{p99:.1f} ms"),
        ("jitter", p99 - med <= limits["jitter_ms"], f"{p99 - med:.1f} ms"),
        ("loss", link.loss_pct < limits["loss_pct"], f"{link.loss_pct:.2f} % of {link.sent}"),
        ("longest gap", link.max_gap <= limits["max_gap"], f"{link.max_gap} commands"),
        ("false trips", link.false_trips == 0, str(link.false_trips)),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", help="the bridge's JSON-lines log")
    ap.add_argument("--min-duration", type=float, default=LIMITS["min_duration_s"], help="seconds")
    a = ap.parse_args(argv)
    with open(a.log) as f:
        link = analyse(load(f))
    results = check(link, {**LIMITS, "min_duration_s": a.min_duration})
    for name, ok, text in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {text}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
