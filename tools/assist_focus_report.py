"""Reads one Gazebo run's core log and report CSV (core_node's report_log) and prints what the
core saw: the obstacle report rate, when a person first came under 2.5 m, the stops and releases,
and the ground reports in the 3 s either side of each stop release.

    python3 tools/assist_focus_report.py LOGS_DIR TAG
"""

import csv
import re
import sys
from pathlib import Path

DECISION = re.compile(r"t=([\d.]+) reason=(.*) stop=(True|False) speed=([\d.]+) mode=(\w+)")


def read_decisions(text: str) -> list[tuple[float, str, bool, float, str]]:
    return [
        (float(m[1]), m[2], m[3] == "True", float(m[4]), m[5])
        for m in map(DECISION.search, text.splitlines())
        if m
    ]


def read_reports(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [
            {**r, "time": float(r["time"]), "distance_m": float(r["distance_m"])}
            for r in csv.DictReader(f)
        ]


def releases(decisions) -> list[float]:
    """The times a decision went from stop to no stop."""
    return [b[0] for a, b in zip(decisions, decisions[1:], strict=False) if a[2] and not b[2]]


def summarise(decisions, reports, window_s: float = 3.0, person_m: float = 2.5) -> list[str]:
    obstacle = [r for r in reports if r["topic"] == "obstacle"]
    ground = [r for r in reports if r["topic"] == "ground"]
    out = []
    if len(obstacle) > 1:
        span = obstacle[-1]["time"] - obstacle[0]["time"]
        out.append(f"obstacle reports: {len(obstacle)}, {(len(obstacle) - 1) / span:.1f} Hz")
    else:
        out.append(f"obstacle reports: {len(obstacle)}")
    near = next((r for r in obstacle if r["kind"] == "person" and r["distance_m"] < person_m), None)
    out.append(
        f"first person report under {person_m} m: t={near['time']:.2f} "
        f"{near['distance_m']:.2f} m ({near['source']}, trust {near['trust']})"
        if near
        else f"no person report under {person_m} m"
    )
    for t, reason, stop, speed, mode in decisions:
        out.append(f"  decision t={t:.2f} stop={stop} speed={speed:.2f} {mode} {reason}")
    for t in releases(decisions):
        out.append(f"ground reports within {window_s:g} s of the release at t={t:.2f}:")
        out += [
            f"  t={r['time']:.2f} ({r['time'] - t:+.2f}) {r['source']} {r['kind']} "
            f"{r['distance_m']:.2f} m trust {r['trust']}"
            for r in ground
            if abs(r["time"] - t) <= window_s
        ]
    return out


def main(argv=None) -> int:
    folder, tag = (
        Path(sys.argv[1] if argv is None else argv[0]),
        (sys.argv[2:] if argv is None else argv[1:])[0],
    )
    log, csv_path = folder / f"{tag}.core.log", folder / f"{tag}.reports.csv"
    if not csv_path.exists() or not log.exists():
        print(f"{tag}: no core log or report csv")
        return 1
    print(f"== {tag}")
    print(
        "\n".join(
            summarise(read_decisions(log.read_text(errors="replace")), read_reports(csv_path))
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
