"""How the position source switched during GPS outages (#42). No ROS.

The position node's reports (time, source) are compared with the outages (start, end): how long
after each start the first report from another source came and which source that was, how many
times the source changed from that start to the next outage (or the end of the run), how long was
spent on each source, and how long after the end GPS came back. The target: a switch to the lidar
map within 2 s, one switch away and one back per outage, and no time on odometry. Away from GPS
is not enough: if the lidar gave no fresh pose, the position node falls back to odometry, which
is also "away" (Waqas, #182). Nor is a switch alone: GPS must come back after the outage, and
not before its end (#466).
"""

from __future__ import annotations

from dataclasses import dataclass

GPS, LIDAR_MAP, ODOMETRY = 0, 1, 2  # mana_msgs/PositionReport
NAMES = {GPS: "GPS", LIDAR_MAP: "lidar map", ODOMETRY: "odometry"}
# GPS time in an outage after the switch away that still passes: the outage's end comes from
# fault_script's log and the reports from /position, so allow a report's worth of skew
GPS_AFTER_SWITCH_S = 0.5


@dataclass
class Outage:
    start_s: float
    end_s: float
    switch_s: float | None  # from the start to the first report from another source
    changes: int  # source changes from the start to the next outage
    back_s: float | None  # from the end to the first GPS report after it
    away_source: int | None = None  # the source of that first other report
    on_s: dict[int, float] | None = None  # seconds on each source, start to end of the outage
    gps_after_s: float = 0.0  # seconds on GPS in the outage after the switch away

    @property
    def passed(self) -> bool:
        return (
            self.switch_s is not None
            and self.switch_s <= 2.0
            and self.away_source == LIDAR_MAP
            and self.changes <= 2
            and (self.on_s or {}).get(ODOMETRY, 0.0) == 0.0
            # back to GPS after the outage, and not during it: a run that never came back, or
            # one that left GPS for a moment and then reported it with the GPS still lost,
            # passed on the switch alone (#466)
            and self.back_s is not None
            and self.gps_after_s <= GPS_AFTER_SWITCH_S
        )


def outcomes(reports: list[tuple[float, int]], outages: list[tuple[float, float]]) -> list[Outage]:
    reports = sorted(reports)
    out = []
    for i, (start, end) in enumerate(outages):
        until = outages[i + 1][0] if i + 1 < len(outages) else float("inf")
        before = [s for t, s in reports if t < start]
        inside = [(t, s) for t, s in reports if start <= t < until]
        first = next(((t, s) for t, s in inside if s != GPS), None)
        away = None if first is None else first[0] - start
        back = next((t - end for t, s in inside if t >= end and s == GPS), None)
        sources = before[-1:] + [s for _, s in inside]
        changes = sum(a != b for a, b in zip(sources, sources[1:], strict=False))
        # each report holds until the next one; counted within the outage itself
        on: dict[int, float] = {}
        gps_after = 0.0
        timeline = ([(start, before[-1])] if before else []) + [
            (t, s) for t, s in inside if t < end
        ]
        for (t, s), (t2, _) in zip(timeline, timeline[1:] + [(end, None)], strict=False):
            on[s] = on.get(s, 0.0) + max(0.0, min(t2, end) - max(t, start))
            if s == GPS and first is not None:
                gps_after += max(0.0, min(t2, end) - max(t, first[0]))
        source = None if first is None else first[1]
        out.append(Outage(start, end, away, changes, back, source, on, gps_after))
    return out


def read_reports(csv_path: str) -> list[tuple[float, int]]:
    """(time, source) from `ros2 topic echo /position --csv`: sec, nanosec, frame, trust, source."""
    out = []
    with open(csv_path) as f:
        for line in f:
            cols = line.strip().split(",")
            if len(cols) >= 5 and cols[0].isdigit():
                out.append((int(cols[0]) + int(cols[1]) * 1e-9, int(cols[4])))
    return out


def read_outages(log_path: str) -> list[tuple[float, float]]:
    """(start, end) of each complete GPS dropout in fault_script's log ("(clock 123.45): gps
    dropout on", then "... off"). A start with no end after it, as when the drive ends during the
    outage, is left out: it cannot be scored."""
    import re

    events = re.findall(r"clock ([\d.]+)\): gps dropout (on|off)", open(log_path).read())
    out, start = [], None
    for t, state in events:
        if state == "on":
            start = float(t)
        elif start is not None:
            out.append((start, float(t)))
            start = None
    return out


def expected_outages(scenario: str = "gps_two_outages") -> int:
    """How many GPS dropouts the fault scenario switches on."""
    from mana_sim.fault_scenarios import FAULT_SCENARIOS

    steps = FAULT_SCENARIOS[scenario].steps
    return sum(s.sensor == "gps" and s.kind == "dropout" and s.active for s in steps)


def main(argv=None) -> int:
    """python3 -m mana_sim.switching position.csv faults.log [scenario]. Every outage of the
    scenario must be in the log and pass: a drive that ends early, or a log that lost a line,
    is a FAIL, not a pass on fewer outages (Komail, #182)."""
    import sys

    args = argv if argv is not None else sys.argv[1:]
    position_csv, fault_log = args[:2]
    expected = expected_outages(*args[2:3])
    outs = outcomes(read_reports(position_csv), read_outages(fault_log))
    for i, o in enumerate(outs, 1):
        away = "never" if o.switch_s is None else f"{o.switch_s:.2f} s"
        to = NAMES.get(o.away_source, "nothing")
        back = "not yet" if o.back_s is None else f"{o.back_s:.2f} s after it ended"
        spent = ", ".join(f"{NAMES.get(s, s)} {v:.1f} s" for s, v in sorted((o.on_s or {}).items()))
        print(f"outage {i} ({o.end_s - o.start_s:.0f} s): to the {to} after {away}, "
              f"{o.changes} source changes, GPS back {back}; on {spent}")  # fmt: skip
    if len(outs) != expected:
        print(f"{len(outs)} complete outages in the log, the scenario has {expected}")
    ok = len(outs) == expected and all(o.passed for o in outs)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
