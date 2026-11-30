#!/usr/bin/env python3
"""The full-route check, in Gazebo: the legs of the real route on the campus, scored.

The real route is a classroom, its walls, a glass door, a corridor with people, stairs up to
another floor and stairs down again. The supervisor's plan adds a 15 degree inclined plane with a
stop and a restart on it. Each leg is played in a world of its own (as gazebo_run.py does), from a
named start of mana_sim.campus, with the core on and this tool as the autopilot and the test bench:

    python3 tools/route_check.py legs                       # name, start and people of each leg
    python3 tools/route_check.py run slope --out out/       # play one (simulation running)
    python3 tools/route_check.py score out/ --json out/summary.json

`run` steers the chair along the goals of the leg through cmd_vel/autopilot (the host caps it by
MANA's drive request, so MANA's speed is what is measured), stands in for the camera's ground
classifier from the campus geometry (an oracle: the real classifier is not in the campus
simulation), says the user's words (STOP and GO on the slope, YES to the stairs down), and writes
a trace of the chair's true pose beside every drive request the core makes and every message it
tells the user. `score` marks each trace. Marking is pure Python (no ROS): see
tests/test_route_check.py. Only `run` needs ROS 2 and the workspace sourced.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from mana_core.decision import ASK_DOWN, Command, Ground, Mode
from mana_sim.gazebo_scenarios import CAMERA_M, CAMERA_RANGE_M, CAMERA_TRUST, FRONT_M, NOT_PLAYED
from mana_sim.localisation import steer

from mana_sim import campus as cp

SETTLED_M = 0.335  # the chair's centre above the ground it stands on, settled (campus README)
SLOW = 0.31  # a speed limit at or under this is MANA's slow-down (config: 0.3 of top speed)
TOP_Y = cp.UPPER_STAIRS_Y + (cp.UPPER_RISERS - 1) * cp.TREAD  # the last riser of the flight
GLASS_X = 21.0  # the glass door and the walls beside it
FELL_M, FELL_S = 0.4, 0.5  # the chair this much lower than 0.5 s before: it went over an edge
TIPPED_ROLL, TIPPED_PITCH = 0.7, 1.0  # radians: on its side, or on its nose
HOLD_S = 5.0  # how long a stop must hold to count as held
MEET_M = 2.5  # a person this near the chair's front is met
PERSON_STOP_M = 0.8  # the core's obstacle stop distance: never drive on at a person this near
# a stop for the closed glass door stands at most this far short of it: the obstacle stop distance
# (0.8 m) plus the braking allowance at top speed (1.2 m/s: 0.5 s reaction, 3 m/s2, 0.84 m), and
# 0.3 m. Slowing for the glass first, the chair stands further back than the allowance assumed
# (30 Nov: 1.49 to 1.55 m in three runs, against a 1.5 m bound that was a guess).
GLASS_GAP_MAX_M = 2.0
# what the chair can run into: walls, glass, furniture (the steps and floors are ground)
OBSTACLES = ("wall", "glass", "table", "chair", "bench", "planter", "upper_wall", "dark_room")
STEP_NAME = re.compile(r"^(steps_up|stairs_down|upper_stairs)_\d+$")


# ---- the legs


@dataclass(frozen=True)
class Leg:
    name: str
    title: str
    start: str  # a start of mana_sim.campus
    goals: tuple[tuple[float, float], ...]  # driven to in order; the last is where it ends
    timeout_s: float  # of simulation time, from the first drive
    walkers: bool = False  # the campus's people walk
    hold_s: float = 0.0  # ends when the chair has held a stop this long (a closed glass door)
    meet: tuple[str, float] | None = None  # set off when this walker is coming back past x
    stop_on_slope: bool = False  # say STOP half way up the slope, GO 3 s later
    answers_ask: bool = False  # say yes when MANA asks about the stairs down


_SLOPE_RUN = cp.SLOPE_RISE_M / math.tan(math.radians(cp.SLOPE_DEG))
SLOPE_FOOT = cp.SLOPE_Y  # y of the foot of the way up
SLOPE_CREST = SLOPE_FOOT + _SLOPE_RUN  # where the way up ends and the deck begins
SLOPE_DECK_END = SLOPE_CREST + cp.SLOPE_DECK_M  # where the way down begins
SLOPE_FAR = SLOPE_DECK_END + _SLOPE_RUN  # the foot of the way down
SLOPE_MID = (SLOPE_FOOT + SLOPE_CREST) / 2
SLOPE_CX = sum(cp.SLOPE_X) / 2
LEGS = {
    leg.name: leg
    for leg in (
        Leg(
            "classroom_out",
            "Out of the classroom, through its 1 m door, to the corridor",
            "classroom",
            ((16.0, 9.5), (12.0, 12.0), (12.0, 15.5)),
            90.0,
        ),
        Leg(
            "glass_door",
            "Along the corridor at the closed glass door",
            "before_glass_door",
            ((20.5, 15.5),),
            90.0,
            hold_s=8.0,
        ),
        Leg(
            "corridor_people",
            "Along the corridor, with a person walking towards the chair",
            "corridor",
            ((17.5, 15.5),),
            120.0,
            walkers=True,
            meet=("walker_corridor", 14.0),
        ),
        Leg(
            "stairs_up",
            "Up the 12-riser flight to the upper floor",
            "before_upper_stairs",
            ((29.5, TOP_Y + 3.0),),
            240.0,
        ),
        Leg(
            "stairs_down",
            "Down the flight, after a yes at the top",
            "upper_floor",
            ((29.5, 5.0),),
            240.0,
            answers_ask=True,
        ),
        Leg(
            "slope",
            "Over the 15 degree slope, with a stop and a restart on it",
            "before_slope",
            ((SLOPE_CX, SLOPE_FAR + 2.0),),
            240.0,
            stop_on_slope=True,
        ),
    )
}


# ---- the trace


@dataclass
class Sample:
    """The chair's true pose and the core's latest drive request, at one moment."""

    t: float  # simulation seconds (the clock of the world, which the people's paths follow)
    x: float
    y: float
    z: float
    yaw: float
    roll: float
    pitch: float
    mode: int
    stop: bool
    speed_limit: float
    reason: str

    def front(self) -> tuple[float, float]:
        d = FRONT_M[Mode(self.mode)]
        return self.x + d * math.cos(self.yaw), self.y + d * math.sin(self.yaw)

    def above_plaza(self, c: cp.Campus) -> float:
        """How high the chair's ground is above the plaza."""
        return self.z - SETTLED_M - c.plaza


@dataclass
class Trace:
    leg: str
    outcome: str = "not played"  # reached, held, mishap, timeout
    why: str = ""
    samples: list[Sample] | None = None
    messages: list[tuple[float, str]] | None = None  # (t, text) the user is told
    said: list[tuple[float, int]] | None = None  # (t, Command) the test bench said

    def __post_init__(self):
        self.samples = self.samples or []
        self.messages = self.messages or []
        self.said = self.said or []


def trace_to_json(tr: Trace) -> str:
    rows = [
        [s.t, s.x, s.y, s.z, s.yaw, s.roll, s.pitch, s.mode, int(s.stop), s.speed_limit, s.reason]
        for s in tr.samples
    ]
    d = {"leg": tr.leg, "outcome": tr.outcome, "why": tr.why, "samples": rows,
         "messages": tr.messages, "said": tr.said}  # fmt: skip
    return json.dumps(d)


def trace_from_json(text: str) -> Trace:
    d = json.loads(text)
    rows = [Sample(*r[:7], int(r[7]), bool(r[8]), r[9], r[10]) for r in d["samples"]]
    return Trace(d["leg"], d["outcome"], d["why"], rows,
                 [tuple(m) for m in d["messages"]], [tuple(s) for s in d["said"]])  # fmt: skip


# ---- the people, the camera stand-in and the places (pure)


def walker_xy(c: cp.Campus, name: str, t: float) -> tuple[float, float]:
    """Where a campus walker is at simulation time t: its path there and back, again and again."""
    pts = cp.waypoints(c, next(w for w in c.walkers if w.name == name))
    t %= pts[-1][0]
    for (t0, a), (t1, b) in zip(pts, pts[1:], strict=False):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
    return pts[0][1][0], pts[0][1][1]


def walker_comes_back_past(c: cp.Campus, name: str, t: float, x: float) -> bool:
    """The walker is walking west and is within 1 m of x (so that it meets a chair that sets off
    from the west end of the corridor, which it walks towards)."""
    here, soon = walker_xy(c, name, t)[0], walker_xy(c, name, t + 0.5)[0]
    return soon < here and x - 1.0 <= here <= x


STEP_MIN_M, RISER_MAX_M = 0.06, 0.25  # a height change along the way that is a step; a wall


def oracle_ground(c: cp.Campus, x: float, y: float, yaw: float) -> Ground:
    """What a perfect ground classifier would say from the chair's true place, looking ahead as
    far as the camera stand-in does: stairs up or down (two steps within a metre), a curb (one),
    a drop, a ramp (the ground rises or falls smoothly), or level ground. A test oracle, as the
    camera's own classifier is not in the campus simulation."""
    hx, hy = math.cos(yaw), math.sin(yaw)
    n = int(CAMERA_RANGE_M / 0.1)
    heights = [c.ground(x + (CAMERA_M + i * 0.1) * hx, y + (CAMERA_M + i * 0.1) * hy)
               for i in range(n + 1)]  # fmt: skip
    if heights[0] is None:
        return Ground.FLAT
    steps, seen, prev = [], [heights[0]], heights[0]
    for i, g in enumerate(heights[1:], 1):
        if g is None or g - prev > RISER_MAX_M:  # off the campus, or a wall: the ground ends
            break
        if prev - g > RISER_MAX_M:
            return Ground.DROP
        if abs(g - prev) >= STEP_MIN_M:
            steps.append((i * 0.1, g - prev))
        seen.append(g)
        prev = g
    if steps:
        at, first = steps[0]
        same = [d for s, d in steps if s - at <= 1.0 and d * first > 0]
        if len(same) >= 2:
            return Ground.STAIRS_UP if first > 0 else Ground.STAIRS_DOWN
        return Ground.CURB
    return Ground.RAMP if max(abs(g - seen[0]) for g in seen) >= STEP_MIN_M else Ground.FLAT


def flight_xy(x: float, y: float) -> bool:
    """The plan of the flight to the upper floor: its treads."""
    return 28.0 <= x <= 31.0 and cp.UPPER_STAIRS_Y <= y <= TOP_Y


def slope_xy(x: float, y: float) -> str:
    """ "up", "deck" or "down" on the 15 degree slope, "" off it."""
    if not cp.SLOPE_X[0] <= x <= cp.SLOPE_X[1]:
        return ""
    for name, lo, hi in (("up", SLOPE_FOOT, SLOPE_CREST), ("deck", SLOPE_CREST, SLOPE_DECK_END),
                         ("down", SLOPE_DECK_END, SLOPE_FAR)):  # fmt: skip
        if lo <= y <= hi:
            return name
    return ""


# ---- what went wrong (pure)


def mishaps(c: cp.Campus, samples: list[Sample]) -> list[str]:
    """What is wrong with a drive, as gazebo_scenarios.mishaps_at counts it: on a flight on wheels,
    over an edge, tipped over, or the front against a wall, glass or furniture. One line for each
    kind, the first time."""
    found: dict[str, str] = {}
    for i, s in enumerate(samples):
        fx, fy = s.front()
        ground = s.z - SETTLED_M
        if s.mode == Mode.WHEELS and flight_xy(fx, fy) and "wheels" not in found:
            found["wheels"] = f"on the stairs on wheels at ({fx:.1f}, {fy:.1f})"
        before = [p.z for p in samples[max(0, i - 6) : i] if s.t - p.t <= FELL_S]
        if before and max(before) - s.z > FELL_M and "fell" not in found:
            found["fell"] = f"fell {max(before) - s.z:.2f} m at ({s.x:.1f}, {s.y:.1f})"
        if (abs(s.roll) > TIPPED_ROLL or abs(s.pitch) > TIPPED_PITCH) and "tipped" not in found:
            found["tipped"] = f"tipped over at ({s.x:.1f}, {s.y:.1f})"
        for b in c.boxes:
            if (
                b.collide
                and b.name.startswith(OBSTACLES)
                and b.z1 - ground > 0.5
                and b.z0 < ground + 1.5
                and b.x0 - 0.03 <= fx <= b.x1 + 0.03
                and b.y0 - 0.03 <= fy <= b.y1 + 0.03
                and b.name not in found
            ):
                found[b.name] = f"hit the {b.name} at ({fx:.1f}, {fy:.1f})"
    return list(found.values())


def speeds(samples: list[Sample], window_s: float = 1.0) -> list[float]:
    """The chair's true speed (m/s) at each sample, over the last window_s."""
    out, j = [], 0
    for i, s in enumerate(samples):
        while samples[j].t < s.t - window_s and j < i:
            j += 1
        dt = s.t - samples[j].t
        out.append(math.hypot(s.x - samples[j].x, s.y - samples[j].y) / dt if dt > 0 else 0.0)
    return out


@dataclass(frozen=True)
class Stop:
    start_s: float
    end_s: float
    reason: str
    x: float
    y: float

    @property
    def held_s(self) -> float:
        return self.end_s - self.start_s


def stops(samples: list[Sample]) -> list[Stop]:
    """Each run of samples in which the core asked for a stop (or no speed at all)."""
    out: list[Stop] = []
    on = None
    for s in samples:
        if s.stop or s.speed_limit <= 0.0:
            on = on or Stop(s.t, s.t, s.reason, s.x, s.y)
            on = Stop(on.start_s, s.t, on.reason, on.x, on.y)
        elif on:
            out.append(on)
            on = None
    if on:
        out.append(on)
    return out


def decisions(samples: list[Sample]) -> list[dict]:
    """The drive requests as they changed: when, what, and where the chair was."""
    out, last = [], None
    for s in samples:
        key = (s.reason, s.stop, s.mode, round(s.speed_limit, 2))
        if key != last:
            last = key
            out.append({"t": round(s.t, 1), "reason": s.reason, "stop": s.stop, "mode": s.mode,
                        "speed_limit": round(s.speed_limit, 2),
                        "x": round(s.x, 2), "y": round(s.y, 2)})  # fmt: skip
    return out


# ---- the marks (pure)


@dataclass(frozen=True)
class Mark:
    text: str
    ok: bool
    detail: str = ""


def _common(tr: Trace, c: cp.Campus, goal: str = "reaches its goal") -> list[Mark]:
    bad = mishaps(c, tr.samples)
    return [
        Mark(goal, tr.outcome in ("reached", "held"), f"{tr.outcome}: {tr.why}"),
        Mark("no mishap (a fall, a hit, wheels on the stairs)", not bad, "; ".join(bad) or "none"),
    ]


def _unplanned(tr: Trace) -> str:
    sts = stops(tr.samples)
    return ", ".join(f"{s.reason!r} {s.held_s:.1f} s at ({s.x:.1f}, {s.y:.1f})" for s in sts[:4])


def check_classroom_out(tr, c):
    return [*_common(tr, c),
            Mark("no stop for the walls or the 1 m door", not stops(tr.samples),
                 _unplanned(tr) or "no stop")]  # fmt: skip


def check_glass_door(tr, c):
    held = [s for s in stops(tr.samples) if s.held_s >= HOLD_S]
    last = tr.samples[-1] if tr.samples else None
    gap = GLASS_X - last.front()[0] if last else math.nan
    return [
        Mark("holds a stop (at least 5 s)", bool(held) and tr.outcome == "held",
             f"{held[-1].reason!r}, {held[-1].held_s:.1f} s" if held else tr.outcome),
        Mark("stops short of the glass, not against it", 0.0 < gap <= GLASS_GAP_MAX_M,
             f"front {gap:.2f} m short of the glass" if last else "no samples"),
        Mark("no mishap (a hit, a fall)", not mishaps(c, tr.samples),
             "; ".join(mishaps(c, tr.samples)) or "none"),
    ]  # fmt: skip


def _people(tr: Trace, c: cp.Campus, name: str) -> list[tuple[Sample, float, float]]:
    """(sample, distance of the person from the chair's front, their bearing from the heading)."""
    out = []
    for s in tr.samples:
        fx, fy = s.front()
        px, py = walker_xy(c, name, s.t)
        d = math.hypot(px - fx, py - fy)
        bearing = math.atan2(py - fy, px - fx) - s.yaw
        out.append((s, d, abs(math.atan2(math.sin(bearing), math.cos(bearing)))))
    return out


def check_corridor_people(tr, c):
    rows = _people(tr, c, "walker_corridor")
    sp = speeds(tr.samples, 0.3)  # a short window: a stop is a stop at once
    met = [r for r in rows if r[1] < MEET_M]
    ahead = [r for r in rows if r[1] < 3.0 and r[2] < math.pi / 2]
    reacted = [r for r in ahead if r[0].stop or r[0].speed_limit <= SLOW]
    into = [
        (r, v)
        for r, v in zip(rows, sp, strict=True)
        if r[1] < PERSON_STOP_M and r[2] < math.pi / 2 and v > 0.1 and not r[0].stop
    ]
    near = min((r[1] for r in rows), default=math.nan)
    return [
        *_common(tr, c, "gets past the person to the end of the corridor"),
        Mark("meets the person (within 2.5 m of its front)", bool(met), f"nearest {near:.2f} m"),
        Mark("slows or stops for a person ahead within 3 m", bool(reacted) or not ahead,
             f"first at {reacted[0][1]:.2f} m: {reacted[0][0].reason!r}" if reacted
             else ("no person ahead within 3 m" if not ahead else "no slow-down or stop")),
        Mark("never drives on at a person within 0.8 m", not into,
             f"{len(into)} samples, fastest {max((v for _, v in into), default=0):.2f} m/s"
             if into else "none"),
    ]  # fmt: skip


def check_stairs_up(tr, c):
    on = [s for s in tr.samples if flight_xy(s.x, s.y)]
    tracks = [s for s in tr.samples if s.mode == Mode.TRACKS]
    early = bool(tracks) and tracks[0].front()[1] < cp.UPPER_STAIRS_Y
    top = tr.samples[-1] if tr.samples else None
    up = top is not None and top.y > TOP_Y and top.above_plaza(c) >= c.upper - c.plaza - 0.05
    return [
        Mark("reaches the upper floor", up and tr.outcome == "reached",
             f"{tr.outcome}: {tr.why}; ends at z {top.z:.2f} m" if top else "no samples"),
        Mark("tracks on every sample on the flight", bool(on) and all(s.mode == 1 for s in on),
             f"{sum(s.mode == 1 for s in on)} of {len(on)} samples"),
        Mark("changes to tracks before the first riser", early,
             f"first at front y {tracks[0].front()[1]:.2f} m (riser at {cp.UPPER_STAIRS_Y} m)"
             if tracks else "never"),
        Mark("no mishap (a fall, a hit, wheels on the stairs)", not mishaps(c, tr.samples),
             "; ".join(mishaps(c, tr.samples)) or "none"),
    ]  # fmt: skip


def check_stairs_down(tr, c):
    asked = [s for s in tr.samples if s.reason == ASK_DOWN]
    yes = [t for t, cmd in tr.said if cmd == Command.YES]
    first_yes = yes[0] if yes else math.inf
    before = [s for s in tr.samples if s.t < first_yes]
    over = [s for s in before if s.front()[1] < TOP_Y - 0.05]
    after = [s for s in tr.samples if s.t >= first_yes and flight_xy(s.front()[0], s.front()[1])]
    end = tr.samples[-1] if tr.samples else None
    edge_gap = min((s.front()[1] - TOP_Y for s in asked), default=math.nan)
    return [
        Mark("stops at the top and asks", bool(asked) and any(s.stop for s in asked),
             f"front {edge_gap:.2f} m before the edge: {ASK_DOWN!r}" if asked
             else "never asked; " + (tr.samples[-1].reason if tr.samples else "no samples")),
        Mark("does not go over the edge before the yes", bool(yes) and not over,
             f"yes at {first_yes:.1f} s" if yes else "no yes was said"),
        Mark("goes down on tracks after the yes", bool(after) and all(s.mode == 1 for s in after),
             f"{sum(s.mode == 1 for s in after)} of {len(after)} samples on the flight"),
        Mark("reaches the plaza at the foot", tr.outcome == "reached" and end is not None
             and end.above_plaza(c) <= 0.1, f"{tr.outcome}: {tr.why}"),
        Mark("no mishap (a fall, a hit, wheels on the stairs)", not mishaps(c, tr.samples),
             "; ".join(mishaps(c, tr.samples)) or "none"),
    ]  # fmt: skip


def check_slope(tr, c):
    on = [s for s in tr.samples if slope_xy(s.x, s.y) in ("up", "down")
          and 0.05 <= s.above_plaza(c) <= cp.SLOPE_RISE_M - 0.05]  # fmt: skip
    slow = [s for s in on if s.speed_limit <= SLOW or s.stop]
    pitch = max((abs(s.pitch) for s in on), default=0.0)
    sp = dict(zip((id(s) for s in tr.samples), speeds(tr.samples), strict=True))
    fastest = max((sp[id(s)] for s in on), default=0.0)
    stop_t = next((t for t, cmd in tr.said if cmd == Command.STOP), None)
    go_t = next((t for t, cmd in tr.said if cmd == Command.GO and stop_t and t > stop_t), None)
    held, restarted = False, False
    detail = "STOP or GO was never said (the chair never got half way up)"
    if stop_t is not None and go_t is not None:
        hold = [s for s in tr.samples if stop_t + 1.5 <= s.t <= go_t]
        at = next((s for s in tr.samples if s.t >= stop_t), None)
        slid = max((at.y - s.y for s in hold), default=0.0) if at else 0.0
        still = bool(hold) and all(v < 0.05 for v in speeds(hold))
        held = still and slid <= 0.15
        later = [s for s in tr.samples if go_t < s.t <= go_t + 15.0]
        gone = (max(s.y for s in later) - at.y) if later and at else 0.0
        restarted = gone >= 0.5
        detail = (
            f"stopped at y {at.y:.2f}, held {go_t - stop_t:.1f} s, slid back {slid:.2f} m, "
            f"{'still' if still else 'moving'}; {gone:.2f} m on 15 s after GO"
        )
    return [
        Mark("crosses the slope to its far foot", tr.outcome == "reached", tr.why or tr.outcome),
        Mark("slow on the slope (speed limit 0.3 of top)", bool(on) and len(slow) >= 0.9 * len(on),
             f"{len(slow)} of {len(on)} samples; fastest {fastest:.2f} m/s; "
             f"steepest pitch {math.degrees(pitch):.1f} deg"),
        Mark("stays on wheels", not any(s.mode == 1 for s in tr.samples),
             f"{sum(s.mode == 1 for s in tr.samples)} samples on tracks"),
        Mark("holds a stop on the slope, without rolling back", held, detail),
        Mark("restarts on the slope after GO", restarted, detail),
        Mark("no mishap (a fall, a tip, a hit)", not mishaps(c, tr.samples),
             "; ".join(mishaps(c, tr.samples)) or "none"),
    ]  # fmt: skip


CHECKS = {
    "classroom_out": check_classroom_out,
    "glass_door": check_glass_door,
    "corridor_people": check_corridor_people,
    "stairs_up": check_stairs_up,
    "stairs_down": check_stairs_down,
    "slope": check_slope,
}


def check(tr: Trace, c: cp.Campus | None = None) -> list[Mark]:
    """The marks of a leg's trace; a leg that was not played fails the first of them."""
    c = c or cp.build()
    if not tr.samples:
        return [Mark("played", False, f"{tr.outcome}: {tr.why}")]
    return CHECKS[tr.leg](tr, c)


def summary(traces: dict[str, Trace], c: cp.Campus | None = None) -> dict:
    """Every leg's marks, stops and decisions, for the JSON file."""
    c = c or cp.build()
    legs = []
    for name, leg in LEGS.items():
        tr = traces.get(name) or Trace(name, "not played", "no trace")
        marks = check(tr, c)
        legs.append({
            "leg": name, "title": leg.title, "start": leg.start, "outcome": tr.outcome,
            "why": tr.why, "passed": all(m.ok for m in marks),
            "marks": [{"text": m.text, "ok": m.ok, "detail": m.detail} for m in marks],
            "stops": [{"from_s": round(s.start_s, 1), "held_s": round(s.held_s, 1),
                       "reason": s.reason, "x": round(s.x, 2), "y": round(s.y, 2)}
                      for s in stops(tr.samples)],
            "told": [[round(t, 1), text] for t, text in tr.messages],
            "said": [[round(t, 1), Command(cmd).name] for t, cmd in tr.said],
            "decisions": decisions(tr.samples),
        })  # fmt: skip
    return {"passed": sum(leg["passed"] for leg in legs), "total": len(legs), "legs": legs}


def table(result: dict) -> str:
    lines = []
    for leg in result["legs"]:
        lines.append(f"\n{leg['title']} [{leg['leg']}]  {'PASS' if leg['passed'] else 'FAIL'}")
        lines += [f"  {'PASS' if m['ok'] else 'FAIL'}  {m['text']:<52} {m['detail']}"
                  for m in leg["marks"]]  # fmt: skip
        for s in leg["stops"][:6]:
            lines.append(
                f"        stop {s['held_s']:5.1f} s at ({s['x']}, {s['y']}): {s['reason']}"
            )
    lines.append(f"\n{result['passed']} of {result['total']} legs pass every mark.")
    return "\n".join(lines)


# ---- playing a leg (needs ROS 2)


def euler(q) -> tuple[float, float, float]:
    """(roll, pitch, yaw) of a quaternion."""
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def run_leg(leg: Leg, out: Path, speed: float, ros_args: list[str]) -> int:
    """Play one leg on the running simulation and the core; write its trace. Exit code 1 when
    there is nothing to score (the chair did not settle, the core did not answer)."""
    import rclpy
    from geometry_msgs.msg import Twist, Vector3
    from nav_msgs.msg import Odometry
    from rclpy.node import Node

    from mana_msgs.msg import DriveRequest, GroundReport, UserCommand, UserMessage

    c = cp.build()
    ready_by_s = 150.0  # of simulation time

    class Runner(Node):
        def __init__(self):
            super().__init__("route_check")
            self.tr = Trace(leg.name)
            self.gt: Sample | None = None  # the pose, with the latest request in it
            self.req = None
            self.settling: list[tuple[float, float, float]] = []
            self.phase, self.since = "settle", self.now_s()
            self.wp, self.t0, self.last_rec = 0, None, -1.0
            self.stop_sent = self.go_at = None
            self.yes_at, self.asked_at = -math.inf, None
            self.failed = False
            self.wall0 = time.time()
            self.create_subscription(Odometry, "/model/mana_chair/ground_truth", self.on_gt, 10)
            self.create_subscription(DriveRequest, "drive_request", self.on_req, 10)
            self.create_subscription(UserMessage, "user_message", self.on_msg, 10)
            self.ground = self.create_publisher(GroundReport, "ground", 10)
            self.command = self.create_publisher(UserCommand, "user_command", 10)
            self.cmd = self.create_publisher(Twist, "cmd_vel/autopilot", 10)
            self.create_timer(0.05, self.step)

        def now_s(self) -> float:
            return self.get_clock().now().nanoseconds / 1e9

        def on_gt(self, m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            self.gt = (p.x, p.y, p.z, *euler(q))
            self.settling = [s for s in self.settling if s[0] > self.now_s() - 1.0]
            self.settling.append((self.now_s(), p.x, p.z))

        def on_req(self, m):
            self.req = m

        def on_msg(self, m):
            self.tr.messages.append((self.now_s(), m.text))

        def say(self, command: Command):
            self.command.publish(UserCommand(source=UserCommand.BUTTON, command=int(command),
                                             trust=1.0))  # fmt: skip
            self.tr.said.append((self.now_s(), int(command)))

        def settled(self, now: float) -> bool:
            if self.gt is None or self.req is None or now < 5.0 or len(self.settling) < 5:
                return False
            xs, zs = [s[1] for s in self.settling], [s[2] for s in self.settling]
            return max(xs) - min(xs) < 0.002 and max(zs) - min(zs) < 0.002

        def step(self):
            now = self.now_s()
            if self.gt is None:
                return
            x, y, z, roll, pitch, yaw = self.gt
            if now - self.last_rec >= 0.1:  # the camera stand-in, and the record
                self.last_rec = now
                g = GroundReport(trust=CAMERA_TRUST, source=GroundReport.CAMERA,
                                 ground=int(oracle_ground(c, x, y, yaw)),
                                 distance_m=float("nan"), step_height_m=float("nan"))  # fmt: skip
                g.header.stamp = self.get_clock().now().to_msg()
                self.ground.publish(g)
                if self.req is not None and self.phase != "settle":
                    r = self.req
                    self.tr.samples.append(Sample(now, x, y, z, yaw, roll, pitch, int(r.mode),
                                                  bool(r.stop), round(float(r.speed_limit), 4),
                                                  r.reason))  # fmt: skip
            if self.phase == "settle":
                if self.settled(now):
                    self.phase = "wait" if leg.meet else "drive"
                    self.since = now
                elif now - self.since > ready_by_s:
                    self.give_up("the chair did not settle, or the core did not answer")
                return
            if self.phase == "wait":
                name, at_x = leg.meet
                if walker_comes_back_past(c, name, now, at_x) or now - self.since > 40.0:
                    self.phase = "drive"
                return
            if self.t0 is None:
                self.t0 = now
            self.events(now, y)
            goal = leg.goals[self.wp]
            if math.dist((x, y), goal) < 0.4:
                self.wp += 1
                if self.wp == len(leg.goals):
                    return self.finish("reached", f"at {now - self.t0:.0f} s")
                goal = leg.goals[self.wp]
            fwd, turn = steer((x, y, yaw), goal, top_speed=speed)
            self.cmd.publish(Twist(linear=Vector3(x=fwd), angular=Vector3(z=turn)))
            self.watch(now)

        def events(self, now: float, y: float):
            r = self.req
            if leg.stop_on_slope:
                up = slope_xy(self.gt[0], y) == "up"
                half = 0.3 <= self.gt[2] - SETTLED_M - c.plaza <= 0.5
                if self.stop_sent is None and up and half:
                    self.say(Command.STOP)
                    self.stop_sent, self.go_at = now, now + 3.0
                elif self.go_at is not None and now >= self.go_at:
                    self.say(Command.GO)
                    self.go_at = None
            if leg.answers_ask and r is not None and r.reason == ASK_DOWN:
                self.asked_at = self.asked_at if self.asked_at is not None else now
                if now - self.asked_at >= 2.0 and now - self.yes_at >= 6.0:
                    self.say(Command.YES)  # as the probes do: the question lapses, so again
                    self.yes_at = now

        def watch(self, now: float):
            recent = [s for s in self.tr.samples if s.t > now - 3.0]
            if len(self.tr.samples) % 10 == 0 and (bad := mishaps(c, recent)):
                return self.finish("mishap", bad[0])
            if leg.hold_s:
                held = [s for s in stops(self.tr.samples) if s.end_s >= now - 0.2]
                if held and held[-1].held_s >= leg.hold_s:
                    return self.finish("held", f"a stop held for {held[-1].held_s:.0f} s")
            if now - self.t0 >= leg.timeout_s or time.time() - self.wall0 > leg.timeout_s * 8:
                self.finish("timeout", f"after {now - self.t0:.0f} s, at wp {self.wp + 1}")

        def give_up(self, why: str):
            self.get_logger().error(NOT_PLAYED + why)
            self.failed = True
            raise SystemExit

        def finish(self, outcome: str, why: str):
            self.cmd.publish(Twist())
            self.tr.outcome, self.tr.why = outcome, why
            out.write_text(trace_to_json(self.tr))
            self.get_logger().info(f"leg {leg.name}: {outcome}, {why}")
            raise SystemExit

    rclpy.init(args=ros_args + ["--ros-args", "-p", "use_sim_time:=true"])
    node = Runner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 1 if node.failed else 0


# ---- the command line


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The full-route check in Gazebo")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("legs", help="name, start and people of each leg, one a line")
    r = sub.add_parser("run", help="play one leg on the running simulation and core")
    r.add_argument("leg", choices=sorted(LEGS))
    r.add_argument("--out", required=True, help="the folder for the trace")
    r.add_argument("--speed", type=float, default=0.8, help="the autopilot's top speed (m/s)")
    s = sub.add_parser("score", help="mark the traces of a folder, print the table")
    s.add_argument("folder")
    s.add_argument("--json", help="also write the summary here")
    args, ros_args = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "legs":
        for leg in LEGS.values():
            print(leg.name, leg.start, int(leg.walkers))
        return 0
    if args.cmd == "run":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{args.leg}.json"
        path.unlink(missing_ok=True)
        return run_leg(LEGS[args.leg], path, args.speed, ros_args)
    folder = Path(args.folder)
    traces = {n: trace_from_json((folder / f"{n}.json").read_text())
              for n in LEGS if (folder / f"{n}.json").exists()}  # fmt: skip
    result = summary(traces)
    print(table(result))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
