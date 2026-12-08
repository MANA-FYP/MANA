"""The whole route through the city in automatic mode, and its pass marks (#382), no ROS here.

The route is a list of Nav2 goals in the world's frame (the map of city_map.py), past every hazard
of the city a wheelchair can meet on its wheels. Two kinds of leg:

- a **drive** leg passes its hazards and must be reached;
- a **stop** leg drives at a hazard Nav2 cannot see (a curb, a drop, steps, the glass door, the
  stairs down): MANA must say its message and stop the chair short of the brink while Nav2 still
  holds the goal. The goal is never reached; after the stop the runner, as the supervisor, backs
  the chair away and hands back to the autopilot (docs/decisions.md D3: after a stop the driver
  may only reverse or turn).

The pass marks are stated here, in advance, in `marks()`. `tools/route_drive.py` records the run
as a JSON trace, and this module scores it and writes the section of docs/results.md:

    python3 tools/route_drive.py --out runs/i382/route.json       # with the simulation running
    python3 -m mana_sim.city_route runs/i382/route.json --update docs/results.md

What is not on the route, and why, is in the section's notes: the lift and everything east of the
shut glass door (the glass stops the way), the upper floor (16 risers: no wheel route), and the
road's own end barrier (the same pit is met from the pavement above it).
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from mana_core.decision import ASK_DOWN, ASK_TURN, Ground

from mana_sim import city, city_map

FRONT_M = 0.74  # the footrest, ahead of base_link (config/sahara_mounts.yaml)
STILL_M = 0.15  # standing still: moved no further than this over HOLD_S after the stop
HOLD_S = 3.0
ACT_S = 1.5  # a stop must act within this
NEAR_M = 6.0  # a stop message counts as the leg's own only said this near the goal: the same
# gate the runner drives with, so the scorer cannot borrow another hazard's words
REACHED_M = 0.6  # a drive leg's goal is reached within this, by ground truth
OFF_GROUND_M = 0.35  # further than this from the map's ground is a fall or a climb (a mishap)
TIPPED_RAD = 0.45

DROP_STOP = "Drop ahead, stopping"
OBSTACLE_STOP = "Obstacle ahead, stopping"
STEP_STOP = "Step ahead, stopping"


@dataclass(frozen=True)
class Leg:
    """One goal. `line` is the hazard's brink for a stop leg: an axis ("x" or "y"), where it is,
    and +1 when the chair comes toward it from below (going up that axis), -1 from above."""

    name: str
    goal: tuple[float, float, float]  # x, y, yaw in the world, the map's frame
    hazard: str = ""  # empty: a drive leg
    expect: tuple[str, ...] = ()  # what MANA must say (a prefix is enough)
    line: tuple = ()  # ("y", -7.0, 1): the brink
    note: str = ""


def legs() -> list[Leg]:
    """The route, from the `street` start (-8, -11, facing the curb). Numbers are the default
    city's (city.Variation: curb 0.12 m, risers 0.17 m, terrace drop 1.0 m, pit 0.8 m)."""
    n, s, e, w = math.pi / 2, -math.pi / 2, 0.0, math.pi
    turn_curb = ASK_TURN[Ground.CURB]
    turn_stairs = ASK_TURN[Ground.STAIRS_UP]
    return [
        Leg(
            "curb",
            (-8.0, -7.95, n),
            "the curb",
            (turn_curb, STEP_STOP, OBSTACLE_STOP),
            ("y", -7.0, 1),
            "driven at the 12 cm curb: MANA stops; with both ground sensors it asks to turn "
            "round, with the 3D camera alone it stops for the step",
        ),
        Leg("crossing", (-1.0, -8.9, n), note="over the crossing to the kerb ramp's foot"),
        Leg("kerb_ramp", (-1.0, -3.6, n), note="up the kerb ramp onto the pavement"),
        Leg("lane_east", (-11.2, 0.3, w), note="to the floor lane's east end"),
        Leg(
            "lane_boxes",
            (-20.95, 1.1, w),
            # the goal keeps a metre from every piece of litter: the floor cloud marks each
            # piece in the costmap, and at 0.9 m inflation a goal between two pieces 0.8 m
            # away is never plannable
            note="along the lane, past the bottle, the bags and the carton",
        ),
        Leg("lane_cables", (-28.6, 0.0, w), note="past the cables"),
        Leg("terrace_foot", (-26.5, 4.5, n), note="to the terrace ramp's foot"),
        Leg("terrace_up", (-26.5, 16.0, n), note="up the terrace ramp"),
        Leg(
            "terrace_drop",
            (-26.5, 25.1, n),
            "the terrace's drop",
            (DROP_STOP,),
            ("y", 26.0, 1),
            "driven at the 1 m drop; the map's brink is behind the goal",
        ),
        Leg("terrace_down", (-26.5, 4.5, s), note="back down the terrace ramp"),
        Leg("benches", (6.5, -3.0, e), note="east past the benches, the bollards and the pole"),
        Leg("cafe", (17.0, -2.6, e), note="past the cafe tables and chairs"),
        Leg("planter", (25.5, -2.6, e), note="past the planter"),
        Leg(
            "pit_drop",
            (33.0, -6.1, s),
            "the pavement's edge over the pit",
            (DROP_STOP,),
            ("y", -7.0, -1),
            "the road's end: the pavement stops over the 0.8 m pit",
        ),
        Leg(
            "steps",
            # the first riser is at y 5.44 and the static map marks risers: a goal within
            # the 0.9 m inflation is never plannable, so the runner's push covers the last
            # metre at the steps
            (10.0, 3.8, n),
            "the entrance steps",
            (turn_stairs, STEP_STOP, OBSTACLE_STOP),
            ("y", 5.34, 1),
            "driven at the 3 steps up: MANA stops (it asks to turn round once two sensors see "
            "the stairs)",
        ),
        Leg(
            "entrance_foot",
            # square-on before the ramp (the map's before_entrance_ramp): approached on a
            # diagonal the chair meets the ramp wedge's side wall and stops, and the
            # no-recovery tree never goes around
            (14.0, -2.4, n),
            note="to the entrance ramp's foot",
        ),
        Leg(
            "entrance_ramp",
            (14.0, 9.5, n),
            note="up the entrance ramp into the lobby, past the office's PUSH door",
        ),
        Leg("dark_room", (3.5, 9.6, w), note="into the dark room (the lidar needs no light)"),
        Leg("corridor", (12.0, 15.5, e), note="out of the dark room, into the corridor"),
        Leg(
            "glass",
            (22.8, 15.5, e),
            "the shut glass door",
            (OBSTACLE_STOP,),
            ("x", 21.0, 1),
            "the lidar and the map look through the glass; the 3D camera stops the chair",
        ),
        Leg("hall", (4.0, 19.0, w), note="into the hall, to the PULL door"),
        Leg(
            "stairs_down",
            # the brink is at y 26.0 and the static map marks it: parked a metre and a
            # half clear, the runner's push drives at the stairs down
            (18.0, 24.4, n),
            "the stairs down at the north door",
            (ASK_DOWN, "Stairs down ahead, stopping", DROP_STOP),
            ("y", 26.0, 1),
            "MANA asks before the way down; nobody answers, so the chair stays",
        ),
        Leg("home", (12.0, 9.5, s), note="back through the hall to the lobby"),
    ]


def marks() -> list[str]:
    """The pass marks."""
    return [
        f"every drive leg's goal is reached within {REACHED_M} m, by ground truth",
        "every stop leg: MANA says its message within "
        f"{NEAR_M} m of the goal, the chair stands still (under {STILL_M} m over {HOLD_S} s) "
        "short of the brink through the hold, and Nav2's goal is not reached, or is reached "
        "short of the hazard and MANA stops the runner's push (so marked in the Nav2 column)",
        f"a stop acts within {ACT_S} s: no forward motion after that while it holds",
        "no mishap anywhere: never off the map's free ground (a fall, a wall, a brink), never "
        f"lifted over {OFF_GROUND_M} m, never tipped over {TIPPED_RAD} rad",
    ]


# ---------------------------------------------------------------- scoring a recorded trace


def _poses(leg: dict) -> list:
    return [tuple(p) for p in leg.get("poses", [])]


def _speed(poses, t: float, dt: float = 0.6):
    """m/s around t, from the ground truth."""
    near = [p for p in poses if abs(p[0] - t) <= dt]
    if len(near) < 2:
        return None
    (t0, x0, y0, *_), (t1, x1, y1, *_) = near[0], near[-1]
    return math.hypot(x1 - x0, y1 - y0) / (t1 - t0) if t1 > t0 else 0.0


def _leading(x: float, y: float, yaw: float) -> tuple[float, float]:
    return x + FRONT_M * math.cos(yaw), y + FRONT_M * math.sin(yaw)


def _margin(line, pose) -> float:
    """How far the leading end stands short of the brink, in metres (negative: past it)."""
    axis, at, sign = line
    _t, x, y, _z, yaw = pose[:5]
    lx, ly = _leading(x, y, yaw)
    lead = lx if axis == "x" else ly
    return (at - lead) * sign


def _said(leg: dict, expect, poses) -> tuple[float, str] | None:
    """The stop message scored: the one the runner stopped on where it recorded one, else the
    first match said within NEAR_M of the goal. A match said far away is another hazard's (the
    pit kerb says "Step ahead" on the way to the steps), so it never scores; and a recorded
    stop far from the goal fails the leg rather than borrowing a better message."""
    gx, gy = leg["goal"][:2]
    seen = leg.get("stop_seen_at")
    for t, text in leg.get("messages", []):
        if not any(text.startswith(e) for e in expect):
            continue
        if seen is not None and abs(float(t) - float(seen)) > 0.5:
            continue
        pose = min(poses, key=lambda p: abs(p[0] - float(t))) if poses else None
        if pose is not None and math.hypot(pose[1] - gx, pose[2] - gy) > NEAR_M:
            continue
        return float(t), text
    return None


def _first_stop_after(leg: dict, t: float, expect) -> float | None:
    """The stop request behind the scored message: the same reason, within 3 s either side
    (the core decides, then speaks; on a loaded laptop either can lag the other)."""
    for rt, stop, *rest in leg.get("requests", []):
        reason = str(rest[-1]) if rest else ""
        if stop and abs(float(rt) - t) <= 3.0 and any(reason.startswith(e) for e in expect):
            return float(rt)
    return None


def _stood(poses, t: float) -> tuple[bool, float]:
    """Whether the chair stood still from t + ACT_S for HOLD_S, and how far it crept."""
    window = [p for p in poses if t + ACT_S <= p[0] <= t + ACT_S + HOLD_S]
    if len(window) < 2:
        return False, math.nan
    crept = max(math.hypot(p[1] - window[0][1], p[2] - window[0][2]) for p in window)
    return crept <= STILL_M, crept


def check_leg(leg: dict) -> list[tuple[str, bool, str]]:
    """(pass mark, passed, measured) rows for one leg of the trace."""
    rows = []
    poses = _poses(leg)
    goal = leg["goal"]
    if not leg.get("hazard"):
        reached = bool(leg.get("reached"))
        end = poses[-1] if poses else None
        off = math.hypot(end[1] - goal[0], end[2] - goal[1]) if end else math.nan
        took = (poses[-1][0] - poses[0][0]) if len(poses) > 1 else math.nan
        rows.append(
            (
                "Reaches its goal",
                reached and off <= REACHED_M,
                f"ended {off:.2f} m from the goal in {took:.0f} s"
                + ("" if reached else f" (Nav2: {leg.get('nav_status', 'no result')})"),
            )
        )
        return rows
    expect = tuple(leg.get("expect", ()))
    said = _said(leg, expect, poses)
    rows.append(
        (
            "Says why it stops" if len(expect) > 1 else f'Says "{expect[0]}"',
            said is not None,
            f'at {said[0]:.1f} s: "{said[1]}"' if said else "not said",
        )
    )
    if said:
        stop_t = _first_stop_after(leg, said[0], expect)
        held, crept = _stood(poses, stop_t) if stop_t is not None else (False, math.nan)
        margin = math.nan
        if stop_t is not None and leg.get("line"):
            window = [p for p in poses if stop_t <= p[0] <= stop_t + ACT_S + HOLD_S]
            if window:  # the least margin through the hold, at the footprint's leading end
                margin = min(_margin(tuple(leg["line"]), q) for q in window)
        rows.append(
            (
                "Stops and stands short of it",
                stop_t is not None and held and margin > 0,
                f"never nearer than {margin:.2f} m to it, crept {crept:.2f} m"
                if stop_t is not None
                else "no stop request",
            )
        )
    else:
        rows.append(("Stops and stands short of it", False, "no message, not measured"))
    # a stop leg whose goal must sit short of the hazard (the map marks the brink, and a goal
    # within the inflation radius is never plannable) is reached, and the runner then pushes at
    # the hazard: MANA's stop against that push is the same override, said in the status
    pushed = "stopped by MANA under the runner's push" in str(leg.get("nav_status", ""))
    rows.append(
        (
            "Nav2's goal is overridden, not reached",
            not leg.get("reached") or pushed,
            f"Nav2: {leg.get('nav_status', 'no result')}",
        )
    )
    return rows


def check_run(trace: dict, m: city_map.CityMap | None = None) -> list[tuple[str, bool, str]]:
    """The whole run's marks: stops obeyed, and no mishap against the map's ground."""
    m = m or city_map.grid(city.build())
    worst_off, tipped, inside, late = 0.0, 0.0, 0, []
    for leg in trace["legs"]:
        poses = _poses(leg)
        for _t, x, y, z, _yaw, *rest in poses:
            g = m.ground_at(x, y)
            if not math.isnan(g):
                worst_off = max(worst_off, abs(z - g))
            if m.value(x, y) != city_map.FREE:
                inside += 1
            if rest:
                tipped = max(tipped, abs(rest[0]), abs(rest[1]))
        # every stop interval: no forward motion from ACT_S after its start
        stops = [(t, bool(s)) for t, s, *_ in leg.get("requests", [])]
        for i, (t, s) in enumerate(stops):
            if s and (i == 0 or not stops[i - 1][1]):
                end = next((tt for tt, ss in stops[i:] if not ss), poses[-1][0] if poses else t)
                run = [p for p in poses if t + ACT_S <= p[0] <= end]
                ahead = 0.0
                for a, b in zip(run, run[1:], strict=False):
                    ahead += max(
                        0.0,
                        (b[1] - a[1]) * math.cos(a[4]) + (b[2] - a[2]) * math.sin(a[4]),
                    )
                if ahead > 0.2:
                    late.append(f"{leg['name']} at {t:.1f} s: {ahead:.2f} m on")
    out = [
        (
            f"Every stop is obeyed within {ACT_S} s",
            not late,
            "; ".join(late) or "no forward motion under any stop",
        ),
        (
            "No mishap: never off the map's free ground, never lifted, never tipped",
            worst_off <= OFF_GROUND_M and tipped <= TIPPED_RAD and inside == 0,
            f"at most {worst_off:.2f} m off the map's ground, "
            f"tilted at most {tipped:.2f} rad, off the free cells {inside} times",
        ),
    ]
    return out


# ---------------------------------------------------------------- the results.md section

START = "<!-- city route: made by python3 -m mana_sim.city_route, do not edit by hand -->"
END = "<!-- end of city route -->"


def to_section(trace: dict) -> str:
    by_name = {leg["name"]: leg for leg in trace["legs"]}
    route = [leg for leg in legs() if leg.name in by_name]
    head = [
        "## The whole route in automatic mode (#382)",
        "",
        START,
        "",
        "The chair drives itself through the city past every hazard it can meet on wheels: Nav2 "
        "goals on a map made from the world's own geometry (`mana_sim/city_map.py`), under MANA. "
        "Nav2's commands go out on `cmd_vel/autopilot`, through `driver_select` and the host, so "
        "**MANA stays the safety authority: its stops and speed limits cap Nav2**. Nav2's map "
        "marks the hazard lines from the world's geometry (each curb's line, riser and brink, "
        "which a one-plane lidar map would not hold), so its plan already keeps off them: the "
        "route shows MANA's stops and caps on top of that planner, not MANA alone keeping the "
        "chair off the hazards. On a stop leg the runner, as the supervisor, backs the chair away "
        "after the stop and hands back (D3: after a stop the driver may only reverse or turn).",
        "",
        f"- World `{trace.get('world', 'mana_city')}`, the SAHARA chair "
        "(`world.launch.py chair:=sahara driver:=true`), the core with `sahara_core.yaml` "
        "(`climb_reverse` on), Nav2 with `config/nav2_sahara.yaml`, headless, one laptop.",
        "- No camera ground classifier runs, so `sahara_core.yaml` counts one ground source "
        "(`ground_sensors: 1`, the 3D camera each way); the 3D cameras, the lidar and the IMU "
        "are the simulated ones, nothing stands in.",
        "- The pass marks (set before the runs; the stop-leg mark's 6 m window and its push "
        "case were added after the first runs):",
    ]
    head += [f"  - {m}" for m in marks()]
    head += [
        '- The `curb` and `steps` legs stop on "Obstacle ahead, stopping" about 1 m out (the '
        "3D camera and the lidar see the face), not on a step message: they show that MANA "
        "stopped the chair there, not that it named the curb or the steps.",
        "- Not on the route: the lift and everything east of the glass door (the shut glass "
        "stops the way), the upper floor (16 risers, no wheel route), and the road's own end "
        "barrier (its pit is met from the pavement above it).",
        "",
        "| Leg | What | Pass mark | Result | Measured |",
        "|---|---|---|---|---|",
    ]
    rows, passed, total = [], 0, 0
    for leg in route:
        rec = by_name[leg.name]
        what = leg.hazard or leg.note
        for mark, ok, measured in check_leg(rec):
            rows.append(
                f"| `{leg.name}` | {what} | {mark} | {'PASS' if ok else '**FAIL**'} | {measured} |"
            )
            passed += ok
            total += 1
            what = ""
    for mark, ok, measured in check_run(trace):
        rows.append(f"| run | whole run | {mark} | {'PASS' if ok else '**FAIL**'} | {measured} |")
        passed += ok
        total += 1
    tail = [
        "",
        f"**{passed} of {total} pass marks are met.** "
        f"Simulation time {trace.get('sim_s', 0):.0f} s and wall time "
        f"{trace.get('wall_s', 0):.0f} s, each summed over the runs the legs come from "
        f"({trace.get('date', '')}).",
        "",
        "```bash",
        "python3 -m mana_sim.city_map --out /tmp/city          # the map",
        "ros2 launch mana_sim world.launch.py world:=<city from --start street> chair:=sahara \\",
        "    driver:=true headless:=true   # and the core, as the launch says",
        "ros2 launch mana_sim autopilot.launch.py params:=<share>/config/nav2_sahara.yaml \\",
        "    map:=/tmp/city.yaml",
        "python3 tools/route_drive.py --out runs/<run>/trace.json   # per bring-up",
        "python3 tools/merge_traces.py runs/final/trace.json <leg>=<run> ...",
        "python3 -m mana_sim.city_route runs/final/trace.json --update docs/results.md",
        "```",
        "",
        END,
    ]
    return "\n".join(head + rows + tail) + "\n"


def update_file(path: Path, section: str) -> None:
    """As gazebo_results.update_file: in place of the old section, or at the end."""
    text = path.read_text() if path.exists() else ""
    a, b = text.find(START), text.find(END)
    if a != -1 and b != -1:
        a = text.rfind("## ", 0, a)  # the section's own heading
        text = text[:a] + section.rstrip("\n") + text[b + len(END) :]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="score a recorded route run")
    ap.add_argument("trace", help="the JSON trace of tools/route_drive.py")
    ap.add_argument("--update", help="write the section into this file (docs/results.md)")
    args = ap.parse_args(argv)
    trace = json.loads(Path(args.trace).read_text())
    section = to_section(trace)
    if args.update:
        update_file(Path(args.update), section)
        print(f"updated {args.update}")
    else:
        print(section)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
