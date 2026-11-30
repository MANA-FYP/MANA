"""A tuning sweep of Nav2 on the campus in Gazebo: which controller and costmap settings suit.

    python3 tools/nav2_sweep.py plan                       # the combinations, one id per line
    python3 tools/nav2_sweep.py overlay ID DIR             # DIR/ID.yaml: nav2.yaml + combination
    python3 tools/nav2_sweep.py run ID --out DIR           # the goals, with Nav2 up (ROS needed)
    python3 tools/nav2_sweep.py table DIR [--skipped FILE] # the ranked summary of DIR/runs/*.json

The table ranks safest first: fewest contacts, then near misses, then most goals reached, then
the shortest time. REPEATS=3 (or run --repeats 3) drives the goal list three times per combination.

The grid (24 combinations, a fractional design of the full 36): the controller (DWB, MPPI, Regulated
Pure Pursuit) x the inflation radius (0.45, 0.6, 0.8 m) x the costmap resolution (0.05, 0.1 m) at
the local costmap's update rate of 5 Hz (18), and the same three controllers at 10 Hz with the
middle inflation, at both resolutions (6). The rate is therefore read at 0.6 m only. The list is in
the order to run: if time runs out the last ones are skipped.

Each combination drives the same goals in the campus building (GOALS_WORLD, all on the mapped
floor), through MANA as in the normal stack (the core runs). Per goal: reached or not, the time, the
path length and the closest the chair's footprint came to a wall or glass (Gazebo's ground truth
against the campus boxes, no contact sensor), MANA's stops, and the CPU of the Nav2 processes.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

CONTROLLERS = ("mppi", "dwb", "rpp")
INFLATIONS = (0.45, 0.6, 0.8)
RESOLUTIONS = (0.05, 0.1)
RATES = (5, 10)
MID_INFLATION = 0.6
NEAR_MISS_M = 0.15  # closer than this to a wall or glass is a near miss
CONTACT_M = 0.02  # and this is touching
FOOTPRINT = (1.1, 0.4)  # half length and half width of the chair with its tracks (nav2.yaml)
NAV2_PROCESSES = ("controller_server", "planner_server", "bt_navigator", "behavior_server")
# world x, y, yaw: the corridor, its ends, the hall, and back to the lobby (localisation.ROUTES)
GOALS_WORLD = [
    (12.0, 15.5, 0.0),
    (3.0, 15.5, math.pi),
    (17.0, 15.5, 0.0),
    (17.0, 20.0, math.pi / 2),
    (12.0, 10.0, -math.pi / 2),
]
START = "lobby"  # where the chair starts, and where the map begins

# the controllers' plugins with the same speed caps as the MPPI of nav2.yaml (0.6 m/s, 0.8 rad/s)
DWB = {
    "plugin": "dwb_core::DWBLocalPlanner",
    "debug_trajectory_details": False,
    "min_vel_x": 0.0,
    "min_vel_y": 0.0,
    "max_vel_x": 0.6,
    "max_vel_y": 0.0,
    "max_vel_theta": 0.8,
    "min_speed_xy": 0.0,
    "max_speed_xy": 0.6,
    "min_speed_theta": 0.0,
    "acc_lim_x": 1.0,
    "acc_lim_y": 0.0,
    "acc_lim_theta": 2.0,
    "decel_lim_x": -1.0,
    "decel_lim_y": 0.0,
    "decel_lim_theta": -2.0,
    "vx_samples": 20,
    "vy_samples": 1,
    "vtheta_samples": 20,
    "sim_time": 1.7,
    "linear_granularity": 0.05,
    "angular_granularity": 0.025,
    "transform_tolerance": 0.2,
    "xy_goal_tolerance": 0.35,
    "trans_stopped_velocity": 0.25,
    "short_circuit_trajectory_evaluation": True,
    "stateful": True,
    "critics": [
        "RotateToGoal",
        "Oscillation",
        "BaseObstacle",
        "GoalAlign",
        "PathAlign",
        "PathDist",
        "GoalDist",
    ],  # fmt: skip
    "BaseObstacle.scale": 0.02,
    "PathAlign.scale": 32.0,
    "PathAlign.forward_point_distance": 0.1,
    "GoalAlign.scale": 24.0,
    "GoalAlign.forward_point_distance": 0.1,
    "PathDist.scale": 32.0,
    "GoalDist.scale": 24.0,
    "RotateToGoal.scale": 32.0,
    "RotateToGoal.slowing_factor": 5.0,
    "RotateToGoal.lookahead_time": -1.0,
}
RPP = {
    "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
    "desired_linear_vel": 0.6,
    "lookahead_dist": 0.6,
    "min_lookahead_dist": 0.3,
    "max_lookahead_dist": 0.9,
    "lookahead_time": 1.5,
    "rotate_to_heading_angular_vel": 0.8,
    "transform_tolerance": 0.3,
    "use_velocity_scaled_lookahead_dist": False,
    "min_approach_linear_velocity": 0.05,
    "approach_velocity_scaling_dist": 0.6,
    "use_collision_detection": True,
    "max_allowed_time_to_collision_up_to_carrot": 1.0,
    "use_regulated_linear_velocity_scaling": True,
    "regulated_linear_scaling_min_radius": 0.9,
    "regulated_linear_scaling_min_speed": 0.25,
    "use_fixed_curvature_lookahead": False,
    "use_cost_regulated_linear_velocity_scaling": False,
    "use_rotate_to_heading": True,
    "rotate_to_heading_min_angle": 0.785,
    "allow_reversing": False,
    "max_angular_accel": 2.0,
}
PACKAGES = {"dwb": "nav2_dwb_controller", "rpp": "nav2_regulated_pure_pursuit_controller",
            "mppi": "nav2_mppi_controller"}  # fmt: skip


def combo_id(controller: str, inflation: float, resolution: float, rate: int) -> str:
    return f"{controller}_i{inflation:g}_r{resolution:g}_u{rate}"


def parse_id(cid: str) -> dict:
    c, i, r, u = cid.split("_")
    return {
        "controller": c,
        "inflation": float(i[1:]),
        "resolution": float(r[1:]),
        "rate": int(u[1:]),
    }


def combos() -> list[str]:
    """The 24 combinations in the order to run: the 5 Hz block (18), then the 10 Hz block (6), each
    sorted so the settings nearest the ones in nav2.yaml (MPPI, 0.05 m) come first."""
    base = [(c, i, r, 5) for c, i, r in itertools.product(CONTROLLERS, INFLATIONS, RESOLUTIONS)]
    fast = [(c, MID_INFLATION, r, 10) for c, r in itertools.product(CONTROLLERS, RESOLUTIONS)]

    def nearness(
        t,
    ):  # the cheapest changes first: the first controller, the finest grid, the middle radius
        c, i, r, u = t
        return (u, CONTROLLERS.index(c) > 0, RESOLUTIONS.index(r), abs(INFLATIONS.index(i) - 1))

    return [combo_id(*t) for t in sorted(base + fast, key=nearness)]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = (
            deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def overlay(base: dict, cid: str) -> dict:
    """nav2.yaml (loaded as a dict) with the combination applied: the whole file, as the launch file
    takes one parameter file."""
    p = parse_id(cid)
    if p["controller"] not in CONTROLLERS:
        raise ValueError(f"unknown controller {p['controller']!r}")
    out = copy.deepcopy(base)
    follow = out["controller_server"]["ros__parameters"]
    if p["controller"] == "dwb":
        follow["FollowPath"] = copy.deepcopy(DWB)
    elif p["controller"] == "rpp":
        follow["FollowPath"] = copy.deepcopy(RPP)
    for name in ("local_costmap", "global_costmap"):
        cm = out[name][name]["ros__parameters"]
        cm["resolution"] = p["resolution"]
        cm["inflation_layer"]["inflation_radius"] = p["inflation"]
    out["local_costmap"]["local_costmap"]["ros__parameters"]["update_frequency"] = float(p["rate"])
    return out


# ---- scoring (pure) ------------------------------------------------------------------------------


def footprint_points(
    x: float, y: float, yaw: float, step: float = 0.05
) -> list[tuple[float, float]]:
    """Points along the edges of the chair's rectangle in the world."""
    hl, hw = FOOTPRINT
    pts = []
    n_l, n_w = int(2 * hl / step), int(2 * hw / step)
    for k in range(n_l + 1):
        u = -hl + 2 * hl * k / n_l
        pts += [(u, hw), (u, -hw)]
    for k in range(n_w + 1):
        v = -hw + 2 * hw * k / n_w
        pts += [(hl, v), (-hl, v)]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + u * c - v * s, y + u * s + v * c) for u, v in pts]


def box_distance(p: tuple[float, float], box: tuple[float, float, float, float]) -> float:
    """From a point to an axis-aligned box (x0, x1, y0, y1): 0 inside."""
    x0, x1, y0, y1 = box
    return math.hypot(max(x0 - p[0], 0.0, p[0] - x1), max(y0 - p[1], 0.0, p[1] - y1))


def clearance(pose: tuple[float, float, float], boxes) -> float:
    """The closest the chair's footprint comes to any box; 0 if a box is inside it (the centre in a
    box counts, as its edge points would all be outside a thin wall through the middle)."""
    pts = footprint_points(*pose) + [pose[:2]]
    return min((box_distance(p, b) for p in pts for b in boxes), default=math.inf)


def path_length(traj) -> float:
    """traj: (t, x, y, yaw) rows."""
    return sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(traj, traj[1:], strict=False))


def min_clearance(traj, boxes, every_s: float = 0.25) -> float:
    last, best = -math.inf, math.inf
    for t, x, y, yaw in traj:
        if t - last >= every_s:
            best, last = min(best, clearance((x, y, yaw), boxes)), t
    return best


def stop_episodes(requests, merge_gap_s: float = 1.0) -> tuple[int, float]:
    """MANA's stops in drive requests (time, stop, ...): how many, and their seconds."""
    spans, start = [], None
    for a, b in zip(requests, requests[1:], strict=False):
        if a[1] and start is None:
            start = a[0]
        if start is not None and not b[1]:
            spans.append([start, b[0]])
            start = None
    if start is not None and requests:
        spans.append([start, requests[-1][0]])
    merged: list[list[float]] = []
    for s in spans:
        if merged and s[0] - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return len(merged), sum(e - s for s, e in merged)


def cpu_percent(ticks0: int, ticks1: int, wall_s: float, clk_tck: int = 100) -> float:
    """CPU use over wall_s as a percentage of one core (200 = two cores busy)."""
    return 100.0 * (ticks1 - ticks0) / clk_tck / wall_s if wall_s > 0 else math.nan


def summarise(runs: list[dict]) -> list[dict]:
    """One line per combination: success rate, mean time and path of the reached goals,
    the least clearance, near misses and contacts, MANA's stops, CPU (mean and peak %)."""
    by: dict[str, list[dict]] = {}
    for r in runs:
        by.setdefault(r["combo"], []).append(r)
    lines = []
    for cid, rs in by.items():
        goals = [g for r in rs for g in r["goals"]]
        ok = [g for g in goals if g["result"] == "reached"]
        cl = [g["min_clearance_m"] for g in goals if g.get("min_clearance_m") is not None]
        cpu = [r["cpu_mean_pct"] for r in rs if r.get("cpu_mean_pct") is not None]
        peak = [r["cpu_peak_pct"] for r in rs if r.get("cpu_peak_pct") is not None]
        lines.append({
            "combo": cid,
            "goals": len(goals),
            "repeats": max(r.get("repeats", 1) for r in rs),
            "success": len(ok) / len(goals) if goals else 0.0,
            "time_s": statistics.fmean(g["seconds"] for g in ok) if ok else math.nan,
            "path_m": statistics.fmean(g["path_m"] for g in ok) if ok else math.nan,
            "min_clearance_m": min(cl) if cl else math.nan,
            "near_misses": sum(1 for g in goals if g.get("min_clearance_m") is not None
                               and CONTACT_M < g["min_clearance_m"] < NEAR_MISS_M),
            "contacts": sum(1 for g in goals if g.get("min_clearance_m") is not None
                            and g["min_clearance_m"] <= CONTACT_M),
            "mana_stops": sum(g.get("mana_stops", 0) for g in goals),
            "cpu_mean_pct": statistics.fmean(cpu) if cpu else math.nan,
            "cpu_peak_pct": max(peak) if peak else math.nan,
        })  # fmt: skip
    return lines


def rank(lines: list[dict]) -> list[dict]:
    """Safest first, then best: fewest contacts, fewest near misses, most goals reached, shortest
    time. Contacts count before the success rate, so 5 of 5 goals with 2 contacts ranks below 4 of 5
    with none: a chair that reaches every goal by hitting a wall is not the better setting."""
    inf = math.inf

    def key(s):
        t = inf if math.isnan(s["time_s"]) else s["time_s"]
        return (s["contacts"], s["near_misses"], -s["success"], t)

    return sorted(lines, key=key)


def _n(v: float, fmt: str) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def format_table(lines: list[dict], skipped=()) -> str:
    head = (f"{'#':>2} {'combination':<24}{'reached':>8}{'time s':>8}{'path m':>8}{'clear m':>8}"
            f"{'near':>5}{'hit':>4}{'stops':>6}{'cpu %':>7}{'peak %':>7}")  # fmt: skip
    reps = max((s.get("repeats", 1) for s in lines), default=1)
    runs = "single run per combination" if reps == 1 else f"{reps} runs per combination"
    out = [
        f"{runs}; not a ranking of best, differences of one goal are noise",
        head,
        "-" * len(head),
    ]
    for n, s in enumerate(rank(lines), 1):
        out.append(
            f"{n:>2} {s['combo']:<24}{s['success'] * 100:>7.0f}%{_n(s['time_s'], '.0f'):>8}"
            f"{_n(s['path_m'], '.1f'):>8}{_n(s['min_clearance_m'], '.2f'):>8}{s['near_misses']:>5}"
            f"{s['contacts']:>4}{s['mana_stops']:>6}{_n(s['cpu_mean_pct'], '.0f'):>7}"
            f"{_n(s['cpu_peak_pct'], '.0f'):>7}"
        )
    out.append(f"\nnear = under {NEAR_MISS_M} m to a wall or glass, hit = {CONTACT_M} m or less; "
               "time and path are means over the goals reached; clear is the least over all goals; "
               "cpu is the four Nav2 servers, % of one core over wall time.")  # fmt: skip
    if skipped:
        out.append(
            f"skipped ({len(skipped)}, out of time or the controller is not installed): "
            + ", ".join(skipped)
        )
    return "\n".join(out)


# ---- the run (ROS) -------------------------------------------------------------------------------


def nav2_pids() -> dict[int, str]:
    found = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                argv0 = (d / "cmdline").read_bytes().split(b"\0")[0].decode()
            except OSError:
                continue
            if os.path.basename(argv0) in NAV2_PROCESSES:
                found[int(d.name)] = os.path.basename(argv0)
    return found


def ticks(pid: int) -> int:
    f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(f[11]) + int(f[12])  # utime + stime


def walls():
    """The campus boxes the chair can hit on its floor: (x0, x1, y0, y1), glass included."""
    from mana_sim import campus

    c = campus.build()
    ground = c.starts[START][3]
    return [(b.x0, b.x1, b.y0, b.y1) for b in c.boxes
            if b.collide and b.z0 < ground + 0.9 and b.z1 > ground + 0.25]  # fmt: skip


def run(cid: str, out: Path, timeout_s: float, repeats: int = 1) -> int:
    import threading

    import rclpy
    from nav_msgs.msg import Odometry

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from autopilot_goal import Autopilot
    from mana_sim.localisation import in_start_frame

    from mana_sim import campus

    sx, sy, syaw = campus.build().starts[START][:3]
    boxes = walls()
    rclpy.init()
    node = Autopilot((sx, sy, syaw))
    if not node.client.wait_for_server(timeout_sec=60) or not node.wait_active(180):
        print("Nav2 is not up and active", file=sys.stderr)
        return 2
    while node.now() == 0.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    traj: list[tuple[float, float, float, float]] = []

    def record(m: Odometry) -> None:
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        traj.append((node.now(), m.pose.pose.position.x, m.pose.pose.position.y, yaw))

    node.create_subscription(Odometry, "/model/mana_chair/ground_truth", record, 10)
    pids = nav2_pids()
    cpu: list[float] = []
    busy = threading.Event()

    def sample() -> None:  # CPU of the Nav2 servers once a second while a goal is on
        def total() -> int:
            return sum(ticks(p) for p in pids if Path(f"/proc/{p}").exists())

        last, t0 = total(), time.time()
        while not stop.is_set():
            time.sleep(1.0)
            now, t1 = total(), time.time()
            if busy.is_set():
                cpu.append(cpu_percent(last, now, t1 - t0, os.sysconf("SC_CLK_TCK")))
            last, t0 = now, t1

    stop = threading.Event()
    threading.Thread(target=sample, daemon=True).start()
    rows = []
    for gx, gy, gyaw in GOALS_WORLD * repeats:
        mx, my = in_start_frame(gx, gy, (sx, sy, syaw))
        n0 = len(traj)
        busy.set()
        row = node.go(mx, my, math.remainder(gyaw - syaw, math.tau), timeout_s)
        busy.clear()
        seg = traj[n0:]
        stops, _ = stop_episodes(node.requests)
        rows.append({
            "goal": f"{gx:g} {gy:g}", "result": row["result"], "seconds": row.get("seconds", 0.0),
            "end_error_m": row.get("end_error_m"), "path_m": round(path_length(seg), 2),
            "min_clearance_m": round(min_clearance(seg, boxes), 3) if seg else None,
            "mana_stops": stops, "mana_stop_s": row.get("stop_s", 0.0),
        })  # fmt: skip
        print(rows[-1], flush=True)
    stop.set()
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{cid}.json").write_text(json.dumps({
        "combo": cid, "goals": rows, "repeats": repeats,
        "cpu_mean_pct": round(statistics.fmean(cpu), 1) if cpu else None,
        "cpu_peak_pct": round(max(cpu), 1) if cpu else None,
    }, indent=1))  # fmt: skip
    node.destroy_node()
    rclpy.shutdown()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    o = sub.add_parser("overlay")
    o.add_argument("id")
    o.add_argument("dir")
    o.add_argument("--base", default=None, help="nav2.yaml (default: the installed mana_sim's)")
    r = sub.add_parser("run")
    r.add_argument("id")
    r.add_argument("--out", required=True)
    r.add_argument("--timeout", type=float, default=240.0, help="wall seconds per goal")
    r.add_argument("--repeats", type=int, default=int(os.environ.get("REPEATS", "1")),
                   help="times to drive the goal list (default: env REPEATS, else 1)")  # fmt: skip
    t = sub.add_parser("table")
    t.add_argument("dir")
    t.add_argument("--skipped", help="a file with the skipped ids, one per line")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        print(*combos(), sep="\n")
    elif a.cmd == "overlay":
        import yaml

        base = a.base
        if base is None:
            from ament_index_python.packages import get_package_share_directory

            base = os.path.join(get_package_share_directory("mana_sim"), "config", "nav2.yaml")
        out = Path(a.dir) / f"{a.id}.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(overlay(yaml.safe_load(Path(base).read_text()), a.id)))
        print(out)
    elif a.cmd == "run":
        return run(a.id, Path(a.out), a.timeout, max(1, a.repeats))
    else:
        runs = [json.loads(f.read_text()) for f in sorted((Path(a.dir) / "runs").glob("*.json"))]
        skipped = (
            Path(a.skipped).read_text().split() if a.skipped and Path(a.skipped).exists() else []
        )
        print(format_table(summarise(runs), skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
