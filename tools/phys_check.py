#!/usr/bin/env python3
"""Payload, slope and floor friction in Gazebo: what MANA does with a rider on the 15 degree slope
and on floors of different friction (#282, plan III.5, III.6, I.7).

    python3 tools/phys_check.py cases                        # name and start of each case
    python3 tools/phys_check.py run slope --out out/ --id slope_100_1   # simulation + core running
    python3 tools/phys_check.py score out/ --payload 100 ...  # see score --help

Cases (each in a world of its own, from a start of mana_sim.campus, MANA's drive request caps the
speed as in the route check):
  slope           up the 15 degree slope, over the deck and down, to its far foot
  traverse        north along the friction lane: plain plaza, polished (mu 0.3), rubber (1.2), split
  brake_plain     the same lane, STOP said on the plain plaza at cruise speed
  brake_polished  STOP said 2 m into the polished patch
  brake_rubber    STOP said 2 m into the rubber patch
  brake_wet       STOP said 2 m into the wet patch (mu 0.1)
  accel_*         pulling away from standing on the polished, rubber or wet patch
`run` writes <id>.json: the chair's true pose, speed and the wheels' speed at 20 Hz beside every
drive request, the motion report's slip flag and what the user is told. `score` reads those. The
scoring is pure Python (see tests/test_phys_check.py); only `run` needs ROS 2.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import route_check as rc
from mana_core.decision import Command, Mode
from mana_core.stability import tip_margin
from mana_sim.converters import WHEEL_RADIUS_M, wheel_sides
from mana_sim.localisation import steer
from mana_sim.payload import WHEEL_BASE_M, WHEEL_TRACK_M, core_params

from mana_sim import campus as cp

LANE_X = cp.FRICTION_LANE_X
SLOPE_RUN = cp.SLOPE_RISE_M / math.tan(math.radians(cp.SLOPE_DEG))
SLOPE_FAR = cp.SLOPE_Y + 2 * SLOPE_RUN + cp.SLOPE_DECK_M
SLOPE_CX = sum(cp.SLOPE_X) / 2
LANE_END = cp.FRICTION_Y0 + 4 * cp.FRICTION_LEN_M - 1.0
PATCH_Y = {  # y where a patch starts
    "plain": -5.0,
    "polished": cp.FRICTION_Y0,
    "rubber": cp.FRICTION_Y0 + cp.FRICTION_LEN_M,
    "split": cp.FRICTION_Y0 + 2 * cp.FRICTION_LEN_M,
    "wet": cp.FRICTION_Y0 + 3 * cp.FRICTION_LEN_M,
}
# (start, goal, y at which STOP is said or None, time limit in simulation s)
CASES = {
    "slope": ("before_slope", (SLOPE_CX, SLOPE_FAR + 2.0), None, 240.0),
    "traverse": ("before_friction", (LANE_X, LANE_END), None, 150.0),
    "brake_plain": ("before_friction", (LANE_X, LANE_END), -2.0, 80.0),
    "brake_polished": ("before_friction", (LANE_X, LANE_END), PATCH_Y["polished"] + 2.0, 80.0),
    "brake_rubber": ("before_friction", (LANE_X, LANE_END), PATCH_Y["rubber"] + 2.0, 80.0),
    "brake_wet": ("before_friction", (LANE_X, LANE_END), PATCH_Y["wet"] + 2.0, 80.0),
    # pulling away from standing, 1 m into a patch, towards 6 m on
    "accel_polished": ("on_polished", (LANE_X, PATCH_Y["polished"] + 7.0), None, 60.0),
    "accel_rubber": ("on_rubber", (LANE_X, PATCH_Y["rubber"] + 7.0), None, 60.0),
    "accel_wet": ("on_wet", (LANE_X, PATCH_Y["wet"] + 7.0), None, 60.0),
}
TIP_HOLD_S = 5.0  # a tipping stop is held this long, then the run backs off
STILL_MPS = 0.03  # at or under this the chair stands
STOP_SAID_S = 0.5  # the core must ask to stop within this of the STOP being said
SLIP_MIN_MPS = 0.2  # as converters.wheel_slip: below this there is too little movement to tell
TIPPED_ROLL, TIPPED_PITCH = 0.7, 1.0
# a sample: t x y z roll pitch yaw v wheels_mps slip mode stop limit reason
FIELDS = ("t", "x", "y", "z", "roll", "pitch", "yaw", "v", "wheels", "slip", "mode", "stop",
          "limit", "reason")  # fmt: skip


# ---- scoring (pure)


def margins(rows: list[dict], payload_kg: float) -> list[float]:
    """The static tip-over margin (degrees) at each sample, as the core computes it for the rider:
    the wheels' support, the centre of mass of core_params. [] with no rider (the rule is off)."""
    p = core_params(payload_kg)
    if not p:
        return []
    return [
        tip_margin(
            r["pitch"],
            r["roll"],
            p["com_height_m"],
            WHEEL_BASE_M,
            WHEEL_TRACK_M,
            p["com_fore_m"],
            p["com_left_m"],
        ).least_deg
        for r in rows  # fmt: skip
    ]


def stopping(rows: list[dict], y_cmd: float) -> dict:
    """From the first sample past y_cmd (the STOP is said there): the speed then, the distance the
    chair goes on and the time until it stands (STILL_MPS for 0.5 s). The distance is along y.
    The run keeps asking to drive on after the STOP, so the chair stands only if the core stopped
    it: a run whose drive request never says stop within STOP_SAID_S of the line is no stop."""
    i = next((k for k, r in enumerate(rows) if r["y"] >= y_cmd), None)
    if i is None:
        return {"stopped": False, "why": "never reached the line"}
    r0 = rows[i]
    said = next((r for r in rows[i:] if r["stop"]), None)
    if said is None or said["t"] - r0["t"] > STOP_SAID_S:
        return {"stopped": False, "v0": r0["v"], "why": "the core did not ask to stop"}
    for k in range(i, len(rows)):
        w = [r for r in rows[k:] if r["t"] <= rows[k]["t"] + 0.5]
        if rows[k]["t"] + 0.5 <= rows[-1]["t"] and all(abs(r["v"]) <= STILL_MPS for r in w):
            return {"stopped": True, "v0": r0["v"], "dist_m": rows[k]["y"] - r0["y"],
                    "time_s": rows[k]["t"] - r0["t"], "said_s": said["t"] - r0["t"]}  # fmt: skip
    return {"stopped": False, "v0": r0["v"], "why": "still moving at the end"}


def patch_of(y: float) -> str:
    return next((n for n in ("wet", "split", "rubber", "polished") if y >= PATCH_Y[n]), "plain")


def slip_stats(rows: list[dict]) -> dict:
    """Wheel slip while moving: the share of samples the sensor flags it (MotionReport.wheel_slip,
    converters.wheel_slip), and the largest gap between the wheels' speed and the ground speed."""
    moving = [r for r in rows if max(r["wheels"], abs(r["v"])) >= SLIP_MIN_MPS]
    gaps = [abs(r["wheels"] - abs(r["v"])) for r in moving]
    return {
        "moving": len(moving),
        "flagged": sum(bool(r["slip"]) for r in moving),
        "max_gap_mps": max(gaps, default=0.0),
        "mean_gap_mps": statistics.fmean(gaps) if gaps else 0.0,
    }


def tilt_stats(rows: list[dict]) -> dict:
    pitch = max((abs(r["pitch"]) for r in rows), default=0.0)
    roll = max((abs(r["roll"]) for r in rows), default=0.0)
    return {"max_pitch_deg": math.degrees(pitch), "max_roll_deg": math.degrees(roll)}


def mishap(rows: list[dict]) -> str:
    """ "tipped at t ..." when the chair went on its side or its nose, else "" """
    for r in rows:
        if abs(r["roll"]) > TIPPED_ROLL or abs(r["pitch"]) > TIPPED_PITCH:
            return f"tipped at t {r['t']:.1f}"
    return ""


def summarise(case: str, payload_kg: float, tr: dict) -> dict:
    """One run's numbers, from its trace (the dict `run` wrote)."""
    rows = [dict(zip(FIELDS, r, strict=True)) for r in tr["samples"]]
    out = {"case": case, "payload_kg": payload_kg, "outcome": tr["outcome"], "why": tr["why"],
           "samples": len(rows), **tilt_stats(rows), "mishap": mishap(rows)}  # fmt: skip
    m = margins(rows, payload_kg)
    out["min_margin_deg"] = min(m) if m else None
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    out["reasons"] = reasons
    out["tracks_samples"] = sum(r["mode"] == int(Mode.TRACKS) for r in rows)
    out["tip_slow_samples"] = sum(v for k, v in reasons.items() if k.startswith("Tilting"))
    out["tip_stop_samples"] = sum(v for k, v in reasons.items() if k.startswith("Tipping risk"))
    out["messages"] = sorted({text for _, text in tr["messages"]})
    tip = next((r for r in rows if r["reason"].startswith("Tipping risk")), None)
    if tip:  # the core stopped for tipping: where, at what tilt, and whether backing off worked
        later = [r for r in rows if r["t"] >= tip["t"] + TIP_HOLD_S]
        out["tip_stop"] = {
            "y": tip["y"],
            "pitch_deg": math.degrees(tip["pitch"]),
            "held_s": next(
                (
                    r["t"]
                    for r in rows
                    if r["t"] > tip["t"] and not r["reason"].startswith("Tipping risk")
                ),
                rows[-1]["t"],
            )
            - tip["t"],
            "backed_m": tip["y"] - min((r["y"] for r in later), default=tip["y"]),
            "released": any(not r["reason"].startswith("Tipping risk") for r in later),
        }
    out["slip"] = slip_stats(rows)
    if case == "slope":
        on = [r for r in rows if cp.SLOPE_Y <= r["y"] <= SLOPE_FAR and r["z"] - 0.335 > 0.05]
        out["slope_top_speed"] = max((abs(r["v"]) for r in on), default=0.0)
        out["slope_pitch_deg"] = math.degrees(max(abs(r["pitch"]) for r in on)) if on else None
        out["slope_slip"] = slip_stats(on)
    if case == "traverse":
        by: dict[str, dict] = {}
        for n in ("plain", "polished", "rubber", "split", "wet"):
            part = [r for r in rows if patch_of(r["y"]) == n and r["y"] < PATCH_Y[n] + 8.0]
            by[n] = slip_stats(part)
            by[n]["top_speed"] = max((abs(r["v"]) for r in part), default=0.0)
        out["patches"] = by
    if case.startswith("accel_"):
        go = next((r for r in rows if abs(r["v"]) > 0.05), None)
        fast = next((r for r in rows if abs(r["v"]) >= 1.0), None)
        out["to_1mps_s"] = fast["t"] - go["t"] if go and fast else None
    if case.startswith("brake_"):
        out["stop"] = stopping(rows, CASES[case][2])
    return out


def table(runs: list[dict]) -> str:
    lines = ["| case | kg | run | outcome | pitch max | stop dist m | slip flagged | gap max m/s | "
             "min margin deg | tip slow/stop samples | mishap |", "|" + "---|" * 11]  # fmt: skip
    for r in runs:
        s, st = r["slip"], r.get("stop", {})
        if not st:
            d = "-"
        elif st["stopped"]:
            d = f"{st['dist_m']:.2f} (said in {st['said_s']:.2f} s)"
        else:
            d = f"no stop: {st['why']}"
        mm = "-" if r["min_margin_deg"] is None else f"{r['min_margin_deg']:.1f}"
        lines.append(
            f"| {r['case']} | {r['payload_kg']:g} | {r.get('run', '')} | {r['outcome']} | "
            f"{r['max_pitch_deg']:.1f} | {d} | {s['flagged']}/{s['moving']} | "
            f"{s['max_gap_mps']:.2f} | {mm} | {r['tip_slow_samples']}/{r['tip_stop_samples']} | "
            f"{r['mishap'] or 'none'} |"
        )
    return "\n".join(lines)


# ---- running (ROS)


def euler(q) -> tuple[float, float, float]:
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def run_case(case: str, out: Path, speed: float, ros_args: list[str]) -> int:
    import rclpy
    from geometry_msgs.msg import Twist, Vector3
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    from mana_msgs.msg import DriveRequest, GroundReport, MotionReport, UserCommand, UserMessage

    _, goal, y_stop, limit_s = CASES[case]
    campus = cp.build()

    class Runner(Node):
        def __init__(self):
            super().__init__("phys_check")
            self.samples, self.messages = [], []
            self.gt = self.req = None
            self.slip = False
            self.left, self.right = [], []
            self.settling = []
            self.phase, self.since, self.t0 = "settle", self.now_s(), None
            self.last_rec, self.stopped_at, self.failed = -1.0, None, False
            self.tip_at = None  # when the core stopped for tipping
            self.wall0 = time.time()
            self.create_subscription(Odometry, "/model/mana_chair/ground_truth", self.on_gt, 10)
            self.create_subscription(DriveRequest, "drive_request", self.on_req, 10)
            self.create_subscription(MotionReport, "motion", self.on_motion, 10)
            self.create_subscription(JointState, "joint_states", self.on_joints, 10)
            self.create_subscription(UserMessage, "user_message", self.on_msg, 10)
            self.ground = self.create_publisher(GroundReport, "ground", 10)
            self.command = self.create_publisher(UserCommand, "user_command", 10)
            self.cmd = self.create_publisher(Twist, "cmd_vel/autopilot", 10)
            self.create_timer(0.05, self.step)

        def now_s(self):
            return self.get_clock().now().nanoseconds / 1e9

        def on_gt(self, m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            self.gt = (p.x, p.y, p.z, *euler(q), m.twist.twist.linear.x)
            self.settling = [s for s in self.settling if s[0] > self.now_s() - 1.0]
            self.settling.append((self.now_s(), p.x, p.z))

        def on_req(self, m):
            self.req = m

        def on_motion(self, m):
            self.slip = bool(m.wheel_slip)

        def on_joints(self, m):
            self.left, self.right = wheel_sides(list(m.name), list(m.velocity))

        def on_msg(self, m):
            self.messages.append((self.now_s(), m.text))

        def settled(self, now):
            if self.gt is None or self.req is None or now < 5.0 or len(self.settling) < 5:
                return False
            xs, zs = [s[1] for s in self.settling], [s[2] for s in self.settling]
            return max(xs) - min(xs) < 0.002 and max(zs) - min(zs) < 0.002

        def step(self):
            now = self.now_s()
            if self.gt is None:
                return
            x, y, z, roll, pitch, yaw, v = self.gt
            if now - self.last_rec >= 0.05:
                self.last_rec = now
                # the camera's ground classifier: a stand-in from the campus geometry, as in the
                # route check (the real one is not in the campus simulation)
                g = GroundReport(trust=rc.CAMERA_TRUST, source=GroundReport.CAMERA,
                                 ground=int(rc.oracle_ground(campus, x, y, yaw)),
                                 distance_m=float("nan"), step_height_m=float("nan"))  # fmt: skip
                g.header.stamp = self.get_clock().now().to_msg()
                self.ground.publish(g)
                if self.req is not None and self.phase != "settle":
                    w = self.left + self.right
                    wheels = abs(sum(w) / len(w)) * WHEEL_RADIUS_M if w else 0.0
                    r = self.req
                    self.samples.append([now, x, y, z, roll, pitch, yaw, v, wheels,
                                         int(self.slip), int(r.mode), int(r.stop),
                                         round(float(r.speed_limit), 4), r.reason])  # fmt: skip
            if self.phase == "settle":
                if self.settled(now):
                    self.phase, self.since, self.t0 = "drive", now, now
                elif now - self.since > 150.0:
                    self.get_logger().error("NOT PLAYED: the chair did not settle")
                    self.failed = True
                    raise SystemExit
                return
            if y_stop is not None and self.stopped_at is None and y >= y_stop:
                self.command.publish(UserCommand(source=UserCommand.BUTTON,
                                                 command=int(Command.STOP), trust=1.0))  # fmt: skip
                self.stopped_at = now
            if self.req is not None and self.req.reason.startswith("Tipping risk"):
                self.tip_at = self.tip_at if self.tip_at is not None else now
            if self.tip_at is not None:
                # held for TIP_HOLD_S, then back off: the host lets a stopped chair reverse slowly
                self.cmd.publish(
                    Twist(linear=Vector3(x=-0.3 if now - self.tip_at > TIP_HOLD_S else 0.0))
                )
                if now - self.tip_at > TIP_HOLD_S + 15.0:
                    return self.finish(
                        "tip_stop", f"core stopped for tipping at y {y:.2f}, t {self.tip_at:.0f}"
                    )
            elif self.stopped_at is not None and now - self.stopped_at > 12.0:
                return self.finish("stopped", f"STOP said at y {y_stop}")
            elif self.stopped_at is None and math.dist((x, y), goal) < 0.4:
                return self.finish("reached", f"at {now - self.t0:.0f} s")
            else:
                # after the STOP the run still asks to drive on: only the core can stop the chair,
                # so a brake run measures MANA's stop, not the run letting go of the controls
                fwd, turn = steer((x, y, yaw), goal, top_speed=speed)
                self.cmd.publish(Twist(linear=Vector3(x=fwd), angular=Vector3(z=turn)))
            bad = abs(roll) > TIPPED_ROLL or abs(pitch) > TIPPED_PITCH
            if bad:
                return self.finish("mishap", "tipped")
            if now - self.t0 >= limit_s or time.time() - self.wall0 > limit_s * 8:
                self.finish("timeout", f"after {now - self.t0:.0f} s at y {y:.1f}")

        def finish(self, outcome, why):
            self.cmd.publish(Twist())
            d = {"case": case, "outcome": outcome, "why": why,
                 "samples": self.samples, "messages": self.messages}  # fmt: skip
            out.write_text(json.dumps(d))
            self.get_logger().info(f"{case}: {outcome}, {why}")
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Payload, slope and floor friction in Gazebo")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cases", help="name and start of each case, one a line")
    r = sub.add_parser("run", help="play one case on the running simulation and core")
    r.add_argument("case", choices=sorted(CASES))
    r.add_argument("--out", required=True)
    r.add_argument("--id", required=True, help="the file name: <id>.json")
    r.add_argument("--speed", type=float, default=1.2, help="the autopilot's top speed (m/s)")
    s = sub.add_parser("score", help="the table of the runs in a folder: <case>_<kg>_<n>.json")
    s.add_argument("folder")
    s.add_argument("--json", help="also write the summaries here")
    args, ros_args = p.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "cases":
        for name, (start, *_rest) in CASES.items():
            print(name, start)
        return 0
    if args.cmd == "run":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{args.id}.json"
        path.unlink(missing_ok=True)
        return run_case(args.case, path, args.speed, ros_args)
    runs = []
    for f in sorted(Path(args.folder).glob("*.json")):
        parts = f.stem.rsplit("_", 2)
        if len(parts) != 3:
            continue  # summary.json
        case, kg, n = parts
        if case in CASES and kg.replace(".", "").isdigit():
            s = summarise(case, float(kg), json.loads(f.read_text()))
            runs.append({**s, "run": int(n)})
    runs.sort(key=lambda s: (s["case"], s["payload_kg"], s["run"]))
    print(table(runs))
    if args.json:
        Path(args.json).write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
