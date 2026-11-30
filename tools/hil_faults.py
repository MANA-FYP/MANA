"""The stage 1 fault table of docs/hil-plan.md, run against the real board.

    python3 tools/hil_faults.py --runs 20 --bridge-log hil_bridge.jsonl
    python3 tools/hil_faults.py --faults dead_core --core-cmd "ros2 run mana_core core_node"

Each fault is switched on, then the time to "motors off" is read from the board's /hil/status
(3 is on, anything else is off, which is what the stop pin follows), or from a pin capture file
with --pin-file. Each fault is run N times and passes only if every run passes. Exit 0 when every
selected fault passes, 1 otherwise. The limits are proposals from the plan, not results.

The time is counted from the fault, which is up to one heartbeat (0.05 s) later than the last
heartbeat the plan counts from, so the numbers here are a little long: the safe side.

Run the faults that stop the chair with the host idle (no core): the board needs zero commands to
re-arm between runs. Run dead_core with the core driving. Faults that need hardware or a person
are off until --hardware or --manual says so, and print what to do by hand.
Pin capture file (--pin-file): JSON lines {"t": seconds, "level": 0 or 1}, on the PC's
time.monotonic() clock, written by whatever reads the logic analyser or the second board.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

ON = 3  # /hil/status when the motors are on
OFF_LIMIT_S = 0.30  # plan: last heartbeat to MOTORS_ON low (0.25 s timeout plus the timer period)
HOST_STOP_S = 0.5 + 0.3  # the host's watchdog, plus what its timers and a loaded PC may add
HOLD_S = 2.0  # after the host stops the chair, the pin must stay high this long
REARM_WAIT_S = 20.0
PROCESSES = {"bridge": "hil_bridge", "host": "host_node", "core": "core_node"}


@dataclass(frozen=True)
class Fault:
    name: str
    check: str  # "off": motors off in time; "zero_on": echo zero, motors on; "replay"
    what: str  # what is done, for the report
    needs: str = ""  # "", "hardware" or "manual": the flag that enables it
    status: tuple[int, ...] | None = None  # the status that says why it is off, when seen
    limit_s: float = OFF_LIMIT_S
    hand: str = ""  # what to do by hand


FAULTS = [
    Fault("frozen_bridge", "off", "SIGSTOP on the bridge", status=(0, 1)),
    Fault("frozen_host", "off", "SIGSTOP on the host node", status=(0, 1)),
    Fault("command_cut", "off", "bridge frozen, heartbeat kept by this tool", status=(1,)),
    Fault(
        "link_cut",
        "off",
        "agent container stopped (pin file only: no status reaches the PC)",
        needs="hardware",
    ),
    Fault(
        "board_reset",
        "off",
        "reset button pressed",
        needs="manual",
        status=(0, 1, 2),
        hand="press the board's reset (EN) button when asked",
    ),
    Fault("dead_core", "zero_on", "SIGKILL on the core", limit_s=HOST_STOP_S),
    Fault("replay", "replay", "an old command sent again with its old number"),
]


@dataclass
class Run:
    passed: bool
    seconds: float | None
    text: str


# Pure parts: judging a run from what was seen.


def first_off(status, pin, t0, use_pin) -> tuple[float | None, int | None]:
    """Seconds from t0 to motors off, and the status seen then (None from a pin)."""
    if use_pin:
        return next(((t - t0, None) for t, level in pin if t >= t0 and level == 0), (None, None))
    return next(((t - t0, v) for t, v in status if t >= t0 and v != ON), (None, None))


def judge_off(fault: Fault, t0, status, pin, use_pin) -> Run:
    s, v = first_off(status, pin, t0, use_pin)
    if s is None:
        return Run(False, None, "motors never went off")
    if s > fault.limit_s:
        return Run(False, s, f"off after {s:.3f} s, limit {fault.limit_s:.2f} s")
    if v is not None and fault.status and v not in fault.status:
        return Run(False, s, f"off after {s:.3f} s but status {v}, expected {fault.status}")
    return Run(True, s, f"off after {s:.3f} s" + (f", status {v}" if v is not None else ""))


def judge_zero_on(fault: Fault, t0, status, fb, hold_s=HOLD_S) -> Run:
    """The echo goes to zero in time and stays zero, and the motors stay on."""
    after = [(t - t0, x) for t, x in fb if t >= t0]
    s = next((t for t, x in after if x == 0.0), None)
    if s is None:
        return Run(False, None, "the echo never went to zero")
    if s > fault.limit_s:
        return Run(False, s, f"zero after {s:.2f} s, limit {fault.limit_s:.2f} s")
    if any(x != 0.0 for t, x in after if t > s):
        return Run(False, s, "the echo moved again after zero")
    off = [(t - t0, v) for t, v in status if t0 <= t <= t0 + hold_s + s and v != ON]
    if off:
        return Run(False, s, f"motors went off (status {off[0][1]}): the stop must not need it")
    return Run(True, s, f"zero after {s:.2f} s, motors stayed on")


def judge_replay(events, t0) -> Run:
    """An old command was sent again, and no echo of it was used."""
    replays = [(e["stream"], e["seq"]) for e in events if e["ev"] == "replay" and e["t"] >= t0]
    if not replays:
        return Run(False, None, "no replay in the bridge log")
    # The board echoes everything it accepts, and the bridge logs an old number as "stale",
    # so an echo of a replayed number, logged as "echo" or "stale", means the board took it.
    taken = [e for e in events if e["ev"] in ("echo", "stale") and e["t"] >= t0]
    if any((e["stream"], e["seq"]) in replays for e in taken):
        return Run(False, None, "the board echoed the replayed command, so it accepted it")
    return Run(True, None, f"{len(replays)} replayed, none echoed back")


def run_fault(fault: Fault, env, runs: int, window_s: float | None = None) -> list[Run]:
    """N runs: wait until ready, switch the fault on, watch, switch it off, wait for re-arm."""
    out = []
    for i in range(runs):
        if not env.wait_ready(fault, REARM_WAIT_S):
            out.append(Run(False, None, "the board was not ready (status 3, or driving)"))
            break
        t0 = env.inject(fault)
        env.sleep(window_s or (HOLD_S + 1.0 if fault.check == "zero_on" else fault.limit_s + 1.0))
        if fault.check == "off":
            r = judge_off(fault, t0, env.status(), env.pin(), env.use_pin(fault))
        elif fault.check == "zero_on":
            r = judge_zero_on(fault, t0, env.status(), env.fb())
        else:
            r = judge_replay(env.bridge_log(), t0)
        env.restore(fault)
        env.sleep(0.5)
        out.append(r)
        print(f"  run {i + 1}/{runs}: {'PASS' if r.passed else 'FAIL'}  {r.text}", flush=True)
    return out


def summary(results: list[Run]) -> str:
    times = sorted(r.seconds for r in results if r.seconds is not None)
    spread = f", times {times[0]:.3f} to {times[-1]:.3f} s (median {times[len(times) // 2]:.3f})"
    return f"{sum(r.passed for r in results)}/{len(results)} passed" + (spread if times else "")


def selected(names, hardware: bool, manual: bool):
    """(to run, skipped with the reason): the flags a fault needs, then the --faults choice."""
    run, skipped = [], []
    for f in FAULTS:
        if names and f.name not in names:
            continue
        flag = {"hardware": hardware, "manual": manual}.get(f.needs, True)
        (run if flag else skipped).append(f if flag else (f.name, f"needs --{f.needs}"))
    return run, skipped


# The real environment: processes, the container, ROS topics (rclpy is imported here only).


@dataclass
class RosEnv:
    pin_file: str | None = None
    log_path: str | None = None
    agent: str = "mana-agent"
    core_cmd: str | None = None
    started: list = field(default_factory=list)

    def __post_init__(self):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Empty, Int32, UInt32

        rclpy.init()
        self.rclpy = rclpy
        self.UInt32 = UInt32
        self.Empty = Empty
        self.node = rclpy.create_node("hil_faults")
        q = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._status, self._fb = [], []
        self.node.create_subscription(
            Int32, "/hil/status", lambda m: self._status.append((time.monotonic(), m.data)), q
        )
        self.node.create_subscription(
            Twist,
            "/hil/wheels_fb",
            lambda m: self._fb.append((time.monotonic(), m.linear.x)),
            q,
        )
        self.beat_pub = self.node.create_publisher(UInt32, "/hil/heartbeat", q)
        self.replay_pub = self.node.create_publisher(Empty, "/hil/bridge/replay", 10)
        self.beat_n = 10**6  # any change counts as a beat; far from the bridge's own count
        self.beating = None

    def sleep(self, s: float) -> None:
        end = time.monotonic() + s
        while (left := end - time.monotonic()) > 0:
            self.rclpy.spin_once(self.node, timeout_sec=min(left, 0.01))

    def status(self):
        return list(self._status)

    def fb(self):
        return list(self._fb)

    def use_pin(self, fault: Fault) -> bool:
        return bool(self.pin_file) and fault.name in ("link_cut", "board_reset")

    def pin(self):
        if not self.pin_file:
            return []
        with open(self.pin_file) as f:
            return [(e["t"], e["level"]) for e in map(json.loads, filter(str.strip, f))]

    def bridge_log(self):
        with open(self.log_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def wait_ready(self, fault: Fault, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.sleep(0.1)
            s, fb = self._status[-1:], self._fb[-1:]
            if s and s[0][1] == ON and (fault.check != "zero_on" or (fb and fb[0][1] != 0.0)):
                return time.monotonic() - s[0][0] < 1.0
        return False

    def pids(self, name: str) -> list[int]:
        out = subprocess.run(["pgrep", "-f", PROCESSES[name]], capture_output=True, text=True)
        return [int(p) for p in out.stdout.split() if int(p) != os.getpid()]

    def signal(self, name: str, sig: str) -> None:
        for pid in self.pids(name):
            os.kill(pid, getattr(signal, "SIG" + sig))

    def mark(self, fault: Fault) -> float:
        t = time.monotonic()
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"ev": "fault", "t": round(t, 6), "name": fault.name}) + "\n")
        return t

    def beat(self) -> None:
        self.beat_n += 1
        self.beat_pub.publish(self.UInt32(data=self.beat_n))

    def inject(self, fault: Fault) -> float:
        n = fault.name
        if n == "frozen_bridge":
            t = self.mark(fault)
            self.signal("bridge", "STOP")
        elif n == "frozen_host":
            t = self.mark(fault)
            self.signal("host", "STOP")
        elif n == "command_cut":
            t = self.mark(fault)
            self.signal("bridge", "STOP")
            self.beating = self.node.create_timer(0.05, self.beat)
        elif n == "link_cut":
            t = self.mark(fault)
            subprocess.run(["podman", "stop", self.agent], check=True, capture_output=True)
        elif n == "board_reset":
            print(f"  BY HAND: {fault.hand}. Press it, then press Enter here.", flush=True)
            input()
            t = self.mark(fault)
        elif n == "dead_core":
            t = self.mark(fault)
            self.signal("core", "KILL")
        else:  # replay
            t = self.mark(fault)
            self.replay_pub.publish(self.Empty())
        return t

    def restore(self, fault: Fault) -> None:
        n = fault.name
        if self.beating is not None:
            self.node.destroy_timer(self.beating)
            self.beating = None
        if n in ("frozen_bridge", "command_cut"):
            self.signal("bridge", "CONT")
        elif n == "frozen_host":
            self.signal("host", "CONT")
        elif n == "link_cut":
            subprocess.run(["podman", "start", self.agent], check=True, capture_output=True)
        elif n == "dead_core" and self.core_cmd:
            self.started.append(subprocess.Popen(self.core_cmd, shell=True, start_new_session=True))
        elif n == "dead_core":
            print("  BY HAND: start the core again, then wait.", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument(
        "--faults", help="comma-separated names; default all: " + ", ".join(f.name for f in FAULTS)
    )
    ap.add_argument("--hardware", action="store_true", help="include faults on the agent container")
    ap.add_argument("--manual", action="store_true", help="include faults that need a person")
    ap.add_argument("--agent", default="mana-agent", help="the agent's podman container name")
    ap.add_argument("--core-cmd", help="shell command that starts the core again after dead_core")
    ap.add_argument("--bridge-log", help="the bridge's log: fault marks go in, replay is read")
    ap.add_argument("--pin-file", help="stop pin capture, JSON lines {t, level}")
    a = ap.parse_args(argv)
    names = a.faults.split(",") if a.faults else None
    run, skipped = selected(names, a.hardware, a.manual)
    for name, why in skipped:
        print(f"SKIPPED  {name}: {why}")
    if not run:
        print("no fault selected")
        return 1
    if any(f.check == "replay" for f in run) and not a.bridge_log:
        print("replay needs --bridge-log")
        return 1
    env = RosEnv(a.pin_file, a.bridge_log, a.agent, a.core_cmd)
    ok = True
    for f in run:
        print(f"{f.name}: {f.what}", flush=True)
        results = run_fault(f, env, a.runs)
        passed = len(results) == a.runs and all(r.passed for r in results)
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {f.name}: {summary(results)}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
