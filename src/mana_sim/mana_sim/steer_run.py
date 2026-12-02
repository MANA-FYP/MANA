"""Plays the steer scenarios of steer_scenarios.py in Gazebo and scores them.

    python3 -m mana_sim.steer_run --mode manual|auto|nav2 [--reps N] [--out DIR] [scenario ...]

As gazebo_run.py: for every run a fresh headless simulation of the run's world, the steer runner,
then the core with config/core.yaml once the chair has settled. Manual runs start the world with
the driver channel (driver:=true), auto runs with the host going round on its own (steer:=true),
nav2 runs with the driver channel and Nav2 as the driver (autopilot.launch.py with
steer_scenarios.nav2_params), started with the core.
Each run's trace and logs go in DIR/<mode>/r<rep>/<scenario>/, the scores in DIR/summary.json.
With RECORD set in the environment the core also writes every report it gets to reports.csv there.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mana_sim import steer_scenarios as ss
from mana_sim.gazebo_run import READY_WAIT_S, RunFailed, _start, _stop, share_dir, why_not_played


def play(name: str, mode: str, out_dir: Path, extra_s: float = 120.0) -> dict:
    """One run; returns its trace. Raises RunFailed if the runner wrote none."""
    run = ss.RUNS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    trace, ready = out_dir / "trace.json", out_dir / "ready"
    trace.unlink(missing_ok=True)
    ready.unlink(missing_ok=True)
    world = out_dir / "world.sdf"
    world.write_text(ss.world_for((share_dir() / "worlds" / "mana_route.sdf").read_text(), run))
    clock = ["--ros-args", "-p", "use_sim_time:=true"]
    how = "steer:=true" if mode == "auto" else "driver:=true"
    procs = [
        _start(
            ["ros2", "launch", "mana_sim", "world.launch.py", "headless:=true", f"world:={world}"]
            + [how],
            out_dir / "launch.log",
        )
    ]
    if topics := ss.walker_topics(run):  # the people's speed in, where they are out
        procs.append(
            _start(
                ["ros2", "run", "ros_gz_bridge", "parameter_bridge", *topics, *clock],
                out_dir / "bridge.log",
            )
        )
    try:
        runner = _start(
            ["ros2", "run", "mana_sim", "steer_runner", name, mode, "--out", str(trace)]
            + ["--ready", str(ready), *clock],
            out_dir / "runner.log",
        )
        procs.append(runner)
        deadline = time.time() + READY_WAIT_S
        while not ready.exists() and runner.poll() is None and time.time() < deadline:
            time.sleep(0.5)
        if ready.exists():
            params = ["--params-file", str(share_dir() / "config" / "core.yaml")]
            if os.environ.get("RECORD"):
                params += ["-p", f"report_log:={out_dir / 'reports.csv'}"]
            procs.append(
                _start(
                    ["ros2", "run", "mana_core", "core_node", *clock, *params], out_dir / "core.log"
                )
            )
            if mode == "nav2":
                nav2 = out_dir / "nav2.yaml"
                nav2.write_text(ss.nav2_params((share_dir() / "config" / "nav2.yaml").read_text()))
                procs.append(
                    _start(
                        ["ros2", "launch", "mana_sim", "autopilot.launch.py", f"params:={nav2}"],
                        out_dir / "nav2.log",
                    )
                )
                extra_s += 600.0  # its bring-up, and three times the time limit
        try:
            runner.wait(timeout=run.duration_s * 4 + extra_s)
        except subprocess.TimeoutExpired:  # scored as not played
            pass
        returncode = runner.poll()
    finally:
        _stop(procs)
    if returncode != 0 or not trace.exists():
        why = why_not_played((out_dir / "runner.log").read_text(errors="replace"), returncode)
        raise RunFailed(f"{why}; logs are in {out_dir}")
    return json.loads(trace.read_text())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="steer_run")
    p.add_argument("--mode", choices=("manual", "auto", "nav2"), required=True)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--out", default="steer_runs")
    p.add_argument("names", nargs="*")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    names = a.names or list(ss.RUNS)
    if bad := [n for n in names if n not in ss.RUNS]:
        print(f"unknown scenario {', '.join(bad)}; choose from: {', '.join(ss.RUNS)}")
        return 2
    out = Path(a.out)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else []
    failed = 0
    for rep in range(1, a.reps + 1):
        for name in names:
            where = out / a.mode / f"r{rep}" / name
            try:
                trace = play(name, a.mode, where)
                marks = (ss.nav2_score if a.mode == "nav2" else ss.score)(ss.RUNS[name], trace)
                end = trace["end"]
            except RunFailed as e:
                marks, end = [("played", False, str(e))], "not played"
            print(f"\n{a.mode} r{rep} {name}: {end}", flush=True)
            for text, ok, said in marks:
                failed += not ok
                print(f"  {'PASS' if ok else 'FAIL'}  {text:<45} {said}", flush=True)
            summary.append({"mode": a.mode, "rep": rep, "name": name, "end": end, "marks": marks})
            out.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=1))
    print("\nAll marks met." if not failed else f"\n{failed} mark(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
