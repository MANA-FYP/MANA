"""Evaluator: runs the scripted scenarios against the decision core in fast time and checks each
pass mark. tests/test_scenarios.py runs it in CI; from a shell:

    python3 -m mana_core.evaluate [scenario ...]     # or: ros2 run mana_core evaluate
    python3 -m mana_core.evaluate --baseline [scenario ...]   # the if-else baseline instead
    python3 -m mana_core.evaluate --compare [scenario ...]    # both, side by side
    python3 -m mana_core.evaluate --world gazebo [scenario ...]   # in Gazebo, same pass marks

It prints one line per pass mark and exits with 1 if any of them fails. --compare prints the pass
marks each controller met and exits with 1 only if MANA misses one.

--world gazebo plays eleven of the scenarios in Gazebo (mana_sim, a built and sourced workspace),
one simulation each, and scores what the chair did with the same pass marks. The traces are kept in
--traces DIR (default gazebo_traces); a scenario with a trace there is not played again unless
--rerun is given.
"""

import sys

from mana_core.baseline import BaselineController
from mana_core.decision import (
    DecisionCore,
    GroundReport,
    Limits,
    LinkReport,
    ObstacleReport,
    PositionReport,
    PresenceReport,
    Priority,
    SoundReport,
)
from mana_core.messages import Message as Heard
from mana_core.messages import MessageQueue, direction
from mana_core.scenarios import SCENARIOS, Message, Sample, Scenario, Trace, check
from mana_core.world import World

DT = 0.1  # the core node decides 10 times a second


def feed(core: DecisionCore, report) -> None:
    if isinstance(report, GroundReport):
        core.on_ground(report)
    elif isinstance(report, ObstacleReport):
        core.on_obstacle(report)
    elif isinstance(report, PositionReport):
        core.on_position(report)
    elif isinstance(report, LinkReport):
        core.on_link(report)
    elif isinstance(report, PresenceReport):
        core.on_presence(report)
    elif isinstance(report, SoundReport):
        core.on_sound(report)
    else:
        core.on_motion(report)


def run(
    scenario: Scenario,
    limits: Limits | None = None,
    controller=DecisionCore,
    cane: bool = False,
    world: World | None = None,
) -> Trace:
    """Play a scenario. trace.messages has every change of reason, as the node makes them;
    trace.heard has what the user would hear, one at a time, urgent first. With cane=True the
    host also says what is ahead (step directions), as a smart cane would. world replaces the
    scripted world, for example with a noisy one (repeat.py)."""
    core, trace = controller(limits), Trace()
    world = world or World(scenario.route)
    queue = MessageQueue()
    says = sorted(scenario.says, key=lambda s: s.at_s)
    t = 0.0
    while t <= scenario.duration_s and not world.finished:
        for report in world.sense(t):
            feed(core, report)
        while says and says[0].at_s <= t:
            say = says.pop(0)
            core.on_command(say.command, say.trust)
            trace.said.append((t, say.command))
        d = core.tick(t)
        if not trace.samples or d.reason != trace.samples[-1].reason:  # as the node does
            speak = d.priority >= Priority.WARNING
            trace.messages.append(Message(t, d.reason, speak))
            queue.push(Heard(d.reason, d.priority, speak, t), t)
        if cane:
            if ahead := direction(core, t):
                queue.push(ahead, t)
            else:
                queue.direction_gone()
        if out := queue.release(t):
            trace.heard.append((t, out))
        trace.samples.append(Sample(t, world.x, d.mode, d.stop, d.speed_limit, d.reason))
        world.move(d.mode, d.stop, d.speed_limit, DT)
        t = round(t + DT, 3)
    trace.end_m, trace.mishaps = world.x, world.mishaps
    return trace


def report(scenario: Scenario, trace: Trace) -> int:
    """Print the pass marks of one run; return how many failed."""
    print(f"\n{scenario.title} [{scenario.name}]: {scenario.shows}")
    failed = 0
    for mark, ok, measured in check(scenario, trace):
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {mark.text:<70} {measured}")
    return failed


def met(scenario: Scenario, controller) -> tuple[int, int, str]:
    """Pass marks met, pass marks in all, and the first mishap ("" when none)."""
    trace = run(scenario, controller=controller)
    results = check(scenario, trace)
    return sum(ok for _, ok, _ in results), len(results), trace.mishaps[0] if trace.mishaps else ""


def compare(names: list[str]) -> int:
    """MANA and the baseline on the same scenarios; returns how many marks MANA missed."""
    print(f"{'Scenario':<38} {'MANA':>6} {'Baseline':>9}  Baseline mishap")
    totals = [0, 0, 0]
    for n in names:
        (mana, marks, _), (base, _, mishap) = (
            met(SCENARIOS[n], c) for c in (DecisionCore, BaselineController)
        )
        totals = [totals[0] + mana, totals[1] + base, totals[2] + marks]
        print(f"{SCENARIOS[n].title:<38} {mana:>3}/{marks:<2} {base:>6}/{marks:<2}  {mishap}")
    print(f"{'All':<38} {totals[0]:>3}/{totals[2]:<2} {totals[1]:>6}/{totals[2]:<2}")
    return totals[2] - totals[0]


def gazebo(
    names: list[str], traces: str, rerun: bool, baseline: bool = False, both: bool = False
) -> int:
    """The scenarios in Gazebo, scored with the same marks; returns how many marks failed.
    With baseline the if-else baseline decides in place of the core; with both (--compare) each
    scenario is played with both and a table is printed (the failed marks counted are MANA's)."""
    from pathlib import Path

    try:
        from mana_sim import gazebo_run as gr
        from mana_sim import gazebo_scenarios as gs
    except ImportError:
        print("--world gazebo needs the mana_sim package: build and source the workspace")
        return 1
    names = names or list(gs.RUNS)
    if bad := [n for n in names if n not in gs.RUNS]:
        print(f"not in Gazebo: {', '.join(bad)}; choose from: {', '.join(gs.RUNS)}")
        return 2
    if both:
        return gazebo_compare(names, Path(traces), rerun, gr, gs)
    failed = 0
    controller = "baseline" if baseline else "mana"
    for n in names:
        scored = gr.results(n, Path(traces), rerun, controller)  # a run not played fails
        print(f"\n{gs.RUNS[n].scenario().title} [{n}]: {gs.RUNS[n].scenario().shows}")
        for text, ok, measured in scored:
            failed += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {text:<70} {measured}")
    print("\nAll pass marks met." if not failed else f"\n{failed} pass mark(s) failed.")
    return 1 if failed else 0


def gazebo_compare(names, traces, rerun, gr, gs) -> int:
    """MANA and the baseline on the same scenarios in Gazebo, one simulation for each."""
    print(f"{'Scenario':<38} {'MANA':>6} {'Baseline':>9}  Baseline mishap")
    totals = [0, 0, 0]
    for n in names:
        mana, base = (gr.results(n, traces, rerun, c) for c in ("mana", "baseline"))
        met = [sum(ok for _, ok, _ in r) for r in (mana, base)]
        last = base[-1]  # the last mark is "no mishap"; a run not played says so instead
        mishap = "" if last[1] else ("not played" if last[2].startswith("not played") else last[2])
        totals = [totals[0] + met[0], totals[1] + met[1], totals[2] + len(mana)]
        title = gs.RUNS[n].scenario().title
        print(f"{title:<38} {met[0]:>3}/{len(mana):<2} {met[1]:>6}/{len(base):<2}  {mishap}")
    print(f"{'All':<38} {totals[0]:>3}/{totals[2]:<2} {totals[1]:>6}/{totals[2]:<2}")
    return totals[2] - totals[0]


def main(argv: list[str] | None = None) -> int:
    given = sys.argv[1:] if argv is None else argv
    args = [p for a in given for p in (a.split("=", 1) if a.startswith("--") else [a])]
    values = {"--world": "scripted", "--traces": None}
    for option in values:
        if option in args:
            i = args.index(option)
            if i + 1 >= len(args):
                print(f"{option} needs a value")
                return 2
            values[option] = args[i + 1]
            del args[i : i + 2]
    world, traces = values["--world"], values["--traces"]
    if world not in ("scripted", "gazebo"):
        print(f"unknown world {world}; use scripted or gazebo")
        return 2
    options = [a for a in args if a.startswith("--")]
    if bad := [o for o in options if o not in ("--baseline", "--compare", "--rerun")]:
        print(f"unknown option {', '.join(bad)}; use --baseline, --compare, --world or --traces")
        return 2
    only = {"gazebo": (), "scripted": ("--rerun", "--traces")}
    if wrong := [o for o in only[world] if o in options or (o == "--traces" and traces)]:
        print(f"{', '.join(wrong)} cannot be used with --world {world}")
        return 2
    names = [a for a in args if not a.startswith("--")]
    if world == "gazebo":
        if "--baseline" in args and "--compare" in args:
            print("--baseline and --compare cannot be used together")
            return 2
        return gazebo(
            names,
            traces or "gazebo_traces",
            "--rerun" in args,
            baseline="--baseline" in args,
            both="--compare" in args,
        )
    names = names or list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        print(f"unknown scenario {', '.join(unknown)}; choose from: {', '.join(SCENARIOS)}")
        return 2
    if "--compare" in args:
        return 1 if compare(names) else 0
    controller = BaselineController if "--baseline" in args else DecisionCore
    failed = sum(report(SCENARIOS[n], run(SCENARIOS[n], controller=controller)) for n in names)
    print("\nAll pass marks met." if not failed else f"\n{failed} pass mark(s) failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
