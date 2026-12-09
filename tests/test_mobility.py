"""Tests for the mobility state read from the decision core (mana_core/mobility.py)."""

import math

import pytest
from mana_core.decision import (
    ASK_DOWN,
    Command,
    Decision,
    DecisionCore,
    Ground,
    GroundReport,
    Mode,
    MotionReport,
    Priority,
    Source,
)
from mana_core.evaluate import run
from mana_core.mobility import ALLOWED, State, Supervisor, read
from mana_core.scenarios import SCENARIOS

from mana_core import mobility


def watched(scenario):
    """Play a scripted scenario with a Supervisor reading the core after every tick."""
    sup = Supervisor()

    class Watched(DecisionCore):
        def tick(self, now):
            d = super().tick(now)
            sup.update(self)
            return d

    run(scenario, controller=Watched)
    return sup


def path(sup):
    """The states in the order they came, each once in a row."""
    return [sup.changes[0].before] + [c.after for c in sup.changes] if sup.changes else []


@pytest.mark.parametrize("name", SCENARIOS)
def test_no_scripted_scenario_makes_a_change_outside_the_allowed_ones(name):
    sup = watched(SCENARIOS[name])
    assert not sup.illegal, [(c.at_s, c.before.value, c.after.value, c.reason) for c in sup.illegal]


def scenario(name):
    return SCENARIOS[name]


def test_a_slow_down_on_the_way_down_stays_a_descent(monkeypatch):
    # a slow-down on the flight (e.g. a motor overload) replaces "Going down the stairs", so
    # read() alone calls the tilted chair on tracks a climb
    sup = Supervisor(state=State.DESCENT)
    core = DecisionCore()
    core.decision = Decision(
        stop=False,
        mode=Mode.TRACKS,
        speed_limit=0.3,
        reason="Motor overloaded, slowing down",
        priority=Priority.WARNING,
    )
    monkeypatch.setattr(mobility, "read", lambda c: State.ASCENT)
    assert sup.update(core) is State.DESCENT
    assert not sup.illegal


def _going(stop: bool, reason: str, mode=Mode.TRACKS) -> Decision:
    return Decision(
        stop=stop,
        mode=mode,
        speed_limit=0.0 if stop else 0.3,
        reason=reason,
        priority=Priority.URGENT if stop else Priority.WARNING,
    )


def test_a_stop_on_the_way_down_and_its_recovery_do_not_make_it_a_climb():
    """The flight does not turn round through a stop either: on the way down the user stops and
    goes on, then a motor overload slows the chair. The state before is RECOVERY, not DESCENT,
    and the climb read() gives was kept (the host's track control told it climbs going down)."""
    sup, core = Supervisor(state=State.DESCENT), DecisionCore()
    sup._tilted = sup._on_flight = True
    for t, d in [(1.0, _going(True, "Stopped by you"))] + [
        (t, _going(False, "Motor overloaded, slowing down")) for t in (1.5, 2.0, 2.6, 3.0)
    ]:
        core.now = t
        core.on_motion(MotionReport(t, 0.9, pitch_rad=0.5))  # nose down, on the flight
        core.decision = d
        sup.update(core)
    assert [(c.before, c.after) for c in sup.changes] == [
        (State.DESCENT, State.STOP),
        (State.STOP, State.RECOVERY),
        (State.RECOVERY, State.DESCENT),
    ]


def test_after_a_descent_ends_on_the_floor_the_next_climb_is_a_climb(monkeypatch):
    sup, core = Supervisor(state=State.DESCENT), DecisionCore()
    core.decision = _going(False, "On the floor", mode=Mode.WHEELS)
    monkeypatch.setattr(mobility, "read", lambda c: State.FLOOR)
    sup.update(core)
    core.decision = _going(False, "Climbing the stairs on tracks")
    monkeypatch.setattr(mobility, "read", lambda c: State.ASCENT)
    sup._tilted = True
    assert sup.update(core) is State.ASCENT


def test_up_a_flight_goes_through_each_stair_state_in_order():
    states = path(watched(scenario("stairs")))
    for a, b in [
        (State.FLOOR_TO_STAIR, State.ASCENT),
        (State.ASCENT, State.STAIR_TO_FLOOR),
        (State.STAIR_TO_FLOOR, State.FLOOR),
    ]:
        assert a in states and b in states[states.index(a) :], states


def test_down_a_flight_asks_first_then_goes_down_and_back_to_the_floor():
    states = path(watched(scenario("stairs_down")))
    first_down = states.index(State.DESCENT)
    assert State.APPROACH in states[:first_down], states  # the question came first
    assert State.STAIR_TO_FLOOR in states[first_down:] and states[-1] == State.FLOOR, states


def test_a_spoken_stop_is_an_emergency_stop_then_recovery():
    states = path(watched(scenario("stop")))
    i = states.index(State.STOP)
    assert states[i + 1] == State.RECOVERY, states


def test_the_table_forbids_the_unsafe_shortcuts():
    assert State.DESCENT not in ALLOWED[State.FLOOR]  # never down a flight without the question
    assert State.FLOOR not in ALLOWED[State.ASCENT] | ALLOWED[State.DESCENT]  # nor off it on wheels
    assert all(State.STOP in nxt for nxt in ALLOWED.values())  # a stop may come from anywhere


def test_every_stop_reason_the_core_may_add_is_a_stop():
    """A stop with a reason this module does not list (a drive fault, tipping) is still a stop."""
    c = DecisionCore()
    c.tick(100.0)
    c.decision = Decision(Mode.TRACKS, True, 0.0, "Drive fault, stopping", Priority.URGENT)
    assert read(c) == State.STOP
    c.decision = Decision(Mode.WHEELS, True, 0.0, ASK_DOWN, Priority.URGENT)
    assert read(c) == State.APPROACH  # the question is still the stair approach


class _Tick:
    """Stands in for the core: what Supervisor.update reads of it."""

    def __init__(self, now):
        self.now = now
        self.decision = Decision(Mode.WHEELS, False, 1.0, "x", Priority.INFO)


def test_the_supervisor_keeps_a_bounded_history_and_counts_every_illegal_change(monkeypatch):
    seq = iter([State.ASCENT, State.FLOOR] * 5000)  # both changes are outside the table
    monkeypatch.setattr(mobility, "read", lambda core: next(seq))
    sup = Supervisor()
    for i in range(10000):
        sup.update(_Tick(float(i)))
    assert len(sup.changes) <= 256 and len(sup.illegal) <= 256
    assert sup.illegal_count == 10000 and sup.changes[-1].at_s == 9999.0


def test_a_yes_while_already_on_tracks_goes_from_the_question_straight_to_descent():
    c, sup, t = DecisionCore(), Supervisor(), 100.0
    c.on_command(Command.TRACKS, 0.9)  # on tracks already, longer than the switch
    flat = (GroundReport(0, 0.9, Source.CAMERA, Ground.FLAT, math.nan),)

    def run_for(seconds, reports):
        nonlocal t
        for _ in range(int(seconds * 10)):
            t += 0.1
            for r in reports:
                c.on_ground(GroundReport(t, r.trust, r.source, r.ground, r.distance_m))
            c.on_motion(MotionReport(t, 0.9, pitch_rad=0.0))
            c.tick(t)
            sup.update(c)

    both = flat + (GroundReport(0, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, math.nan),)
    down = (
        GroundReport(0, 0.9, Source.CAMERA, Ground.STAIRS_DOWN, math.nan),
        GroundReport(0, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 1.0),
    )
    run_for(5.0, both)
    run_for(2.0, down)
    assert c.decision.reason == ASK_DOWN and sup.state == State.APPROACH
    c.on_command(Command.YES, 0.9)
    run_for(0.5, down)
    assert c.decision.reason == "Going down the stairs on tracks"
    assert sup.state == State.APPROACH  # the yes is given, the chair still level at the top edge
    tilt = sup  # on the flight: nose down
    for _ in range(5):
        t += 0.1
        for r in down:
            c.on_ground(GroundReport(t, r.trust, r.source, r.ground, r.distance_m))
        c.on_motion(MotionReport(t, 0.9, pitch_rad=0.5))
        c.tick(t)
        tilt.update(c)
    assert sup.state == State.DESCENT, c.decision
    assert not sup.illegal, sup.illegal


@pytest.mark.parametrize("pitch, legal", [(0.0, True), (0.5, False)])
def test_a_yes_still_level_at_the_top_edge_may_ask_again_but_not_on_the_flight(
    monkeypatch, pitch, legal
):
    # Gazebo, 1 Dec: after the yes the chair sat level at the top edge and was asked again; with
    # the nose down (on the flight) the same change is still flagged
    sup, core = Supervisor(state=State.APPROACH), DecisionCore()
    core.now = 1.0
    core.on_motion(MotionReport(1.0, 0.9, pitch_rad=pitch))
    going = Decision(Mode.TRACKS, False, 0.3, "Going down the stairs on tracks", Priority.INFO)
    asking = Decision(Mode.TRACKS, True, 0.0, ASK_DOWN, Priority.URGENT)
    monkeypatch.setattr(mobility, "read", lambda c: State.DESCENT)
    core.decision = going
    assert sup.update(core) == (State.APPROACH if pitch == 0.0 else State.DESCENT)
    monkeypatch.setattr(mobility, "read", lambda c: State.APPROACH)
    core.decision = asking
    sup.update(core)
    assert sup.state == State.APPROACH and (not sup.illegal) == legal, sup.illegal


def test_the_scripted_scenarios_give_the_numbers_in_the_description():
    sups = [watched(s) for s in SCENARIOS.values()]
    pairs = {(c.before, c.after) for s in sups for c in s.changes}
    assert (len(sups), len(pairs), sum(len(s.changes) for s in sups)) == (22, 18, 69)
    assert not any(s.illegal for s in sups)
