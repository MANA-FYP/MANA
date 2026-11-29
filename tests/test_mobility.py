"""Tests for the mobility state read from the decision core (mana_core/mobility.py)."""

import pytest
from mana_core.decision import DecisionCore
from mana_core.evaluate import run
from mana_core.mobility import ALLOWED, State, Supervisor
from mana_core.scenarios import SCENARIOS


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
