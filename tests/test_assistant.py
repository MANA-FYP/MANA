"""Tests for the offline questions (mana_core.assistant): intents, answers from the core's state,
and that a question never changes a decision or holds back an urgent message."""

import pytest
from mana_core.decision import DecisionCore, Mode, ObstacleReport, Priority, Source
from mana_core.messages import NOTICE, Message, MessageQueue

from demo.middleware import Middleware
from mana_core import assistant


def core_with_obstacle(distance_m: float, now: float = 1.0) -> DecisionCore:
    core = DecisionCore()
    core.on_obstacle(ObstacleReport(now, 0.9, Source.LIDAR, distance_m, "person"))
    core.tick(now)
    return core


def ask(text, core, now=1.0, **kw):
    return assistant.answer(text, core, now, **kw)


@pytest.mark.parametrize(
    "text, intent",
    [
        ("why did you stop", "why"),
        ("um why are we slowing down please", "why"),
        ("mana tell me why you stopped", "why"),
        ("whey did you stoped", "why"),
        ("what is ahead", "ahead"),
        ("what do you see", "ahead"),
        ("hey is there anything in front of me", "ahead"),
        ("is the way clear", "way"),
        ("which way is open", "way"),
        ("uh is the path free now", "way"),
        ("what mode are we in", "mode"),
        ("are we on tracks", "mode"),
        ("is it on manual", "mode"),
        ("how is the batery", "battery"),
        ("what is the battery level", "battery"),
        ("help", "help"),
        ("what can I say", "help"),
        ("please list the commands", "help"),
    ],
)
def test_phrasings_pick_their_intent(text, intent):
    assert assistant.intent_of(text) == intent


@pytest.mark.parametrize("text", ["what can you see", "what can you see ahead"])
def test_what_can_you_see_is_answered_with_what_is_ahead_not_the_help_line(text):
    """Any question with "what" and "can" was the help line, so the user asking what MANA sees
    heard the list of commands instead of the person 1.2 m ahead."""
    core = core_with_obstacle(1.2)
    assert assistant.intent_of(text) == "ahead"
    assert ask(text, core) == ask("what is ahead", core)
    assert ask(text, core) != assistant.HELP


def test_what_can_you_do_still_gets_the_help_line():
    assert ask("what can you do", DecisionCore()) == ask("what can I say", DecisionCore())


def test_why_gives_the_decisions_reason():
    core = core_with_obstacle(0.5)
    assert core.decision.stop
    out = ask("why did you stop", core)
    assert out.startswith("I stopped. ") and core.decision.reason.rstrip(".") in out
    assert ask("um why did we stop please", core) == out


def test_why_when_nothing_is_wrong():
    core = DecisionCore()
    core.decision = type(core.decision)(Mode.WHEELS, False, 1.0, "Clear", Priority.INFO)
    assert ask("why are we slowing", core) == "I am not stopping or slowing."
    core.decision = type(core.decision)(Mode.WHEELS, False, 0.5, "Crowded", Priority.INFO)
    assert ask("why are we slowing", core) == "I am slowing. Crowded."


def test_why_after_the_user_said_stop():
    core = DecisionCore()
    core.stopped_by_user = True
    assert "You told me to stop" in ask("why did you stop", core)


def test_ahead_names_the_nearest_hazard_the_core_trusts():
    core = core_with_obstacle(0.5)
    assert "Person ahead" in ask("what is ahead", core)
    assert ask("what do you see", DecisionCore()) == "I see nothing ahead that I trust."


def test_way_uses_the_hosts_answer_or_says_it_does_not_know():
    core = DecisionCore()
    assert ask("is the way clear", core) == "I do not know which way is open."
    assert ask("which way is open", core, way="Left is open") == "Left is open."


def test_mode_reads_wheels_or_tracks_and_manual_or_automatic():
    core = DecisionCore()
    assert ask("what mode are we in", core) == "I am on wheels, in automatic mode."
    core.automatic = False
    core.decision = type(core.decision)(Mode.TRACKS, False, 0.5, "Rough ground", Priority.INFO)
    assert ask("are we on tracks", core) == "I am on tracks, in manual mode."
    assert ask("what mode", core, on_foot=True) == "You are on foot, in manual mode."


def test_battery_is_unknown_without_a_health_report():
    core = DecisionCore()
    assert ask("battery", core) == "I do not know the battery level."
    assert ask("battery level", core, battery=71.6) == "The battery is at 72 percent."


def test_help_lists_commands_and_questions():
    out = ask("what can I say", DecisionCore())
    assert "stop" in out and "what is ahead" in out


@pytest.mark.parametrize("text", ["banana split", "what is the capital of france", "tell a joke"])
def test_unknown_questions_get_the_help_line(text):
    assert ask(text, DecisionCore()) == assistant.HELP_LINE


def test_a_question_never_changes_the_decision():
    core = core_with_obstacle(0.5)
    state = lambda: (  # noqa: E731
        core.decision,
        core.automatic,
        core.user_mode,
        core.user_speed,
        core.stopped_by_user,
    )
    before = state()
    for q in ["why did you stop", "what is ahead", "what mode", "manual", "go faster", "tracks"]:
        ask(q, core)
    assert state() == before
    assert core.tick(1.0).stop == before[0].stop


def test_an_answer_never_delays_an_urgent_message():
    q = MessageQueue()
    q.push(Message("Answer one.", Priority.INFO, True, 1.0, NOTICE), 1.0)
    q.push(Message("Stop. Person ahead.", Priority.URGENT, True, 1.0), 1.0)
    assert q.release(1.0).text == "Stop. Person ahead."


def test_a_question_to_the_middleware_is_a_notice_line():
    """An urgent message pushed before the question goes out first; the answer follows at INFO."""
    m = Middleware()
    m.queue.push(Message("Stop. Person ahead.", Priority.URGENT, True, 1.0), 1.0)
    m.on_heard("why did you stop", now=1.0)
    first, second = m.queue.release(1.0), m.queue.release(4.0)
    assert first.text == "Stop. Person ahead." and first.priority == Priority.URGENT
    assert second.priority == Priority.INFO and second.kind == NOTICE
    assert second.text.startswith("I stopped.")  # from the core's state before its first tick
    assert m.inputs[-1]["command"] == "Question"


@pytest.mark.parametrize(
    "text",
    [
        "the tower is tall",  # not "power"
        "clean the table",  # not "clear"
        "I can see the sea",
        "go ahead and help yourself",
        "in front of the house",
        "I love my mana",  # "mana" not first
        "banana",
    ],
)
def test_casual_speech_is_not_a_question(text):
    assert not assistant.is_question(text)
    m = Middleware()
    m.on_heard(text, now=1.0)
    assert m.inputs[-1]["command"] == ""


@pytest.mark.parametrize(
    "text",
    [
        "why did you stop",
        "hey what is ahead",
        "what's ahead",
        "mana help",
        "mana battery",
        "the way is clear",  # a whole intent phrase, spelt exactly
        "is the path free",
    ],
)
def test_real_questions_are_questions(text):
    assert assistant.is_question(text)


def test_the_fuzzy_match_is_stricter():
    assert assistant.words_of("tower") == ["tower"]
    assert assistant.words_of("clean") == ["clean"]
    assert assistant.words_of("batery") == ["battery"]


def test_a_stale_way_answer_is_not_given():
    m = Middleware()
    m.on_way(2.0, 0.3, 0.3, now=1.0)
    m.on_way(2.0, 0.3, 0.3, now=1.5)
    way = m._way
    assert way
    m.on_heard("is the way clear", now=3.0)
    assert m.decisions[-1]["text"] == way
    m.on_heard("is the way clear", now=20.0)
    assert m.decisions[-1]["text"] == "I do not know which way is open."


@pytest.mark.parametrize(
    "text",
    ["why did you stop", "Why are we stopping?", "hey, why did it stop", "mana why stopped"],
)
def test_only_asking_why_it_stopped_is_kept_from_stopping(text):
    assert assistant.asks_why_stopped(text)


@pytest.mark.parametrize(
    "text",
    [
        "can you stop",
        "what are you doing stop",
        "how about you stop",
        "why don't you stop",
        "why did you stop, stop",
        "is it safe, stop",
        "stop",
    ],
)
def test_any_other_phrase_with_stop_in_it_still_stops(text):
    """#270 review: a phrase starting with a question word dropped its stop."""
    assert not assistant.asks_why_stopped(text)
