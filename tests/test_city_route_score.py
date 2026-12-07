"""The route scorer's stop rules (#382): the nearness gate, the reason-matched
stop request, and the margin as the least through the hold."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_sim"))

from mana_sim import city_route as cr  # noqa: E402

STOP = "Step ahead, stopping"


def leg(poses, messages, requests, **kw):
    out = {
        "name": "steps",
        "goal": [10.0, 0.0, 0.0],
        "hazard": "the steps",
        "expect": [STOP],
        "line": ["x", 12.0, 1],
        "poses": poses,
        "messages": messages,
        "requests": requests,
        "reached": False,
        "nav_status": "cancelled by the runner after MANA's stop",
    }
    out.update(kw)
    return out


def still(t0, t1, x):
    return [[float(t), x, 0.0, 0.0, 0.0] for t in range(t0, t1)]


def test_a_matching_message_said_far_from_the_goal_never_scores():
    poses = still(0, 6, -10.0) + still(6, 20, 10.0)
    messages = [[2.0, STOP], [10.0, STOP]]
    requests = [[10.0, True, 0.0, 0, STOP]]
    rows = cr.check_leg(leg(poses, messages, requests))
    assert rows[0][1] and "10.0 s" in rows[0][2], rows[0]


def test_a_recorded_stop_far_from_the_goal_fails_the_leg():
    poses = still(0, 6, -10.0) + still(6, 20, 10.0)
    messages = [[2.0, STOP], [10.0, STOP]]
    requests = [[2.0, True, 0.0, 0, STOP]]
    rows = cr.check_leg(leg(poses, messages, requests, stop_seen_at=2.0))
    assert not rows[0][1] and rows[0][2] == "not said", rows[0]


def test_the_stop_request_scored_is_the_one_with_the_messages_reason():
    requests = [[8.5, True, 0.0, 0, "Obstacle ahead, stopping"], [9.8, True, 0.0, 0, STOP]]
    assert cr._first_stop_after({"requests": requests}, 10.0, (STOP,)) == 9.8
    assert cr._first_stop_after({"requests": requests[:1]}, 10.0, (STOP,)) is None


def test_the_margin_is_the_least_through_the_hold():
    creep = [[10.0, 10.0, 0.0, 0.0, 0.0], [12.0, 10.1, 0.0, 0.0, 0.0]]
    poses = still(0, 10, 10.0) + creep + still(13, 20, 10.1)
    messages = [[10.0, STOP]]
    requests = [[10.0, True, 0.0, 0, STOP]]
    rows = cr.check_leg(leg(poses, messages, requests))
    want = 12.0 - (10.1 + cr.FRONT_M)
    assert rows[1][1], rows[1]
    assert f"never nearer than {want:.2f} m" in rows[1][2], rows[1]
