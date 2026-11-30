"""The HIL bridge's logic (src/mana_sim/mana_sim/hil_logic.py): no ROS needed."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_sim"))
from mana_sim.hil_logic import EchoHold, Heartbeat, RoundTrip, is_fresh, log_line  # noqa: E402


def test_fresh_means_seen_and_not_older_than_the_timeout():
    assert not is_fresh(None, 10.0, 0.2)
    assert is_fresh(9.9, 10.0, 0.2)
    assert is_fresh(9.8, 10.0, 0.2)
    assert not is_fresh(9.7, 10.0, 0.2)
    assert not is_fresh(10.5, 10.0, 0.2)  # from the future: a clock fault, not fresh


def test_the_heartbeat_counts_only_while_commands_are_fresh():
    hb = Heartbeat(0.2)
    assert hb.next_beat(1.0, None) is None
    assert [hb.next_beat(1.0 + 0.05 * i, 1.0) for i in range(3)] == [1, 2, 3]
    assert hb.next_beat(1.5, 1.0) is None  # commands stopped
    assert hb.next_beat(2.0, 2.0) == 4  # back: the counter goes on, never repeats


def test_the_round_trip_is_the_echo_time_minus_the_send_time():
    rt = RoundTrip()
    seq = rt.stamp("wheels", 10.0)
    e = rt.echo("wheels", seq, 10.012)
    assert e.status == "ok"
    assert e.rtt_s == pytest.approx(0.012)


def test_streams_have_their_own_numbers():
    rt = RoundTrip()
    assert rt.stamp("wheels", 0.0) == rt.stamp("tracks", 0.0) == 1
    assert rt.echo("tracks", 1, 0.01).status == "ok"
    assert rt.echo("wheels", 1, 0.01).status == "ok"


def test_an_echo_that_is_not_above_the_last_one_is_stale():
    rt = RoundTrip()
    seqs = [rt.stamp("wheels", 0.05 * i) for i in range(5)]
    assert rt.echo("wheels", seqs[3], 0.3).status == "ok"
    assert rt.echo("wheels", seqs[1], 0.31).status == "stale"  # reordered or replayed
    assert rt.echo("wheels", seqs[3], 0.32).status == "stale"  # the same one twice
    assert rt.echo("wheels", seqs[4], 0.33).status == "ok"


def test_an_echo_of_a_number_never_sent_is_unknown():
    rt = RoundTrip()
    rt.stamp("wheels", 0.0)
    assert rt.echo("wheels", 99, 0.1).status == "unknown"


def test_old_numbers_are_forgotten_and_cannot_be_replayed_from_the_book():
    rt = RoundTrip(keep_s=1.0)
    for i in range(100):
        rt.stamp("wheels", 0.05 * i)
    assert rt.old("wheels", 5) == 95
    assert rt.old("wheels", 99) is None  # sent 4.95 s ago, past keep_s


def test_the_simulated_chair_gets_zero_once_the_echoes_stop():
    hold = EchoHold(0.3)
    assert hold.speed(0.0) == (0.0, 0.0)  # nothing yet
    hold.update(0.36, 0.1, 1.0)
    assert hold.speed(1.2) == (0.36, 0.1)
    assert hold.speed(1.4) == (0.0, 0.0)  # link cut or board off: not the last command


def test_the_log_line_is_json_with_event_and_time():
    d = json.loads(log_line("echo", 12.3456789, stream="wheels", seq=7, rtt_s=0.01))
    assert d == {"ev": "echo", "t": 12.345679, "stream": "wheels", "seq": 7, "rtt_s": 0.01}
