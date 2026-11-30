"""The logic of the hardware-in-the-loop bridge (docs/hil-plan.md, stage 1), without ROS.

hil_bridge.py wires these to topics. Times are seconds on one monotonic clock, the PC's.

- Freshness and the heartbeat: a beat goes out only while the host's commands are fresh.
- Sequence numbers: each command carries one in linear.z, the board echoes it back unchanged.
- Round trip: send time to echo time, per stream. An echo whose number is not above the last
  accepted one is stale (a replayed or reordered command) and is not used.
- Echo hold: the simulated chair follows the echo, and gets zero when the echoes stop.
"""

import json
from dataclasses import dataclass

STREAMS = ("wheels", "tracks")


def is_fresh(last_at: float | None, now: float, timeout_s: float) -> bool:
    """True when something arrived at last_at and it is no older than timeout_s."""
    return last_at is not None and 0.0 <= now - last_at <= timeout_s


class Heartbeat:
    """A counter that goes up by one per beat, and only while the host's commands are fresh."""

    def __init__(self, timeout_s: float):
        self.timeout_s = timeout_s
        self.count = 0

    def next_beat(self, now: float, last_command_at: float | None) -> int | None:
        if not is_fresh(last_command_at, now, self.timeout_s):
            return None
        self.count += 1
        return self.count


@dataclass(frozen=True)
class Echo:
    stream: str
    seq: int
    status: str  # "ok", "stale" (not above the last accepted number) or "unknown" (never sent)
    rtt_s: float | None = None


class RoundTrip:
    """Matches echoes to the commands that were sent, by stream and sequence number."""

    def __init__(self, keep_s: float = 5.0):
        self.keep_s = keep_s
        self.sent: dict[str, dict[int, float]] = {s: {} for s in STREAMS}
        self.last_seq = dict.fromkeys(STREAMS, 0)
        self.counter = dict.fromkeys(STREAMS, 0)

    def stamp(self, stream: str, now: float) -> int:
        """The next sequence number of a stream, noting when it was sent."""
        self.counter[stream] += 1
        seq = self.counter[stream]
        pending = self.sent[stream]
        pending[seq] = now
        for old in [k for k, t in pending.items() if now - t > self.keep_s]:
            del pending[old]
        return seq

    def old(self, stream: str, back: int) -> int | None:
        """The number that was sent `back` commands ago, to replay it. None if too far back."""
        seq = self.counter[stream] - back
        return seq if seq in self.sent[stream] else None

    def echo(self, stream: str, seq: int, now: float) -> Echo:
        if seq <= self.last_seq[stream]:
            return Echo(stream, seq, "stale")
        sent_at = self.sent[stream].get(seq)
        if sent_at is None:
            return Echo(stream, seq, "unknown")
        self.last_seq[stream] = seq
        return Echo(stream, seq, "ok", now - sent_at)


class EchoHold:
    """The speed to give the simulated chair: the last accepted echo, zero once echoes stop."""

    def __init__(self, timeout_s: float):
        self.timeout_s = timeout_s
        self.value = (0.0, 0.0)
        self.at: float | None = None

    def update(self, linear: float, angular: float, now: float) -> None:
        self.value, self.at = (linear, angular), now

    def speed(self, now: float) -> tuple[float, float]:
        return self.value if is_fresh(self.at, now, self.timeout_s) else (0.0, 0.0)


def log_line(ev: str, t: float, **fields) -> str:
    """One JSON line of the bridge log. tools/hil_link.py and hil_faults.py read these.

    ev: "cmd" (stream, seq: sent to the board), "echo" (stream, seq, rtt_s: matched), "stale"
    (stream, seq: an echo that was not used), "hb" (n), "status" (v), "fault" (name: marks an
    injected fault, so that a trip after it is not a false trip), "replay" (stream, seq).
    """
    return json.dumps({"ev": ev, "t": round(t, 6), **fields}, separators=(",", ":"))
