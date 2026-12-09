"""The device's mobility state, read from the decision core each tick, and its transitions checked.

The decision core is a behaviour tree: each tick its highest branch that holds decides. A host's
low-level control (motors, the track lift) and its supervisor want the same decision as a named
state with known transitions: where the device is in crossing a flight of stairs, whether it is
recovering from a stop. `Supervisor` gives that state and records every change; a change that is
not in `ALLOWED` is flagged, so a test can show that the core never makes one (for example, never
back onto wheels on a flight, never down a flight without the stop and the question first).

It decides nothing itself: the state is read from the core's own decision, branch and motion.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from mana_core.decision import ASK_DOWN, UNSURE, DecisionCore, Mode


class State(Enum):
    IDLE = "idle"  # no ground sensor has reported yet: waiting, slowly
    FLOOR = "floor navigation"
    OBSTACLE = "obstacle avoidance"  # slowing for something in the way, or someone near
    APPROACH = "stair approach"  # a step or stairs ahead, not yet on tracks, or the question
    FLOOR_TO_STAIR = "floor-to-stair transition"  # tracks coming down, until on the flight
    ASCENT = "stair ascent"
    DESCENT = "stair descent"
    STAIR_TO_FLOOR = "stair-to-floor transition"  # off a flight, level, on tracks till level_hold_s
    STOP = "emergency stop"  # stopped for a hazard or by the user
    RECOVERY = "recovery"  # the first recovery_s after a stop is released


HISTORY = 256  # changes kept: the recent ones; the count of illegal ones is kept for good
ON_FLOOR = {State.IDLE, State.FLOOR, State.OBSTACLE, State.APPROACH}
ON_STAIRS = {State.ASCENT, State.DESCENT}
EVERY = set(State)
# from each state, the states that may follow. A stop may come from anywhere and is left through
# recovery (or the question at the top of a flight). Back on the floor only through the
# stair-to-floor transition; onto a flight only through the floor-to-stair transition (or from a
# landing); down a flight never from the floor directly: the question comes first.
ALLOWED = {
    State.IDLE: ON_FLOOR | {State.FLOOR_TO_STAIR, State.STOP},
    State.FLOOR: ON_FLOOR | {State.FLOOR_TO_STAIR, State.STOP},
    State.OBSTACLE: ON_FLOOR | {State.FLOOR_TO_STAIR, State.STOP},
    # the yes while already on tracks: no switch to wait for, so straight onto the flight
    State.APPROACH: ON_FLOOR | {State.FLOOR_TO_STAIR, State.DESCENT, State.STOP},
    # tracks down but no flight met: back onto wheels is still safe (a curb or stairs not taken)
    State.FLOOR_TO_STAIR: ON_FLOOR | ON_STAIRS | {State.FLOOR_TO_STAIR, State.STOP},
    State.ASCENT: {State.ASCENT, State.STAIR_TO_FLOOR, State.STOP},
    State.DESCENT: {State.DESCENT, State.STAIR_TO_FLOOR, State.STOP},
    State.STAIR_TO_FLOOR: ON_FLOOR | ON_STAIRS | {State.STAIR_TO_FLOOR, State.STOP},
    State.STOP: {State.STOP, State.RECOVERY, State.APPROACH},
    State.RECOVERY: EVERY,  # it resumes whatever was interrupted, on the floor or on a flight
}


def fired(core: DecisionCore) -> str:
    """The name of the core's branch that decided the last tick ("" before any)."""
    for child in core.tree.children:
        if child.status.name == "SUCCESS":
            return child.name
    return ""


def _pitch(core: DecisionCore) -> float:
    m = core.motion
    return m.pitch_rad if m is not None else math.nan


def read(core: DecisionCore) -> State:
    """The state the core's last decision puts the device in, without recovery (Supervisor)."""
    d, rule = core.decision, fired(core)
    if d.stop and d.reason != ASK_DOWN:  # any stop but the question, whatever branch added it
        return State.STOP
    if d.reason == ASK_DOWN:
        return State.APPROACH
    if d.mode == Mode.TRACKS:
        if core._switching():
            return State.FLOOR_TO_STAIR
        if rule == "going down" or d.reason == "Going down the stairs on tracks":
            return State.DESCENT
        if (
            not abs(_pitch(core)) <= core.limits.level_rad
        ):  # tilted, or the tilt unknown: on a flight
            return State.ASCENT
        return State.STAIR_TO_FLOOR
    if rule == "waiting" or not core.decision.reason:
        return State.IDLE
    if rule in ("someone near",) or d.reason.startswith("Obstacle ahead"):
        return State.OBSTACLE
    if d.reason.startswith(("Possible step ahead", "Stairs down ahead", "Drop ahead", UNSURE)):
        return State.APPROACH
    return State.FLOOR


@dataclass
class Change:
    at_s: float
    before: State
    after: State
    reason: str

    @property
    def allowed(self) -> bool:
        return self.after in ALLOWED[self.before]


@dataclass
class Supervisor:
    """Call update(core) after each core.tick(now): the state now, the recent changes kept, and
    those not in ALLOWED in `illegal` (`illegal_count` counts them all)."""

    recovery_s: float = 1.0
    state: State = State.IDLE
    changes: deque[Change] = field(default_factory=lambda: deque(maxlen=HISTORY))
    illegal: deque[Change] = field(default_factory=lambda: deque(maxlen=HISTORY))
    illegal_count: int = 0
    _stop_ended: float = -math.inf
    _on_flight: bool = False  # tilted on a flight since the tracks came down
    _tilted: bool = False  # tilted (or the tilt unknown) since the tracks came down
    _descending: bool = False  # going down this flight, through any stop and recovery on it

    def update(self, core: DecisionCore) -> State:
        now, new = core.now, read(core)
        if core.decision.mode != Mode.TRACKS:
            self._tilted = False
        elif not abs(_pitch(core)) <= core.limits.level_rad:
            self._tilted = True
        if self.state == State.DESCENT:
            self._descending = True
        if core.decision.mode != Mode.TRACKS:
            self._descending = False
        if self._descending and new == State.ASCENT:
            # a flight does not turn round: a slow-down on the way down (e.g. a motor overload)
            # replaces the "going down" words, and read() alone would call it a climb. Also after
            # a stop on the flight and its recovery: the state before is then RECOVERY, and the
            # climb was not caught (the host's track control told it climbs going down)
            new = State.DESCENT
        if new == State.DESCENT and not self._tilted:
            # the yes was given on tracks and the chair is still level at the top edge: not on the
            # flight yet, so wheels or the question again are still safe (Gazebo, 1 Dec)
            new = State.APPROACH
        if core.decision.mode != Mode.TRACKS:
            self._on_flight = False
        elif new in ON_STAIRS:
            self._on_flight = True
        elif new == State.STAIR_TO_FLOOR and not self._on_flight:
            new = State.FLOOR_TO_STAIR  # level on tracks before the flight: not off one yet
        if new == State.DESCENT:
            self._descending = True
        elif new in ON_FLOOR or new in (State.ASCENT, State.STAIR_TO_FLOOR, State.FLOOR_TO_STAIR):
            self._descending = False  # off this flight, or on another way: no longer going down
        if self.state == State.STOP and new not in (State.STOP, State.APPROACH):
            self._stop_ended = now
        if new != State.STOP and 0.0 <= now - self._stop_ended < self.recovery_s:
            new = State.RECOVERY
        if new != self.state:
            change = Change(now, self.state, new, core.decision.reason)
            self.changes.append(change)
            if not change.allowed:
                self.illegal.append(change)
                self.illegal_count += 1
            self.state = new
        return new
