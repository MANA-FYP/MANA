"""Steering around something in the path: "Chair ahead, move left a little.", then "Way clear, go
ahead.". Pure Python, no ROS.

The user's ask: "if a chair is ahead it should say move left or right a little until that hazard
is clear and then go ahead", for a person driving and for a device that drives itself. The 3D
camera reports three corridors as wide as the device (its width and a margin each side,
mana_perception.structure.way): to the left, ahead and to the right, each the distance from the
device's front to the nearest thing in it (inf: nothing out to WAY_OPEN_M; NaN: not seen). Because
the side corridors are one device width over, an open one is a gap the device fits through: one
corridor narrower than the device is never open, so a gap too narrow is "blocked".

- Something in the corridor ahead nearer than STEER_M, and a side corridor open: tell the user to
  move a little to that side, and give the host the same side (DriveRequest.steer). Both open: the
  one with more room, and on a tie the right.
- Hysteresis, so the advice never flip-flops: the side told is kept for as long as it stays open
  (nothing nearer than KEEP_M in it), even when the other side has more room; any change (a new
  side, no side, the way clear) must come from `confirm` frames in a row. Something that appears
  on the side told, while the other side is open, changes the side once.
- The same side again only after repeat_s; "Way clear, go ahead." once, when the corridor ahead is
  clear again after a side was told.
- No side open: nothing from here. The core's obstacle stop and "Way ahead blocked, and to both
  sides." (messages.WayTeller) stay as they are.

This only advises: it never stops, never releases a stop and never raises a speed. The core node
caps the speed at Limits.slow while a side is told (in manual mode too: a person at full speed
met the obstacle stop before they had moved over, Gazebo), and the obstacle stop, its distances and
the monitor are unchanged.
"""

import math

from mana_core.decision import Priority
from mana_core.messages import NOTICE, WAY_OPEN_M, Message, MessageQueue

LEFT, RIGHT = 1, -1  # REP 103: left is positive, as DriveRequest.steer
# short (said at about 14 characters a second, and "Way clear, go ahead." waits for it), with
# what is ahead first ("Chair ahead, move left a little."): guidance studies
# found a bare "slight left" followed unreliably
MOVE = {LEFT: "move left a little.", RIGHT: "move right a little."}
GO_AHEAD = "Way clear, go ahead."
STEER_M = WAY_OPEN_M  # something in the corridor ahead nearer than this, from the front: steer
# two thresholds: a side opens with nothing in it out to WAY_OPEN_M, and the side told stays open
# until something is nearer than KEEP_M in it, so noise at the edge of reach does not flip it
KEEP_M = 2.0
FRESH_S = 1.0  # a hint older than this (no corridor report since) is no hint
# the 3D camera's own labels: a detector's name ("chair", "person") is said before them
GENERIC = frozenset({"obstacle", "wall", "overhang", "narrow opening"})
_CLEAR = None  # a frame's verdict: the way ahead is clear; 0 is blocked with no side open


def free(d, within: float = WAY_OPEN_M) -> bool:
    return d is None or d >= within  # NaN compares False: a side not seen is not open


def move_text(side: int, what: str = "") -> str:
    """ "Chair ahead, move left a little.", or without a name "Obstacle ahead, ..."."""
    return f"{(what or 'obstacle').capitalize()} ahead, {MOVE[side]}"


def _ours(text: str) -> bool:
    return text == GO_AHEAD or text.endswith(tuple(MOVE.values()))


class SteerGuide:
    """Which side to steer to, from the corridors of each 3D camera frame. side is the side told
    (LEFT, RIGHT) or 0 (the way clear, or no side open)."""

    def __init__(self, repeat_s: float = 7.0, confirm: int = 3):
        # repeat_s: above the queue's max_age_s (6 s), which drops the same notice again sooner
        self.repeat_s = repeat_s
        self.confirm = confirm
        self.side = 0
        self.at = -math.inf  # the last frame's time
        self._state = _CLEAR  # the confirmed verdict
        self._seen: tuple[int | None, int] = (_CLEAR, 0)  # a new verdict, and frames in a row
        self._told_at = -math.inf
        self._steering = False  # a side told since the way was last clear
        self._first_at = -math.inf  # when the first side of this way round was told

    def hint(self, now: float) -> int:
        """The side for the host now: 0 once the corridor reports have stopped coming."""
        return self.side if 0.0 <= now - self.at <= FRESH_S else 0

    def _verdict(self, left, ahead, right) -> int | None:
        if not ahead < STEER_M:
            return _CLEAR
        if self.side and free({LEFT: left, RIGHT: right}[self.side], KEEP_M):
            return self.side  # keep the side told while it stays open
        open_ = {LEFT: free(left), RIGHT: free(right)}
        sides = [s for s in (RIGHT, LEFT) if open_[s]]
        if len(sides) < 2:
            return sides[0] if sides else 0
        room = {
            LEFT: math.inf if left is None else left,
            RIGHT: math.inf if right is None else right,
        }
        return LEFT if room[LEFT] > room[RIGHT] else RIGHT

    def on_frame(
        self,
        left_m,
        ahead_m,
        right_m,
        now: float,
        queue: MessageQueue | None = None,
        what: str = "",
    ) -> Message | None:
        """What to say for this frame, if anything. left_m, ahead_m, right_m are from the device's
        front (None or inf: nothing there; NaN: not seen). A frame whose way ahead is not seen
        changes nothing. queue: lines of this guide still waiting there that are no longer true are
        dropped once the verdict changes. what: the name of what is ahead, if a sensor gave one."""
        if ahead_m is not None and math.isnan(ahead_m):
            return None
        self.at = now
        verdict = self._verdict(left_m, math.inf if ahead_m is None else ahead_m, right_m)
        if verdict == self._state:
            self._seen = (verdict, 0)
            if self.side and now - self._told_at >= self.repeat_s:
                return self._tell(move_text(self.side, what), now)
            return None
        n = self._seen[1] + 1 if self._seen[0] == verdict else 1
        self._seen = (verdict, n)
        if n < self.confirm:
            return None
        self._state, self.side = verdict, verdict or 0
        text = None
        if verdict:
            if not self._steering:
                self._first_at = now  # the first side of this way round
            text, self._steering = move_text(verdict, what), True
        elif verdict is _CLEAR and self._steering:
            text, self._steering = GO_AHEAD, False
        if queue is not None:
            dropped = [m for m in queue.waiting if m.kind == NOTICE and _ours(m.text)]
            queue.waiting = [m for m in queue.waiting if m not in dropped or m.text == text]
            if text == GO_AHEAD and any(m.stamp == self._first_at for m in dropped):
                text = None  # the side was never said: nothing to go ahead from
        return self._tell(text, now) if text else None

    def _tell(self, text: str, now: float) -> Message:
        self._told_at = now
        return Message(text, Priority.WARNING, True, now, NOTICE)
