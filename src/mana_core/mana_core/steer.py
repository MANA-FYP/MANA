"""Steering around something in the path: "Chair ahead, move left a little.", then "Way clear, go
ahead.". Pure Python, no ROS.

The user's ask: "if a chair is ahead it should say move left or right a little until that hazard
is clear and then go ahead", for a person driving and for a device that drives itself. The 3D
camera reports three corridors as wide as the device (its width and a margin each side,
mana_perception.structure.way): to the left, ahead and to the right, each the distance from the
device's front to the nearest thing in it (inf: nothing out to WAY_OPEN_M; NaN: not seen). Because
the side corridors are one device width over, an open one is a gap the device fits through: one
corridor narrower than the device is never open, so a gap too narrow is "blocked". The 3D camera
also reports the move to each side that frees a corridor as wide as the device along the whole
way it looks (structure.lanes: WayReport.left_shift_m, right_shift_m; 0 when none up to one
corridor does), so a gap that needs less than a full corridor of move is open too.

- Something in the corridor ahead nearer than STEER_M, and a side open: tell the user to move a
  little to that side, and give the host the same side (DriveRequest.steer) and how far over
  (DriveRequest.steer_m). Both open: the one with the smaller move, then the one with more room,
  and on a tie the right.
- Hysteresis, so the advice never flip-flops: the side told is kept for as long as it stays open
  (nothing nearer than KEEP_M in it, or a move to it still found), even when the other side has
  more room; any change (a new side, no side, the way clear) must come from `confirm` frames in a
  row. Something that appears on the side told, while the other side is open, changes the side
  once.
- The same side again after repeat_s, or sooner (at least half_s after it was last said) once
  what is ahead has come to half the distance it was at then: "Chair still ahead, move left a
  little." (route guidance repeats an instruction as the turn comes nearer). "Way clear, go
  ahead." once, when the corridor ahead is clear again after a side was told.
- No side open: nothing from here. The core's obstacle stop and "Way ahead blocked, and to both
  sides." (messages.WayTeller) stay as they are.

This only advises: it never stops, never releases a stop and never raises a speed. The core node
caps the speed at Limits.slow while a side is told (in manual mode too: a person at full speed
met the obstacle stop before they had moved over, Gazebo), and the obstacle stop, its distances and
the monitor are unchanged.

Who acts on the side: a person, and a host that steers itself from DriveRequest.steer and steer_m
(the simulated chair with steer:=true, mana_sim.steer_drive). The Nav2 autopilot
(mana_sim autopilot.launch.py) does not read them: its planner goes round what its costmaps hold,
on the side it finds cheaper, which need not be the side said. The low things on the floor the 3D
camera finds are in those costmaps too (depth_node floor_cloud, mana_sim config/nav2.yaml
floor_layer), so it plans round them as round what its lidar sees; the obstacle stop is unchanged.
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
# two sides that differ by no more than this (the move to each, or the room in each) are a tie,
# told as PREFERRED: with a person standing dead ahead on the campus plaza, the same place gave
# "move right a little" in one take and "move left a little" in the next, the side picked by a
# centimetre of noise (Gazebo, game takes a_r2, b_r2, a_r5, 5 Dec)
TIE_M = 0.15
PREFERRED = RIGHT
FRESH_S = 1.0  # a hint older than this (no corridor report since) is no hint
# the 3D camera's own labels: a detector's name ("chair", "person") is said before them
GENERIC = frozenset({"obstacle", "wall", "overhang", "narrow opening"})
# the 3D camera's label for a low thing across the whole path with no move round it (a cable, a
# hose: mana_perception.floor_hazard.ACROSS): no side, so said in place of "Way ahead blocked, ..."
ACROSS = "something low across the path"
# the 3D camera's label for a low thing on the floor (mana_perception.floor_hazard.LABEL)
ON_FLOOR = "something on the floor"
ACROSS_TEXT = "Something low across the path, no way round. Stop."
_CLEAR = None  # a frame's verdict: the way ahead is clear; 0 is blocked with no side open


def free(d, within: float = WAY_OPEN_M) -> bool:
    return d is None or d >= within  # NaN compares False: a side not seen is not open


def close_side(left, right, shifts, distance_m: float, bearing_rad: float):
    """The all-round view's nearest thing (Source.SURROUND, from the front, bearing positive to the
    left) closes the side it is on: that corridor reads it, and no move to that side is offered.
    The front 3D camera saw past a bottle 0.9 m ahead and 0.2 m left of the line ahead, said
    "move left a little" while the robot's own front-low camera had it, and the robot turned
    into it and back for 220 s (Gazebo, mws2, 5 Dec). Nothing within STEER_M, or no bearing:
    nothing changes. Returns (left, right, shifts)."""
    if not (distance_m < STEER_M) or not math.isfinite(bearing_rad) or bearing_rad == 0.0:
        return left, right, shifts

    def nearer(x):
        return distance_m if x is None or math.isnan(x) or x > distance_m else x

    if bearing_rad > 0:
        return nearer(left), right, (0.0, shifts[1])
    return left, nearer(right), (shifts[0], 0.0)


def move_text(side: int, what: str = "", still: bool = False) -> str:
    """ "Chair ahead, move left a little.", or without a name "Obstacle ahead, ...", or the repeat
    "Chair still ahead, ..."."""
    where = "still ahead" if still else "ahead"
    return f"{(what or 'obstacle').capitalize()} {where}, {MOVE[side]}"


def _move(m) -> float:
    """A move from a WayReport: 0 for none (0, None or NaN)."""
    return m if m is not None and m > 0.0 else 0.0


def _ours(text: str) -> bool:
    return text == GO_AHEAD or text.endswith(tuple(MOVE.values()))


class SteerGuide:
    """Which side to steer to, from the corridors of each 3D camera frame. side is the side told
    (LEFT, RIGHT) or 0 (the way clear, or no side open); shift how far over to it, in metres, from
    the latest frame (0: not known)."""

    def __init__(
        self,
        repeat_s: float = 7.0,
        confirm: int = 3,
        half_s: float = 3.0,
        quiet_under_stop: bool = False,
    ):
        # quiet_under_stop: on_frame's stopped is heeded (the megabot's params,
        # steer_quiet_under_stop); off, the guide speaks as it always has
        # repeat_s: above the queue's max_age_s (6 s), which drops the same notice again sooner;
        # the "still ahead" line is another text, and half_s keeps it from crowding the first
        self.repeat_s = repeat_s
        self.half_s = half_s
        self.confirm = confirm
        # "Way clear, go ahead." waits while a stop holds. Stopped at a doorway it was not lined
        # up with, the robot heard "move right a little" and "Way clear, go ahead." take turns
        # every few seconds for five minutes (Gazebo, mws2, 4 Dec): under the stop the clear way
        # is not said, and the same side again is a repeat (repeat_s), not a new line
        self.quiet_under_stop = quiet_under_stop
        self._reset()

    def _reset(self) -> None:
        self._go_held = False
        self._held_side = 0  # the side told before a clear way that was not said
        self._last_side = 0
        self.side = 0
        self.shift = 0.0
        self.at = -math.inf  # the last frame's time
        self._state = _CLEAR  # the confirmed verdict
        self._seen: tuple[int | None, int] = (_CLEAR, 0)  # a new verdict, and frames in a row
        self._told_at = -math.inf
        self._told_ahead = math.inf  # how far ahead it was when the side was last said
        self._steering = False  # a side told since the way was last clear
        self._first_at = -math.inf  # when the first side of this way round was told

    def hint(self, now: float) -> int:
        """The side for the host now: 0 once the corridor reports have stopped coming."""
        return self.side if 0.0 <= now - self.at <= FRESH_S else 0

    def pending(self, now: float) -> bool:
        """A side seen in a frame or two, not yet told, from fresh frames: the core holds back the
        slow-down line meanwhile, so that the side is said first (Gazebo, 1 Dec)."""
        return bool(self._seen[0]) and self._seen[1] > 0 and 0.0 <= now - self.at <= FRESH_S

    def _verdict(self, left, ahead, right, shifts=(0.0, 0.0)) -> int | None:
        if not ahead < STEER_M:
            return _CLEAR
        moves = {LEFT: _move(shifts[0]), RIGHT: _move(shifts[1])}
        d = {LEFT: left, RIGHT: right}
        if self.side and (free(d[self.side], KEEP_M) or moves[self.side]):
            return self.side  # keep the side told while it stays open
        sides = [s for s in (RIGHT, LEFT) if free(d[s]) or moves[s]]
        if len(sides) < 2:
            return sides[0] if sides else 0
        if moves[LEFT] and moves[RIGHT] and abs(moves[LEFT] - moves[RIGHT]) > TIE_M:
            return LEFT if moves[LEFT] < moves[RIGHT] else RIGHT  # the smaller move
        room = {s: math.inf if d[s] is None or math.isnan(d[s]) else d[s] for s in (LEFT, RIGHT)}
        if room[LEFT] == room[RIGHT] or abs(room[LEFT] - room[RIGHT]) <= TIE_M:
            return PREFERRED  # nothing to choose between them: the same side every time
        return LEFT if room[LEFT] > room[RIGHT] else RIGHT

    def on_frame(
        self,
        left_m,
        ahead_m,
        right_m,
        now: float,
        queue: MessageQueue | None = None,
        what: str = "",
        shifts: tuple = (0.0, 0.0),
        stopped: bool = False,
    ) -> Message | None:
        """What to say for this frame, if anything. left_m, ahead_m, right_m are from the device's
        front (None or inf: nothing there; NaN: not seen). A frame whose way ahead is not seen
        changes nothing. queue: lines of this guide still waiting there that are no longer true are
        dropped once the verdict changes. what: the name of what is ahead, if a sensor gave one.
        shifts: the moves to the left and to the right that get round it (0: none found).
        stopped: the core holds a stop. "Way clear, go ahead." is never said then (it was said under
        an obstacle stop with a person lying in front of the robot, Gazebo, 4 Dec): it waits until
        the stop is let go, and is said then if the way is still clear. Only with
        quiet_under_stop."""
        if now < self.at:
            # the clock went back (a world reset, a bag played again): start again, as the
            # MessageQueue does, or the side told before stays told until the new clock passes
            # the old one (#496)
            self._reset()
        stopped = stopped and self.quiet_under_stop
        if self._state is not _CLEAR:
            self._go_held = False
        if self._go_held and self._state is _CLEAR and now - self._told_at >= self.repeat_s:
            self._held_side = 0  # the side told is long past: told afresh if it comes back
        if ahead_m is not None and math.isnan(ahead_m):
            return None
        self.at = now
        ahead = math.inf if ahead_m is None else ahead_m
        verdict = self._verdict(left_m, ahead, right_m, shifts)
        if self._go_held and not stopped and verdict is _CLEAR and self._state is _CLEAR:
            # the go ahead owed from under the stop, on a frame that itself reads the way clear
            # (said before the frame was read, it went out on one that read something 0.2 m
            # ahead: komail0's review of #371)
            self._go_held, self._steering, self._held_side = False, False, 0
            self._seen = (verdict, 0)
            return self._tell(GO_AHEAD, now)
        if verdict == self._state:
            self._seen = (verdict, 0)
            if self.side:
                self.shift = _move(shifts[0 if self.side == LEFT else 1])
                if now - self._told_at >= self.repeat_s:
                    return self._tell(move_text(self.side, what), now, ahead)
                if ahead <= self._told_ahead / 2.0 and now - self._told_at >= self.half_s:
                    return self._tell(move_text(self.side, what, still=True), now, ahead)
            return None
        n = self._seen[1] + 1 if self._seen[0] == verdict else 1
        self._seen = (verdict, n)
        if n < self.confirm:
            return None
        again = verdict and verdict == self._held_side and now - self._told_at < self.repeat_s
        self._held_side = 0
        self._state, self.side, self._seen = verdict, verdict or 0, (verdict, 0)
        self.shift = _move(shifts[0 if self.side == LEFT else 1]) if self.side else 0.0
        text = None
        if again:
            pass  # the side told before the way read clear under the stop: not said again yet
        elif verdict:
            if not self._steering:
                self._first_at = now  # the first side of this way round
            text, self._steering = move_text(verdict, what), True
        elif verdict is _CLEAR and self._steering:
            text, self._steering = GO_AHEAD, False
            if stopped:
                text, self._go_held, self._held_side = None, True, self._last_side
                self._steering = True  # still going round: the go ahead is owed
        if queue is not None:
            dropped = [m for m in queue.waiting if m.kind == NOTICE and _ours(m.text)]
            queue.waiting = [m for m in queue.waiting if m not in dropped or m.text == text]
            if text == GO_AHEAD and not self._side_heard(queue):
                text = None  # no side of this way round was said: nothing to go ahead from
        return self._tell(text, now, ahead) if text else None

    def _side_heard(self, queue: MessageQueue) -> bool:
        """The last of this guide's lines that went out is a side, said on this way round. Only
        the first line's being dropped was checked: a side that changed while its line waited
        behind "Narrow passage, slowing down" dropped the first, then the second, and "Way clear,
        go ahead." followed with no side ever said (game, campus5, cross_r3, 5 Dec)."""
        ours = [(at, text) for text, at in queue.said_at.items() if _ours(text)]
        if not ours:
            return False
        at, text = max(ours)
        return text != GO_AHEAD and at >= self._first_at

    def _tell(self, text: str, now: float, ahead: float = math.inf) -> Message:
        self._told_at, self._told_ahead = now, ahead
        if self.side:
            self._last_side = self.side
        return Message(text, Priority.WARNING, True, now, NOTICE)
