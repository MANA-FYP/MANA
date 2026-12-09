"""What the user hears: one message at a time, the most urgent first, and step directions.

The decision core makes a message every time its reason changes. Said as they come, an old
"Level ground" could be spoken before a new "Drop ahead, stopping", and two warnings could talk over
each other. The queue fixes that: it lets one message out at a time, urgent ones first, and it drops
what is no longer true. `direction` adds a short sentence about what is ahead, for a host with no
chair to drive, such as a smart cane or glasses. Pure Python, no ROS.

Contract with the host that says the messages: an URGENT message means "interrupt what you are
saying and say this now" (the dashboard does it with speechSynthesis.cancel()). A message that is
not URGENT is said after the one before it has finished.
"""

import math
from dataclasses import dataclass

from mana_core.decision import (
    CLOSE_BESIDE,
    PASSING,
    STEPS,
    STILL_LABELS,
    DecisionCore,
    Ground,
    Priority,
    Source,
)

DECISION = "decision"
DIRECTION = "direction"
NOTICE = "notice"  # a host's own line (a siren heard, a door's sign): not a decision


@dataclass(frozen=True)
class Message:
    text: str
    priority: Priority
    speak: bool  # also say it aloud, not only show it
    stamp: float  # seconds, when it was made
    kind: str = DECISION  # DECISION, DIRECTION or NOTICE


class MessageQueue:
    """Lets one message out at a time.

    - The most urgent message goes first. The same priority goes decision first, then oldest first:
      what the core has just decided is newer than a direction that was pushed every tick.
    - Only the latest decision is true. When a decision is pushed, the decisions and the directions
      that are still waiting are dropped; an URGENT message (a stop) stays and is still said. A
      NOTICE (a host's own line, such as a siren heard or a door's sign) is not a decision: it is
      not dropped by one, and it drops nothing when it is pushed.
    - A new message waits until the one before it has been said (its length at chars_per_s, and at
      least gap_s). An URGENT message does not wait for a less urgent one: it goes at once and
      replaces every waiting message that is less urgent but a NOTICE, which is said after it. It
      does wait for an URGENT one, so a stop never cuts off another stop.
    - A message older than max_age_s is dropped, because it may no longer be true. An URGENT one is
      never dropped for its age: a stop is always answered.
    - A message is not said twice in a row. A decision is a repeat when it is the same text as the
      decision pushed before it (within max_age_s), or as the one said last. A direction is a repeat
      until it has changed or `direction_gone` says that nothing is ahead any more. An URGENT
      decision is always said again, so a second STOP is answered. An URGENT direction is dropped
      when an URGENT message went out less than max_age_s ago: the user has been told to stop.
    - If the clock goes back (a simulation or a bag was reset) the queue starts again.
    """

    def __init__(self, gap_s: float = 1.5, max_age_s: float = 6.0, chars_per_s: float = 14.0):
        if gap_s >= max_age_s:
            raise ValueError(
                "gap_s must be shorter than max_age_s, or every queued message expires"
            )
        self.gap_s = gap_s
        self.max_age_s = max_age_s
        self.chars_per_s = chars_per_s
        self.waiting: list[Message] = []
        self._reset()

    def _reset(self) -> None:
        self.waiting.clear()
        self._now = -math.inf  # the latest time the queue has seen
        self._free_at = -math.inf  # when the message that went out last has been said
        self._pushed: dict[str, tuple[str, float]] = {}  # kind -> the last text pushed, and when
        self._said: dict[str, tuple[str, float]] = {}  # kind -> the last text said, and when
        self._last_urgent_at = -math.inf  # when an URGENT message went out last
        self._last_priority = Priority.INFO  # of the message that went out last
        self._last_text = ""  # and its text
        self.said_at: dict[str, float] = {}  # text -> when it last went out

    def _clock(self, now: float) -> None:
        if now < self._now:
            self._reset()
        self._now = now

    def direction_gone(self) -> None:
        """Nothing is ahead any more: the same direction may be said again if it comes back."""
        self._pushed.pop(DIRECTION, None)
        self._said.pop(DIRECTION, None)

    def cut_short(self, texts, now: float) -> None:
        """The line being said now is one of texts, and a line waiting says it too, with more:
        let what waits out at once. It is not URGENT, so the host still says it after that line
        (it does not cut it off), but it can no longer be held back here and then dropped as no
        longer true: a steer line held behind "Obstacle ahead, slowing down" was dropped once the
        device had moved over, so the user never heard which side (Gazebo, 1 Dec)."""
        self._clock(now)
        if self._last_text in texts:
            self._free_at = min(self._free_at, now)

    def push(self, message: Message, now: float) -> None:
        self._clock(now)
        # the same text already waiting: keep whichever ranks higher, as release() ranks them
        # (priority, then a decision before a direction), so a stop is never lost behind a copy
        rank = (message.priority, message.kind == DECISION)
        same = [w for w in self.waiting if w.text == message.text]
        if any((w.priority, w.kind == DECISION) >= rank for w in same):
            return
        self.waiting = [w for w in self.waiting if w not in same]
        if self._repeats(message):
            return
        if message.kind == DECISION:
            # the newest decision is the only true one; a stop that is waiting is still answered
            stale = [
                w
                for w in self.waiting
                if w.priority < Priority.URGENT and w.kind in (DECISION, DIRECTION)
            ]
            dropped = stale
            self.waiting = [w for w in self.waiting if w not in stale]
            if any(w.kind == DIRECTION for w in dropped):
                self.direction_gone()  # what was dropped may come back at the next tick
        self._pushed[message.kind] = (message.text, message.stamp)
        self.waiting.append(message)

    def _repeats(self, message: Message) -> bool:
        if (
            message.kind == DIRECTION
            and message.priority == Priority.URGENT
            and message.stamp - self._last_urgent_at <= self.max_age_s
        ):
            return True  # a stop has just been said
        if message.kind == DECISION and message.priority == Priority.URGENT:
            return False  # a stop is answered every time
        last = self._pushed.get(message.kind)
        if last is None or last[0] != message.text:
            return False
        if message.kind == DIRECTION:
            return True  # said again only after the direction has changed or gone
        return message.stamp - last[1] <= self.max_age_s

    def _expire(self, now: float) -> None:
        kept = [
            m
            for m in self.waiting
            if m.priority == Priority.URGENT or now - m.stamp <= self.max_age_s
        ]
        if any(m.kind == DIRECTION for m in self.waiting) and not any(
            m.kind == DIRECTION for m in kept
        ):
            self.direction_gone()  # a direction that never got said may be pushed again
        self.waiting = kept

    def release(self, now: float) -> Message | None:
        """The message to say now, or None. Call it once per tick."""
        self._clock(now)
        self._expire(now)
        while self.waiting:
            best = max(self.waiting, key=lambda m: (m.priority, m.kind == DECISION, -m.stamp))
            if now < self._free_at and not (
                best.priority == Priority.URGENT and self._last_priority < Priority.URGENT
            ):
                return None
            self.waiting.remove(best)
            said = self._said.get(best.kind)
            if (
                best.kind == DECISION
                and best.priority < Priority.URGENT
                and said is not None
                and said[0] == best.text
                and now - said[1] <= self.max_age_s
            ):
                continue  # the same decision has just been said: nothing changed for the user
            if best.priority == Priority.URGENT:
                # less urgent ones are replaced; a waiting urgent direction would repeat the stop.
                # A notice is kept, said after the stop: a door's PUSH or PULL read as the user
                # comes up to the door is needed just when the stop at that door comes (review)
                self.waiting = [
                    m
                    for m in self.waiting
                    if (m.priority >= Priority.URGENT and m.kind != DIRECTION) or m.kind == NOTICE
                ]
            spoken_s = len(best.text) / self.chars_per_s if best.speak else 0.0
            self._free_at = now + max(self.gap_s, spoken_s)
            self._said[best.kind] = (best.text, now)
            self.said_at[best.text] = now
            self._last_priority, self._last_text = best.priority, best.text
            if best.priority == Priority.URGENT:
                self._last_urgent_at = now
            return best
        return None


def metres(distance_m: float) -> str:
    """A distance a person can use: whole metres, rounded down so that a hazard never sounds
    farther than it is, and "less than a metre" when it is closer."""
    if distance_m < 1.0:
        return "less than a metre"
    d = math.floor(distance_m)
    return "1 metre" if d == 1 else f"{d} metres"


# Labels said otherwise than they are written. The 3D camera's "narrow opening" is a gap narrower
# than the device (mana_perception.structure): said as written it sounds like a way through.
SAID_AS = {"narrow opening": "gap too narrow", "walker": "someone walking"}


# the obstacle reasons that can carry the name of what is in the way (named_reason)
NAMEABLE = ("Obstacle ahead, stopping", "Obstacle ahead, slowing down")
# a detector's thing and a range sensor's obstacle within this of each other are the same thing
CONFIRM_M = 0.5
# labels that name no class (the detector's own GENERIC, the 3D camera's labels)
UNNAMED = frozenset(
    {"", "obstacle", "wall", "overhang", "narrow opening", "something on the floor"}
    | {"something low across the path"}
)


def named_reason(core: DecisionCore, reason: str, now: float) -> str:
    """An obstacle reason with the name of what is in the way, when the object detector names it
    and a range sensor (3D camera, lidar, all-round view) has an obstacle where it is: "Person
    ahead, stopping" in place of "Obstacle ahead, stopping". The detector's thing must be the
    nearest obstacle (within CONFIRM_M), so the name is that of what stops the device. Otherwise,
    and for any other reason, the reason as it is. A person, a cable and a bottle were all
    "Obstacle ahead" (game, campus5, 5 Dec). Distances are compared from the device's front."""
    if reason not in NAMEABLE:
        return reason
    lim = core.limits
    front = {
        r.source: core.from_front_m(r.source, r.distance_m)
        for r in core.obstacles.values()
        if r.trust >= lim.min_trust
        and 0.0 <= now - r.stamp <= lim.max_age_s
        and r.label not in PASSING
        and r.label not in STILL_LABELS  # beside or behind: not what is ahead
        and math.isfinite(r.distance_m)
    }
    seen = core.obstacles.get(Source.DETECTOR)
    if Source.DETECTOR not in front or seen.label.lower() in UNNAMED:
        return reason
    at = front[Source.DETECTOR]
    ranged = [x for src, x in front.items() if src not in (Source.DETECTOR, Source.CAMERA)]
    if at > min(front.values()) + CONFIRM_M or not any(abs(x - at) <= CONFIRM_M for x in ranged):
        return reason
    name = SAID_AS.get(seen.label, seen.label).removeprefix("floor ")
    return name[:1].upper() + name[1:] + reason.removeprefix("Obstacle")


def direction(core: DecisionCore, now: float) -> Message | None:
    """The one thing most worth telling the user about what is ahead, or None.

    Only reports the core trusts and that are not too old count. A step (stairs or a curb) is told
    only when the core confirms it with two different sensors, so the direction never says as a fact
    what the decision calls "a possible step". A drop or a ramp needs one sensor, as for the core. A
    drop, stairs down or an obstacle at stopping distance is URGENT; anything else on the way within
    the core's reaction distances is a WARNING. Once the user has said yes to stairs down
    (`core.down_ok`) the decision already says that MANA is going down, so no direction is given
    for them. The nearest of the most urgent hazards wins.
    """
    lim = core.limits

    def good(report) -> bool:
        # as the core's own check: not stamped further ahead than max_age_s either
        return (
            -lim.max_age_s <= now - report.stamp <= lim.max_age_s and report.trust >= lim.min_trust
        )

    found: list[tuple[Priority, float, str]] = []  # priority, distance, sentence
    step = core._confirmed_step()  # two sensors agree, and the distance is known
    reports = [
        r for r in core.ground.values() if good(r) and r.ground in {Ground.DROP, Ground.RAMP}
    ]
    if step is not None:
        reports.append(step)
    for r in reports:
        # an unknown distance counts as near; a confirmed step is near by the core's own test,
        # which on wheels counts from the tracks' tip (#144)
        known = not math.isnan(r.distance_m)
        stops_m = lim.edge_m + core.mount.travel_m(core.moving_speed) + core.mount.walker_reach_m
        unsure = (
            r.ground == Ground.DROP
            and not r.confirmed
            and known
            and r.distance_m > core._sure_stop_m(stops_m)
        )
        # while the core holds a stop (a drop up to release_m past the limit, or for hold_s after
        # it was seen) the walker is stopped: "Slow." would contradict "Stop", so nothing is said
        if unsure and core.decision.stop:
            continue
        # a drop only one cue says is told from as far as the core slows for it (the warn distance
        # stops_m), which on foot is past step_m
        near = r is step or not r.distance_m > (max(stops_m, lim.step_m) if unsure else lim.step_m)
        if not near or r.ground not in STEPS | {Ground.DROP, Ground.RAMP}:
            continue
        where = f", {metres(r.distance_m)}" if known else ""
        at_edge = known and r.distance_m <= lim.edge_m
        if unsure:
            found.append((Priority.WARNING, r.distance_m, f"Uncertain ground ahead{where}. Slow."))
        elif r.ground == Ground.DROP:
            found.append(
                (
                    Priority.URGENT if at_edge else Priority.WARNING,
                    r.distance_m,
                    f"Drop ahead{where}. Stop.",
                )
            )
        elif r.ground == Ground.STAIRS_DOWN:
            if core.down_ok:
                continue
            found.append(
                (
                    Priority.URGENT if at_edge else Priority.WARNING,
                    r.distance_m,
                    f"Steps down ahead{where}. Stop.",
                )
            )
        elif r.ground == Ground.STAIRS_UP:
            found.append((Priority.WARNING, r.distance_m, f"Steps up ahead{where}."))
        elif r.ground == Ground.CURB:
            found.append((Priority.WARNING, r.distance_m, f"Curb ahead{where}."))
        else:
            found.append((Priority.WARNING, r.distance_m, f"Ramp ahead{where}."))
    for r in (r for r in core.obstacles.values() if good(r)):
        # an obstacle with no distance (NaN) is not one the core acts on: it is not told either.
        # NaN passed the test below and metres() raised on it, every tick. -inf is not skipped:
        # the core stops for it (_obstacle_within), so the stop is told
        if math.isnan(r.distance_m) or r.distance_m > lim.obstacle_slow_m:
            continue
        if r.label == CLOSE_BESIDE:  # alongside, not ahead: no distance ahead to tell
            found.append((Priority.WARNING, r.distance_m, "Something close beside."))
            continue
        if r.label in STILL_LABELS:  # a place, not a name: never "Beside ahead"
            if r.distance_m <= lim.obstacle_stop_m:
                found.append((Priority.URGENT, r.distance_m, f"Stop. Obstacle {r.label}."))
            continue
        label = SAID_AS.get(r.label, r.label or "obstacle").capitalize()
        if r.distance_m <= lim.obstacle_stop_m and r.label not in PASSING:  # it never stops
            found.append(
                (Priority.URGENT, r.distance_m, f"Stop. {label} ahead, {metres(r.distance_m)}.")
            )
        else:
            found.append(
                (Priority.WARNING, r.distance_m, f"{label} ahead, {metres(r.distance_m)}.")
            )
    if not found:
        return None
    # most urgent first, then the nearest; an unknown distance (NaN) sorts last
    priority, _, text = min(found, key=lambda f: (-f[0], math.inf if math.isnan(f[1]) else f[1]))
    return Message(text, priority, True, now, DIRECTION)


# Which way is open (readiness review: "if only the right is open, tell me to go right"). The way
# ahead counts as blocked when something stands in it within WAY_BLOCKED_M, and a side as open when
# nothing stands in it within WAY_OPEN_M, both from the device's front. The phone reads the left,
# middle and right of its picture; the chair's 3D camera three lanes as wide as the chair, each
# looked at and its floor seen out to WAY_OPEN_M from the front (mana_perception.structure.way).
WAY_BLOCKED_M = 1.5
WAY_OPEN_M = 2.5
WAY_TEXT = {
    (True, False): "Way ahead blocked. Open to your left.",
    (False, True): "Way ahead blocked. Open to your right.",
    (True, True): "Way ahead blocked. Open on both sides.",
    (False, False): "Way ahead blocked, and to both sides.",
}


def way_open(left_m, middle_m, right_m) -> str | None:
    """What to tell the user about which way is open, from the nearest thing standing to the left,
    ahead and to the right (None or inf: nothing there; NaN: not seen, so not open); None when the
    way ahead is clear or not seen."""

    def free(d):
        return d is None or d >= WAY_OPEN_M  # NaN compares False: a side not seen is not open

    if middle_m is None or not middle_m < WAY_BLOCKED_M:
        return None
    return WAY_TEXT[(free(left_m), free(right_m))]


class WayTeller:
    """Says which way is open when the same answer comes from two frames in a row, and not the
    same answer again within repeat_s. A NOTICE: a decision does not drop it; a stop goes first.
    Once a different answer comes from two frames in a row (the way clear too), a way line still
    waiting in the queue is dropped: it is no longer true (review of #254)."""

    def __init__(self, repeat_s: float = 10.0):
        self.repeat_s = repeat_s
        self._last: str | None = None
        self._said: tuple[str, float] | None = None

    def on_frame(
        self, left_m, middle_m, right_m, now: float, queue: MessageQueue | None = None
    ) -> Message | None:
        text = way_open(left_m, middle_m, right_m)
        last, self._last = self._last, text
        if text != last:
            return None
        if queue is not None:
            stale = set(WAY_TEXT.values()) - {text}
            queue.waiting = [m for m in queue.waiting if not (m.kind == NOTICE and m.text in stale)]
        if text is None:
            return None
        if self._said and self._said[0] == text and 0 <= now - self._said[1] < self.repeat_s:
            return None
        self._said = (text, now)
        return Message(text, Priority.WARNING, True, now, NOTICE)
