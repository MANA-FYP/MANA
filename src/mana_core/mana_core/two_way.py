"""A device that drives both ways, with sensors looking ahead and behind (SAHARA climbs stairs
backwards, #374). While it reverses, the core and the monitor read the sensors that look behind,
with the distances from the rear of the device; while it drives forward, those that look ahead.

Each way keeps its own memory of the hazards: its sensors' reports, the stops it holds and where
their edges are. So a stop for a drop ahead lets the device back away from it, and is still held
when it turns to drive forward again. Reports for the way not driven are kept up to date, and
decide nothing until the device turns that way. The mode, the user's commands, motion, health,
position and link are the device's own and are shared. Used by core_node with rear_sensors true;
without it DecisionCore and Monitor are as they were.

The way changes at the first request for it, so a stop for that way is never decided late. A yes
to stairs down stays with the way it was given while the device is pitched on that flight: one
request the other way and back must not stop it half-way down. Off a flight a change of way drops
it, and the user is asked again. Kept for the way not driven, it lapses down_forget_s after the
device was last nose down for that way, as a yes in use does once its stairs are out of sight, and
at a landing: a quiet motion sensor, or ground never level for long, must not carry it to other
stairs.

Pure Python, no ROS.
"""

import math
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace

from mana_core.decision import (
    SOMEONE_NEAR,
    SOUND_NAMES,
    CloseApproach,
    Command,
    DecisionCore,
    MotionReport,
    Mount,
)
from mana_core.monitor import Monitor
from mana_core.proprio import ProprioDetector

# slower than this either way is standing still: the way last driven stays
MOVING_MPS = 0.01
# the drive faults' times in the core's _seen_at: the device's own, taken along at a change of way
DRIVE_FAULTS = ("actuator_fault", "overcurrent")


def way(speed_mps: float, behind: bool) -> bool:
    """Whether the device is to look behind it, from the forward speed asked of it."""
    if speed_mps < -MOVING_MPS:
        return True
    if speed_mps > MOVING_MPS:
        return False
    return behind


def said_behind(text: str) -> str:
    """What the core says, for the way behind. Where a sound comes from and where someone is
    sensed are told from the device, not from the way it drives, and stay as they are."""
    if text.startswith((SOMEONE_NEAR, *(f"A {name} " for name in SOUND_NAMES.values()))):
        return text
    return text.replace("ahead", "behind")


def mirrored(m: MotionReport) -> MotionReport:
    """The device's tilt as seen going backwards: its nose down is the way it goes up."""
    return replace(m, pitch_rad=-m.pitch_rad, roll_rad=-m.roll_rad)


def _behind(limits, mount) -> CloseApproach:
    """The close approach of the way behind: odometry's forward is away from what it sees."""
    close = CloseApproach(limits, mount)
    close.sign = -1.0
    return close


class _TwoWay:
    VIEW: tuple[str, ...] = ()  # the attributes each way has its own of
    SHARED: tuple[str, ...] = ()  # and the device's. Every attribute is in one of the two (a test)

    def _start(self, rear_mount: Mount) -> None:
        self.behind = False
        self._other = {name: deepcopy(getattr(self, name)) for name in self.VIEW}
        self._other["mount"] = rear_mount

    def _swap(self) -> None:
        for name, value in list(self._other.items()):
            self._other[name] = getattr(self, name)
            setattr(self, name, value)

    @contextmanager
    def _view(self, behind: bool):
        """The memory of one way, for taking in a report."""
        swap = behind != self.behind
        if swap:
            self._swap()
        try:
            yield
        finally:
            if swap:
                self._swap()


class TwoWayCore(_TwoWay, DecisionCore):
    VIEW = (
        "mount",
        # what the sensors report, and the stops held for it
        "ground",
        "ground_own",
        "obstacles",
        "close",  # each way's close approach (CloseApproach)
        "tracks",
        "_latch",
        "_obstacle_seen_at",  # the all-round view's obstacle latch (Mount.surround), with _latch
        "_edge",
        "_edge_by",
        "_seen_to",  # where the ground its 3D camera last measured ends (D20)
        "_seen_at",
        "_depth_step",
        "_slow_last",
        # stairs down: the question, the yes and where they are
        "turn_for",
        "asking_down",
        "down_ok",
        "down_went",
        "down_seen_at",
        "asked_at",
        "down_riser_at",
        "down_really_at",
        "down_start_m",
        "down_flight_m",
        "down_yes_m",
        "down_yes_odo",
        "down_yes_at",
    )
    SHARED = (
        "limits",
        "now",
        "tree",
        "decision",
        "mode",
        "mode_changed_at",
        "step_seen_at",
        "slip_seen_at",
        "moving_speed",
        "travelled_m",
        "stopped_at",
        "sent_stop",
        "sent_speed",
        "_was_stop",
        "motion",  # mirrored at a change of way
        "proprio",  # started afresh at a change of way: its pitches were for the other front
        "tilted",
        "level_since",
        "positions",
        "links",
        "presence",
        "sounds",
        "health",
        "_fault_open",
        "automatic",
        "stopped_by_user",
        "user_mode",
        "user_speed",
    )

    def __init__(self, limits=None, mount=None, rear_mount=None):
        super().__init__(limits, mount)
        # the centre of mass as seen going backwards, as the tilt is (mirrored): without this the
        # tip-over margin is taken at the wrong edge (review of #388)
        rear = replace(
            rear_mount or self.mount,
            com_fore_m=-self.mount.com_fore_m,
            com_left_m=-self.mount.com_left_m,
        )
        self._start(rear)
        self._other["close"] = _behind(self.limits, rear)
        self._left_at = 0.0  # travelled_m when the way not driven was left
        self._kept_at = -math.inf  # when the device was last nose down for the way not driven

    def _looks_behind(self) -> bool:
        return self.behind

    def on_ground(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_ground(report)

    def on_obstacle(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_obstacle(report)

    def on_detector_frame(self, report) -> None:
        with self._view(False):  # the detector looks ahead
            super().on_detector_frame(report)

    def on_motion(self, report) -> None:
        super().on_motion(mirrored(report) if self.behind else report)

    def on_odometry(self, stamp: float, speed_mps: float, turn_rad_s: float = 0.0) -> None:
        for close in (self.close, self._other["close"]):  # both ways keep their places
            close.on_odometry(stamp, speed_mps, turn_rad_s)

    def on_command(self, command, trust: float) -> None:
        super().on_command(command, trust)
        if command in (Command.STOP, Command.NO):  # takes back a yes kept for the other way too
            self._other["down_ok"] = False

    def tick(self, now: float):
        if now < self.now:  # the clock went back: what was kept for the other way is gone
            self._other["down_ok"] = False
        decision = super().tick(now)
        m = self.motion if self._ok(self.motion) else None
        # mirrored: the way not driven, pitched as steep as its flight (a ramp keeps nothing, #354)
        if m is not None and -m.pitch_rad >= self.limits.flight_pitch_rad:
            self._kept_at = now
        # a landing or the bottom, or off that flight for down_forget_s: asked again (#388)
        if self._level_held() or not now - self._kept_at <= self.limits.down_forget_s:
            self._other["down_ok"] = False
        return decision

    def look(self, behind: bool) -> None:
        if behind == self.behind:
            return
        if not self._descending():  # not on a flight: taking the yes back is safe, ask again
            self.down_ok = self.down_went = self.asking_down = False
            self.down_seen_at = self.asked_at = -math.inf
        faults = {name: at for name, at in self._seen_at.items() if name in DRIVE_FAULTS}
        left, self._left_at = self._left_at, self.travelled_m
        self._swap()
        self.behind = behind
        self._kept_at = self.now
        self._seen_at.update(faults)
        # a held edge stays as far off as it was when left: the device has only gone away from it
        gone = self.travelled_m - left
        self._edge = {name: at + gone for name, at in self._edge.items()}
        # and the end of the ground its 3D camera last measured (D20), as far off as it was when
        # it was last measured or the way was left, whichever came later: that camera reports
        # while the other way is driven too, and its end is then already in today's terms. From
        # when the way was left, a drive of 10 m forward let the device back up 10.8 m on ground
        # the rear camera measured to 1.5 m (#476). By odometry it stays put.
        place, seen, gaps, at = self._seen_to
        since = self.travelled_m - max(left, at)
        self._seen_to = (place + since, seen, gaps, self.travelled_m)
        self.tracks.clear()  # an obstacle's approach is told from reports made while looking at it
        if self.proprio is not None:
            self.proprio = ProprioDetector()
        if self.motion is not None:
            self.motion = mirrored(self.motion)


class TwoWayMonitor(_TwoWay, Monitor):
    VIEW = (
        "mount",
        "ground",
        "obstacles",
        "close",  # each way's close approach (CloseApproach)
        "said_yes",
        "foot_ok",
        "stairs_seen",
        "yes_seen",
        "yes_odo",
        "asking",
        "asked_at",
    )
    SHARED = ("lim", "links", "user_stop", "manual", "motion", "now", "overrides")

    def __init__(self, limits=None, mount=None, rear_mount=None):
        super().__init__(limits, mount)
        self._start(rear_mount or self.mount)
        self._other["close"] = _behind(self.lim, rear_mount or self.mount)
        self._kept_at = -math.inf  # as the core's

    def on_ground(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_ground(report)

    def on_obstacle(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_obstacle(report)

    def on_detector_frame(self, report) -> None:
        with self._view(False):  # the detector looks ahead
            super().on_detector_frame(report)

    def on_motion(self, report) -> None:
        super().on_motion(mirrored(report) if self.behind else report)

    def on_odometry(self, stamp: float, speed_mps: float, turn_rad_s: float = 0.0) -> None:
        for close in (self.close, self._other["close"]):  # both ways keep their places
            close.on_odometry(stamp, speed_mps, turn_rad_s)

    def on_command(self, command, trust: float) -> None:
        super().on_command(command, trust)
        if command in (Command.STOP, Command.NO):
            self._other.update(said_yes=False, foot_ok=False)

    def check(self, now: float, stop: bool, speed_limit: float, asking: bool = False):
        m = self.motion
        if m is not None and self._fresh(m, now) and -m.pitch_rad >= self.lim.flight_pitch_rad:
            self._kept_at = now  # as the core's: only as steep as the flight (#354)
        # the clock went back, or the way not driven is off its flight (and so at a landing)
        if now < self.now or not now - self._kept_at <= self.lim.down_forget_s:
            self._other.update(said_yes=False, foot_ok=False)
        return super().check(now, stop, speed_limit, asking)

    def look(self, behind: bool) -> None:
        if behind == self.behind:
            return
        m = self.motion
        on_flight = (  # as the core: the yes is kept while pitched on its flight
            self.said_yes
            and m is not None
            and self._fresh(m, self.now)
            and self._down_pitched(m.pitch_rad, self.now)
        )
        if not on_flight:
            self.said_yes = self.foot_ok = False
            self.stairs_seen = self.yes_seen = self.asked_at = -math.inf
            self.asking = False
        self._swap()
        self.behind = behind
        self._kept_at = self.now
        if self.motion is not None:
            self.motion = mirrored(self.motion)
