"""A device that drives both ways, with sensors looking ahead and behind (SAHARA climbs stairs
backwards, #374). While it reverses, the core and the monitor read the sensors that look behind,
with the distances from the rear of the device; while it drives forward, those that look ahead.

Each way keeps its own memory of the hazards: its sensors' reports, the stops it holds and where
their edges are. So a stop for a drop ahead lets the device back away from it, and is still held
when it turns to drive forward again. Reports for the way not driven are kept up to date, and
decide nothing until the device turns that way. The mode, the user's commands, motion, health,
position and link are the device's own and are shared. Used by core_node with rear_sensors true;
without it DecisionCore and Monitor are as they were.

Pure Python, no ROS.
"""

import math
from contextlib import contextmanager
from dataclasses import replace

from mana_core.decision import DecisionCore, MotionReport, Mount
from mana_core.monitor import Monitor

# slower than this either way is standing still: the way last driven stays
MOVING_MPS = 0.01


def way(speed_mps: float, behind: bool) -> bool:
    """Whether the device is to look behind it, from the forward speed asked of it."""
    if speed_mps < -MOVING_MPS:
        return True
    if speed_mps > MOVING_MPS:
        return False
    return behind


def mirrored(m: MotionReport) -> MotionReport:
    """The device's tilt as seen going backwards: its nose down is the way it goes up."""
    return replace(m, pitch_rad=-m.pitch_rad, roll_rad=-m.roll_rad)


class _TwoWay:
    VIEW: tuple[str, ...] = ()  # the attributes each way has its own of

    def _start(self, rear_mount: Mount) -> None:
        self.behind = False
        self._other = {name: {} for name in self.VIEW}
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
    VIEW = ("ground", "ground_own", "obstacles", "tracks", "_latch", "_edge", "_seen_at")

    def __init__(self, limits=None, mount=None, rear_mount=None):
        super().__init__(limits, mount)
        self._start(rear_mount or self.mount)
        self._other["_depth_step"] = None
        self._left_at = 0.0  # travelled_m when the way not driven was left

    def on_ground(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_ground(report)

    def on_obstacle(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_obstacle(report)

    def on_motion(self, report) -> None:
        super().on_motion(mirrored(report) if self.behind else report)

    def look(self, behind: bool) -> None:
        if behind == self.behind:
            return
        left, self._left_at = self._left_at, self.travelled_m
        self._swap()
        self.behind = behind
        # a held edge stays as far off as it was when left: the device has only gone away from it
        gone = self.travelled_m - left
        self._edge = {name: at + gone for name, at in self._edge.items()}
        self.tracks.clear()  # an obstacle's approach is told from reports made while looking at it
        if self.motion is not None:
            self.motion = mirrored(self.motion)
        # a yes to stairs down was for the stairs the way it was going: taking it back is safe
        self.down_ok = self.down_went = self.asking_down = False
        self.down_seen_at = self.asked_at = -math.inf


class TwoWayMonitor(_TwoWay, Monitor):
    VIEW = ("ground", "obstacles")

    def __init__(self, limits=None, mount=None, rear_mount=None):
        super().__init__(limits, mount)
        self._start(rear_mount or self.mount)

    def on_ground(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_ground(report)

    def on_obstacle(self, report, behind: bool = False) -> None:
        with self._view(behind):
            super().on_obstacle(report)

    def on_motion(self, report) -> None:
        super().on_motion(mirrored(report) if self.behind else report)

    def look(self, behind: bool) -> None:
        if behind == self.behind:
            return
        self._swap()
        self.behind = behind
        if self.motion is not None:
            self.motion = mirrored(self.motion)
        self.said_yes = self.foot_ok = False
        self.stairs_seen = self.yes_seen = self.asked_at = -math.inf
