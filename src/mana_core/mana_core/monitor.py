"""An independent output monitor, outside the behaviour tree (runtime assurance, as in simplex
architectures: a small checker that can only force a stop, never allow motion).

It is fed the same reports and commands as the core, keeps its own copy of the few it needs, and
is shown the core's chosen output. Its rules are written on their own, in a few lines each, not
taken from the tree. It returns the output unchanged, or a more cautious one: a stop, or a lower
speed limit. It never raises a speed limit, never turns a stop into motion, and never changes mode.

Distances are taken as the reports give them, with no mount offsets and none of the core's stop
reach or holds, so on a host whose front is ahead of its sensors the monitor is the looser of the
two and agrees with a healthy tree. It is a last check, not a second controller.
"""

import math
from dataclasses import dataclass

from mana_core.decision import (
    Command,
    Ground,
    GroundReport,
    Limits,
    LinkReport,
    ObstacleReport,
    Source,
)

LIDAR_ON_STEPS_M = (
    0.3  # as in the core: a lidar "obstacle" at the foot of a step the 3D camera sees
)
TOP = 1.0


@dataclass(frozen=True)
class Verdict:
    stop: bool
    speed_limit: float
    reason: str | None = None  # None: the monitor agrees with the core

    @property
    def overridden(self) -> bool:
        return self.reason is not None


class Monitor:
    def __init__(self, limits: Limits | None = None):
        self.lim = limits or Limits()
        self.ground: dict[Source, GroundReport] = {}
        self.obstacles: dict[Source, ObstacleReport] = {}
        self.links: dict[object, LinkReport] = {}
        self.user_stop = False
        self.manual = False
        self.said_yes = False  # a yes to stairs down, until a no, a stop or the stairs are gone
        self.stairs_seen = -math.inf
        self.overrides = 0

    # ---- inputs: the latest report per source (a late, older one is dropped)

    def _keep(self, held: dict, key, report) -> None:
        old = held.get(key)
        if (
            old is None
            or report.stamp >= old.stamp
            or old.stamp - report.stamp > self.lim.clock_back_s
        ):
            held[key] = report

    def on_ground(self, report: GroundReport) -> None:
        self._keep(self.ground, report.source, report)

    def on_obstacle(self, report: ObstacleReport) -> None:
        self._keep(self.obstacles, report.source, report)

    def on_link(self, report: LinkReport) -> None:
        self._keep(self.links, report.link, report)

    def on_command(self, command: Command, trust: float) -> None:
        if command == Command.STOP:
            self.user_stop, self.said_yes = True, False
        elif command == Command.NO:
            self.said_yes = False
        elif trust >= self.lim.min_trust:
            if command == Command.GO:
                self.user_stop = False
            elif command == Command.YES:
                self.said_yes = True
            elif command == Command.AUTOMATIC:
                self.manual = False
            elif command in (
                Command.MANUAL,
                Command.WHEELS,
                Command.TRACKS,
                Command.SPEED_UP,
                Command.SLOW_DOWN,
            ):
                self.manual = True

    # ---- the check

    def _fresh(self, report, now: float, max_age_s: float | None = None) -> bool:
        age = self.lim.max_age_s if max_age_s is None else max_age_s
        return (
            -self.lim.max_age_s <= now - report.stamp <= age and report.trust >= self.lim.min_trust
        )

    def _stop_reason(self, now: float) -> str | None:
        lim = self.lim
        if self.user_stop:
            return "the user said stop"
        grounds = [g for g in self.ground.values() if self._fresh(g, now)]
        stairs = any(g.ground == Ground.STAIRS_DOWN for g in grounds)
        self.stairs_seen = now if stairs else self.stairs_seen
        self.said_yes = self.said_yes and now - self.stairs_seen <= lim.down_forget_s
        for g in grounds:
            near = g.distance_m <= lim.edge_m  # False for NaN
            # after a yes, a shallow drop is the foot of those stairs, as in the core
            foot = self.said_yes and g.step_height_m <= lim.down_drop_m
            if near and g.ground == Ground.DROP and not foot:
                return "a drop within the stop distance"
            if near and g.ground == Ground.STAIRS_DOWN and not self.said_yes:
                return "stairs down within the stop distance"
        steps = [  # where the 3D camera sees a step begin: the lidar's wall there is that step
            g.distance_m
            for g in grounds
            if g.source == Source.DEPTH_CAMERA
            and g.ground in (Ground.STAIRS_UP, Ground.CURB)
            and math.isfinite(g.distance_m)
        ]
        for o in self.obstacles.values():
            on_step = o.source == Source.LIDAR and any(
                o.distance_m >= s - LIDAR_ON_STEPS_M for s in steps
            )
            if self._fresh(o, now) and o.distance_m <= lim.obstacle_stop_m and not on_step:
                return "an obstacle within the stop distance"
        return None

    def _speed_cap(self, now: float) -> tuple[float, str | None]:
        """The fastest the output may be when it is not a stop, and why."""
        lim = self.lim
        if not any(self._fresh(g, now) for g in self.ground.values()):
            return lim.slow, "no fresh, trusted ground report"
        link_ok = any(
            self._fresh(r, now, lim.link_max_age_s)
            and r.connected
            and r.missed_heartbeats < lim.missed_heartbeats
            for r in self.links.values()
        )
        if self.links and not link_ok and not self.manual:
            return lim.slow, "no alert link"
        return TOP, None

    def check(self, now: float, stop: bool, speed_limit: float) -> Verdict:
        """The core's output, or a more cautious one with the reason it was changed."""
        if stop:  # a stop is as cautious as it gets, whatever speed comes with it
            return Verdict(True, speed_limit)
        if why := self._stop_reason(now):
            return self._override(True, 0.0, why)
        if not speed_limit >= 0.0:  # negative or NaN
            return self._override(True, 0.0, "no valid speed limit")
        cap, why = self._speed_cap(now)
        if speed_limit > TOP and cap == TOP:
            cap, why = TOP, "speed above the top speed"
        if speed_limit > cap:
            return self._override(False, cap, why)
        return Verdict(False, speed_limit)

    def _override(self, stop: bool, speed_limit: float, why: str) -> Verdict:
        self.overrides += 1
        return Verdict(stop, speed_limit, why)
