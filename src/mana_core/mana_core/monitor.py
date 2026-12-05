"""An independent output monitor, outside the behaviour tree (runtime assurance, as in simplex
architectures: a small checker that can only force a stop, never allow motion).

It is fed the same reports and commands as the core, keeps its own copy of the few it needs, and
is shown the core's chosen output. Its rules are written on their own, in a few lines each, not
taken from the tree. It returns the output unchanged, or a more cautious one: a stop, or a lower
speed limit. It never raises a speed limit, never turns a stop into motion, and never changes mode.

Distances are measured from the front, as the core measures them (Mount.ahead_of_sensor), and the
stop distances reach as far as the host goes while it stops (Mount.travel_m at the speed asked),
so on a host whose front is ahead of its sensors the monitor trips where the host can still stop.
It leaves out the rest of the core's rules (the mode in force, the holds and their release, the
walker's reach, an obstacle's approach), so it is the looser of the two and agrees with a healthy
tree. With the default Mount (all 0) the reports are taken as they are, as the scripted world's
are. It is a last check, not a second controller.
"""

import math
from dataclasses import dataclass
from itertools import combinations

from mana_core.decision import (
    NARROW_PASSAGE,
    SENSOR_OF,
    STATIONARY,
    STRUCTURE,
    Command,
    Ground,
    GroundReport,
    Limits,
    LinkReport,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)

LIDAR_ON_STEPS_M = (
    0.3  # as in the core: a lidar "obstacle" at the foot of a step the 3D camera sees
)
TOP = 1.0
# as the core's approach trend: a thing's distances over the last WINDOW_S, spanning SPAN_S
WINDOW_S, SPAN_S = 1.0, 0.4


@dataclass(frozen=True)
class Verdict:
    stop: bool
    speed_limit: float
    reason: str | None = None  # None: the monitor agrees with the core

    @property
    def overridden(self) -> bool:
        return self.reason is not None


class Monitor:
    def __init__(self, limits: Limits | None = None, mount: Mount | None = None):
        self.lim = limits or Limits()
        self.mount = mount or Mount()
        self.ground: dict[Source, GroundReport] = {}
        self.obstacles: dict[Source, ObstacleReport] = {}
        self.links: dict[object, LinkReport] = {}
        self.user_stop = False
        self.manual = False
        # a yes to stairs down, until a no, a stop or the stairs are gone: kept alive by those
        # stairs still seen, as the core keeps its own (yes_seen); and, for a shallow drop at their
        # foot, only while a sensor's own stairs down were seen within down_forget_s (foot_ok,
        # stairs_seen), as before, so a drop never stops less than it did
        self.said_yes = self.foot_ok = False
        self.stairs_seen = self.yes_seen = -math.inf
        self.motion: MotionReport | None = None  # pitched on a flight keeps the yes (as the core)
        self.asking = False  # the core's output is the question at the top of stairs down
        self.asked_at = -math.inf
        self.now = math.nan  # the time of the last check; no clock until the first
        self.overrides = 0
        # close approach to static structure (_static): each source's recent distances from the
        # front, and the speeds asked recently, (stamp, value)
        self.places: dict[Source, list[tuple[float, float]]] = {}
        self.asked: list[tuple[float, float]] = []

    # ---- inputs: the latest report per source (a late, older one is dropped)

    def _keep(self, held: dict, key, report) -> None:
        """As the core does: a late older report is dropped, unless the clock went back, or the
        one held is stamped ahead of the clock (it would otherwise hide every later report)."""
        old = held.get(key)
        if (
            old is None
            or report.stamp >= old.stamp
            or old.stamp - report.stamp > self.lim.clock_back_s
            or old.stamp - self.now > self.lim.max_age_s
        ):
            held[key] = report

    def on_ground(self, report: GroundReport) -> None:
        self._keep(self.ground, report.source, report)

    def on_obstacle(self, report: ObstacleReport) -> None:
        self._keep(self.obstacles, report.source, report)
        seen = self.places.setdefault(report.source, [])
        if (seen and report.stamp <= seen[-1][0]) or not math.isfinite(report.distance_m):
            seen.clear()  # late, the clock went back, or nothing: what it was is not known
        if math.isfinite(report.distance_m):
            seen.append((report.stamp, self._from_front(report, body=True)))
        seen[:] = [p for p in seen if p[0] >= report.stamp - WINDOW_S]

    def on_link(self, report: LinkReport) -> None:
        self._keep(self.links, report.link, report)

    def on_motion(self, report: MotionReport) -> None:
        if self.motion is None or report.stamp >= self.motion.stamp:
            self.motion = report

    def on_command(self, command: Command, trust: float) -> None:
        if command == Command.STOP:
            self.user_stop, self.said_yes, self.foot_ok = True, False, False
        elif command == Command.NO:
            self.said_yes = self.foot_ok = False
        elif trust >= self.lim.min_trust:
            if command == Command.GO:
                self.user_stop = False
            elif command == Command.YES:  # it answers the question, as in the core, or nothing
                if self.asking or self.now - self.asked_at <= self.lim.answer_s:
                    self.said_yes = self.foot_ok = True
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

    def _sensor_m(self, source: Source) -> float:
        """How far ahead of the device's point the source's sensor is."""
        return self.mount.front_m(Mode.WHEELS, False, True) - self.mount.ahead_of_sensor(
            source, Mode.WHEELS, False, True
        )

    def _from_front(self, report, body: bool = False) -> float:
        """The report's distance from the front, as the core measures it. The ground is measured
        from the nearer of the two fronts, the obstacle from the furthest point: the monitor does
        not know the mode, and the nearer front is the looser. NaN and inf stay as they are."""
        if not math.isfinite(report.distance_m):
            return report.distance_m
        ahead = min(self.mount.ahead_of_sensor(report.source, m, False, body) for m in Mode)
        return max(0.0, report.distance_m - ahead)

    def _track(self, now: float) -> list[GroundReport]:
        """The yes and the foot, kept or lapsed by what is in sight now: run at every check, the
        core's stops too, so a gap while it stops is a gap (#342). Returns the fresh grounds."""
        lim = self.lim
        grounds = [g for g in self.ground.values() if self._fresh(g, now)]
        # a flight's riser: a deeper or unknown step keeps nothing (a pit read as stairs down)
        stairs = any(
            g.ground == Ground.STAIRS_DOWN and g.step_height_m <= lim.riser_max_m for g in grounds
        )
        # the stairs still in sight after the yes, as the core has it (DecisionCore._still_down):
        # their own stairs down, or the camera classifier's stairs while the 3D camera reads the
        # hidden risers as a shallow drop. At the top edge in Gazebo (30 Nov, run 10) the 3D
        # camera gave no stairs down for 3.2 s, the monitor's yes lapsed while the core's held,
        # and the monitor stopped the chair at the flight it had been told to go down
        still = stairs or (
            any(g.source == Source.CLASSIFIER and g.ground == Ground.STAIRS_UP for g in grounds)
            and any(
                g.source == Source.DEPTH_CAMERA
                and g.ground == Ground.DROP
                and g.step_height_m <= lim.down_drop_m
                for g in grounds
            )
        )
        # a camera's stairs down that measure no step (the classifier's, the scripted camera's)
        # are a sensor's own stairs down for the core (_really_down): they keep the yes and the
        # foot here too (Gazebo, stairs_down: the 3D camera read only a drop from the top edge
        # on, the other camera the stairs)
        seen = stairs or any(
            g.source != Source.DEPTH_CAMERA and g.ground == Ground.STAIRS_DOWN for g in grounds
        )
        # still pitched on the flight after the yes: the yes holds, as in the core
        m = self.motion
        pitched = m is not None and self._fresh(m, now) and m.pitch_rad > lim.level_rad
        self.stairs_seen = now if seen else self.stairs_seen
        self.yes_seen = now if still or seen else self.yes_seen
        self.said_yes = self.said_yes and (pitched or now - self.yes_seen <= lim.down_forget_s)
        # riser-high stairs down read after the yes (not only before it) keep the foot: in Gazebo
        # the 3D camera read the hidden risers as a drop when the yes was given, and the foot
        # had lapsed at the first check, before its stairs down came (#342, run 02)
        self.foot_ok = (self.foot_ok or (self.said_yes and stairs)) and (
            now - self.stairs_seen <= lim.down_forget_s or (pitched and self.said_yes)
        )
        return grounds

    def _stop_reason(self, now: float, speed_limit: float) -> str | None:
        lim = self.lim
        if self.user_stop:
            return "the user said stop"
        # the stop distances hold where the host stands still: it goes on for travel_m at this speed
        reach = self.mount.travel_m(min(speed_limit, TOP))
        grounds = self._track(now)
        for g in grounds:
            near = self._from_front(g) <= lim.edge_m + reach  # False for NaN
            # after a yes, a shallow drop is the foot of those stairs, as in the core
            # a drop deeper than a riser is that foot only just after riser-high stairs down (the
            # chair tipping over onto the flight, as in the core), not any time in the 1.5 s
            foot = (
                self.foot_ok
                and g.step_height_m <= lim.down_drop_m
                and (
                    g.step_height_m <= lim.riser_max_m
                    or now - self.stairs_seen <= lim.tip_window_s
                    # another sensor's stairs down in sight: the core's own rule (_grounds)
                    or any(
                        h.ground == Ground.STAIRS_DOWN
                        and SENSOR_OF.get(h.source, h.source) != SENSOR_OF.get(g.source, g.source)
                        for h in grounds
                    )
                )
            )
            if near and g.ground == Ground.DROP and not foot:
                return "a drop within the stop distance"
            # a yes kept by the hidden risers lets by only stairs a riser can be: a deeper or
            # unknown step is stopped for until a sensor's own stairs down vouch for the yes
            # (review of #340: a pit read as stairs down beside the flight)
            riser = (self.said_yes or self.foot_ok) and g.step_height_m <= lim.riser_max_m
            if near and g.ground == Ground.STAIRS_DOWN and not riser:  # False for NaN
                return "stairs down within the stop distance"
        steps = [  # where the 3D camera sees a step begin: the lidar's wall there is that step
            g.distance_m + self._sensor_m(g.source)
            for g in grounds
            if g.source == Source.DEPTH_CAMERA
            and g.ground in (Ground.STAIRS_UP, Ground.CURB)
            and math.isfinite(g.distance_m)
        ]
        for o in self.obstacles.values():
            on_step = o.source == Source.LIDAR and any(
                o.distance_m + self._sensor_m(o.source) >= s - LIDAR_ON_STEPS_M for s in steps
            )
            near = self._from_front(o, body=True) <= lim.obstacle_stop_m + reach
            # a return beside the path, outside the swept width (a door jamb): the core slows for
            # it and never stops (#308), so the monitor does not stop for it either
            beside = o.label == NARROW_PASSAGE
            if self._fresh(o, now) and near and not on_step and not beside:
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

    def _static(self, now: float, speed_limit: float) -> set:
        """The sources whose obstacle the monitor stops for at static_clear_m, by its own reading:
        asked to go no faster than the crawl; the 3D camera's or the lidar's, labelled as
        structure, on a straight face static_surface_m long (its own or the other 3D sensor's at
        that distance); at least 3 distances over SPAN_S, none nearer than an earlier one by
        more than the device could have driven meanwhile (the fastest speed asked since, braking
        included) plus static_nearer_m; no detector name within obstacle_slow_m that is not
        STATIONARY; no step up in the 3D camera's view (the lidar's wall there is that step).
        A thing coming at the device, which the core may have taken for static, is stopped for at
        obstacle_stop_m."""
        lim, top = self.lim, self.mount.top_mps
        if not (lim.static_clear_m > 0 and top > 0 and speed_limit <= lim.crawl):
            return set()
        fresh = [o for o in self.obstacles.values() if self._fresh(o, now)]
        if any(
            o.source == Source.DETECTOR
            and o.label not in STATIONARY
            and self._from_front(o, body=True) <= lim.obstacle_slow_m
            for o in fresh
        ) or any(
            g.source == Source.DEPTH_CAMERA and g.ground in (Ground.STAIRS_UP, Ground.CURB)
            for g in self.ground.values()
            if self._fresh(g, now)
        ):
            return set()
        fastest = top * max(v for _, v in self.asked)
        static = set()
        for o in fresh:
            seen = [p for p in self.places.get(o.source, ()) if p[0] >= now - WINDOW_S]
            if (
                o.source in (Source.DEPTH_CAMERA, Source.LIDAR)
                and o.label in STRUCTURE
                and any(  # on a long straight face, as one 3D sensor or the other measured
                    p.surface_m >= lim.static_surface_m
                    and abs(self._from_front(p, True) - self._from_front(o, True))
                    <= lim.static_nearer_m
                    for p in fresh
                    if p.source in (Source.DEPTH_CAMERA, Source.LIDAR)
                )
                and len(seen) >= 3
                and seen[-1][0] - seen[0][0] >= SPAN_S
                and all(
                    a - b <= fastest * (tb - ta) + lim.static_nearer_m
                    for (ta, a), (tb, b) in combinations(seen, 2)
                )
            ):
                static.add(o.source)
        return static

    def _stop_reason_near_structure(self, now: float, speed_limit: float) -> str | None:
        """_stop_reason with static structure (_static) left to its own, shorter stop distance:
        static_clear_m plus the travel at the speed asked, no more than the core's."""
        static = self._static(now, speed_limit)
        held = self.obstacles
        self.obstacles = {s: o for s, o in held.items() if s not in static}
        try:
            why = self._stop_reason(now, speed_limit)
        finally:
            self.obstacles = held
        near = self.lim.static_clear_m + self.mount.travel_m(min(speed_limit, TOP))
        if why is None and any(self._from_front(held[s], body=True) <= near for s in static):
            return "static structure within its stop distance"
        return why

    def check(self, now: float, stop: bool, speed_limit: float, asking: bool = False) -> Verdict:
        """The core's output, or a more cautious one with the reason it was changed. asking: the
        output is the question at the top of stairs down, which a yes may then answer."""
        if now < self.now:  # the clock went back (a world reset, a bag played again): start over
            self.said_yes = self.foot_ok = False
            self.stairs_seen = self.yes_seen = self.asked_at = -math.inf
        self.now, self.asking = now, asking
        # the speeds asked while a distance in the window was read, and for a stop's length before
        keep_s = WINDOW_S + self.mount.stop_s(TOP)
        self.asked = [p for p in self.asked if now - keep_s <= p[0] <= now]
        self.asked.append((now, 0.0 if stop or not speed_limit >= 0.0 else min(speed_limit, TOP)))
        if asking:
            self.asked_at = now
        if stop:  # a stop is as cautious as it gets, whatever speed comes with it
            self._track(now)
            return Verdict(True, speed_limit)
        if why := self._stop_reason_near_structure(now, speed_limit):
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
