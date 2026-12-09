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

from mana_core.decision import (
    FLIGHT_RUN_M,
    PASSING,
    SENSOR_OF,
    STILL_LABELS,
    CloseApproach,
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
    obstacle_key,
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
        self.yes_odo: float | None = None  # the odometer at the yes (CloseApproach), if known
        self.motion: MotionReport | None = None  # pitched on a flight keeps the yes (as the core)
        self.asking = False  # the core's output is the question at the top of stairs down
        self.asked_at = -math.inf
        self.now = math.nan  # the time of the last check; no clock until the first
        self.overrides = 0
        # close approach to static structure: the core's rule, its own copy (decision.py)
        self.close = CloseApproach(self.lim, self.mount)

    # ---- inputs: the latest report per source (a late, older one is dropped)

    def _takes(self, old, report) -> bool:
        """As the core does: a late older report is dropped, unless the clock went back, or the
        one held is stamped ahead of the clock (it would otherwise hide every later report)."""
        return (
            old is None
            or report.stamp >= old.stamp
            or old.stamp - report.stamp > self.lim.clock_back_s
            or old.stamp - self.now > self.lim.max_age_s
        )

    def _keep(self, held: dict, key, report) -> None:
        if self._takes(held.get(key), report):
            held[key] = report

    def on_ground(self, report: GroundReport) -> None:
        self._keep(self.ground, report.source, report)

    def on_obstacle(self, report: ObstacleReport) -> None:
        # the ring's pair (D21) from the nearer end, as the core has it on wheels
        body = self.close.pair == Source.LIDAR
        self.close.on_obstacle(report, self._from_front(report, body=body))
        self._keep(self.obstacles, obstacle_key(report), report)

    def on_detector_frame(self, report: ObstacleReport) -> None:
        self.close.on_frame(report, self._from_front(report, body=True))

    def on_odometry(self, stamp: float, speed_mps: float, turn_rad_s: float = 0.0) -> None:
        self.close.on_odometry(stamp, speed_mps, turn_rad_s)

    def on_link(self, report: LinkReport) -> None:
        self._keep(self.links, report.link, report)

    def on_motion(self, report: MotionReport) -> None:
        # as every other report: after the clock went back, the old run's motion would otherwise
        # be held until the clock passed its stamp, and the pitch on a flight never seen (#474)
        if self._takes(self.motion, report):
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
                    self.yes_odo = self.close.odometer(self.now)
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
        self.stairs_seen = now if seen else self.stairs_seen
        self.yes_seen = now if still or seen else self.yes_seen
        # still pitched on the flight after the yes: the yes holds, as in the core
        # (DecisionCore._down_pitched): as steep as stairs, or the flight seen within down_forget_s
        m = self.motion
        pitched = m is not None and self._fresh(m, now) and self._down_pitched(m.pitch_rad, now)
        self.said_yes = self.said_yes and (pitched or now - self.yes_seen <= lim.down_forget_s)
        # riser-high stairs down read after the yes (not only before it) keep the foot: in Gazebo
        # the 3D camera read the hidden risers as a drop when the yes was given, and the foot
        # had lapsed at the first check, before its stairs down came (#342, run 02)
        self.foot_ok = (self.foot_ok or (self.said_yes and stairs)) and (
            now - self.stairs_seen <= lim.down_forget_s or (pitched and self.said_yes)
        )
        return grounds

    def _down_pitched(self, pitch_rad: float, now: float) -> bool:
        """Pitched nose down on the yes's flight, as the core has it (DecisionCore._down_pitched): a
        ramp's pitch alone keeps no yes (review of #354), and a slow tip keeps it within
        FLIGHT_RUN_M of the yes by odometry; without fresh odometry, by time only (#418)."""
        lim = self.lim
        odo, at = self.close.odometer(now), self.yes_odo
        near = at is not None and odo is not None and abs(odo - at) <= FLIGHT_RUN_M
        return pitch_rad > lim.level_rad and (
            pitch_rad >= lim.flight_pitch_rad or now - self.yes_seen <= lim.down_forget_s or near
        )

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
            on_step = (
                o.source == Source.LIDAR
                and o.label not in STILL_LABELS
                and any(
                    o.distance_m + self._sensor_m(o.source) >= s - LIDAR_ON_STEPS_M for s in steps
                )
            )
            near = self._from_front(o, body=True) <= lim.obstacle_stop_m + reach
            # a return beside the path, outside the swept width (a door jamb): the core slows for
            # it and never stops (#308), so the monitor does not stop for it either
            beside = o.label in PASSING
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

    def _stop_reason_near_structure(self, now: float, speed_limit: float) -> str | None:
        """_stop_reason with static structure (CloseApproach, as the core) left to its own, shorter
        stop distance: static_clear_m plus the travel at the speed asked, no more than the core's,
        and only when asked for no more than the crawl; and a close face lost from sight holds."""
        if self.close.blind is not None:
            return "a close face went out of sight"
        if speed_limit > self.lim.crawl and self.close.let_go(now):
            return "faster than the crawl just after a held face was let go"
        static = set()
        if speed_limit <= self.lim.crawl:
            static = set(self.close.credited)
            r = self.obstacles.get(Source.SURROUND)  # as the core: only where it is the face
            fresh = r is not None and self._fresh(r, now)
            if fresh and self.close.surround_is_face(r, self._from_front(r, body=True), now):
                static.add(Source.SURROUND)
        held = self.obstacles
        self.obstacles = {s: o for s, o in held.items() if s not in static}
        try:
            why = self._stop_reason(now, speed_limit)
        finally:
            self.obstacles = held
        near = self.close.clear_m() + self.mount.travel_m(min(speed_limit, TOP))
        if why is None and static and self.close.front_m(now) <= near:  # by odometry
            return "static structure within its stop distance"
        return why

    def check(self, now: float, stop: bool, speed_limit: float, asking: bool = False) -> Verdict:
        """The core's output, or a more cautious one with the reason it was changed. asking: the
        output is the question at the top of stairs down, which a yes may then answer."""
        if now < self.now:  # the clock went back (a world reset, a bag played again): start over
            self.said_yes = self.foot_ok = False
            self.stairs_seen = self.yes_seen = self.asked_at = -math.inf
            self.yes_odo = None
        self.now, self.asking = now, asking
        g = self.ground.get(Source.DEPTH_CAMERA)  # how far it measured the ground, from the front
        ahead = min(self.mount.ahead_of_sensor(Source.DEPTH_CAMERA, m, False) for m in Mode)
        level = g is not None and self._fresh(g, now) and g.ground in (Ground.FLAT, Ground.RAMP)
        # the ring's close approach behind only level (D21): the monitor does not know the mode,
        # and a fresh, level motion report is as near as it gets (the core also needs wheels)
        m, lim = self.motion, self.lim
        flat = (
            m is not None
            and self._fresh(m, now)
            and abs(m.pitch_rad) <= lim.level_rad
            and abs(m.roll_rad) <= lim.level_rad
        )
        if level:  # as the core
            self.close.update(now, (g.stamp, g.seen_to_m - ahead, g.clear_m - ahead), flat)
        else:
            self.close.update(now, None, flat)
        if stop:  # as the core: the crawl after a face let go counts from moving
            self.close.stopped(now)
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
