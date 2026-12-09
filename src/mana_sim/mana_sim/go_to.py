"""go_to: take the chair to a named place, across floors. No ROS here.

`GoTo` turns "room 305" into legs with mana_sim.floor_graph and carries them out one tick at a
time through a `Robot`: the node (go_to_node) gives it the real one, the tests a simulated one.

- drive: a Nav2 goal on the level's map. Nav2's command goes to MANA's gate like any driver's.
- lift: call it, wait until its door has been seen shut and then open with the doorway clear
  (the lift has no door sensors: its door shuts on whatever is in it), drive in, ask for the
  level, turn round, wait for the door there, drive out. If the doorway is not cleared in time the
  chair backs out and tries again; a lift that does not come is blocked and the stairs are taken.
- stairs: a storey is two flights with a half landing. Up (the SAHARA chair climbs backwards):
  rear to the flight, back to the first riser, tracks asked of MANA, up, wheels again on the
  landing. Down: nose to the flight, the question "go down?" answered by the user (and the yes
  passed to MANA), tracks, down, wheels. On the landings the chair finds itself from the
  stairwell's walls.

Every movement is a command to MANA's gate (`Robot.drive`, or Nav2's): nothing here reaches the
wheels by another way, and a stop of MANA's is waited out, never driven through.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from mana_sim.floor_graph import FloorGraph, Leg, NoRoute

TICK_S = 0.1
GAIN_M = 0.05  # _line(gaining=True): this much nearer the end is the chair still getting there
# _line's steering onto its line: per rad of heading off it, per m beside it, at most (rad/s)
LINE_YAW_GAIN, LINE_SIDE_GAIN, LINE_TURN_MAX = 1.5, 1.0, 0.3


def door_reach(off_m: float, door_m: float, p, v: float = 0.5, dt: float = 0.02) -> float:
    """How far from a doorway's middle line the chair reaches at most while any of it is in the
    doorway, driven in by _line along that line at v from off_m beside it, square to the door
    (its plane door_m ahead): its side, and a corner as it turns back onto the line. The top
    speed is the worst case (less way to come back onto the line before the door)."""
    e, th, s, most = off_m, 0.0, 0.0, 0.0
    while s < door_m + p.rear_m:
        if s >= door_m - p.front_m:
            most = max(most, abs(e) + p.half_width_m * math.cos(th) + p.front_m * abs(math.sin(th)))
        w = max(-LINE_TURN_MAX, min(LINE_TURN_MAX, -LINE_YAW_GAIN * th - LINE_SIDE_GAIN * e))
        th += w * dt
        e += v * math.sin(th) * dt
        s += v * math.cos(th) * dt
    return most


SPEED_STEP = 0.25  # one SLOW_DOWN or SPEED_UP of the user's speed with MANA (decision.SPEED_STEP)
ASK_DOWN = "Stairs down ahead. Say yes to go down on tracks"  # as MANA's own question
ASK_TURN = "Turn the chair round"  # in MANA's question at stairs up ahead (core: climb_reverse)


@dataclass(frozen=True)
class Profile:
    """The chair, as far as go_to needs to know it (defaults: the SAHARA chair)."""

    climbs_backwards: bool = True
    # MANA's gate takes a flight up by itself once it sees the stairs ahead (the SAHARA gate:
    # it turns the chair round, backs it to the first riser, brings the tracks down, climbs)
    half_width_m: float = 0.38
    gate_flights: bool = True
    # how near the nose goes to a flight's first riser while MANA is left to take it: the gate
    # turns the chair round where it stands, and its rear swings 0.79 m about the turning point
    nose_gap_m: float = 0.45
    # from base_link, on wheels: to the footrest's front, to the tracks' rear end, and to the
    # point the chair turns about on the spot (measured in Gazebo: 0.19 m ahead of base_link;
    # 0.22 m from 39 turns, 9 Dec: multifloor.launch.py gives go_to_node AMCL's turn_centre_x)
    front_m: float = 0.74
    rear_m: float = 0.46
    pivot_m: float = 0.19
    drive_mps: float = 0.5  # straight moves on wheels (into the lift, across a landing)
    back_mps: float = 0.25  # backwards on wheels
    creep_mps: float = 0.08  # against the first riser while the tracks come down
    stair_mps: float = 0.15  # on a flight, up
    down_mps: float = 0.12  # and down
    turn_rps: float = 0.6
    riser_gap_m: float = 0.44  # centre to the first riser when the tracks come down
    park_m: float = 0.55  # centre past the top edge before the wheels come back
    top_gap_m: float = 0.75  # centre before the top edge when the tracks come down to go down
    foot_clear_m: float = 1.3  # centre past the foot before the wheels come back
    level_rad: float = 0.09  # pitch under this on a landing, on wheels


@dataclass(frozen=True)
class Mana:
    """MANA's last decision, as the gate got it, and the user's own choices it holds
    (DriveRequest automatic, user_mode, user_speed): automatic mode or manual, and for manual
    mode the undercarriage and the speed, 0.25 to 1.0 of the top speed."""

    stop: bool = False
    reason: str = ""
    tracks: bool = False
    automatic: bool = True
    user_speed: float = 1.0
    user_tracks: bool = False
    # the decision was made for the way behind (DriveRequest.behind: the chair backing, or
    # standing after backing), and it holds the turn and the reverse too (DriveRequest.still)
    behind: bool = False
    still: bool = False


class Robot:
    """What go_to needs of the chair and the building. Positions are (x, y, yaw) in the map frame
    unless said otherwise; every method returns at once (the executor is ticked)."""

    def now(self) -> float:  # seconds, the simulation's clock
        raise NotImplementedError

    def pose(self) -> tuple[float, float, float] | None:  # from the localisation; None: not known
        raise NotImplementedError

    def odom(self) -> tuple[float, float, float]:  # drifts, never jumps: for short moves
        raise NotImplementedError

    def pose_spread(self) -> float:
        """m: how unsure the localisation is of its pose (its spread); 0: sure."""
        return 0.0

    def pitch(self) -> float:  # rad, the chassis
        raise NotImplementedError

    def mana(self) -> Mana:
        raise NotImplementedError

    def drive(self, v: float, w: float) -> None:  # one command to MANA's gate; repeat each tick
        raise NotImplementedError

    def command(self, name: str) -> None:  # to MANA: tracks, wheels, automatic, yes, no,
        # slower, faster (the user's speed, a step)
        raise NotImplementedError

    def on_tracks(self) -> bool | None:  # what the chair itself reports; None: changing over
        raise NotImplementedError

    def flight(self) -> str:  # the gate's flight phase; "" or "drive": it is not taking one
        return ""

    def nav_start(self, x: float, y: float, yaw: float | None) -> None:
        raise NotImplementedError

    def nav_state(self) -> str:  # "active", "reached", "failed"
        raise NotImplementedError

    def nav_cancel(self) -> None:
        raise NotImplementedError

    def nav_path(self) -> list[tuple[float, float]]:
        """Nav2's plan for the goal it is driving to now (map frame, from the chair on); []
        when there is none or it is not known."""
        return []

    def clear_costmaps(self) -> None:  # forget what the planner's sensors marked (a person
        pass  # gone by): before the same ways are tried again

    def clear_near(self, size_m: float) -> None:
        """Forget what the planner's sensors marked in a square size_m across round the chair:
        a person who walked through it leaves marks under its footprint that its own lidar,
        ahead, never clears, and Nav2 then finds no way from where it stands."""

    def relocalise(self, x: float, y: float, yaw: float) -> None:  # the chair is here, on
        pass  # this level's map: for a localisation that is told (AMCL's initial pose)

    def set_level(self, level: int, x: float, y: float, yaw: float) -> None:
        """The chair is now on this level, about here: its map, and the localisation started."""
        raise NotImplementedError

    def lift_call(self, connector: dict, level: int) -> None:
        raise NotImplementedError

    def lift_level(self, connector: dict) -> int | None:
        raise NotImplementedError

    def way_clear(self, depth_m: float, half_width_m: float, left_m: float = 0.0) -> bool | None:
        """Nothing nearer than depth_m ahead within half_width_m of the line left_m to the left
        of the chair's own, parallel to it (the lidar); None: no fresh scan."""
        raise NotImplementedError

    def sees_past(self, depth_m: float, half_width_m: float) -> bool | None:
        """Whether the lidar sees anything further than depth_m ahead within half_width_m of
        the chair's line (past an open door's plane); None: it cannot say."""
        return None

    def door_ahead(self, near_m: float, far_m: float) -> tuple[float, float, float] | None:
        """The doorway in the wall ahead, between near_m and far_m: (how far the chair is
        turned from square to the wall, left positive; where the opening's middle lies to the
        chair's left along the wall; its width). None: none found."""
        return None

    def wall_beside(self, left: bool, near_m: float, far_m: float) -> tuple | None:
        """The straight wall beside the chair on its left (or right), near_m to far_m ahead
        (the lidar): (its direction from the chair's heading, rad, left positive; its face's
        distance from the chair's line, m, left positive). None: none seen."""
        return None

    def wall_turn(self, near_m: float, far_m: float, half_width_m: float) -> float | None:
        """How far the chair is turned (rad, left positive) from square to the wall ahead of
        it, between near_m and far_m ahead and half_width_m either side; None: no one wall."""
        return None

    def box_fix(self, box: list[float], guess: tuple) -> tuple | None:  # x or y None: not seen
        """Where the chair is in a room with straight walls (the stairwell), from the lidar and
        a guess (x, y, yaw); None: not to be told now."""
        raise NotImplementedError

    def say(self, text: str, urgent: bool = False) -> None:
        raise NotImplementedError


class Blocked(Exception):
    """A leg could not be done; `edge` is what to leave out of the next route."""

    def __init__(self, edge: str, why: str):
        super().__init__(why)
        self.edge, self.why = edge, why


class Failed(Exception):
    """The trip cannot go on (and no other route would help)."""


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class GoTo:
    graph: FloorGraph
    robot: Robot
    level: int = 0
    profile: Profile = field(default_factory=Profile)
    use: tuple[str, ...] = ("lift", "stairs")
    auto_yes: bool = False  # answer the question before the stairs down by itself (test runs)
    nav_retries: int = 2
    max_reroutes: int = 8  # ways tried after a blocked one, before the trip fails
    retries: int = 2  # every way blocked: tried again this many times, retry_s apart
    retry_s: float = 15.0
    wait_s: float = 90.0  # a stop of MANA's is waited out this long before the way is blocked
    lift_wait_s: float = 120.0
    # the lift's door is taken to shut this long before it does (its open time: the
    # connector's open_s)
    door_margin_s: float = 1.0
    answer_wait_s: float = 120.0
    # Nav2 standing this near its goal for near_s (MANA holding it before a wall, the controller
    # not turning on the spot): go_to takes the last step itself
    near_m: float = 0.45
    # the localisation's own pose is told back to it after go_to's turns only while it is this
    # sure of it (pose_spread)
    sure_m: float = 0.3
    near_s: float = 3.0
    held_s: float = 6.0  # held by MANA this long without a break, a step short of a door hop's end
    stuck_s: float = (
        6.0  # Nav2 standing this long with MANA holding the chair: turned along the way
    )
    # Nav2 driving, its plan going round something on the chair's line, and MANA holding the
    # chair this long without a break (the thing in its lane, which Nav2's forward-only
    # controller keeps the nose on): go_to turns the chair the way the plan goes, or backs it
    # off, and gives the goal again (_unstick); this many times a goal, then the waiting and
    # another way as before. A plan straight on (someone Nav2 does not mark): waited for
    unstick_s: float = 8.0
    unsticks: int = 3
    back_off_m: float = 0.8
    look_m: float = 1.5  # how far on along Nav2's plan the chair is turned towards
    # the lane pass (_lane_pass): beside the thing the chair's line is this far (at most) off
    # the lane's middle when its nose reaches the thing; it backs at most lane_back_m for room
    lane_settled_m: float = 0.15
    lane_back_m: float = 1.5
    lane_thing_m: float = 0.3  # the thing's half length along the way (not known: a box's)
    # out of a climb facing the flight's top edge: backed until the point it turns about is the
    # reach of its front corners and this much more from the edge, before any turn
    edge_margin_m: float = 0.3
    off_top_max_m: float = 2.0  # a point this near is backed to; never further (landing 2.5 m)

    state: str = "idle"  # idle, running, asking, arrived, failed, cancelled
    trips: int = 0  # how many were asked for
    goal: str = ""
    text: str = ""
    legs: list[Leg] = field(default_factory=list)
    leg: int = 0
    reroutes: int = 0
    blocked: set[str] = field(default_factory=set)
    stepwise: set[int] = field(default_factory=set)  # levels driven junction by junction
    cuts: dict[str, set[str]] = field(default_factory=dict)  # piece -> its junctions not reached
    events: list[tuple[float, str]] = field(default_factory=list)
    _run: object = None
    _answer: bool | None = None
    _yes_at: float = -math.inf  # when MANA's question was last answered
    _frame: tuple | None = None  # (map pose, odom pose) when the chair was last placed
    _held: bool = False  # the choice of wheels or tracks is held with MANA (_hold)
    _user: Mana | None = None  # the user's choices as MANA had them before the hold (_hold)
    _down_yes: bool = False  # the user has said yes to the stairs down being taken (_ask_down)
    _go_on: bool = False  # lined up before a flight: MANA's question to turn round is answered
    _retries: int = 0  # times every way was blocked and tried again
    # (top, foot) of the last flight a stairs-up leg climbed, until the next drive starts by it
    _climbed: tuple | None = None

    # ---- the user's side
    def start(self, text: str) -> bool:
        name = self.graph.find(text)
        if self.state in ("running", "asking"):
            self.cancel()
        self.trips += 1
        if name is None:
            self.goal, self.state = text.strip(), "failed"
            self._note(f"I do not know a place called {text.strip()}", urgent=True)
            return False
        self.goal, self.state, self.reroutes, self.blocked = name, "running", 0, set()
        self.stepwise, self.cuts, self._retries = set(), {}, 0
        self.legs, self.leg, self._answer = [], 0, None
        self._user, self._down_yes, self._climbed = None, False, None
        # a placement left by a trip that was cancelled or failed is not where the chair is now
        # (it may have been driven since): the localisation is in charge until the next (#514)
        self._frame = None
        self._run = self._trip(name)
        return True

    def cancel(self) -> None:
        if self.state in ("running", "asking"):
            self.robot.nav_cancel()
            self.robot.drive(0.0, 0.0)
            self._release()
            self.state, self._run, self._frame = "cancelled", None, None
            self._note("Stopped. The trip is cancelled")

    def answer(self, yes: bool) -> None:
        if self.state == "asking":
            self._answer = yes

    def tick(self) -> None:
        if self._run is None:
            return
        try:
            next(self._run)
        except StopIteration:
            self._run = None
        except Failed as e:
            self.robot.nav_cancel()
            self.robot.drive(0.0, 0.0)
            self._release()
            self.state, self._run, self._frame = "failed", None, None
            self._note(str(e), urgent=True)

    def status(self) -> dict:
        return {
            "state": self.state,
            "trip": self.trips,
            "goal": self.goal,
            "level": self.level,
            "leg": self.leg,
            "legs": [f"{leg.kind} {leg.level}>{leg.to_level} {leg.goal.name}" for leg in self.legs],
            # each leg's points (its start, then the nodes it passes), for a map of the route
            "route": [
                {
                    "kind": leg.kind,
                    "level": leg.level,
                    "to": leg.to_level,
                    "pts": [[round(n.x, 2), round(n.y, 2)] for n in (leg.start, *leg.nodes) if n],
                }
                for leg in self.legs
            ],
            "text": self.text,
            "reroutes": self.reroutes,
            "blocked": sorted(self.blocked),
        }

    def _note(self, text: str, urgent: bool = False) -> None:
        self.text = text
        self.events.append((self.robot.now(), text))
        self.robot.say(text, urgent)

    # ---- the trip
    def _trip(self, goal: str):
        r = self.robot
        while True:
            here = self._here() or r.pose()
            if here is None:
                yield from self._until(lambda: r.pose() is not None, 30.0)
                here = r.pose()
                if here is None:
                    raise Failed("I do not know where I am")
            try:
                self.legs = self.graph.route(
                    self.level,
                    here[0],
                    here[1],
                    goal,
                    self.blocked,
                    self.use,
                    direct=self.level not in self.stepwise,
                    cut=self.cuts.get(self.graph.piece(self.level, here[0], here[1]), ()),
                )
            except NoRoute:
                why = f" ({', '.join(sorted(self.blocked))} blocked)" if self.blocked else ""
                # (only corridor pieces: a lift or stairs given up stays given up this trip)
                stops = tuple(f"{c}@" for c in self.graph.connectors)
                pieces = self.blocked and all(
                    "@" in b and not any(c in b for c in stops) for b in self.blocked
                )
                if not pieces or self._retries >= self.retries:
                    raise Failed(f"There is no way to {self._name(goal)}{why}") from None
                # every way blocked: what blocked them may have moved on (people in a corridor
                # MANA waited for): after a while the same ways again, never round for good
                self._retries += 1
                self._note(f"No other way{why}. Trying again in {self.retry_s:.0f} seconds")
                yield from self._until(lambda: False, self.retry_s)
                self.blocked, self.cuts = set(), {}
                self.robot.clear_costmaps()
                continue
            self._note(self._plan_words(goal))
            try:
                for i, leg in enumerate(self.legs):
                    self.leg = i
                    nxt = self.legs[i + 1] if i + 1 < len(self.legs) else None
                    if leg.kind == "drive":
                        yield from self._drive(leg, nxt)
                    elif leg.kind == "lift":
                        yield from self._lift(leg)
                    else:
                        yield from self._stairs(leg)
                self._release()
                self.state, self._frame = "arrived", None
                self._note(f"You have arrived at {self._name(goal)}")
                return
            except Blocked as b:
                r.nav_cancel()
                r.drive(0.0, 0.0)
                self._release()
                if b.edge.startswith("level "):
                    self.stepwise.add(int(b.edge.split()[1]))
                else:
                    self.blocked.add(b.edge)
                self.reroutes += 1
                if self.reroutes > self.max_reroutes:  # never round and round for good
                    raise Failed(f"{b.why}. I found no other way to {self._name(goal)}") from None
                self._note(f"{b.why}. Looking for another way")

    def _name(self, place: str) -> str:
        return "the point on the map" if place == "map_point" else place.replace("_", " ")

    def _plan_words(self, goal: str) -> str:
        parts = []
        for leg in self.legs:
            if leg.kind == "lift":
                parts.append(f"the lift to {self.graph.levels[leg.to_level]['name']}")
            elif leg.kind == "stairs" and (not parts or not parts[-1].startswith("the stairs")):
                parts.append("the stairs " + ("up" if leg.to_level > leg.level else "down"))
        by = " by " + ", then ".join(parts) if parts else ""
        return f"Going to {self._name(goal)}{by}"

    # ---- small steps, shared
    def _until(self, done, seconds: float):
        """Wait (commanding nothing) until done() or the time is up; the result is done()."""
        t0 = self.robot.now()
        while not done() and self.robot.now() - t0 < seconds:
            yield
        return bool(done())

    def _stood(self, seconds: float):
        """A stop() for a move: MANA has held the chair for this long without a break."""
        since = [None]

        def held() -> bool:
            if not self.robot.mana().stop:
                since[0] = None
                return False
            since[0] = self.robot.now() if since[0] is None else since[0]
            return self.robot.now() - since[0] >= seconds

        return held

    def _hold(self) -> None:
        """In a stairwell the choice of wheels or tracks is go_to's, held with MANA as the
        user's (UserCommand WHEELS: MANA's manual mode, on wheels). MANA's stops and its
        question before stairs down hold as ever. What it does not do then is start a flight by
        itself while the chair is still coming through the door or being lined up on a landing:
        its gate turns the chair round where it stands and backs it up the flight."""
        if not self._held:
            self._held = True
            # what is to be put back: read before go_to changes any of it, at every hold, since
            # the user may choose another speed between two holds of a trip (#513). Only the
            # mode lent to MANA's gate for a flight (_release(automatic=True)) is not read
            # again: it is the user's from before the flight that the next release puts back
            now = self.robot.mana()
            if self._user is not None:
                now = Mana(
                    automatic=self._user.automatic,
                    user_speed=now.user_speed,
                    user_tracks=self._user.user_tracks,
                )
            self._user = now
            self.robot.command("wheels")
            # and the user's speed at its lowest (a quarter of the top speed): MANA's stop
            # distance grows with the speed it allows, 1.47 m at the user's full speed, and on
            # a landing 2.5 m deep everything is nearer than that; 0.94 m then. Only the steps
            # that change it: the core does not go below the lowest, and as many go back after
            for _ in range(self._steps()):
                self.robot.command("slower")

    def _steps(self) -> int:
        """The user's speed in steps above the lowest."""
        return max(0, round((self._user.user_speed - SPEED_STEP) / SPEED_STEP))

    def _release(self, automatic: bool = False) -> None:
        """The user's speed and mode as they were before the hold: the steps taken off given
        back, AUTOMATIC only to a user who was in automatic mode, and to one in manual mode on
        tracks the tracks (held, it was on wheels). automatic: MANA's own choice whatever the
        user's, for a flight its gate takes (it takes none in manual mode); the next hold and
        release put the user's mode back."""
        if self._held:
            self._held = False
            for _ in range(self._steps()):
                self.robot.command("faster")
            if automatic or self._user.automatic:
                self.robot.command("automatic")
            elif self._user.user_tracks:
                self.robot.command("tracks")
            if not automatic:  # all put back: the next hold reads the user's choices afresh
                self._user = None

    def _place(self, x: float, y: float, yaw: float) -> None:
        """The chair is at this map pose now: later moves are measured from here by odometry."""
        self._frame = ((x, y, yaw), self.robot.odom())

    def _here(self) -> tuple[float, float, float] | None:
        """The map pose by odometry since the chair was last placed (lift, stairwell)."""
        if self._frame is None:
            return None
        (mx, my, myaw), (ox, oy, oyaw) = self._frame
        x, y, yaw = self.robot.odom()
        d = myaw - oyaw
        c, s = math.cos(d), math.sin(d)
        dx, dy = x - ox, y - oy
        return mx + c * dx - s * dy, my + s * dx + c * dy, wrap(yaw + d)

    def _turn(self, yaw: float, seconds: float = 40.0):
        """On the spot to a map heading (by odometry). MANA lets a stopped chair turn. Its
        gate holds a turn that would take a corner of the chair into something beside it: not
        turning for 3 s, the chair is turned the other way round; held that way too, not."""
        p, r = self.profile, self.robot
        t0 = last = r.now()
        at, way, flips = self._here()[2], 0.0, 0
        while r.now() - t0 < seconds:
            h = self._here()[2]
            err = wrap(yaw - h)
            if abs(err) < 0.04:
                r.drive(0.0, 0.0)
                return True
            if abs(wrap(h - at)) > 0.05:
                at, last = h, r.now()
            elif r.now() - last > 3.0:
                if flips == 2:
                    break
                flips, last = flips + 1, r.now()
                way = -math.copysign(1.0, way or err)
            if way and way * err < 0:
                err += way * 2 * math.pi  # the long way round
            w = max(-p.turn_rps, min(p.turn_rps, 2.0 * err))
            r.drive(0.0, w if abs(err) > 0.15 else math.copysign(0.15, err))
            yield
        r.drive(0.0, 0.0)
        return False

    def _line(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        seconds: float,
        stop=None,
        gaining=False,
        still=False,
    ):
        """Along the line through (x, y) with heading yaw, forwards (v > 0) or backwards, until
        the chair has passed (x, y) along it, within seconds; stop(): give up now. True: there.
        gaining: within seconds of the chair last coming GAIN_M nearer, so that a crawl MANA
        lets (D21 behind) is not given up while it still gets there. still: while MANA stops
        the chair going on, no steering on the spot either (beside a thing in a narrow lane, a
        turn there swings a corner towards it)."""
        t0, held, last = self.robot.now(), 0.0, self.robot.now()
        best = math.inf
        c, s = math.cos(yaw), math.sin(yaw)
        # the time MANA holds the chair (up to wait_s) is not the move's own
        while self.robot.now() - t0 < seconds + min(held, self.wait_s):
            now = self.robot.now()
            if v > 0 and self.robot.mana().stop:
                held += now - last
            last = now
            hx, hy, hyaw = self._here()
            ahead = ((x - hx) * c + (y - hy) * s) * math.copysign(1.0, v)
            if ahead <= 0.0:
                self.robot.drive(0.0, 0.0)
                return True
            if gaining and ahead < best - GAIN_M:
                best, t0 = ahead, now
            if stop is not None and stop():
                break
            side = -(hx - x) * s + (hy - y) * c  # left of the line: positive
            steer = LINE_YAW_GAIN * wrap(yaw - hyaw) - LINE_SIDE_GAIN * side * math.copysign(1.0, v)
            speed = v if ahead > 0.3 else math.copysign(max(0.08, abs(v) * ahead / 0.3), v)
            if v > 0 and not self._go_on and self._asked_to_turn():
                # MANA has stopped the chair before stairs up and asks for the turn round. Its
                # gate takes "go on" for the answer and turns the chair round where it stands:
                # not said before the chair is lined up for the flight (_climb_by_gate)
                speed = 0.0
            if still and v > 0 and self.robot.mana().stop:
                speed = steer = 0.0
            self.robot.drive(speed, max(-LINE_TURN_MAX, min(LINE_TURN_MAX, steer)))
            yield
        self.robot.drive(0.0, 0.0)
        return False

    # ---- drive: Nav2 on this level's map
    def _drive(self, leg: Leg, nxt: Leg | None):
        """One Nav2 goal as far as the next doorway (or the leg's end); a doorway is driven
        straight through (_through). If a goal fails, the level is driven junction by junction
        from then on, so that the piece that cannot be passed is known and left out."""
        r, pivot = self.robot, self.profile.pivot_m
        steps = leg.level in self.stepwise
        nodes, hops = leg.nodes, leg.hops
        if self._climbed is not None and nodes:
            yield from self._off_the_top(nodes[0])
        i, passed = 0, None  # passed: a junction Nav2 had no way to, left out for the next
        while i < len(nodes):
            if hops[i] == "door":
                yield from self._through(leg, i, nxt)
                i += 1
                continue
            j = i  # the Nav2 goal: the last point before a doorway, or one point at a time
            while not steps and j + 1 < len(nodes) and hops[j + 1] != "door":
                j += 1
            node = nodes[j]
            here = self._here() or r.pose()
            if nxt is not None and nxt.kind == "stairs" and j + 1 == len(nodes):
                if here and self.graph.within(node, here[0], here[1]):
                    return  # on the stairwell's landing already: the stairs leg lines it up
            yaw = node.yaw
            if j + 1 < len(nodes):  # a doorway next: face it
                yaw = math.atan2(nodes[j + 1].y - node.y, nodes[j + 1].x - node.x)
            elif nxt is not None and nxt.kind == "stairs":
                yaw = self._stairs_yaw(nxt)
            # Nav2 ends heading the way it comes. Facing a door, the lift or a wall at the
            # end is go_to's own turn: from the corridor's middle the nose is then within
            # MANA's stop distance of the wall, MANA holds the chair (it lets a stopped
            # chair turn) and Nav2's controller does not turn on the spot. The goal is
            # set so that the turn, about a point ahead of base_link, ends on the place
            frm = nodes[j - 1] if j > 0 else leg.start
            far = math.hypot(node.x - frm.x, node.y - frm.y) > 0.3
            way = math.atan2(node.y - frm.y, node.x - frm.x) if far else None
            gx, gy = node.x, node.y
            if way is not None and yaw is not None:
                gx += pivot * (math.cos(yaw) - math.cos(way))
                gy += pivot * (math.sin(yaw) - math.sin(way))
            placed = self._here()
            here = placed or r.pose()
            near = here and math.hypot(here[0] - node.x, here[1] - node.y) < self.near_m
            if here and not near and self._off_the_way(here, nodes[i:j], (gx, gy), 0.6):
                # nor at the start: a chair facing away from its way it swings round forwards,
                # nose to the corridor's wall, where MANA stops it (Gazebo, t14). Round on the
                # spot first, where the chair stands
                self._place(*here)
                unsure = placed is None and r.pose_spread() > self.sure_m
                yield from self._turn(self._way_on(here, nodes[i:j], (gx, gy)))
                if unsure:
                    # the place was the localisation's own while it was unsure (spread 1 m: it
                    # had jumped 2.3 m off the chair in the corridor by the lift). Told back to
                    # it, sure, that place stayed: every Nav2 plan then started 2.4 m off, in
                    # the counter's inflation (Gazebo, 9 Dec). It finds the chair again itself
                    self._frame = None
            if self._frame is not None:
                # after go_to's own moves the localisation is told where they left the chair
                # (where it had the chair before them, and the odometry since): it lags turns
                # on the spot, 0.2 m after one and 1.2 m after three (Gazebo, 5 Dec)
                # and Nav2 is given no goal before it has taken that place: its planner starts
                # from where the localisation has the chair (Gazebo, t14: 5.6 m away 0.8 s
                # after it was told, "Start occupied")
                told = self._here()
                r.relocalise(*told)
                yield from self._until(lambda: False, 0.5)
                yield from self._until(lambda at=told: self._agrees(r.pose(), at), 10.0)
            self._frame = None  # the localisation is in charge
            here = r.pose()
            if not (here and math.hypot(here[0] - node.x, here[1] - node.y) < self.near_m):
                try:
                    yield from self._nav(leg, (gx, gy), way, j if steps else None, nodes[i:j])
                except Blocked as b:
                    # junction by junction: a junction is a point to pass, not a place to
                    # stand. Something lying on it (in Nav2's costmap by MANA's floor finder)
                    # leaves no goal there: on to the next point, round the thing. No way to
                    # that one either: it is the piece before the junction that is blocked
                    on = j + 1 < len(nodes) and hops[j + 1] != "door"
                    if passed is not None or not (steps and node.kind == "junction" and on):
                        raise passed or b from None
                    passed, i = b, j + 1
                    continue
                passed = None
                here = r.pose()
            door_next = j + 1 < len(nodes) and hops[j + 1] == "door"
            if here is not None and not (door_next and i == j and i == 0 and near):
                # the last step and the turn: go_to's own moves (starting at a room's place
                # they are the door hop's: it may have to leave rear first)
                want = here[2] if yaw is None else yaw
                off = math.hypot(here[0] - node.x, here[1] - node.y)
                if off > 0.12 or abs(wrap(want - here[2])) >= 0.1:
                    self._place(*here)
                    yield from self._to(node.x, node.y, want)
            i = j + 1

    @staticmethod
    def _agrees(pose: tuple | None, told: tuple) -> bool:
        return (
            pose is not None
            and math.hypot(pose[0] - told[0], pose[1] - told[1]) < 0.3
            and abs(wrap(pose[2] - told[2])) < 0.3
        )

    def _nav(self, leg: Leg, xy: tuple, yaw: float | None, step: int | None, via=()):
        """A Nav2 goal, given again after a stop of MANA's; Blocked when Nav2 cannot do it.
        Standing a step short of the goal (MANA holding the chair before a wall, the controller
        not turning on the spot) counts as there: the last step is go_to's own. Standing
        elsewhere with MANA holding the chair (swung at a wall on its way round something):
        go_to turns it along the way, through the points `via`, and gives the goal again."""
        r = self.robot
        tries = turns = unstuck = 0
        axis = None
        self._release()
        while True:
            r.nav_start(xy[0], xy[1], yaw)
            at, since, turned = r.odom(), r.now(), False
            held = None  # since when MANA has stopped the chair without a break
            ahead = None  # and for the way on
            while r.nav_state() == "active":
                here, now = r.pose(), r.odom()
                held = (held or r.now()) if r.mana().stop else None  # any stop: the give-up
                ahead = (ahead or r.now()) if self._stopped_ahead() else None
                if (
                    ahead is not None
                    and r.now() - ahead > self.unstick_s
                    and unstuck < self.unsticks
                    and here is not None
                    and math.hypot(here[0] - xy[0], here[1] - xy[1]) >= self.near_m
                    # (turned towards the plan once already, it may run along the chair now)
                    and (self._plan_side(here) != 0.0 or axis is not None)
                ):
                    plan = self.robot.nav_path()  # Nav2's way round, kept past the cancel
                    r.nav_cancel()
                    unstuck, turned = unstuck + 1, True
                    # the line the chair was held on first (facing the thing), for a lane pass
                    # once a turn towards the plan has not got it round (_unstick)
                    axis = here[2] if unstuck == 1 else axis
                    yield from self._unstick(here, via, xy, plan, axis if unstuck > 1 else None)
                    break
                if held is not None and r.now() - held > self.wait_s:
                    # Nav2 keeps driving into MANA's stop (something it does not see): the goal
                    # ends here, and the waiting and the other way below take over
                    r.nav_cancel()
                    break
                moved = math.hypot(now[0] - at[0], now[1] - at[1]) > 0.03
                if moved or abs(wrap(now[2] - at[2])) > 0.05 or here is None:
                    at, since = now, r.now()
                elif (
                    r.now() - since > self.near_s
                    and math.hypot(here[0] - xy[0], here[1] - xy[1]) < self.near_m
                ):
                    r.nav_cancel()
                    return
                elif r.now() - since > self.stuck_s and r.mana().stop and turns < 4:
                    if self._off_the_way(here, via, xy):
                        r.nav_cancel()
                        turns, turned = turns + 1, True
                        yield from self._face_the_way(here, via, xy)
                        break
                    since = r.now()
                yield
            if turned:
                continue
            if r.nav_state() == "reached":
                return
            # not reached: a stop of MANA's (someone in the way) is waited out and the goal
            # given again; a way Nav2 cannot find or follow is blocked
            here = r.pose()
            if r.mana().stop and turns < 4 and here and self._off_the_way(here, via, xy):
                # held before something that is not on its way (the wall it faces after a
                # door): that stop is not over by waiting
                turns += 1
                yield from self._face_the_way(here, via, xy)
                continue
            tries += 1
            gone = tries > self.nav_retries
            if not gone and self._stopped_ahead():
                self._note(f"Waiting: {r.mana().reason}")
                gone = not (yield from self._until(lambda: not self._stopped_ahead(), self.wait_s))
            if gone:
                raise Blocked(self._piece(leg, step), self._blocked_words(leg))
            if tries == self.nav_retries:
                # the last try: all that the planner's sensors marked is forgotten first (people
                # who walked through the lobby left marks across the way to the corridor: Nav2
                # had "no valid path" and the lift was given up; Gazebo, 9 Dec). MANA's things
                # come back as soon as its 3D camera sees them again
                r.clear_costmaps()
            else:
                r.clear_near(2.0)  # Nav2 failed: nothing marked under the chair holds it again
            yield from self._until(lambda: False, 2.0)  # the costmaps catch up

    def _stopped_ahead(self) -> bool:
        """MANA stops the chair going on: any stop but one decided for the way behind
        (DriveRequest.behind), which it keeps while the chair stands after backing (two_way: the
        way last asked) and lets go of once Nav2 asks to go forward again. Not the reason's
        words: the core says "Obstacle behind" for a thing ahead while something behind is near
        too (decision: a report ahead never replaces one beside or behind; review of #415)."""
        m = self.robot.mana()
        return m.stop and not m.behind

    def _off_the_way(self, here: tuple, via, goal: tuple, by: float = 0.3) -> bool:
        return abs(wrap(self._way(here, via, goal) - here[2])) > by

    def _face_the_way(self, here: tuple, via, goal: tuple):
        """go_to's own turn on the spot, along the way on (MANA lets a stopped chair turn)."""
        self._place(*here)
        yield from self._turn(self._way(here, via, goal))
        self._frame = None

    def _way(self, here: tuple, via, goal: tuple) -> float:
        """The heading along the way on: Nav2's plan, while it drives one (round what its
        costmaps hold, MANA's obstacles among them), else the route's points (_way_on)."""
        on = self._plan_way(here)
        return self._way_on(here, via, goal) if on is None else on

    def _plan_way(self, here: tuple, pts=None) -> float | None:
        """The heading from the chair to the point of Nav2's plan (pts: a plan kept) look_m on
        from the chair (past the point of it nearest the chair); None: no plan, or its end is
        under 0.3 m off."""
        pts = self.robot.nav_path() if pts is None else pts
        if len(pts) < 2:
            return None
        k = min(range(len(pts)), key=lambda i: math.dist(pts[i], here[:2]))
        to = next((q for q in pts[k:] if math.dist(q, here[:2]) >= self.look_m), pts[-1])
        if math.dist(to, here[:2]) < 0.3:
            return None
        return math.atan2(to[1] - here[1], to[0] - here[0])

    def _plan_side(self, here: tuple, pts=None, reach_m: float = 3.0, lane_m: float = 0.3):
        """Which way Nav2's plan (pts: a plan kept) leaves the chair's lane (its line straight
        on, lane_m a side) within reach_m along it: 1.0 left, -1.0 right, 0.0 not (or no plan):
        round something on the chair's line that its costmaps hold."""
        pts = self.robot.nav_path() if pts is None else pts
        if len(pts) < 2:
            return 0.0
        c, s = math.cos(here[2]), math.sin(here[2])
        k = min(range(len(pts)), key=lambda i: math.dist(pts[i], here[:2]))
        went, prev = 0.0, pts[k]
        for q in pts[k:]:
            went += math.dist(q, prev)
            prev = q
            if went > reach_m:
                break
            dx, dy = q[0] - here[0], q[1] - here[1]
            left = -dx * s + dy * c
            if dx * c + dy * s > 0.0 and abs(left) > lane_m:
                return math.copysign(1.0, left)
        return 0.0

    def _unstick(self, here: tuple, via, goal: tuple, plan: list, axis: float | None = None):
        """MANA has held the chair for unstick_s while Nav2 drove round something on its line:
        the thing is in the chair's lane, and Nav2's controller, forward only, keeps the nose on
        it. Round on the spot towards Nav2's way round (plan, kept), a little past it, until
        MANA lets the chair go (it lets a stopped chair turn). Still held (a wall the other way
        too: Gazebo, 9 Dec, a box before the lift's door): round as it stood and back_off_m
        straight back (MANA looks behind a backing chair and stops it there too), so that Nav2's
        way round begins before MANA's stop distance; then towards the plan again. Nothing MANA
        stops for is driven at: only turns on the spot and a move away from it."""
        r = self.robot
        self._note(f"Held: {r.mana().reason}. Finding a way round")
        self._place(*here)
        if axis is not None:
            # turned towards the plan before and held again (the nose swung at a wall or the
            # thing: a narrow corridor): back onto the line it was first held on, and the lane
            # pass from there
            yield from self._turn(axis, 15.0)
            if (yield from self._lane_pass(plan)):
                r.drive(0.0, 0.0)
                self._frame = None
                return
            here = self._here()
        way = self._plan_way(here, plan)
        way = self._way_on(here, via, goal) if way is None else way
        off = wrap(way - here[2])
        side = self._plan_side(here, plan) or (1.0 if off >= 0.0 else -1.0)
        if not (yield from self._sweep(side, max(0.0, side * off) + 0.3)):
            yield from self._turn(here[2], 15.0)
            if (yield from self._lane_pass(plan)):
                r.drive(0.0, 0.0)
                self._frame = None
                return
            yield from self._back_off(here[2])
            hx, hy, _ = self._here()
            on = self._plan_way((hx, hy, here[2]), plan)
            if on is not None and abs(wrap(on - here[2])) > 0.1:
                yield from self._turn(on, 15.0)
        r.drive(0.0, 0.0)
        self._frame = None

    @staticmethod
    def _plan_widest(here: tuple, plan: list, reach_m: float = 4.0):
        """The point of Nav2's plan (kept) furthest beside the chair's line within reach_m on
        along it: (how far on, how far beside, left positive); None: no plan."""
        c, s = math.cos(here[2]), math.sin(here[2])
        best = None
        for qx, qy in plan:
            dx, dy = qx - here[0], qy - here[1]
            on, beside = dx * c + dy * s, -dx * s + dy * c
            if 0.0 < on <= reach_m and (best is None or abs(beside) > abs(best[1])):
                best = (on, beside)
        return best

    @staticmethod
    def _merge_m(beside: float, settled: float, v: float, dt: float = 0.05) -> float:
        """How far along a line _line drives a chair standing `beside` it and parallel to it,
        at v, before it is within `settled` of the line (_line's own steering)."""
        e, th, s = abs(beside), 0.0, 0.0
        while e > settled and s < 20.0:
            w = max(-0.3, min(0.3, -1.5 * th + 1.0 * e))
            th += w * dt
            e -= v * math.sin(th) * dt
            s += v * math.cos(th) * dt
        return s

    def _lane_pass(self, plan: list):
        """The thing on the chair's line is in a narrow corridor (Gazebo, 9 Dec, replan: a box
        in floor 3's corridor, 1.2 m lanes beside it): turned towards Nav2's way round, the nose
        meets a wall or a door's jamb within MANA's stop distance, and the controller swings it
        there. go_to passes it itself, every move through MANA's gate: the user's speed at its
        lowest (MANA's stop distance 0.94 m, _hold), back along the line for room if needed,
        then _line onto the middle of the lane Nav2's plan takes (its point furthest beside the
        line), settled there by the time the nose reaches the thing, and on past it by the
        chair's rear. False: no plan beside the line, or no room behind to start from (MANA
        stopped the backing): the caller goes on as before (back off, then the wait)."""
        p = self.profile
        here = self._here()
        wide = self._plan_widest(here, plan)
        if wide is None or abs(wide[1]) < p.half_width_m:
            return False
        on, beside = wide
        hx, hy, h0 = here
        c, s = math.cos(h0), math.sin(h0)
        v = p.drive_mps * 0.5
        self._note("Passing it in the lane beside it")
        self._hold()
        try:
            need = self._merge_m(beside, self.lane_settled_m, v) + p.front_m + self.lane_thing_m
            back = max(0.0, need - on)
            if back > self.lane_back_m:
                return False
            if back > 0.0:
                to = (hx - back * c, hy - back * s)
                yield from self._line(
                    *to, h0, -p.back_mps, back / p.back_mps + 4.0, self._stood(2.0)
                )
                bx, by, _ = self._here()
                if (hx - bx) * c + (hy - by) * s < back - 0.1:
                    return False  # held short behind: no room to come across before the thing
            # the lane's middle line, past the thing by the chair's rear and a little
            past = on + self.lane_thing_m + p.rear_m + 0.3
            lx, ly = hx + past * c - beside * s, hy + past * s + beside * c
            return (yield from self._line(lx, ly, h0, v, (past + back) / v + 20.0, still=True))
        finally:
            self._release()

    def _back_off(self, yaw: float):
        """back_off_m straight back along heading yaw (the chair placed: _place); MANA looks
        behind a backing chair and stops it there too."""
        p, d = self.profile, self.back_off_m
        hx, hy, _ = self._here()
        to = (hx - d * math.cos(yaw), hy - d * math.sin(yaw))
        yield from self._line(*to, yaw, -p.back_mps, d / p.back_mps + 4.0)
        self.robot.drive(0.0, 0.0)

    def _sweep(self, side: float, most: float, seconds: float = 20.0):
        """On the spot to the left (side 1) or right, until MANA has let the chair go for half a
        second, or it has turned `most` rad (a turn the gate holds: until the time is up). True:
        MANA lets it go."""
        r, p = self.robot, self.profile
        start, t0, free = self._here()[2], r.now(), None
        while r.now() - t0 < seconds:
            if self._stopped_ahead():
                free = None
            else:
                free = r.now() if free is None else free
                if r.now() - free >= 0.5:
                    break
            if abs(wrap(self._here()[2] - start)) >= most:
                break
            r.drive(0.0, side * min(p.turn_rps, 0.3))
            yield
        r.drive(0.0, 0.0)
        return not self._stopped_ahead()

    @staticmethod
    def _way_on(here: tuple, via, goal: tuple) -> float:
        """The heading along the way from where the chair is: towards the end of the piece of
        the line through `via` and on to the goal that it is nearest to (the next point when
        that end is within 0.8 m)."""
        pts = [(n.x, n.y) for n in via] + [goal]
        k_best, best = 0, math.inf
        for k in range(1, len(pts)):
            (ax, ay), (bx, by) = pts[k - 1], pts[k]
            ex, ey = bx - ax, by - ay
            ll = ex * ex + ey * ey
            u = 0.0 if ll < 1e-9 else ((here[0] - ax) * ex + (here[1] - ay) * ey) / ll
            u = max(0.0, min(1.0, u))
            d = math.hypot(here[0] - ax - u * ex, here[1] - ay - u * ey)
            if d <= best + 1e-9:  # of two as near, the later piece
                k_best, best = k, d
        while k_best + 1 < len(pts) and math.dist(pts[k_best], here[:2]) < 0.8:
            k_best += 1
        to = pts[k_best]
        return math.atan2(to[1] - here[1], to[0] - here[0])

    def _through(self, leg: Leg, i: int, nxt: Leg | None):
        """Straight through a doorway, from the point on its line where the chair stands to
        the one on the other side: square to the door, so that no door post is in MANA's lane.
        A stop of MANA's is waited out; a doorway that stays shut to the chair is blocked."""
        r = self.robot
        a = leg.start if i == 0 else leg.nodes[i - 1]
        b = leg.nodes[i]
        here = self._here() or r.pose()
        if here is None:
            raise Blocked(leg.edges[i], "I lost my place at a door")
        self._place(*here)
        last_hop = i + 1 == len(leg.nodes)
        if last_hop and nxt is not None and nxt.kind == "stairs":
            self._hold()  # into the stairwell: MANA sees the stairs from its door
        yaw = math.atan2(b.y - a.y, b.x - a.x)
        head, v = yaw, self.profile.drive_mps * 0.6
        # out of doors (a crossing, a ramp: junction to junction) there is no doorway to find
        outside = a.kind == "junction" and b.kind == "junction"
        if (yield from self._onto(a, yaw)):
            if not outside:
                yield from self._at_door(a, yaw)
        else:
            # no room to turn round here (a door's leaf or furniture beside the chair: MANA's
            # gate holds the turn both ways). Out as it came in, its back to the door
            head, v = wrap(yaw + math.pi), -self.profile.back_mps
            if not (yield from self._turn(head)):
                raise Blocked(leg.edges[i], self._blocked_words(leg))
        last, at, held = r.now(), self._here(), None
        # a long hop out of doors (the entrance ramp: 9.9 m) is steered by odometry from one
        # placement: 3 degrees out there is 0.5 m off at its end. A straight wall along it
        # (the graph's guide) places the chair again, across the line and in heading, from
        # the lidar as it passes
        guide = self.graph.guides.get(leg.edges[i]) if outside and head == yaw else None
        for _ in self._line(b.x, b.y, head, v, 600.0):
            if guide is not None:
                self._by_guide(guide, head)
            here = self._here()
            if math.hypot(here[0] - at[0], here[1] - at[1]) > 0.1:
                at, last = here, r.now()
            if r.now() - last > self.wait_s:
                r.drive(0.0, 0.0)
                raise Blocked(leg.edges[i], self._blocked_words(leg))
            # a step short of the far point with MANA holding the chair (a room's furniture
            # ahead, the corridor's far wall): as near as it lets the chair go
            held = (held or r.now()) if r.mana().stop else None
            off = math.hypot(here[0] - b.x, here[1] - b.y)
            if held is not None and off < self.near_m and r.now() - held > self.held_s:
                r.drive(0.0, 0.0)
                break
            yield
        end = b.yaw
        if last_hop and nxt is not None and nxt.kind == "stairs":
            end = self._stairs_yaw(nxt)
        else:
            self._release()  # out of the stairwell
        if end is not None and last_hop and head == yaw:
            yield from self._turn(end)

    def _by_guide(self, guide: tuple, head: float) -> None:
        """Place the chair again from the guide wall beside it (its face from (x0, y0) to
        (x1, y1)), when the lidar sees a straight wall where that one should be: at least 1 m
        of it in view, within 0.4 m and 0.15 rad of where the placement has it."""
        p = self.profile
        (x0, y0), (x1, y1) = guide
        ux, uy = x1 - x0, y1 - y0
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        if ux * math.cos(head) + uy * math.sin(head) < 0.0:
            x0, y0, ux, uy = x1, y1, -ux, -uy  # along the way the chair goes
        nx, ny = -uy, ux  # to the left of that way
        hx, hy, hyaw = self._here()
        along = (hx - x0) * ux + (hy - y0) * uy
        across = (hx - x0) * nx + (hy - y0) * ny  # < 0: the wall on the chair's left
        near, far = p.front_m, 4.0
        if min(along + far, n) - max(along + near, 0.0) < 1.0:
            return  # not 1 m of it in the lidar's view beside the chair
        seen = self.robot.wall_beside(across < 0.0, near, far)
        if seen is None:
            return
        turn, off = seen
        wall = math.atan2(uy, ux)
        yaw = wrap(wall - turn)  # the chair's heading, from the wall's direction
        to = -off  # the chair's place across the wall's line
        if abs(to - across) > 0.4 or abs(wrap(yaw - hyaw)) > 0.15:
            return  # not that wall (or the placement is further out than this corrects)
        self._place(hx + (to - across) * nx, hy + (to - across) * ny, yaw)

    def _onto(self, a, yaw: float):
        """Onto the door's line through a, facing along it. Only what the chair is off across
        the line is made up; along it, it starts from where it is (no step back for a place
        the chair is already past, no slanted step towards the door's wall: MANA holds both)."""
        p = self.profile
        hx, hy, hyaw = self._here()
        c, s = math.cos(yaw), math.sin(yaw)
        px, py = hx + math.cos(hyaw) * p.pivot_m - a.x, hy + math.sin(hyaw) * p.pivot_m - a.y
        if abs(-px * s + py * c) <= 0.08:  # the point it turns about is on the line
            return (yield from self._turn(yaw))
        along = px * c + py * s - p.pivot_m
        return (yield from self._to(a.x + along * c, a.y + along * s, yaw))

    def _at_door(self, a, yaw: float):
        """Before a door, onto the line through the middle of the opening the lidar finds in
        the wall ahead, square to that wall: the localisation's own place for the chair can be
        0.2 to 0.4 m out, more than a 1.1 m door leaves a 0.74 m chair."""
        r, p = self.robot, self.profile
        for _ in range(2):
            yield from self._until(lambda: False, 0.5)  # standing: a scan from this place
            found = r.door_ahead(p.front_m + 0.05, 2.4)
            if found is None:
                return
            turn, left, _width = found
            if abs(left) < 0.05 and abs(turn) < 0.03:
                return
            hx, hy, _ = self._here()
            c, s = math.cos(yaw), math.sin(yaw)
            along = (hx - a.x) * c + (hy - a.y) * s
            # the opening's middle is `left` to the chair's left: the chair that far right of it
            self._place(a.x + along * c + left * s, a.y + along * s - left * c, wrap(yaw + turn))
            yield from self._onto(a, yaw)

    def _piece(self, leg: Leg, step: int | None) -> str:
        """What to leave out after a drive failed: the corridor piece being driven; from where
        the chair stands in a piece, that piece (and its junction ahead is not tried again from
        here); on the first failure nothing yet: the level is then driven junction by junction."""
        if step is None:
            return f"level {leg.level}"
        edge, here = leg.edges[step], self.robot.pose()
        if leg.hops[step] == "door":
            return edge
        if "here" not in edge or here is None:
            return edge
        piece = self.graph.piece(leg.level, here[0], here[1])
        if piece is None:
            return edge
        self.cuts.setdefault(piece, set()).add(leg.nodes[step].name)
        return piece

    def _blocked_words(self, leg: Leg) -> str:
        return f"The way to {self._name(leg.goal.name.split('@')[0])} is blocked"

    # ---- the lift
    def _lift(self, leg: Leg):
        r = self.robot
        c = self.graph.connectors[leg.connector]
        stop = leg.nodes[0]
        yaw = stop.yaw
        name = self.graph.levels[leg.to_level]["name"]
        for attempt in range(3):
            # where the chair's own last moves left it, when it has just made some: the
            # localisation lags a turn on the spot by 0.2 m (Gazebo, 5 Dec)
            here = self._here() or r.pose()
            if here is None:
                raise Blocked(leg.connector, "I lost my place at the lift")
            self._place(*here)
            if attempt == 0:
                yield from self._to(stop.x, stop.y, yaw)
            else:  # again from where it stands, clear of the door (MANA may not let it back)
                yield from self._turn(yaw)
            yield from self._square(yaw, c["door_m"])
            self._note("Calling the lift" if attempt == 0 else "Calling the lift again")
            if (yield from self._board(leg.connector, c, stop, leg.level)):
                break
        else:
            raise Blocked(leg.connector, "I could not get into the lift")
        # the level, and round to face the door while the lift goes
        self._note(f"In the lift. Going to {name}")
        r.lift_call(c, leg.to_level)
        turned = yield from self._turn(wrap(yaw + math.pi))
        there = lambda: r.lift_level(c) == leg.to_level  # noqa: E731
        # _alight takes the door to open 3 s after the lift reports the level: the report is
        # timed as it comes, not after a turn made again below, whose seconds would otherwise
        # be taken for time the door still stands open (#512). A lift already there once the
        # turn has ended came at a time not known: its door must be seen shut and open again
        timed = not there()
        if not (yield from self._until(there, self.lift_wait_s)):
            r.lift_call(c, leg.to_level)
            if not (yield from self._until(there, self.lift_wait_s)):
                raise Failed(f"The lift did not reach {name}. I am in the lift")
        reported = r.now() if timed else None
        # a turn MANA's gate held (something beside the chair): again where the lift stands.
        # Never out facing the cabin's back wall
        if not turned and not (yield from self._turn(wrap(yaw + math.pi))):
            raise Failed("I could not turn round in the lift. I am in the lift")
        self.level = leg.to_level
        r.set_level(self.level, *self._here())
        # out into the corridor. The door that opens as the lift arrives is fresh; one found
        # open later must be seen shut first
        for attempt in range(4):
            if (yield from self._alight(c, stop, leg.to_level, reported if attempt == 0 else None)):
                return
        raise Failed(f"The lift's door at {name} did not open, or the way out is not clear")

    def _square(self, yaw: float, wall_m: float):
        """Square to the wall ahead (the one the lift's door is in), by the lidar: the chair's
        heading taken from the localisation can be a tenth of a radian out after a turn on the
        spot, and from 1.8 m that puts the door's jamb in its way."""
        r, p = self.robot, self.profile
        for _ in range(3):
            yield from self._until(lambda: False, 0.5)  # standing: a scan from this heading
            off = r.wall_turn(p.front_m + 0.05, wall_m + 0.6, 1.5)
            if off is None or abs(off) < 0.02:
                return
            hx, hy, _ = self._here()
            self._place(hx, hy, wrap(yaw + off))
            yield from self._turn(yaw)

    def _board(self, name: str, c: dict, stop, level: int):
        """From the stop into the cabin, once the door has opened on a clear doorway. In before
        the door shuts (it has no sensors): past its line in time, or out again. True: inside."""
        p = self.profile
        yaw, door = stop.yaw, c["door_m"]
        half = p.half_width_m + 0.08  # the chair's own lane through the doorway
        # the look through the doorway: as far as the cabin's back wall, from where it stands,
        # along the line the chair is driven in on (_line, the stop's) when it comes back onto
        # it before the doorway with its own lane's margin to the jambs (door_reach); else along
        # its own line, which then meets a jamb: it waits (Gazebo, 9 Dec: 0.21 m beside the
        # stop's line, 0.02 rad askew, the east jamb 0.449 m off its line, in the 0.46 m lane)
        depth = c["back_m"] - self._along(stop, yaw) - 0.5
        hx, hy, _ = self._here()
        beside = (hx - stop.x) * -math.sin(yaw) + (hy - stop.y) * math.cos(yaw)  # left of it
        reach = door_reach(beside, door - self._along(stop, yaw), p, p.drive_mps)
        left = -beside if reach + half - p.half_width_m <= c["width_m"] / 2 else 0.0
        ahead = door - self._along(stop, yaw)
        opened = yield from self._door_opens(c, level, depth, half, ahead, left)
        if opened is None:
            raise Blocked(name, "The lift did not come, or its doorway is not clear")
        self._note("The lift is here. Going in")
        cabin = (stop.x + math.cos(yaw) * c["cabin_m"], stop.y + math.sin(yaw) * c["cabin_m"])
        rear_in = lambda: self._along(stop, yaw) - p.rear_m > door + 0.2  # noqa: E731
        # still to go until the rear is in; to back until the nose is out again
        fwd = lambda: door + 0.2 + p.rear_m - self._along(stop, yaw)  # noqa: E731
        back = lambda: self._along(stop, yaw) + p.front_m - (door - 0.2)  # noqa: E731
        done = self._door_rule(opened + c.get("open_s", 12.0), fwd, back, p.drive_mps)
        yield from self._line(*cabin, yaw, p.drive_mps, 30.0, stop=done)
        if rear_in():
            return True
        # not in. With the nose in the doorway: straight back, just clear of the door (no
        # turning round before it, and no further: MANA looks behind a backing chair too, and
        # the corridor's far wall is near). Before the doorway: it stays where it is
        if back() > 0.0:
            self._note("Not in the lift in time. Backing out")
            clear = door - 0.3 - p.front_m
            to = (stop.x + math.cos(yaw) * clear, stop.y + math.sin(yaw) * clear)
            yield from self._line(*to, yaw, -p.back_mps, 15.0)
        return False

    def _alight(self, c: dict, stop, level: int, reported: float | None):
        """From the cabin out into the corridor, nose first, once the door is open and the way
        out clear. Not through in time: back into the cabin. True: out."""
        r, p = self.robot, self.profile
        yaw, door = stop.yaw, c["door_m"]
        out = wrap(yaw + math.pi)
        half = p.half_width_m + 0.08  # the chair's own lane through the doorway
        reach = self._along(stop, yaw) + p.front_m
        if reported is not None:
            # the lift reports a level a few seconds before its door opens there (Gazebo: the
            # state changed 2.5 s before the cabin stood, the door was open 2 s later). A door
            # seen open within 8 s of the report has just opened; it is taken to have opened 3 s
            # after the report, sooner than it does, so the time left is never overestimated
            wait = max(0.0, reported + 8.0 - r.now())
            if not (yield from self._until(lambda: r.way_clear(reach, half), wait)):
                return False
            opened = reported + 3.0
        else:
            opened = yield from self._door_opens(c, level, reach, half, reach - p.front_m - door)
            if opened is None:
                return False
        self._note(f"{self.graph.levels[level]['name'].capitalize()}. Going out")
        # as far as its rear well clear of the door: the corridor's far wall is close ahead, and
        # MANA would hold the chair before the stop itself
        d = max(0.0, door - p.rear_m - 0.4)
        to = (stop.x + math.cos(yaw) * d, stop.y + math.sin(yaw) * d)
        clear = lambda: self._along(stop, yaw) + p.rear_m < door - 0.2  # noqa: E731
        stood = self._along(stop, yaw)  # where it stood in the cabin while the door moved
        fwd = lambda: self._along(stop, yaw) + p.rear_m - (door - 0.2)  # noqa: E731
        back = lambda: stood - self._along(stop, yaw)  # noqa: E731
        done = self._door_rule(opened + c.get("open_s", 12.0), fwd, back, p.drive_mps)
        yield from self._line(*to, out, p.drive_mps, 30.0, stop=done)
        if clear():
            return True
        if stood - self._along(stop, yaw) > 0.02:  # back to where it stood in the cabin
            self._note("Not out of the lift in time. Backing in")
            back_to = (stop.x + math.cos(yaw) * stood, stop.y + math.sin(yaw) * stood)
            yield from self._line(*back_to, out, -p.back_mps, 15.0)
        return False

    def _door_rule(self, shuts: float, fwd, back, v: float):
        """When to give up going on through the lift's doorway (the stop() of that move). The
        door has no sensors and shuts at `shuts` on whatever stands in it, and MANA may hold
        the chair on the way; it lets a chair back away. fwd(): metres still to go until the
        chair is clear of the door beyond it; back(): metres to back until it is clear on this
        side (0 or less: not in the doorway yet).

        Not into the doorway without time for all of it and a second more, at the speed MANA
        lets the chair have there (it slows it between the jambs). In it, on while backing
        out would still be in time, but not standing there: held by MANA for 1.5 s, out
        again. At the last moment to back out: back out if MANA is holding
        the chair or the way on would take more than half the time there is; else on, to the
        end (from then on a hold of MANA's can leave the chair in the doorway: only door
        sensors, which a real lift has, would help). Through: on until MANA holds the chair
        (the wall ahead)."""
        r, p = self.robot, self.profile
        on = [False]  # past the last moment to back out
        held = [None]  # since when MANA has been holding the chair in the doorway
        was = [(r.now(), fwd())]  # for the speed MANA lets the chair have here
        pace = [0.6 * v]

        def stop() -> bool:
            f, b = fwd(), back()
            if f <= 0.0:
                return r.mana().stop
            t0, f0 = was[0]
            if r.now() - t0 >= 1.0:  # the speed over the last second, never taken as under 0.15
                pace[0] = max(0.15, min(v, (f0 - f) / (r.now() - t0)))
                was[0] = (r.now(), f)
            v_now = pace[0]
            left = shuts - self.door_margin_s - r.now()
            if b <= 0.0:  # before the doorway: on only with a second to spare at this pace
                return left < f / v_now + 1.0
            if on[0]:
                return False
            held[0] = (held[0] or r.now()) if r.mana().stop else None
            if held[0] is not None and r.now() - held[0] > 1.5:
                return True  # held in the doorway: out of the door's way, and again later
            if b / p.back_mps < left - 0.3:
                return False
            if r.mana().stop or f / v_now > left / 2.0:
                return True
            on[0] = True
            return False

        return stop

    def _along(self, stop, yaw: float) -> float:
        """How far the chair is on from the lift's stop, along the way in."""
        hx, hy, _ = self._here()
        return (hx - stop.x) * math.cos(yaw) + (hy - stop.y) * math.sin(yaw)

    def _door_opens(
        self, c: dict, level: int, depth: float, half: float, door: float, left: float = 0.0
    ):
        """Call the lift and wait for its door, `door` m ahead, to open with the way through
        clear as far as depth. The time the door opened, or None (not in lift_wait_s). The door
        must first be seen shut, since one found open may shut at any moment (no door sensors),
        and it is the door that is watched: open when the lidar sees past its plane. Somebody
        standing in an open doorway is not a shut door, and the door's time runs meanwhile."""
        r = self.robot
        t0 = called = r.now()
        r.lift_call(c, level)
        seen_shut, opened = False, None
        while r.now() - t0 < self.lift_wait_s:
            clear = r.way_clear(depth, half, left)
            # past the door's plane, as wide as the cabin behind it (or the corridor)
            is_open = r.sees_past(door + 0.4, c["width_m"] / 2 + 0.3)
            is_open = clear if is_open is None else is_open
            if is_open is False:
                seen_shut, opened = True, None
                if r.now() - called > 25.0:  # shut for long: the call was lost, or it shut again
                    called = r.now()
                    r.lift_call(c, level)
            elif is_open and seen_shut and opened is None:
                opened = r.now()
            if clear and opened is not None and r.lift_level(c) == level:
                return opened
            yield
        return None

    def _to(self, x: float, y: float, yaw: float, near: float = 0.1):
        """A short move on wheels to a pose (by odometry): round, straight, round. The chair
        turns about a point pivot_m ahead of base_link: that point is taken to where the last
        turn leaves base_link on (x, y), forwards or, when it lies behind, backwards. Where MANA
        holds the chair on the way (a wall within its stop distance ahead, or behind a backing
        chair), that is as near as it goes: the move is not insisted on."""
        p = self.profile
        hx, hy, hyaw = self._here()
        px, py = x + math.cos(yaw) * p.pivot_m, y + math.sin(yaw) * p.pivot_m
        cx, cy = hx + math.cos(hyaw) * p.pivot_m, hy + math.sin(hyaw) * p.pivot_m
        if math.hypot(px - cx, py - cy) > near:
            face = math.atan2(py - cy, px - cx)
            # a place behind the chair is backed to: no turning right round for a short step
            v = p.drive_mps * 0.5
            if abs(wrap(face - hyaw)) > math.pi / 2:
                face, v = wrap(face + math.pi), -p.back_mps
            yield from self._turn(face)
            bx, by = px - math.cos(face) * p.pivot_m, py - math.sin(face) * p.pivot_m
            yield from self._line(bx, by, face, v, 20.0, stop=self._stood(self.near_s))
        return (yield from self._turn(yaw))

    # ---- the stairs
    def _off_the_top(self, node):
        """The first drive after a climb. The gate may leave the chair facing the top edge of
        the flight it came up (Gazebo, 9 Dec: out at (2.14, 12.81), the point 0.8 m behind; the
        turn round towards it was held by MANA, rightly, and the trip ended "no way"). Facing
        that edge, the chair backs straight: to the point's line when it lies behind, and at
        least until a turn on the spot no longer swings a front corner over the edge
        (edge_margin_m past their reach from the point it turns about). No turn is asked first;
        MANA looks behind a backing chair and may stop it short."""
        (tx, ty), (fx, fy) = self._climbed
        self._climbed = None
        p, r = self.profile, self.robot
        here = self._here() or r.pose()
        if here is None:
            return
        hx, hy, hyaw = here
        c, s = math.cos(hyaw), math.sin(hyaw)
        n = math.hypot(tx - fx, ty - fy) or 1.0
        ux, uy = (tx - fx) / n, (ty - fy) / n  # up the flight, across its top edge
        facing = -(c * ux + s * uy)  # 1.0: straight back down the flight
        if facing < 0.5:
            return  # turned round on the landing already
        past = (hx + c * p.pivot_m - tx) * ux + (hy + s * p.pivot_m - ty) * uy
        reach = math.hypot(p.front_m - p.pivot_m, p.half_width_m) + self.edge_margin_m
        behind = -((node.x - hx) * c + (node.y - hy) * s)
        # a point on the landing is backed to; one further (through the stairwell's door) is
        # turned to once the edge is clear
        to_point = behind if math.hypot(node.x - hx, node.y - hy) <= self.off_top_max_m else 0.0
        need = min(max((reach - past) / facing, to_point, 0.0), self.off_top_max_m)
        if need < 0.05:
            return
        self._place(*here)
        to = (hx - need * c, hy - need * s)
        yield from self._line(
            *to, hyaw, -p.back_mps, need / p.back_mps + 4.0, self._stood(self.near_s)
        )
        r.drive(0.0, 0.0)

    def _stairs_yaw(self, leg: Leg) -> float:
        """The heading to arrive with on the landing before a stairs leg."""
        c = self.graph.connectors[leg.connector]
        up = leg.to_level > leg.level
        f = c["flights"][0] if up else c["flights"][-1]
        a, b = (f["foot"], f["top"]) if up else (f["top"], f["foot"])
        h = math.atan2(b[1] - a[1], b[0] - a[0])
        p = self.profile
        return wrap(h + math.pi) if up and p.climbs_backwards and not p.gate_flights else h

    def _stairs(self, leg: Leg):
        r = self.robot
        c = self.graph.connectors[leg.connector]
        up = leg.to_level > leg.level
        flights = c["flights"] if up else c["flights"][::-1]
        self._down_yes = False
        self._hold()
        if not (yield from self._fix(c)):
            raise Blocked(leg.connector, "I cannot find my place in the stairwell")
        if not up:
            yield from self._ask_down(leg)
        self._note(f"Taking the stairs {'up' if up else 'down'} on tracks")
        for i, f in enumerate(flights):
            ok = yield from (self._climb(c, f) if up else self._descend(c, f))
            if not ok:
                if i == 0 and not r.on_tracks() and abs(r.pitch()) < self.profile.level_rad:
                    raise Blocked(leg.connector, "I could not get onto the stairs")
                raise Failed("I am stopped on the stairs")
        self.level = leg.to_level
        yield from self._fix(c)
        r.set_level(self.level, *self._here())
        self._note(f"{self.graph.levels[self.level]['name'].capitalize()}. On wheels again")
        if up:  # the next drive starts by its top edge (_off_the_top)
            f = flights[-1]
            self._climbed = (tuple(f["top"]), tuple(f["foot"]))

    def _ask_down(self, leg: Leg):
        """Nothing goes down a flight before the user has said yes. MANA asks again itself
        where it sees each flight's top: the user's yes is passed on to it there (_yes)."""
        self.state, self._answer = "asking", True if self.auto_yes else None
        self._note(ASK_DOWN, urgent=True)
        yield from self._until(lambda: self._answer is not None, self.answer_wait_s)
        self.state = "running"
        if not self._answer:
            raise Blocked(leg.connector, "Not going down the stairs")
        self._down_yes = True  # for this leg's flights: _stairs takes it back at the next

    def _asked(self) -> bool:
        m = self.robot.mana()
        return m.stop and m.reason.startswith("Stairs down ahead")

    def _yes(self) -> None:
        """Answer MANA's question at the top of a flight with the yes the user gave for these
        stairs (once a second while it asks). No yes of the user's for stairs down, no yes."""
        if not self._down_yes:
            return
        if self._asked() and self.robot.now() - self._yes_at >= 1.0:
            self._yes_at = self.robot.now()
            self.robot.command("yes")

    def _fix(self, c: dict, tries: int = 20):
        """Place the chair from the stairwell's walls (level, on wheels). Along or across the
        stairwell where no wall is in the lidar's sight, it stays where the odometry has it."""
        for _ in range(tries):
            guess = self._here() or self.robot.pose()
            fix = self.robot.box_fix(c["box"], guess) if guess is not None else None
            if fix is not None:
                self._place(*(g if v is None else v for v, g in zip(fix, guess, strict=True)))
                return True
            yield
        return False

    def _landing(self, c: dict, y_edge: float) -> float:
        """The middle (along the flights) of the landing that ends at y_edge."""
        _x0, _x1, y0, y1 = c["box"]
        feet = [f["foot"][1] for f in c["flights"]] + [f["top"][1] for f in c["flights"]]
        far = y1 if y_edge >= max(feet) - 1e-6 else y0
        return (y_edge + far) / 2

    def _to_line(self, c: dict, x: float, y_edge: float, yaw: float):
        """On a landing, on wheels: onto the flight's line x near the landing's middle, facing
        yaw. Towards the middle first (away from a flight's edge), then across, then round.

        Across goes rear first. A flight's line is 0.9 m from the stairwell's side wall, and
        nose first MANA stops the chair its stop distance before that wall, short of the line;
        a chair backing it lets as near as its footprint check does. The way to the middle is
        not insisted on: MANA may hold it (a wall or a flight's spine ahead), and a quarter of
        a metre off the middle still leaves the turns room."""
        p = self.profile
        mid = self._landing(c, y_edge)
        yield from self._fix(c, 5)
        hx, hy, hyaw = self._here()
        along = math.copysign(math.pi / 2, math.sin(hyaw))  # the chair lies along the flights
        ok = yield from self._turn(along)
        # the point the chair turns about onto the landing's middle: the turns that follow
        # then keep as far from the flights' edges as from the wall behind
        to = mid - math.sin(along) * p.pivot_m
        if abs(to - hy) > 0.25:
            v = p.drive_mps * 0.5 if (to - hy) * math.sin(along) > 0 else -p.back_mps
            near = lambda: abs(to - self._here()[1]) < 0.25 and self.robot.mana().stop  # noqa: E731
            yield from self._line(hx, to, along, v, 15.0, stop=near)
        yield from self._fix(c, 5)
        hx, hy, hyaw = self._here()
        # a flight is taken on the line the chair stands on, where its tracks are clear of
        # the side wall and the spine by 0.15 m; else across to the flight's middle
        tol = c.get("width_m", 2 * p.half_width_m + 0.3) / 2 - p.half_width_m - 0.15
        if abs(hx - x) > tol:
            away = math.pi if x > hx else 0.0  # the rear towards the line
            ok = ok and (yield from self._turn(away))
            # the chair turns about a point ahead of base_link: on past the line by that much.
            # MANA may hold it short of that, at the wall behind (D21: 0.35 m off campus5's east
            # wall, 0.11 m short, Gazebo, 9 Dec): near enough the line that the turn about the
            # pivot still leaves it on the line is enough
            to = x - math.cos(away) * p.pivot_m
            on = lambda: abs(self._here()[0] - x) <= tol - p.pivot_m  # noqa: E731
            held = lambda: self.robot.mana().stop and on()  # noqa: E731
            # within 40 s of the last 5 cm gained: on a slow lab, crawling at the wall behind,
            # the chair took 40 s for 1 m and was 0.3 m short when a flat 40 s ran out (g9, 9 Dec)
            here = self._here()[1]
            done = yield from self._line(to, here, away, -p.back_mps, 40.0, held, gaining=True)
            ok = ok and (done or held())
        ok = ok and (yield from self._turn(yaw))
        yield from self._fix(c, 5)
        return ok

    def _asked_to_turn(self) -> bool:
        m = self.robot.mana()
        return m.stop and ASK_TURN in m.reason

    def _held_for_the_ground(self) -> bool:
        """MANA is stopping the chair for what it sees of the ground ahead (a step, a drop,
        stairs down it has not been told to go down)."""
        m = self.robot.mana()
        return m.stop and m.reason.startswith(("Step ahead", "Drop ahead", "Stairs down ahead,"))

    def _mode(self, tracks: bool, v: float = 0.0, seconds: float = 25.0):
        """Ask MANA for the tracks (or the wheels) and wait until the chair is on them. The
        tracks are not asked for while MANA stops the chair for the ground ahead: on its tracks
        MANA lets the user over a step, and that stop is not go_to's to lift."""
        r = self.robot
        if tracks and self._held_for_the_ground():
            return False
        r.command("tracks" if tracks else "wheels")
        t0 = r.now()
        while r.now() - t0 < seconds:
            if r.on_tracks() is tracks and r.now() - t0 > 2.0:
                return True
            r.drive(v, 0.0)
            yield
        return False

    def _flight(self, x: float, y: float, yaw: float, v: float, length: float, down=False):
        """On tracks along a flight to (x, y); a stop of MANA's is waited out. False: no progress
        for a minute. down: a flight down, where MANA asks at the top edge and the user's yes is
        passed on (forward is not down: a chair that climbs nose first goes up forwards)."""
        r = self.robot
        seconds = length / abs(v) * 2.0 + 60.0
        t0, last, at = r.now(), r.now(), self._here()
        gen = self._line(x, y, yaw, v, seconds)
        for _ in gen:
            if down:
                self._yes()
            here = self._here()
            if math.hypot(here[0] - at[0], here[1] - at[1]) > 0.1:
                at, last = here, r.now()
            if r.now() - last > 60.0 or r.now() - t0 > seconds:
                r.drive(0.0, 0.0)
                return False
            yield
        hx, hy, _ = self._here()
        c, s = math.cos(yaw), math.sin(yaw)
        return ((x - hx) * c + (y - hy) * s) * math.copysign(1.0, v) <= 0.02

    def _climb(self, c: dict, f: dict):
        """Up one flight. Where MANA's gate takes flights itself, the chair is put nose to the
        flight and MANA does it (_climb_by_gate). Else, or where MANA did not see the stairs:
        rear (or nose) to it, to the first riser, the tracks asked for, up, wheels."""
        p = self.profile
        if p.gate_flights:
            done = yield from self._climb_by_gate(c, f)
            if done is not None:
                return done
        (fx, fy), (tx, ty) = f["foot"], f["top"]
        up = math.copysign(1.0, ty - fy)
        h = math.atan2(ty - fy, tx - fx)
        yaw = wrap(h + math.pi) if p.climbs_backwards else h
        sign = -1.0 if p.climbs_backwards else 1.0
        if not (yield from self._to_line(c, fx, fy, yaw)):
            return False
        own = self._here()[0]  # its own line, from here on
        if not (yield from self._line(own, fy - up * p.riser_gap_m, yaw, sign * p.back_mps, 40.0)):
            return False
        if not (yield from self._mode(True, sign * p.creep_mps)):
            return False
        length = abs(ty - fy) + p.riser_gap_m + p.park_m
        ok = yield from self._flight(own, ty + up * p.park_m, yaw, sign * p.stair_mps, length)
        if not ok:
            return False
        return (yield from self._mode(False))

    def _climb_by_gate(self, c: dict, f: dict):
        """Up one flight as MANA takes it: onto the flight's line, nose to it, MANA's own choice
        of undercarriage given back, and forward. MANA sees the stairs ("Stairs ahead, changing
        to tracks") and its gate turns the chair round, backs it to the first riser, brings the
        tracks down, climbs, and puts it on its wheels again past the top, while the driver only
        says go on. True: up. False: stopped on the way. None: MANA did not take the flight
        (the chair is on the landing before it, on wheels, the choice held again)."""
        r, p = self.robot, self.profile
        (fx, fy), (tx, ty) = f["foot"], f["top"]
        up = math.copysign(1.0, ty - fy)
        h = math.atan2(ty - fy, tx - fx)
        taking = lambda: r.flight() not in ("", "drive")  # noqa: E731
        if not (yield from self._to_line(c, fx, fy, h)):
            return None
        self._release(automatic=True)
        offered = lambda: self._asked_to_turn() or r.mana().reason.endswith("changing to tracks")  # noqa: E731
        yield from self._until(offered, 3.0)
        # forward, slowly: the gate starts a flight only while the driver says go on (with the
        # core's climb_reverse that answers its question: the gate turns the chair round)
        near = fy - up * (p.front_m + p.nose_gap_m)
        self._go_on = True
        try:
            yield from self._line(self._here()[0], near, h, 0.12, 20.0, stop=taking)
        finally:
            self._go_on = False
        if not taking():
            held = self._held_for_the_ground()
            # MANA stopped for a step up its 3D camera alone sees (its camera's stairs model did
            # not agree: in Gazebo, 9 Dec, the rising flight lay above its ground ROI): the map
            # says this is the flight, so go_to takes it by hand, MANA on its tracks looking
            # behind the chair. A drop or stairs down it stopped for are not taken
            step = held and self.robot.mana().reason.startswith("Step ahead")
            self._hold()
            return False if held and not step else None
        last, at = r.now(), r.odom()
        while taking() or r.on_tracks() is not False or abs(r.pitch()) > p.level_rad:
            r.drive(p.stair_mps, 0.0)
            now = r.odom()
            if (
                math.hypot(now[0] - at[0], now[1] - at[1]) > 0.05
                or abs(wrap(now[2] - at[2])) > 0.05
            ):
                at, last = now, r.now()
            if r.now() - last > 90.0:
                r.drive(0.0, 0.0)
                return False
            yield
        self._hold()  # on a landing again
        yield from self._fix(c, 10)
        hy = self._here()[1]
        if (hy - ty) * up > 0.2:  # past the top edge
            return True
        return None if (hy - fy) * up < 0.0 else False  # the gate gave it up before the flight

    def _descend(self, c: dict, f: dict):
        """Down one flight, nose first: to its top edge, tracks, down, wheels. Where MANA sees
        the stairs it stops the chair and asks; the user's yes is passed on, and MANA puts the
        chair on tracks itself. Where it does not, the tracks are asked for near the edge."""
        r, p = self.robot, self.profile
        (fx, fy), (tx, ty) = f["foot"], f["top"]
        down = math.copysign(1.0, fy - ty)
        yaw = math.atan2(fy - ty, fx - tx)
        if not (yield from self._to_line(c, tx, ty, yaw)):
            return False
        hy = self._here()[1]
        v = p.drive_mps * 0.4 if (ty - down * p.top_gap_m - hy) * down > 0 else -p.back_mps
        own = self._here()[0]  # its own line, from here on
        near = yield from self._line(own, ty - down * p.top_gap_m, yaw, v, 40.0, stop=self._asked)
        if self._asked():  # MANA's question: the yes, then on slowly until the tracks are down
            t0 = r.now()
            while r.on_tracks() is not True and r.now() - t0 < 30.0:
                self._yes()
                r.drive(p.creep_mps, 0.0)
                yield
            if r.on_tracks() is not True:
                return False
        elif not near or not (yield from self._mode(True)):
            return False
        length = abs(ty - fy) + p.top_gap_m + p.foot_clear_m
        to = fy + down * p.foot_clear_m
        ok = yield from self._flight(own, to, yaw, p.down_mps, length, down=True)
        if not ok:
            return False
        return (yield from self._mode(False))


def post_allowed(content_type: str | None, origin: str | None, port: int) -> bool:
    """Whether go_to_node's page server takes a POST (/api/go: a place, "cancel", "yes"). Only
    JSON, which a page on another site cannot send without asking the server first (a CORS
    preflight, never answered here), and from no browser page but the server's own: a yes
    there answers the question before stairs down."""
    kind = (content_type or "").split(";")[0].strip().lower()
    pages = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
    return kind == "application/json" and (origin is None or origin in pages)
