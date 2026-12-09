"""How the SAHARA chair takes a flight of stairs when MANA decides it. Pure Python, no ROS.

The SAHARA chair (src/sahara_bringup, docs/sahara-chair.md) drives on four wheels (its "drive"
mode) and climbs stairs on two tracks ("stair" mode): it climbs backwards, with the rear facing
up the flight, and leans back 14 degrees on the flight (46 on level ground with the tracks down).
Going down, the same way round: the front faces down the flight (in Gazebo, 4 Dec: the chair
went down the 8 steps of stairs.sdf front first at 0.12 m/s, 14 degrees back all the way).

MANA's core decides as for its own chair (mana_core.decision): tracks for stairs or a curb up
("... changing to tracks"), a stop and a question before stairs down, tracks after the yes
("Going down the stairs on tracks"), wheels on level ground. Flight turns that into the chair's
modes and moves, while the driver asks to go on (forward); the driver stopping pauses it:

up    turn    stop and turn round on the wheels, so that the back faces the flight
      back    reverse slowly until the rear wheels touch the first riser (the chair stops moving)
      deploy  stair mode, creeping back against the riser while the arms move
      climb   up the flight, backwards, at the driver's speed (the gate caps it at the tracks')
      top     the tracks lie flat again (the chassis at its level-ground pitch in stair mode) and
              the chair has gone park_m further: stop, drive mode
      face    turn round again, the front the way the driver was going
down  (line up: after the yes the chair stays on its wheels, the driver turning it, until the
      flight is in the front 3D camera's path and the driver goes straight at it)
      approach on the wheels, slowly, until the edge is deploy_edge_m from the chair's middle:
              in stair mode the backrest leans back 1.34 m behind it, which a wall behind the
              place of the question did not leave room for
      deploy  stair mode, standing at the top
      descend down the flight, front first
      foot    level again and park_m further: stop, drive mode

The user may also choose the tracks (UserCommand TRACKS: the core's manual mode, "Manual mode"
on TRACKS): stair mode, the driver's command as it is, MANA looking the way the chair goes.

Commands are in the travel frame: forward is the way the chair travels, which is backwards for
the chair while `reversed` (back, deploy, climb, top). The gate checks them in that frame, with
the sensors that look that way (the rear 3D camera for the core while reversed), and turns them
into the chair's own command. Turning on the tracks is never asked for while the chassis is
pitched (on a flight); the gate holds it too (pitched()).
"""

import math
from dataclasses import dataclass

WHEELS, TRACKS = 0, 1  # DriveRequest.mode
MANUAL_REASON = "Manual mode"
UP_REASONS = ("Stairs ahead, changing to tracks", "Curb ahead, changing to tracks")
DOWN_REASON = "Going down the stairs on tracks"
# the core's question at a step up ahead with climb_reverse (mana_core.decision.ASK_TURN, #401):
# it stops, and the turn round is the answer
TURN_REASONS = (
    "Stairs ahead. Turn the chair round to climb them backwards",
    "Curb ahead. Turn the chair round to climb it backwards",
)

DRIVE, TURN, BACK, DEPLOY_UP, CLIMB, TOP, FACE = (
    "drive",
    "turn",
    "back",
    "deploy",
    "climb",
    "top",
    "face",
)
DEPLOY_DOWN, DESCEND, FOOT = "deploy down", "descend", "foot"
APPROACH = "approach"  # after the yes, on the wheels, to where the tracks come down
MANUAL = "manual tracks"  # the user chose the tracks (UserCommand TRACKS, the core's manual mode)
REVERSED = (BACK, DEPLOY_UP, CLIMB, TOP)
STAIR_PHASES = (DEPLOY_UP, CLIMB, DEPLOY_DOWN, DESCEND)  # the chair in stair mode


def stair_rear_on(phase: str, on_steps: bool, reversed_: bool, arm: float) -> bool:
    """Whether the Stair-mode rear sensors (STAIR_REAR) count: backing up a flight once the tracks
    are all on it, or over the top of a shorter one and level again (Flight.on_steps), or on its
    top landing, the arms all down (arm, 0 to 1). In any other posture they look at the floor,
    the sky or, at the foot, into the steps."""
    top = phase == TOP or (phase == CLIMB and on_steps)
    return reversed_ and arm > 0.95 and top


def stair_camera_on(phase: str, on_steps: bool, reversed_: bool, arm: float, pitched: bool) -> bool:
    """Whether the backrest's 3D camera counts as STAIR_REAR: as stair_rear_on, and only with the
    chassis level (not pitched on the flight). Its reader takes the ground for a level landing
    0.51 m under the camera; on the flight the steps cross that plane, and it read them as
    something 0.6 to 0.8 m behind (Gazebo, campus5 flight A, 9 Dec: the climb stood half way up).
    The lidar scans a plane parallel to the nosings there: it counts on the flight."""
    return stair_rear_on(phase, on_steps, reversed_, arm) and not pitched


@dataclass(frozen=True)
class FlightSettings:
    turn_rps: float = 0.4  # turning round on the spot
    yaw_tol_rad: float = 0.04
    back_mps: float = 0.08  # to the first riser
    creep_mps: float = 0.06  # against the riser while the tracks come down
    deploy_s: float = 2.5  # the arms take about 2.2 s to move (docs/sahara-chair.md)
    stall_mps: float = 0.015  # slower than this, asked to move: the wheels are at the riser
    stall_s: float = 0.8
    back_max_m: float = 3.0  # no riser this far back: not a flight, give up
    flat_pitch_rad: float = -0.80  # the chassis on level ground in stair mode (-45.9 degrees)
    level_rad: float = 0.05  # within this of flat_pitch_rad: the tracks lie flat
    flight_rad: float = 0.12  # further than this from it: on the flight
    settle_m: float = 0.25  # gone this far into a climb or a descent before a tilt is the flight
    # the tracks' length on the ground (sahara_view.Fronts.ground_tracks: 0.24 m ahead of the base
    # origin, 0.92 behind): backed this far up a flight from its foot, they are all on it
    tracks_m: float = 1.16
    park_m: float = 0.8  # on from where the tracks lay flat again, before the wheels come down
    # (turning round the chair swings its wheels 0.55 m about a point 0.19 m ahead of the base
    # origin: 0.8 m keeps them off the flight just climbed)
    park_still_s: float = 1.5  # or, flat, the chair has not moved for this long (a stop)
    held_s: float = 1.5  # a turn held this long by the gate (a corner would touch): the other way
    backoff_s: float = 3.0  # held both ways: back away this long at back_mps, then try again
    flip_s: float = 0.5  # the driver's other way asked this long, standing, turns the view round
    centre_m: float = 0.15  # turning round held: closer to the middle than this, it turns
    tries: int = 2  # turning round after a climb held both ways this many times: given up
    straight_rps: float = 0.1  # the driver's turn under this: going straight at the flight
    # the tracks come down with the edge this far from the chair's middle: its front wheels 0.6 m
    # short of it, and 1.5 m free behind on a 2.5 m landing for the backrest, which leans 1.34 m
    # behind the middle in stair mode (sahara_view.Fronts body_tracks)
    deploy_edge_m: float = 1.0
    approach_mps: float = 0.1


@dataclass(frozen=True)
class Sensed:
    """What the flight needs each tick. driver: the driver's (forward, turn), None when not
    fresh; request: the core's (mode, stop, reason), None when not fresh; status: the chair's
    /sahara/status; pitch: the chassis' (REP 103, nose down positive), yaw and xy from odometry,
    speed: forward speed along the chassis (odometry); held: the gate held the last turn."""

    now: float
    driver: tuple[float, float] | None
    request: tuple[int, bool, str] | None
    status: str
    pitch: float
    yaw: float
    xy: tuple[float, float]
    speed: float
    held: bool = False
    sent: float = 0.0  # the forward speed the gate last sent (travel frame)
    # (ahead, behind): how far an edge is from the wheels or tracks along the chair, straight
    # ahead and behind (the all-round view's drops); None when not known
    room: tuple[float, float] | None = None
    # the side an edge near the chair is on (+1 left, -1 right, 0 none or not known): a turn
    # round starts the other way, so that its front does not swing over to that edge
    edge_side: float = 0.0
    # the front 3D camera reads stairs down (or a drop) in the path ahead now: the way down after
    # the yes begins only facing the flight
    down_ahead: bool = True
    # how far that edge is from the chair's middle (the 3D camera's reading), NaN when not known
    edge_ahead_m: float = math.nan
    # (left, right): turning half round that way keeps clear of what the all-round view has
    # (sahara_view.turn_clears); None when not known
    clears: tuple[bool, bool] | None = None


@dataclass(frozen=True)
class Plan:
    forward: float  # travel frame
    turn: float
    mode: str  # "drive" or "stair": the chair's mode to be in
    reversed: bool
    phase: str


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Flight:
    def __init__(self, settings: FlightSettings | None = None):
        self.st = settings or FlightSettings()
        self.phase = DRIVE
        self.since = 0.0  # when the phase began
        self.target = 0.0  # yaw to turn to
        self.side = 1.0  # the way round (left positive)
        self.held_since: float | None = None
        self.turn_at: tuple[float, float] | None = None
        self.start_xy = (0.0, 0.0)
        self.slow_since: float | None = None
        self.on_flight = False
        self.on_steps = False  # climbing: the tracks all on the flight, or past it (stair_rear_on)
        self.flat_xy: tuple[float, float] | None = None
        self.still_since: float | None = None
        self.flips = 0  # turns held one way, then the other
        self.backoff_until = -math.inf
        self.backoffs = 0  # times backed away from a turn held both ways round
        self.gave_up_at = -math.inf  # turning round after a climb given up: no room
        self.last = ""  # the last thing done, for the log
        self.back = False  # in manual tracks: going backwards
        self.other_since: float | None = None  # the driver asking the other way, since

    def _go(self, phase: str, s: Sensed) -> None:
        self.phase, self.since = phase, s.now
        self.held_since = self.slow_since = self.still_since = None
        self.turn_at = None  # (time, yaw) when the turn last made headway
        self.flips, self.backoff_until, self.backoffs = 0, -math.inf, 0
        self.other_since = None
        self.start_xy = s.xy
        if phase in (TURN, FACE):
            self.target = _wrap(s.yaw + math.pi)
            if s.edge_side:
                # on a landing with the stairs down beside the flight up (campus5, 9 Dec): turned
                # towards them, the chair faced their edge, where it may not turn, and stood
                self.side = -s.edge_side
            if s.clears is not None and s.clears[0] != s.clears[1]:
                # only one way round keeps clear of a wall (campus5, 9 Dec, g9: at flight A's
                # top, 8 cm west of its middle, the turn to the right swept a corner to 5 cm off
                # the stairwell's wall and was held there; the left kept 9 cm)
                self.side = 1.0 if s.clears[0] else -1.0
        if phase in (CLIMB, DESCEND):
            self.on_flight, self.flat_xy, self.on_steps = False, None, False

    def pitched(self, pitch: float, stair: bool) -> bool:
        """The chassis is pitched on a flight: in stair mode and away from its level pitch."""
        return stair and abs(pitch - self.st.flat_pitch_rad) > self.st.level_rad

    @staticmethod
    def edge_holds_forward(phase: str, pitched: bool) -> bool:
        """Whether an edge near the wheels holds the forward speed (the gate's edge check; a turn
        it always holds). Not going down a flight, which goes over the top edge on purpose after
        the user's yes, and not while pitched on a flight: there the ground under the tracks is
        the line of the nosings, and the level landing at the top lies below that line, an
        "edge" ahead (Gazebo, stairs.sdf, 5 Dec: the climb stood 0.4 m below the top for good).
        The core's own drop stop still holds there."""
        return not pitched and phase not in (DEPLOY_DOWN, DESCEND, FOOT)

    def _turned(self, s: Sensed) -> tuple[bool, float]:
        """(done, the turn to ask for) turning round to self.target."""
        err = _wrap(self.target - s.yaw)
        if abs(err) <= self.st.yaw_tol_rad:
            return True, 0.0
        # not turning at all though asked to (a hold the gate does not see: the host keeps a
        # chair from turning at stairs down, which this turn brought into view on a landing with
        # the up and down flights side by side, Gazebo campus5, 9 Dec): the other way round
        if self.turn_at is None or abs(_wrap(s.yaw - self.turn_at[1])) > 0.03:
            self.turn_at = (s.now, s.yaw)
        elif s.now - self.turn_at[0] >= self.st.held_s * 2:
            self.side, self.turn_at = -self.side, (s.now, s.yaw)
            self.flips += 1
        if s.held:
            self.held_since = s.now if self.held_since is None else self.held_since
            if s.now - self.held_since >= self.st.held_s:
                self.side, self.held_since = -self.side, None  # round the other way
                self.flips += 1
        else:
            self.held_since = None
        # the last part of the turn at a lower rate, so that it ends on the yaw
        return False, self.side * min(self.st.turn_rps, max(0.15, 1.5 * abs(err)))

    def _centre(self, s: Sensed) -> float:
        """Turning round held by an edge, with more room the other way along the chair: the
        creep there (+ ahead, - back), 0 when it is about the middle or the room is not known. In
        Gazebo (stairs.sdf, 5 Dec, v13) the core's drop stop parked the chair 0.2 m short of the
        landing's middle; turning round there swung a corner over the top step, both ways round,
        and backing off went towards the far edge: it stood half turned for 220 s."""
        if s.room is None:
            return 0.0
        ahead, behind = s.room
        if abs(ahead - behind) <= self.st.centre_m:
            return 0.0
        return self.st.creep_mps if ahead > behind else -self.st.creep_mps

    def _all_on(self, s: Sensed) -> bool:
        """Climbing, the tracks all on the flight: pitched off the level and backed tracks_m up
        it since the climb began at its foot. The pitch alone is not that: at the foot the tracks'
        rear end is up on the first step already (Gazebo, campus5 flight A, 9 Dec: 34 degrees
        back, 12 off the level, as the climb began), and the backrest's lidar, level with the
        flight only once the chair leans with it, saw the steps rising behind as something 0.32 m
        from the chair's end: the core held "Obstacle behind, stopping" at the foot for good."""
        off = abs(s.pitch - self.st.flat_pitch_rad)
        return off > self.st.flight_rad and math.dist(s.xy, self.start_xy) >= self.st.tracks_m

    def _parked(self, s: Sensed) -> bool:
        """On the flight, then level again (tracks flat) for park_m."""
        st = self.st
        off = abs(s.pitch - st.flat_pitch_rad)
        # on the flight: tilted away from the level stair pitch, once the chair has gone on from
        # where the phase began (the tracks still settling after the deploy tilt it too: in
        # Gazebo, 9 Dec, a descent that began 1.8 m before the top edge took that for the
        # flight, then the level landing for its foot, and put the wheels down there)
        if off > st.flight_rad and math.dist(s.xy, self.start_xy) > st.settle_m:
            self.on_flight, self.flat_xy = True, None
        elif self.on_flight and off <= st.level_rad:
            self.flat_xy = self.flat_xy or s.xy
            if abs(s.speed) > st.stall_mps:
                self.still_since = None
            else:
                self.still_since = s.now if self.still_since is None else self.still_since
            # far enough on, or standing (the core stopped it: an edge or something ahead)
            still = self.still_since is not None and s.now - self.still_since >= st.park_still_s
            return math.dist(self.flat_xy, s.xy) >= st.park_m or still
        elif off > st.level_rad:
            self.flat_xy = None
        return False

    def step(self, s: Sensed) -> Plan:
        st = self.st
        fwd, turn = s.driver if s.driver is not None else (0.0, 0.0)
        on = fwd > 0.02  # the driver asks to go on
        mode, stop, reason = s.request if s.request is not None else (WHEELS, True, "")
        stair = s.status.upper().startswith("STAIR")
        p = self.phase

        if p == DRIVE:
            if mode == TRACKS and on and not stop:
                if reason == DOWN_REASON and s.down_ahead and abs(turn) < st.straight_rps:
                    # facing the flight, going straight at it: not where the question came, which
                    # may be part way through a turn on the landing (Gazebo, campus5, 9 Dec: asked
                    # 20 degrees off the flight, the way down would have gone across its top)
                    far = s.edge_ahead_m > st.deploy_edge_m  # NaN: not known, there
                    self._go(APPROACH if far else DEPLOY_DOWN, s)
                elif reason in UP_REASONS:
                    self._go(TURN, s)
            if on and reason in TURN_REASONS:  # a stop with it: the turn on the spot is let through
                self._go(TURN, s)
            if mode == TRACKS and reason == MANUAL_REASON:
                self._go(MANUAL, s)
                self.back = False
            if self.phase == DRIVE:
                return Plan(fwd, turn, "drive", False, DRIVE)
            p = self.phase

        if p == MANUAL:
            # the user drives on the tracks: the way the driver asks (backwards up a flight as
            # the chair climbs), MANA looking that way; wheels again when the core says so
            if s.request is None:
                # no fresh request (the gate passes none once the core's is older than its
                # watchdog): not the core saying wheels. Read as wheels, a late request on a
                # flight asked for drive mode there and, back again, turned MANA's view
                # forward (#508): stand, on the tracks, the way the chair was going
                self.other_since = None
                return Plan(0.0, 0.0, "stair", self.back, MANUAL)
            if mode != TRACKS:
                self._go(DRIVE, s)
                return Plan(fwd, turn, "drive", False, DRIVE)
            # the other way only once asked for flip_s with the chair standing: a single tick
            # backwards must not turn MANA's view round half way up a flight
            other = (fwd < -0.03) != self.back and abs(fwd) > 0.03
            if not other or abs(s.speed) > st.stall_mps:
                self.other_since = None
            else:
                self.other_since = self.other_since if self.other_since is not None else s.now
                if s.now - self.other_since >= st.flip_s:
                    self.back, self.other_since = not self.back, None
            along = -fwd if self.back else fwd
            return Plan(max(0.0, along), turn, "stair", self.back, MANUAL)

        if p in (TURN, FACE):
            if not on:
                # the driver let go: the turn stands, so no headway and no hold to count while
                # it does (else on going on the turn flipped side at once, and two pauses backed
                # the chair away, #509)
                self.turn_at = self.held_since = None
                away = p == TURN and fwd < -0.03
                if not away:
                    self.other_since = None
                elif self.other_since is None:
                    self.other_since = s.now
                if away and s.now - self.other_since >= st.flip_s:
                    self._go(DRIVE, s)  # the driver backs away, and keeps to it: not this flight
                    return Plan(fwd, turn, "drive", False, DRIVE)
                return Plan(0.0, 0.0, "drive", False, p)
            # going on: the driver backing away has to keep to it for flip_s from here, not
            # from a single tick back long before (#509)
            self.other_since = None
            if s.now < self.backoff_until:  # held both ways round: back away from it
                return Plan(-st.back_mps, 0.0, "drive", False, p)
            done, w = self._turned(s)
            centre = self._centre(s) if not done and s.held else 0.0
            if centre:
                return Plan(centre, 0.0, "drive", False, p)
            if not done and self.flips >= 2 and p == FACE and self.backoffs >= st.tries:
                # no room to turn round on this landing (b14n, campus flight A, 5 Dec: it stood
                # half turned 35 s with nothing said): the driver steers from here, MANA's
                # all-round view still holding what would touch or go over an edge
                self.gave_up_at = s.now
                self._go(DRIVE, s)
                return Plan(0.0, 0.0, "drive", False, DRIVE)
            if not done and self.flips >= 2:
                self.flips, self.backoff_until = 0, s.now + st.backoff_s
                self.backoffs += 1
                return Plan(-st.back_mps, 0.0, "drive", False, p)
            if not done:
                return Plan(0.0, w, "drive", False, p)
            self._go(BACK if p == TURN else DRIVE, s)
            p = self.phase
            if p == DRIVE:
                return Plan(0.0, 0.0, "drive", False, DRIVE)

        if p == BACK:
            if not on:
                self.slow_since = None
                return Plan(0.0, 0.0, "drive", True, BACK)
            if math.dist(s.xy, self.start_xy) > st.back_max_m:
                self._go(FACE, s)  # no riser: turn back round and leave it to the driver
                return Plan(0.0, 0.0, "drive", False, FACE)
            moving = abs(s.speed) > st.stall_mps
            # standing counts only while the gate sends the chair back: stopped by the core or
            # held for something behind, it is not at a riser (it may be at a wall or a person)
            pushing = s.sent >= 0.5 * st.back_mps and not stop
            if moving or not pushing or s.now - self.since < 1.0:
                self.slow_since = None
            else:
                self.slow_since = s.now if self.slow_since is None else self.slow_since
                if s.now - self.slow_since >= st.stall_s:
                    self._go(DEPLOY_UP, s)
                    return Plan(st.creep_mps, 0.0, "stair", True, DEPLOY_UP)
            return Plan(st.back_mps, 0.0, "drive", True, BACK)

        if p == DEPLOY_UP:
            if stair and s.now - self.since >= st.deploy_s:
                self._go(CLIMB, s)
            else:
                return Plan(st.creep_mps if on else 0.0, 0.0, "stair", True, DEPLOY_UP)
            p = self.phase

        if p == APPROACH:
            if mode != TRACKS or reason != DOWN_REASON:
                self._go(DRIVE, s)  # the yes is gone (the core asks again, or it is wheels)
                return Plan(0.0, 0.0, "drive", False, DRIVE)
            if s.edge_ahead_m > st.deploy_edge_m:
                return Plan(min(max(fwd, 0.0), st.approach_mps), 0.0, "drive", False, APPROACH)
            self._go(DEPLOY_DOWN, s)  # there, or the edge out of the camera's sight: here
            return Plan(0.0, 0.0, "stair", False, DEPLOY_DOWN)

        if p == DEPLOY_DOWN:
            if stair and s.now - self.since >= st.deploy_s:
                self._go(DESCEND, s)
            else:
                return Plan(0.0, 0.0, "stair", False, DEPLOY_DOWN)
            p = self.phase

        if p in (CLIMB, DESCEND):
            parked = self._parked(s)
            if p == CLIMB and not self.on_steps:
                # the tracks all on the flight; or, on a curb or a flight shorter than the tracks
                # (2 or 3 risers), over its top and level again before that (Waqas's review)
                flat = abs(s.pitch - st.flat_pitch_rad) <= st.level_rad
                self.on_steps = self._all_on(s) or (self.on_flight and flat)
            if parked:
                self._go(TOP if p == CLIMB else FOOT, s)
                return Plan(0.0, 0.0, "drive", p == CLIMB, self.phase)
            return Plan(max(0.0, fwd), 0.0, "stair", p == CLIMB, p)

        if p in (TOP, FOOT):
            if stair or s.now - self.since < st.deploy_s:
                return Plan(0.0, 0.0, "drive", p == TOP, p)
            self._go(FACE if p == TOP else DRIVE, s)
            return Plan(0.0, 0.0, "drive", False, self.phase)

        return Plan(0.0, 0.0, "drive", False, self.phase)
