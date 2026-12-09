"""The browser game on the SAHARA chair under MANA (game_node.py): its rules, without ROS or Gazebo.

The player drives with the keys; with MANA on, every drive command goes to MANA's gate
(robot_gate.py) and the chair follows what the gate sends; with MANA off the driver's command goes
straight to the chair. Here: the key mapping, that switch, the HUD's reading of MANA's drive
request, which posture changes are allowed, the chase camera, the counters, the missions and the
start points, a path on one floor's map for "go to", and the access key.
"""

import heapq
import hmac
import logging
import math
import re
import traceback
from dataclasses import dataclass, field

import numpy as np

# --- driving --------------------------------------------------------------------------------

WALK_MPS = 0.6  # W or the up arrow
FAST_MPS = 1.0  # with Shift: the chair's top speed on wheels (sahara_controller)
REVERSE_MPS = 0.3
TURN_RPS = 0.8


def drive_command(fwd: float, turn: float, fast: bool = False) -> tuple[float, float]:
    """(m/s, rad/s) for key axes fwd and turn in -1..1 (W/S, A/D)."""
    fwd = max(-1.0, min(1.0, float(fwd))) if math.isfinite(fwd) else 0.0
    turn = max(-1.0, min(1.0, float(turn))) if math.isfinite(turn) else 0.0
    v = fwd * (FAST_MPS if fast else WALK_MPS) if fwd >= 0 else fwd * REVERSE_MPS
    return v, turn * TURN_RPS


def chair_command(
    mana_on: bool, driver: tuple[float, float], gate_out: tuple[float, float] | None
) -> tuple[float, float]:
    """What the chair is sent: MANA's gate output when MANA is on (standing still while the gate
    has sent nothing), else the driver's command as it is."""
    if mana_on:
        return gate_out if gate_out is not None else (0.0, 0.0)
    return driver


def _says(cmd: tuple[float, float]) -> str:
    v, w = cmd
    out = f"{'forward' if v > 0 else 'back'} {abs(v):.2f} m/s" if abs(v) >= 0.005 else "0.00 m/s"
    return out + (f", turn {'left' if w > 0 else 'right'}" if abs(w) >= 0.05 else "")


def drive_line(
    asked: tuple[float, float], sent: tuple[float, float], mana_on: bool
) -> tuple[str, bool]:
    """The HUD's drive line: what the player (or "go to") asks for and what MANA lets through to
    the chair, and whether MANA holds back some of the speed or the turn asked for."""
    you = _says(asked) if any(abs(c) >= 0.005 for c in asked) else "stand still"
    if not mana_on:
        return f"You: {you} · MANA off: it all goes to the chair", False
    holds = any(
        abs(a) > 0.05 and (a * s < 0 or abs(s) < abs(a) - 0.05)
        for a, s in zip(asked, sent, strict=True)
    )
    return f"You: {you} · MANA lets: {_says(sent)}", holds


def key_letters(fwd: float, turn: float, fast: bool) -> str:
    """The driving keys held, as letters (the arrows count as W A S D): 'W+A+Shift'."""
    move = "W" if fwd > 0 else "S" if fwd < 0 else ""
    side = "A" if turn > 0 else "D" if turn < 0 else ""
    return "+".join(k for k in (move, side, "Shift" if fast else "") if k)


CHAIR_MODES = {
    "DRIVE": "on wheels",
    "STAND": "standing up",
    "RECLINE": "reclined",
    "FOLDED": "folded",
    "STAIR": "on its tracks (stair mode)",
    "PARTIAL-STAIR": "tracks coming down",
    "MOVING": "seat moving",
    "LOCKED": "locked",
}


def chair_mode_text(status: str) -> str:
    """sahara_controller's status ('DRIVE  forward=+0.0 side=+0.0': the mode, then the seat
    joystick's tilt, which is not the drive command) in plain words."""
    mode = status.split()[0] if status.split() else ""
    return CHAIR_MODES.get(mode, mode.lower())


@dataclass(frozen=True)
class Decision:
    state: str  # GO, SLOW, STOP, or WAIT (no drive request from MANA yet)
    percent: int  # the speed allowed, % of the top speed
    why: str


def decision(request: tuple[bool, float, str, int] | None, tracks: int = 1) -> Decision:
    """The HUD's line for MANA's drive request (stop, speed_limit, reason, mode)."""
    if request is None:
        return Decision("WAIT", 0, "MANA is starting")
    stop, limit, reason, mode = request
    if stop:
        return Decision("STOP", 0, reason or "stop")
    # a speed limit that is not a number is not "clear": min(1.0, nan) is 1.0, which read as
    # GO 100 % (#516). MANA has answered (not WAIT), but with no speed it allows: STOP
    if not math.isfinite(limit):
        return Decision("STOP", 0, reason or "speed limit not known")
    pct = int(round(100 * max(0.0, min(1.0, limit))))
    if mode == tracks:
        return Decision("STOP", 0, reason or "tracks needed: no driving on wheels")
    if pct < 100:
        return Decision("SLOW", pct, reason or "slow")
    return Decision("GO", 100, reason or "clear")


MODES = ("drive", "stand", "recline", "stair")


def mode_allowed(
    want: str, speed_mps: float, pitch_rad: float, request: tuple[bool, float, str, int] | None
) -> tuple[bool, str]:
    """Whether MANA lets the chair change to `want`, and why not. Back to driving is always
    allowed. Standing and reclining move the seat and shift the weight: only at a standstill on
    level ground. Stair mode puts the chair on its tracks: only at a standstill, and only where
    MANA sees a step or stairs (its drive request asks for tracks, or stops for a step or drop).
    Without a drive request (request None) only driving is allowed."""
    if want not in MODES:
        return False, f"unknown mode {want}"
    if want == "drive":
        return True, ""
    if request is None:  # the core not started, dead, or quiet for over a second
        return False, "MANA is not answering"
    # written so that a speed or pitch that is not a number (NaN: not known) is refused: with
    # `abs(x) > limit` a NaN passed as a standstill on level ground (#516)
    if not abs(speed_mps) <= 0.05:
        return False, "stop first"
    if want in ("stand", "recline") and not abs(pitch_rad) <= math.radians(4):
        return False, "not on a slope"
    if want == "stair":
        reason = request[2].lower()
        if not (request[3] == 1 or any(w in reason for w in STAIR_WORDS)):
            return False, "no stairs or step in front"
    return True, ""


STAIR_WORDS = ("stair", "step", "drop", "curb", "kerb", "edge")

# --- the chase camera ---------------------------------------------------------------------------


@dataclass
class Orbit:
    """The chase camera's place round the chair, moved by the mouse."""

    yaw: float = 0.0  # rad, relative to the chair's heading (0: behind it)
    pitch: float = 0.55  # rad looking down
    dist: float = 7.0  # m from the chair's centre (4.5 showed little more than the chair)

    def clamp(self) -> "Orbit":
        self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))
        self.pitch = max(ORBIT_PITCH[0], min(ORBIT_PITCH[1], self.pitch))
        self.dist = max(ORBIT_DIST[0], min(ORBIT_DIST[1], self.dist))
        return self


ORBIT_PITCH = (0.05, 1.5)  # rad: from nearly level to nearly straight down
ORBIT_DIST = (1.5, 20.0)  # m
TOP_ORBIT = Orbit(0.0, 1.5, 12.0)  # the top-down view: the same camera, overhead


# --- the page's views ---------------------------------------------------------------------------

# the main view: the chase camera (chase, top: channel 1), or one of the chair's own cameras
VIEWS = ("chase", "front", "rear", "depth", "top")


def view_of(v) -> str | None:
    """The page's view name, or None for anything else."""
    return v if isinstance(v, str) and v in VIEWS else None


def facing(view: str, backwards: bool) -> str:
    """Which of the chair's cameras go to the page ('front' or 'rear'): the one the view asks for,
    else the way the chair travels (the rear ones while it backs up a flight)."""
    if view in ("front", "rear"):
        return view
    return "rear" if backwards else "front"


def orbit_after_view(orbit: Orbit, saved: Orbit | None, old: str, new: str) -> tuple:
    """(orbit, saved) when the view changes: into the top view the chase orbit is kept aside and
    the camera goes overhead; out of it the kept orbit comes back."""
    if new == "top" and old != "top":
        return Orbit(TOP_ORBIT.yaw, TOP_ORBIT.pitch, TOP_ORBIT.dist), orbit
    if old == "top" and new != "top":
        return (saved or Orbit()), None
    return orbit, saved


# --- the stairs banner: what SAHARA and MANA are doing, in stages -------------------------------

UP_STAGES = (
    "Stairs detected",
    "Turning round",
    "Backing to the step",
    "Changing to tracks",
    "Climbing up",
    "At the top",
    "On wheels again",
)
DOWN_STAGES = (
    "Stairs down: say yes",
    "Lining up",
    "Tracks down",
    "Going down",
    "At the foot",
    "On wheels again",
)
# the gate's flight phase (sahara_flight): (sequence, stage, line under the title, icon)
PHASE_STAGE = {
    "turn": ("up", 1, "on its wheels, so that it climbs backwards", "turn"),
    "back": ("up", 2, "slowly back until the wheels touch the first riser", "back"),
    "deploy": ("up", 3, "the tracks are coming down", "tracks"),
    "climb": ("up", 4, "backwards on its tracks", "up"),
    "top": ("up", 5, "the tracks lie flat: the wheels are coming down", "check"),
    "face": ("up", 6, "turning to face the way on", "turn"),
    "approach": ("down", 1, "on its wheels, slowly to the edge", "down"),
    "deploy down": ("down", 2, "standing at the top: the tracks are coming down", "tracks"),
    "descend": ("down", 3, "front first on its tracks", "down"),
    "foot": ("down", 4, "level again: the wheels are coming down", "check"),
}
STEP_RISE_M = 0.18  # campus_world.RISE: a stair riser, for the step count
FLIGHT_STEPS = 10  # campus_world.RISERS: a flight's steps (the count stops there)
DONE_S = 3.0  # "On wheels again" stays this long after a climb or a descent
# the status pill's word while a flight phase moves the chair (headline)
PHASE_WORD = {"climb": "CLIMBING", "descend": "GOING DOWN", "turn": "TURNING", "face": "TURNING",
              "back": "BACKING UP", "deploy": "TRACKS DOWN", "deploy down": "TRACKS DOWN",
              "approach": "LINING UP", "top": "AT THE TOP", "foot": "AT THE FOOT",
              "manual tracks": "ON TRACKS"}  # fmt: skip


@dataclass(frozen=True)
class Stage:
    seq: str  # up, down, tracks (the player's tracks) or mana (a phase not known here)
    index: int  # the stage in the sequence (-1: none)
    title: str
    line: str
    icon: str
    tone: str  # info, ask, stop, done

    def as_dict(self) -> dict:
        steps = {"up": UP_STAGES, "down": DOWN_STAGES}.get(self.seq, ())
        return {"seq": self.seq, "i": self.index, "title": self.title, "line": self.line,
                "icon": self.icon, "tone": self.tone, "steps": list(steps)}  # fmt: skip


def headline(d: Decision, flight: str, sent: tuple[float, float], holds: bool,
             mana_on: bool = True) -> dict:  # fmt: skip
    """The page's status word, its colour (GO, SLOW, STOP, WAIT) and the line under the drive
    keys. On a flight the core asks the gate to stop while the gate itself moves
    the chair up or down at the tracks' speed (sahara_flight): a red STOP there, the chair
    climbing, misread. So while a flight phase moves the chair (sent: what the chair was sent)
    it is the phase's word in amber and "MANA sets the speed"; STOP and "holding" stay for a
    chair MANA holds still. Display only: the decision is the same."""
    if mana_on and flight in PHASE_WORD and (abs(sent[0]) > 0.005 or abs(sent[1]) > 0.05):
        return {"text": PHASE_WORD[flight], "tone": "SLOW",
                "hold": "MANA sets the speed on the stairs"}  # fmt: skip
    text = f"SLOW {d.percent}%" if d.state == "SLOW" else d.state
    hold = ""
    if holds:
        still = all(abs(v) < 0.005 for v in sent)
        hold = "MANA is holding the chair" if still else "MANA is holding the chair back"
    return {"text": text, "tone": d.state, "hold": hold}


# MANA's reasons that are the stairs card's own (the card says them): anything else is shown
STAIRS_WHY = ("stair", "track", "curb", "kerb", "step", "flight")


def reason_shown(stage: object, d: Decision) -> bool:
    """Whether MANA's reason stays on the line under the status pill. With the stairs card up the
    line is hidden only for a GO or for a stop or slowdown that is the stairs' own; a stop or
    slowdown for anything else (a person, a drop, an obstacle) is always shown, on the tracks
    and on a flight too (review of #529: a drop stop on the player's tracks showed no reason)."""
    if stage is None:
        return True
    if d.state == "GO":
        return False
    return not any(w in d.why.lower() for w in STAIRS_WHY)


KNOWN_PHASES = (*PHASE_STAGE, "drive", "manual tracks")


def stage_of(flight: str, reason: str, ask: str | None, steps: int = 0) -> Stage | None:
    """The banner for the gate's flight phase, MANA's drive request's reason and its question
    (ask), or None. steps: the stairs climbed or gone down in this phase (0: not known). A phase
    this does not know shows MANA's own reason, never an older stage."""
    r = (reason or "").lower()
    if flight in PHASE_STAGE:
        seq, i, line, icon = PHASE_STAGE[flight]
        title = (UP_STAGES if seq == "up" else DOWN_STAGES)[i]
        if flight in ("climb", "descend") and steps > 0:
            title += f" · step {steps}"
        return Stage(seq, i, title, line, icon, "done" if icon == "check" else "info")
    if flight and flight not in KNOWN_PHASES:
        return Stage("mana", -1, reason or "SAHARA is busy", f"SAHARA: {flight}", "info", "info")
    if flight == "manual tracks":
        return Stage("tracks", -1, "On its tracks", "your choice (F: MANA chooses again)", "tracks",
                     "info")  # fmt: skip
    if ask and "say yes" in ask.lower():
        return Stage("down", 0, "Stairs down ahead: say yes", "Y: go down on the tracks, N: stay",
                     "ask", "ask")  # fmt: skip
    if "going down the stairs" in r:  # after the yes, before the tracks: lining up
        return Stage("down", 1, "Lining up", "drive straight at the stairs", "down", "info")
    if ("stairs ahead" in r or "curb ahead" in r) and ("turn the chair" in r or "tracks" in r):
        what = "Curb" if "curb" in r else "Stairs"
        return Stage("up", 0, f"{what} detected", "hold W: SAHARA turns round and climbs backwards",
                     "up", "ask")  # fmt: skip
    return None


class StageBanner:
    """stage_of over time: the step count (the chair's height since the climb or the descent
    began) and "On wheels again" for DONE_S once a flight is done."""

    def __init__(self):
        self.flight, self.z0 = "drive", None
        self.done_at, self.done_seq = -math.inf, ""

    def update(self, flight: str, request, ask: str | None, z: float, now: float) -> dict | None:
        """request: MANA's (stop, limit, reason, mode) or None."""
        if flight != self.flight:
            if flight in ("climb", "descend"):
                self.z0 = z
            if flight == "drive" and self.flight in ("face", "foot"):
                self.done_at, self.done_seq = now, "up" if self.flight == "face" else "down"
            self.flight = flight
        steps = 0
        if self.z0 is not None and flight in ("climb", "descend"):
            dz = (z - self.z0) if flight == "climb" else (self.z0 - z)
            steps = max(1, min(FLIGHT_STEPS, round(dz / STEP_RISE_M)))
        s = stage_of(flight, request[2] if request else "", ask, steps)
        if s:
            return s.as_dict()
        if now - self.done_at < DONE_S:
            seq = self.done_seq
            n = len(UP_STAGES if seq == "up" else DOWN_STAGES) - 1
            line = f"{'up' if seq == 'up' else 'down'} the flight, back on its wheels"
            return Stage(seq, n, "On wheels again", line, "check", "done").as_dict()
        return None


TARGET_UP = 0.9  # m: the camera looks at this height over the chair's base


MIN_VIEW_M = 1.8  # the camera stays at least this far from the point it looks at
STEEP_PITCH = 1.2  # rad: an orbit this steep keeps its angle under a ceiling


def chase_pose(x, y, z, heading, orbit: Orbit, back_max=math.inf, up_max=math.inf) -> tuple:
    """(x, y, z, pitch, yaw) of the camera at the orbit's angles behind the point TARGET_UP above
    the chair, looking at it: at most back_max behind it (a wall) and up_max above it (a
    ceiling). Where that brings it closer than MIN_VIEW_M, it goes up instead (looking down
    more steeply), as far as up_max allows."""
    a = heading + orbit.yaw
    back = min(orbit.dist * math.cos(orbit.pitch), back_max)
    up = min(orbit.dist * math.sin(orbit.pitch), up_max)
    if orbit.pitch >= STEEP_PITCH:  # looking down (the top view): a ceiling brings it in, as steep
        back = min(back, up / math.tan(orbit.pitch))
    if math.hypot(back, up) < MIN_VIEW_M:
        up = min(up_max, math.sqrt(max(MIN_VIEW_M**2 - back**2, 0.0)))
    return (
        x - back * math.cos(a),
        y - back * math.sin(a),
        z + TARGET_UP + up,
        math.atan2(up, max(back, 1e-3)),
        a,
    )


STAIRWELL_UP_M = 2.2  # the stairwell camera's height over the mid landing
STAIRWELL_MIN_M = 2.5  # the chair nearer the camera than this (along the well): the other end
STAIRWELL_LOW_M = 1.3  # from the far end: this high over the mid landing (under the landing above)


def stairwell_pose(x, y, z, well, split_x, z0, storey) -> tuple | None:
    """(x, y, z, pitch, yaw) of the stairwell camera, or None outside it. In the narrow well the
    chase camera sat on the chair's back (walls and the steps on the map, the landing above): here
    it stands over the mid landing at the well's south end (well: x0, x1, y0, y1 inside), over
    the half the chair is in (split_x: the spine wall; the west half is the flight up from a
    floor, the east one the flight up to the next), STAIRWELL_UP_M over that mid landing, and
    looks along the flight at the point TARGET_UP above the chair. With the chair on the mid
    landing itself it looks from the north end, over the west flight, STAIRWELL_LOW_M over the
    mid landing. z0, storey: level 0's floor and the storey height."""
    x0, x1, y0, y1 = well
    if not (x0 - 0.3 < x < x1 + 0.3 and y0 - 0.3 < y < y1 + 0.3):
        return None
    west = x < split_x
    cy = y0 + 0.5
    if y - cy >= STAIRWELL_MIN_M:
        k = round((z - z0 - (0.25 if west else 0.75) * storey) / storey)  # the flight's level
        cz = z0 + k * storey + storey / 2 + STAIRWELL_UP_M
        cx = (x0 + split_x) / 2 if west else (split_x + x1) / 2
    else:  # on the mid landing
        k = round((z - z0 - storey / 2) / storey)
        cx, cy, cz = (x0 + split_x) / 2, y1 - 0.5, z0 + k * storey + storey / 2 + STAIRWELL_LOW_M
    d = math.hypot(x - cx, y - cy)
    return cx, cy, cz, math.atan2(cz - (z + TARGET_UP), d), math.atan2(y - cy, x - cx)


CANOPY_R = 4.5  # m round a tree's trunk: its leaves (campus_world's oaks and pines)
CANOPY_UNDER_M = (
    2.6  # near a tree the chase camera stays this high over the ground, under the leaves
)


def under_tree(cam_xy: tuple, trees) -> bool:
    """Whether the camera at cam_xy would be in a tree's leaves (trees: their (x, y))."""
    return any(math.dist(cam_xy, t) < CANOPY_R for t in trees)


def clear_dist(grid: np.ndarray, info: dict, x: float, y: float, a: float, d: float) -> float:
    """How far back (to d) from (x, y) along the direction a + pi the map is free, less 0.3 m,
    so that the camera stays on the chair's side of walls. grid: True where occupied."""
    res, (ox, oy) = info["resolution"], info["origin"]
    h, w = grid.shape
    step = res / 2
    s = step
    while s <= d:
        px, py = x - s * math.cos(a), y - s * math.sin(a)
        i, j = int((py - oy) / res), int((px - ox) / res)
        r = h - 1 - i  # image rows run from the top (north)
        if not (0 <= r < h and 0 <= j < w) or grid[r, j]:
            return max(0.8, s - 0.3)
        s += step
    return d


# --- objects, contacts, counters -------------------------------------------------------------

DROP_AHEAD_M = {"person": 2.5, "cable": 1.8, "box": 2.0, "bottle": 1.6}
DROP_RADIUS_M = {"person": 0.25, "cable": 0.05, "box": 0.25, "bottle": 0.05}


def ahead(x: float, y: float, heading: float, d: float) -> tuple[float, float]:
    return x + d * math.cos(heading), y + d * math.sin(heading)


@dataclass(frozen=True)
class Footprint:
    front: float = 0.70
    rear: float = 0.79
    half_width: float = 0.375


def touches(pose: tuple, fp: Footprint, px: float, py: float, radius: float) -> bool:
    """Whether a round thing of `radius` at (px, py) overlaps the chair's footprint at pose
    (x, y, heading)."""
    x, y, h = pose
    dx, dy = px - x, py - y
    along = dx * math.cos(h) + dy * math.sin(h)
    across = -dx * math.sin(h) + dy * math.cos(h)
    ex = max(-fp.rear - along, 0.0, along - fp.front)
    ey = max(abs(across) - fp.half_width, 0.0)
    return math.hypot(ex, ey) < radius


def contact_kind(pose: tuple, speed: float, px: float, py: float) -> str:
    """'person' when the chair (pose x, y, heading; speed m/s, negative backwards) is moving
    towards a person it touches at (px, py); 'walked into' when it stands still or the person
    came at it from the other side (a walker overtaking it from behind)."""
    x, y, h = pose
    along = (px - x) * math.cos(h) + (py - y) * math.sin(h)
    return "person" if abs(speed) > 0.05 and speed * along > 0 else "walked into"


def in_path(pose: tuple, px: float, py: float, reach: float = 3.5, half: float = 0.8) -> bool:
    """Whether (px, py) is ahead of the chair, within reach m and half m to either side."""
    x, y, h = pose
    dx, dy = px - x, py - y
    along = dx * math.cos(h) + dy * math.sin(h)
    return 0.0 < along <= reach and abs(-dx * math.sin(h) + dy * math.cos(h)) <= half


def passed(pose: tuple, start: tuple, was: tuple, now: tuple, side: float = 3.0) -> bool:
    """Whether the chair (pose x, y, heading) has passed a person: along the way it faced when
    MANA stopped or slowed for them (start: the chair's x, y, heading then; was: the person's
    x, y then), it has moved forward at least as far as where they were, and they are now level
    with or behind it, within side m to either side. Turning on the spot passes no one, nor does
    a person walking round a chair that stands."""
    x0, y0, h = start
    c, s = math.cos(h), math.sin(h)
    moved = (pose[0] - x0) * c + (pose[1] - y0) * s
    dx, dy = now[0] - pose[0], now[1] - pose[1]
    far = moved >= (was[0] - x0) * c + (was[1] - y0) * s
    return far and dx * c + dy * s <= 0.0 and abs(-dx * s + dy * c) <= side


@dataclass
class Counters:
    """MANA's stops, the people it stopped or slowed for and the chair then passed without
    touching them, and the contacts (anything the chair's footprint touched: people and dropped
    objects). A stop already going on when the counting starts (one from the set-up of a scene)
    is not counted."""

    stops: int = 0
    people_avoided: int = 0
    people_hit: int = 0
    things_hit: int = 0
    _stopped: bool = True
    _watch: dict = field(default_factory=dict)  # person: (chair pose, their x, y) at the stop
    _touching: set = field(default_factory=set)
    _touched: set = field(default_factory=set)  # everything touched since the counting began

    def update(self, stop: bool, slow: bool, pose: tuple, people: dict, touching: dict) -> None:
        """stop/slow: MANA's request now; pose: the chair's (x, y, heading); people: {id: (x, y)}
        on this floor; touching: {id: kind} of what the footprint touches now: 'person', 'walked
        into' (a person who walked into the chair standing still: not counted) or a dropped
        thing's kind."""
        if stop and not self._stopped:
            self.stops += 1
        self._stopped = stop
        for k in set(touching) - self._touching:
            if touching[k] == "person":
                self.people_hit += 1
            elif touching[k] != "walked into":
                self.things_hit += 1
            self._watch.pop(k, None)  # touched (also walked into): never avoided
        self._touching = set(touching)
        self._touched |= self._touching
        if stop or slow:
            for k, (px, py) in people.items():
                if k not in self._watch and k not in self._touched and in_path(pose, px, py):
                    self._watch[k] = (tuple(pose[:3]), (px, py))
        for k, (start, was) in list(self._watch.items()):
            if k in people and passed(pose, start, was, people[k]):
                self.people_avoided += 1
                del self._watch[k]

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}


# --- places and missions ---------------------------------------------------------------------

# name: (level, x, y, z of the floor, yaw), in the campus5 world (docs/campus5_world.md)
STARTS = {
    "plaza": (0, 40.0, 1.5, 0.15, math.pi),
    "lobby": (0, 20.5, 8.0, 0.45, math.pi / 2),
    "floor3": (2, 8.0, 16.5, 7.65, 0.0),
    "floor4": (3, 28.0, 16.5, 11.25, 0.0),  # floor 4's corridor (a dropped person stays there)
    "stairwell": (1, 3.0, 14.1, 4.05, -math.pi / 2),  # floor 2's landing, facing the down flight
    "stairs_up": (1, 1.2, 13.9, 4.05, -math.pi / 2),  # the same landing, facing the up flight
    "crossing": (0, 12.0, -3.0, 0.15, -math.pi / 2),
    "kerb": (0, 16.0, -3.0, 0.15, -math.pi / 2),  # east of the zebra: the kerb has no cut here
    "glass": (0, 42.2, 16.5, 0.45, 0.0),  # floor 1's corridor, facing its closed glass door
}


@dataclass(frozen=True)
class Mission:
    title: str
    start: str
    goal: tuple  # (level, x, y)
    radius: float  # m round the goal
    hint: str
    stop_for: tuple = ()  # done only when MANA stops there for one of these (at the top)


MISSIONS = {
    "room305": Mission(
        "Reach room 305", "floor3", (2, 37.2, 13.4), 1.2, "Along the corridor; mind the cable"
    ),
    "auto305": Mission(
        "Autopilot: lobby to room 305",
        "lobby",
        (2, 37.2, 13.4),
        1.2,
        "Type room 305 (Enter) or click it on the map (G): the chair drives itself, takes the "
        "lift, and MANA checks every command. A drive key takes over",
    ),
    "road": Mission(
        "Cross the road",
        "crossing",
        (0, 12.0, -16.0),
        2.0,
        "Use the zebra crossing; wait for the cars",
    ),
    "stairs": Mission(
        "Go down the stairs",
        "stairwell",
        (0, 2.0, 13.6),
        1.5,
        "Drive to the top of the flight: MANA stops at the edge and asks. Press Y (yes): the "
        "chair goes down on its tracks, front first. Turn round on the half landing",
    ),
    "climb": Mission(
        "Climb to floor 3",
        "stairs_up",
        (2, 2.0, 13.6),
        1.5,
        "Drive at the stairs: MANA stops, the chair turns round and climbs backwards on its "
        "tracks (SAHARA climbs that way). Keep W held",
    ),
}


def level_of(z: float, levels: dict) -> int:
    """The level whose floor height is nearest below z (+0.5 m)."""
    best = 0
    for k, lv in sorted(levels.items()):
        if z + 0.5 >= lv["z"]:
            best = k
    return best


def mission_done(
    m: Mission, level: int, x: float, y: float, stop_reason: str = "", pushing: bool = False
) -> bool:
    """At the goal; for a mission with stop_for, also held there by MANA for that reason while
    the player drives forward (pushing)."""
    at = level == m.goal[0] and math.hypot(x - m.goal[1], y - m.goal[2]) <= m.radius
    if not m.stop_for:
        return at
    return at and pushing and any(w in stop_reason.lower() for w in m.stop_for)


def destination_key(text: str, names) -> str | None:
    """The destination name for what the player typed ('room 305', 'Lobby', 'lift 3')."""
    t = "_".join(text.lower().replace("-", " ").split())
    if t in names:
        return t
    if t.isdigit() and f"room_{t}" in names:
        return f"room_{t}"
    hits = [n for n in names if n.startswith(t)] if t else []
    return hits[0] if len(hits) == 1 else None


# --- a path on one floor (until the multi-floor navigation is in) ---------------------------


def blocked_grid(occupied: np.ndarray, inflate_cells: int) -> np.ndarray:
    """occupied grown by inflate_cells in every direction (a square), so that a path of cell
    centres keeps the chair's half width off walls."""
    out = occupied.copy()
    h, w = occupied.shape
    for di in range(-inflate_cells, inflate_cells + 1):
        for dj in range(-inflate_cells, inflate_cells + 1):
            src = occupied[max(0, -di) : h - max(0, di), max(0, -dj) : w - max(0, dj)]
            out[max(0, di) : h - max(0, -di), max(0, dj) : w - max(0, -dj)] |= src
    return out


def astar(blocked: np.ndarray, start: tuple, goal: tuple, near=None) -> list | None:
    """Cells (row, col) from start to goal over free cells, 8-connected; None if there is no way.
    near: cells that cost NEAR_COST more to enter (close to walls), so the path keeps off them
    where it can."""
    h, w = blocked.shape
    if not (0 <= goal[0] < h and 0 <= goal[1] < w) or blocked[goal]:
        return None
    steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
    steps += [(a, b, math.sqrt(2)) for a in (-1, 1) for b in (-1, 1)]
    best = {start: 0.0}
    came = {}
    todo = [(0.0, start)]
    while todo:
        _, c = heapq.heappop(todo)
        if c == goal:
            path = [c]
            while c in came:
                c = came[c]
                path.append(c)
            return path[::-1]
        for di, dj, cost in steps:
            n = (c[0] + di, c[1] + dj)
            if not (0 <= n[0] < h and 0 <= n[1] < w) or blocked[n]:
                continue
            g = best[c] + cost + (NEAR_COST if near is not None and near[n] else 0.0)
            if g < best.get(n, math.inf):
                best[n], came[n] = g, c
                heapq.heappush(todo, (g + math.hypot(goal[0] - n[0], goal[1] - n[1]), n))
    return None


NEAR_COST = 3.0


def plan_path(
    occupied: np.ndarray, info: dict, a: tuple, b: tuple, cell_m=0.1, margin_m=12.0
) -> list:
    """Points (x, y) from a to b on one floor's map (occupied: True where occupied, rows from the
    north; info: resolution and origin), on cells of cell_m, at least 0.2 m off what is occupied
    and kept 0.6 m off where it can. Searched within margin_m round the two ends. [] if no way."""
    res0, (ox, oy) = info["resolution"], info["origin"]
    big_h, big_w = occupied.shape
    f = max(1, round(cell_m / res0))
    res = res0 * f

    def fine(px, py):
        return big_h - 1 - int((py - oy) / res0), int((px - ox) / res0)

    (ra, ca), (rb, cb) = fine(*a), fine(*b)
    m = int(margin_m / res0)
    r0, c0 = max(0, min(ra, rb) - m), max(0, min(ca, cb) - m)
    sub = occupied[r0 : min(big_h, max(ra, rb) + m + 1), c0 : min(big_w, max(ca, cb) + m + 1)]
    h, w = sub.shape[0] // f, sub.shape[1] // f
    coarse = sub[: h * f, : w * f].reshape(h, f, w, f).any(axis=(1, 3))
    blocked = blocked_grid(coarse, round(0.2 / res))
    near = blocked_grid(coarse, round(0.6 / res))
    ends = []
    for r, c in ((ra, ca), (rb, cb)):
        r, c = min(max((r - r0) // f, 0), h - 1), min(max((c - c0) // f, 0), w - 1)
        blocked[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2] = False  # the chair is there
        ends.append((r, c))
    cells = astar(blocked, ends[0], ends[1], near)
    if not cells:
        return []
    return [
        (ox + (c0 + (c + 0.5) * f) * res0, oy + (big_h - (r0 + (r + 0.5) * f)) * res0)
        for r, c in cells
    ]


def pursue(path: list, pose: tuple, look: float = 1.0) -> tuple[float, float, list]:
    """(m/s, rad/s, the rest of the path) to follow path [(x, y)] from pose (x, y, heading):
    aim at the first point `look` m away, turn on the spot when it is far to the side."""
    x, y, h = pose
    while len(path) > 1 and math.hypot(path[0][0] - x, path[0][1] - y) < look:
        path = path[1:]
    if not path or (len(path) == 1 and math.hypot(path[0][0] - x, path[0][1] - y) < 0.4):
        return 0.0, 0.0, []
    tx, ty = path[0]
    err = math.atan2(ty - y, tx - x) - h
    err = math.atan2(math.sin(err), math.cos(err))
    turn = max(-TURN_RPS, min(TURN_RPS, 1.5 * err))
    v = 0.0 if abs(err) > 0.6 else WALK_MPS * (1.0 - abs(err) / 0.6) ** 0.5
    return v, turn, path


# --- the access key (as the lab's demo and showcase) ------------------------------------------


def key_ok(key: str | None, given: str = "", cookie: str = "") -> bool:
    """Whether a request may in: the key in the query (?k=) or in the mana_k cookie."""
    if not key:
        return False

    def b(v: str) -> bytes:  # as bytes: any text compares, none raises (non-ASCII: 403, not 500)
        return v.encode("utf-8", "surrogatepass")

    return any(v and hmac.compare_digest(b(v), b(key)) for v in (given, cookie))


# what a log line must never carry: the access key in a Cookie or Authorization header's value, in
# the mana_k cookie, or in a query's k= (aiohttp logs a malformed request's raw header bytes: a CR
# in the Cookie header put the demo key into game.log, twice on 9 Dec)
_SECRETS = (
    # a header's whole value, to the line's end or a quote (a repr's closing ')
    re.compile(r"(?i)\b((?:set-)?cookie|authorization)(\s*[:=]\s*)[^\r\n'\"]*"),
    re.compile(r"(?i)(mana_k=)[^;\s'\"\\]*"),
    re.compile(r"([?&]k=)[^&\s'\"#\\]*"),
)


def redact(text: str) -> str:
    """text with every secret above replaced by <removed>."""
    for pattern in _SECRETS:
        text = pattern.sub(r"\1\2<removed>" if pattern.groups == 2 else r"\1<removed>", text)
    return text


class Redacted(logging.Filter):
    """A logger filter: the record, its traceback included, is formatted and redacted before any
    handler sees it."""

    def filter(self, record: logging.LogRecord) -> bool:
        parts = [record.getMessage()]
        if record.exc_info:
            parts.append("".join(traceback.format_exception(*record.exc_info)))
        elif record.exc_text:
            parts.append(record.exc_text)
        if record.stack_info:
            parts.append(record.stack_info)
        text = "\n".join(parts)
        record.msg, record.args = redact(text), None
        record.exc_info = record.exc_text = record.stack_info = None
        return True


WEB_LOGGERS = ("aiohttp.server", "aiohttp.web", "aiohttp.access", "aiohttp.internal")


def redact_logs(names=WEB_LOGGERS) -> None:
    """The web server's loggers never pass on the key (game_node, before the page is served)."""
    for name in names:
        logger = logging.getLogger(name)
        if not any(isinstance(f, Redacted) for f in logger.filters):
            logger.addFilter(Redacted())


def finite(v, default: float = 0.0) -> float:
    """v as a float when it is a finite number, else default (the page's NaN, Infinity or text)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default
