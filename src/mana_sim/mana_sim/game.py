"""The browser game on the SAHARA chair under MANA (game_node.py): its rules, without ROS or Gazebo.

The player drives with the keys; with MANA on, every drive command goes to MANA's gate
(robot_gate.py) and the chair follows what the gate sends; with MANA off the driver's command goes
straight to the chair. Here: the key mapping, that switch, the HUD's reading of MANA's drive
request, which posture changes are allowed, the chase camera, the counters, the missions and the
start points, a path on one floor's map for "go to", and the access key.
"""

import heapq
import hmac
import math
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
    pct = int(round(100 * max(0.0, min(1.0, limit))))
    if stop:
        return Decision("STOP", 0, reason or "stop")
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
    if abs(speed_mps) > 0.05:
        return False, "stop first"
    if want in ("stand", "recline") and abs(pitch_rad) > math.radians(4):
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
    pitch: float = 0.45  # rad looking down
    dist: float = 4.5  # m from the chair's centre

    def clamp(self) -> "Orbit":
        self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))
        self.pitch = max(0.05, min(1.4, self.pitch))
        self.dist = max(1.5, min(12.0, self.dist))
        return self


TARGET_UP = 0.9  # m: the camera looks at this height over the chair's base


MIN_VIEW_M = 1.8  # the camera stays at least this far from the point it looks at


def chase_pose(x, y, z, heading, orbit: Orbit, back_max=math.inf, up_max=math.inf) -> tuple:
    """(x, y, z, pitch, yaw) of the camera at the orbit's angles behind the point TARGET_UP above
    the chair, looking at it: at most back_max behind it (a wall) and up_max above it (a
    ceiling). Where that brings it closer than MIN_VIEW_M, it goes up instead (looking down
    more steeply), as far as up_max allows."""
    a = heading + orbit.yaw
    back = min(orbit.dist * math.cos(orbit.pitch), back_max)
    up = min(orbit.dist * math.sin(orbit.pitch), up_max)
    if math.hypot(back, up) < MIN_VIEW_M:
        up = min(up_max, math.sqrt(max(MIN_VIEW_M**2 - back**2, 0.0)))
    return (
        x - back * math.cos(a),
        y - back * math.sin(a),
        z + TARGET_UP + up,
        math.atan2(up, max(back, 1e-3)),
        a,
    )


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
    "stairs_up": (1, 1.2, 14.1, 4.05, -math.pi / 2),  # the same landing, facing the up flight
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
        "Autopilot: plaza to room 305",
        "plaza",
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


def plan_path(occupied: np.ndarray, info: dict, a: tuple, b: tuple, cell_m=0.1) -> list:
    """Points (x, y) from a to b on one floor's map (occupied: True where occupied, rows from the
    north; info: resolution and origin), on cells of cell_m, at least 0.2 m off what is occupied
    and kept 0.6 m off where it can. Searched within 12 m round the two ends. [] if no way."""
    res0, (ox, oy) = info["resolution"], info["origin"]
    big_h, big_w = occupied.shape
    f = max(1, round(cell_m / res0))
    res = res0 * f

    def fine(px, py):
        return big_h - 1 - int((py - oy) / res0), int((px - ox) / res0)

    (ra, ca), (rb, cb) = fine(*a), fine(*b)
    m = int(12.0 / res0)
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


def finite(v, default: float = 0.0) -> float:
    """v as a float when it is a finite number, else default (the page's NaN, Infinity or text)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


# --- the autopilot's route on the page -----------------------------------------------------


def path_length(pts: list) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:], strict=False))


def turn_hint(pts: list, pose: tuple, near: float = 1.5, far: float = 12.0) -> str:
    """The next turn along pts [(x, y)] from pose (x, y, heading), as a driver's hint: "Turn
    left in 6 m", "Straight on". The first point between near and far m along the path where
    the way (a piece of the path) bends by more than 35 degrees from the chair's heading."""
    if len(pts) < 2:
        return ""
    x, y, h = pose
    along, prev = 0.0, (x, y)
    for p in pts:
        step = math.dist(prev, p)
        if step < 1e-6:
            continue
        a = math.atan2(p[1] - prev[1], p[0] - prev[0]) - h
        a = math.atan2(math.sin(a), math.cos(a))
        if along > far:
            break
        if along >= near and abs(a) > math.radians(35):
            return f"Turn {'left' if a > 0 else 'right'} in {along:.0f} m"
        along += step
        prev = p
    return "Straight on"


def nav_view(status: dict | None, flight: str, plan_len: float | None) -> dict:
    """The page's "nav" (see g1_notes.md) from go_to's status JSON (go_to/status), the SAHARA
    gate's flight phase and the length of Nav2's plan on this level (None: none)."""
    if not status:
        return {"goal": None, "state": "idle", "leg": "", "eta_s": None, "dist_m": None,
                "next": "", "text": ""}  # fmt: skip
    state = status.get("state", "idle")
    legs, i = status.get("legs", []), status.get("leg", 0)
    leg = legs[i] if 0 <= i < len(legs) else ""
    kind = leg.split()[0] if leg else ""
    if state == "running":
        state = {"lift": "lift", "stairs": "stairs"}.get(kind, "driving")
        if flight not in ("", "drive"):
            state = "stairs"
    dist = eta = None
    if status.get("state") in ("running", "asking"):
        dist, eta = plan_len or 0.0, 0.0
        for k, r in enumerate(status.get("route", [])):
            if k < i:
                continue
            if r["kind"] == "drive":
                if k > i or plan_len is None:
                    dist += path_length(r["pts"])
            else:
                eta += 60.0 if r["kind"] == "lift" else 75.0 * abs(r["to"] - r["level"])
        eta = round(eta + dist / 0.45)
        dist = round(dist, 1)
    goal = status.get("goal") or None
    return {
        "goal": goal.replace("map_point", "point on the map").replace("_", " ") if goal else None,
        "state": state,
        "leg": leg,
        "eta_s": eta,
        "dist_m": dist,
        "next": "",
        "text": status.get("text", ""),
    }
