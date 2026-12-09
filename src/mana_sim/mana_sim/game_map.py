"""The game page's map and navigation: places, the planned route per floor, distance, ETA and the
next turn. No ROS: game_node calls it, and its output goes to the page (web/game_map.js).

A route is a list of legs as the page draws them:
    {"kind": "drive", "level": 2, "to_level": 2, "pts": [[x, y], ...], "dist_m": 31.0,
     "to": "Room 305"}
    {"kind": "lift" | "stairs", "level": 0, "to_level": 2, "pts": [[x, y]], "cost_s": 84.0,
     "to": "floor 3"}
Drive legs are the path on the level's map (game.plan_path), simplified; lift and stairs legs are
the connector's stop. route_from_legs turns floor_graph legs (go_to's plan, or plan_route's own)
into this; nav_status says where the chair is on it and what comes next.

Navigator is the stand-in that drives a route on the old game stack (one floor at a time, with
game.pursue); the SAHARA stack's go_to replaces its driving, the rest stays.
"""

from __future__ import annotations

import math
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

from mana_sim import game as g
from mana_sim.floor_graph import DRIVE_MPS, FloorGraph, Leg, Node, NoRoute

ARRIVE_M = 1.0  # this near the goal (on its level): arrived
LEG_END_M = 1.2  # this near a drive leg's end: on to the next leg (the lift, the stairs)
OFF_ROUTE_M = 3.0  # this far off the route on its level: plan again
REPLAN_S = 5.0  # at most this often
TURN_RAD = 0.7  # a bend of more than ~40 degrees is a turn to say
TURN_SPAN_M = 2.5  # measured over this much of the path each side of the bend
STUB_M = 1.0  # a last bend with less than this to the leg's end is not said
SIMPLIFY_M = 0.2  # the drawn route keeps within this of the planned path

# kind in destinations.yaml -> the icon the page draws; places of other kinds are not shown
ICONS = {
    "classroom": "room",
    "lab": "lab",
    "staff": "staff",
    "lift door": "lift",
    "toilets": "toilets",
    "lobby": "lobby",
    "entrance": "entrance",
    "ramp": "ramp",
    "ramp to the car park": "ramp",
    "crossing": "crossing",
    "bus stop": "bus",
    "car park": "parking",
    "bike rack": "bike",
    "plaza": "park",
    "lawn": "park",
    "roof": "roof",
    "corridor": "corridor",
}


def label(name: str, kind: str = "") -> str:
    """What the page calls a place: "Room 305", "Lift", "Women's toilets", "Crossing (west)"."""
    if m := re.fullmatch(r"room_(\d+)", name):
        return f"Room {m.group(1)}"
    if kind.startswith("stairwell") or name.startswith("stairs_"):
        return "Stairs"
    if name.startswith("lift_"):
        return "Lift"
    if m := re.fullmatch(r"toilets_([mw])_\d+", name):
        return "Men's toilets" if m.group(1) == "m" else "Women's toilets"
    if m := re.fullmatch(r"corridor_(east|west)_\d+", name):
        return f"{m.group(1).capitalize()} corridor"
    if m := re.fullmatch(r"crossing_x(-?\d+)", name):
        return "Crossing (west)" if int(m.group(1)) < 30 else "Crossing (east)"
    special = {"entrance_main": "Main entrance", "entrance_ramp_foot": "Entrance ramp"}
    return special.get(name, name.replace("_", " ").capitalize())


def places(dests: dict, levels: dict) -> list[dict]:
    """The places the map shows and the search finds: name, label, level, x, y, kind (the icon),
    sub (what it is, and its floor). Hazards (a cable, a shut glass door, a flight's top) are left
    out: they are for MANA to find."""
    out = []
    for name, d in sorted(dests.items()):
        kind = d.get("kind", "")
        icon = "stairs" if kind.startswith("stairwell") else ICONS.get(kind)
        if icon is None:
            continue
        floor = levels[d["level"]]["name"]
        what = {"staff": "staff room", "lift door": "lift", "stairwell door (stairs: hazard)": ""}
        sub = what.get(kind, kind)
        out.append({
            "name": name,
            "label": label(name, kind),
            "level": int(d["level"]),
            "x": round(float(d["x"]), 2),
            "y": round(float(d["y"]), 2),
            "kind": icon,
            "sub": f"{sub}, {floor}" if sub and sub != "stairs" else floor,
        })  # fmt: skip
    return out


def map_meta(levels: dict, ginfo: dict, shapes: dict) -> dict:
    """Each level's map for the page: name, floor height, resolution, origin (the image's
    bottom-left corner in the world), image size in pixels. shapes: level -> (rows, cols)."""
    return {
        k: {
            "name": lv["name"],
            "z": lv["z"],
            "res": ginfo[k]["resolution"],
            "origin": list(ginfo[k]["origin"][:2]),
            "w": int(shapes[k][1]),
            "h": int(shapes[k][0]),
        }
        for k, lv in levels.items()
    }


def connectors(graph: FloorGraph) -> list[dict]:
    """The lift's and the stairwell's stops for the map (and the stairwell's walls)."""
    out = []
    for name, c in graph.connectors.items():
        stop = c.get("stop", {})
        lv = sorted(n.level for n in graph.nodes.values() if n.name.startswith(name + "@"))
        out.append({"name": name, "kind": c.get("kind", name), "x": stop.get("x"),
                    "y": stop.get("y"), "levels": lv, "box": c.get("box")})  # fmt: skip
    return out


def to_px(meta: dict, x: float, y: float) -> tuple[float, float]:
    """A world point on a level's map image: (column, row), rows from the top (north)."""
    return (x - meta["origin"][0]) / meta["res"], meta["h"] - (y - meta["origin"][1]) / meta["res"]


def from_px(meta: dict, col: float, row: float) -> tuple[float, float]:
    return meta["origin"][0] + col * meta["res"], meta["origin"][1] + (meta["h"] - row) * meta[
        "res"
    ]


# ---- geometry


def simplify(pts: list, tol: float = SIMPLIFY_M) -> list:
    """Ramer-Douglas-Peucker: the fewest points that stay within tol of the polyline."""
    if len(pts) < 3:
        return [tuple(p) for p in pts]
    (ax, ay), (bx, by) = pts[0], pts[-1]
    dx, dy = bx - ax, by - ay
    n = math.hypot(dx, dy)
    best, at = -1.0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        d = abs((px - ax) * dy - (py - ay) * dx) / n if n > 1e-9 else math.hypot(px - ax, py - ay)
        if d > best:
            best, at = d, i
    if best <= tol:
        return [tuple(pts[0]), tuple(pts[-1])]
    return simplify(pts[: at + 1], tol)[:-1] + simplify(pts[at:], tol)


def length(pts: list) -> float:
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def project(pts: list, x: float, y: float) -> tuple[int, tuple, float]:
    """The nearest point of a polyline to (x, y): (segment index, the point, distance)."""
    if len(pts) == 1:
        return 0, tuple(pts[0]), math.dist(pts[0], (x, y))
    best = (0, tuple(pts[0]), math.inf)
    for i in range(len(pts) - 1):
        (ax, ay), (bx, by) = pts[i], pts[i + 1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
        p = (ax + t * dx, ay + t * dy)
        d = math.dist(p, (x, y))
        if d < best[2]:
            best = (i, p, d)
    return best


def rest_of(pts: list, x: float, y: float) -> tuple[list, float]:
    """The polyline still ahead of the chair (from its nearest point on it), and how far off the
    chair is."""
    i, p, d = project(pts, x, y)
    return [p] + [tuple(q) for q in pts[i + 1 :]], d


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _bearing(a, b) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


# ---- the route


def _r(v: float) -> float:
    return round(float(v), 2)


def _thin(cells: list) -> list:
    """A grid path (0.1 m cells) to every third cell and its end: what game.pursue follows."""
    out = [tuple(p) for p in cells[::3]]
    return out + [tuple(cells[-1])] if out[-1] != tuple(cells[-1]) else out


def leg_path(plan, level: int, nodes: list) -> tuple[list, list, bool]:
    """The path of a drive leg through its graph nodes [(x, y)]: (dense, follow, planned). The
    whole leg in one search first; when that finds nothing (plan_path searches only 12 m round the
    two ends), hop by hop from node to node, joined; a hop the planner cannot do is a straight
    line, and then planned is False. dense: for drawing; follow: what the autopilot follows, grid
    pieces thinned to every third cell, every node kept."""
    whole = plan(level, nodes[0], nodes[-1])
    if whole:
        return [tuple(p) for p in whole], _thin(whole), True
    dense, follow, planned = [nodes[0]], [nodes[0]], True
    for a, b in zip(nodes, nodes[1:], strict=False):
        if math.dist(a, b) < 1e-6:
            continue
        piece = plan(level, a, b)
        if piece:
            dense += [tuple(p) for p in piece[1:]]
            follow += _thin(piece)[1:]
        else:
            planned = False
        for path in (dense, follow):  # every node kept, the corners too
            if path[-1] != tuple(b):
                path.append(tuple(b))
    return dense, follow, planned


def route_from_legs(legs: list[Leg], plan, here: tuple | None = None, levels=None) -> list[dict]:
    """The page's route from floor_graph legs. plan(level, (x, y), (x, y)) -> [(x, y)] the path
    on a level's map, [] if none (leg_path). here: the chair (x, y), the first drive leg's start.
    levels: level -> {"name"} for the labels. A drive leg says "planned": False when a piece of it
    is only a straight line between graph nodes (the autopilot does not drive such a leg)."""

    def floor(k):
        return levels[k]["name"] if levels and k in levels else f"level {k}"

    out = []
    for i, leg in enumerate(legs):
        goal = leg.goal
        if leg.kind == "drive":
            start = here if (i == 0 and here is not None) else (leg.start.x, leg.start.y)
            nodes = [tuple(start)] + [(n.x, n.y) for n in leg.nodes]
            dense, follow, planned = leg_path(plan, leg.level, nodes)
            pts = simplify(dense)
            to = _node_label(goal, floor)
            out.append({"kind": "drive", "level": leg.level, "to_level": leg.level,
                        "pts": [[_r(a), _r(b)] for a, b in pts], "dist_m": round(length(pts), 1),
                        "to": to, "planned": planned, "_follow": follow})  # fmt: skip
        else:
            a = leg.nodes[0]
            out.append({"kind": leg.kind, "level": leg.level, "to_level": leg.to_level,
                        "pts": [[_r(a.x), _r(a.y)]], "cost_s": round(leg.cost_s, 1),
                        "to": floor(leg.to_level)})  # fmt: skip
    return out


def _node_label(n: Node, floor) -> str:
    if n.name.startswith("lift@"):
        return "the lift"
    if n.name.startswith("stairs@"):
        return "the stairs"
    if n.kind == "pin":
        return f"the point on {floor(n.level)}"
    return label(n.name, n.kind)


def plan_route(
    graph: FloorGraph, plan, level: int, x: float, y: float, goal, use=None, levels=None
):
    """The route from the chair (level, x, y) to a place's name or to a point (level, x, y) on
    any floor: the connectors from floor_graph (quickest: the lift; stairs if use says so), the
    paths on each level from plan. Raises NoRoute."""
    if isinstance(goal, str):
        legs = graph.route(level, x, y, goal, use=use)
    else:
        gl, gx, gy = goal
        if gl not in graph.levels:
            raise NoRoute(f"no level {gl}")
        adj = {k: list(v) for k, v in graph.adj.items()}
        pin = FloorGraph(dict(graph.nodes), adj, graph.connectors, graph.levels, graph.places)
        pin.inner = set(graph.inner)
        pin.add(Node("pin", gl, gx, gy, None, "pin"))
        near = pin.nearest(gl, gx, gy)
        if near is not None:
            pin.join("pin", near.name)
        else:  # a level with no corridor (the roof): one open space
            for n in [n for n in graph.nodes.values() if n.level == gl]:
                pin.join("pin", n.name)
        legs = pin.route(level, x, y, "pin", use=use)
    return route_from_legs(legs, plan, (x, y), levels)


def public(route: list[dict]) -> list[dict]:
    """The route as the state sends it (without the dense path game_node follows)."""
    return [{k: v for k, v in leg.items() if not k.startswith("_")} for leg in route]


def where_on(route: list[dict], level: int, x: float, y: float) -> tuple[int, list, float]:
    """Which leg the chair is on (-1: none, it is on a level the route does not use), what is
    left of that leg's line, and how far the chair is off it."""
    for i, leg in enumerate(route):
        if leg["kind"] == "drive" and leg["level"] == level:
            rest, off = rest_of(leg["pts"], x, y)
            if i + 1 < len(route) and length(rest) < LEG_END_M:
                return i + 1, route[i + 1]["pts"], off  # at the lift or the stairs
            return i, rest, off
    for i, leg in enumerate(route):  # between flights: on a level the route only climbs past
        if leg["kind"] != "drive" and leg["level"] == level:
            return i, leg["pts"], math.dist(leg["pts"][0], (x, y))
    return -1, [], math.inf


def connector_words(leg: dict, first_down: bool = True) -> str:
    """first_down: the trip's first flight down (go_to asks the user once a trip, before it)."""
    if leg["kind"] == "lift":
        return f"take the lift to {leg['to']}"
    if leg["to_level"] > leg["level"]:
        return f"stairs up to {leg['to']}: MANA will climb backwards"
    return f"stairs down to {leg['to']}" + (": MANA will ask you first" if first_down else "")


def _words(route: list[dict], i: int) -> str:
    down = [
        j
        for j, leg in enumerate(route)
        if leg["kind"] == "stairs" and leg["to_level"] < leg["level"]
    ]
    return connector_words(route[i], not down or i <= down[0])


def _along(pts: list, j: int, d: float) -> tuple:
    """The point d m along the polyline from its vertex j (d < 0: back), or its end."""
    step = 1 if d > 0 else -1
    left, at = abs(d), pts[j]
    k = j + step
    while 0 <= k < len(pts):
        seg = math.dist(at, pts[k])
        if seg >= left:
            t = left / seg
            return at[0] + (pts[k][0] - at[0]) * t, at[1] + (pts[k][1] - at[1]) * t
        left -= seg
        at = pts[k]
        k += step
    return tuple(at)


def _metres(d: float) -> str:
    return f"{round(d)} m" if d < 100 else f"{int(round(d, -1))} m"


def next_hint(route: list[dict], i: int, rest: list, heading: float | None = None) -> tuple:
    """(text, icon) for what comes next: "in 12 m turn left", "take the lift to floor 3",
    "stairs: MANA will climb backwards", "Room 305 in 8 m". icon: left, right, straight, around,
    lift, stairs_up, stairs_down, arrive."""
    if i < 0 or i >= len(route):
        return "", ""
    leg = route[i]
    if leg["kind"] != "drive":
        w = _words(route, i)
        icon = "lift" if leg["kind"] == "lift" else (
            "stairs_up" if leg["to_level"] > leg["level"] else "stairs_down")  # fmt: skip
        return w[0].upper() + w[1:], icon
    pts = [p for j, p in enumerate(rest) if j == 0 or math.dist(p, rest[j - 1]) > 0.05]
    if len(pts) >= 2 and heading is not None:
        first = _bearing(pts[0], pts[1])
        if abs(_wrap(first - heading)) > 2.3 and math.dist(pts[0], pts[1]) > 0.8:
            return "Turn around", "around"
    run = 0.0
    for j in range(1, len(pts) - 1):
        run += math.dist(pts[j - 1], pts[j])
        if j == len(pts) - 2 and math.dist(pts[j], pts[-1]) < STUB_M:
            continue  # a nudge onto the goal at the leg's end is no turn
        # the way in and the way out over TURN_SPAN_M each side: a sidestep round a bin is no turn
        turn = _wrap(
            _bearing(pts[j], _along(pts, j, TURN_SPAN_M))
            - _bearing(_along(pts, j, -TURN_SPAN_M), pts[j])
        )
        if abs(turn) > TURN_RAD:
            side = "left" if turn > 0 else "right"
            if run < 1.5:
                return f"Turn {side} now", side
            return f"In {_metres(run)} turn {side}", side
    run += math.dist(pts[-2], pts[-1]) if len(pts) >= 2 else 0.0
    if i + 1 < len(route):
        w, icon = next_hint(route, i + 1, route[i + 1]["pts"])
        return (f"In {_metres(run)}: {w[0].lower() + w[1:]}" if run >= 1.5 else w), icon
    if run < ARRIVE_M:
        return f"Arrived at {leg['to']}", "arrive"
    return f"{leg['to'][0].upper() + leg['to'][1:]} in {_metres(run)}", "straight"


def nav_status(route: list[dict], level: int, x: float, y: float, heading: float | None = None):
    """Where the chair is on the route: the leg index (-1: off the route's levels), its words, the
    distance left (m, driving), the ETA (s: driving at DRIVE_MPS, plus each lift's or stairs'
    time), the next hint and its icon, how far off the line the chair is."""
    i, rest, off = where_on(route, level, x, y)
    if i < 0:
        dist = sum(leg.get("dist_m", 0.0) for leg in route)
        eta = dist / DRIVE_MPS + sum(leg.get("cost_s", 0.0) for leg in route)
        return {"leg_i": -1, "leg": "", "dist_m": round(dist, 1), "eta_s": round(eta),
                "next": "", "turn": "", "off_m": None}  # fmt: skip
    dist = length(rest) if route[i]["kind"] == "drive" else 0.0
    later = route[i + 1 :]
    dist += sum(leg.get("dist_m", 0.0) for leg in later)
    eta = dist / DRIVE_MPS + sum(leg.get("cost_s", 0.0) for leg in route[i:])
    leg = route[i]
    words = f"drive to {leg['to']}" if leg["kind"] == "drive" else _words(route, i)
    text, icon = next_hint(route, i, rest, heading)
    return {"leg_i": i, "leg": words, "dist_m": round(dist, 1), "eta_s": round(eta), "next": text,
            "turn": icon, "off_m": round(off, 2) if math.isfinite(off) else None}  # fmt: skip


def resolve(text: str, place_list: list[dict], level: int, graph: FloorGraph | None = None):
    """The place someone typed ("room 305", "305", "toilets", "lift", "lobby"): its name, or None.
    A word that fits several (toilets, lift, stairs) gives the one on the chair's floor, else the
    nearest floor."""
    t = " ".join(text.lower().replace("_", " ").replace("-", " ").split())
    if not t:
        return None
    names = {p["name"] for p in place_list}
    key = t.replace(" ", "_")
    if key in names:
        return key
    if graph is not None and (found := graph.find(text)) in names:
        return found
    if found := g.destination_key(text, names):
        return found
    words = t.replace("'s", "").split()
    hits = [p for p in place_list
            if all(w in f"{p['label']} {p['sub']} {p['name']}".lower().replace("'s", "")
                   for w in words)]  # fmt: skip
    if not hits:
        return None
    hits.sort(key=lambda p: (abs(p["level"] - level), p["label"], p["name"]))
    return hits[0]["name"]


# ---- the planner, in a process of its own

_GRIDS: dict = {}


def _init(grids, ginfo) -> None:
    _GRIDS.update(grids=grids, ginfo=ginfo)


WIDE_M = 45.0  # a search game.plan_path's 12 m window misses: again this far round, on 0.2 m cells


def plan_on(grid, info: dict, a: tuple, b: tuple) -> list:
    """game.plan_path, and when its 12 m window round the two ends finds nothing (a way round a
    building, the graph's straight join from the chair to a lift or to the goal), once more within
    WIDE_M on 0.2 m cells (a few seconds at most on floor 1's map). [] if neither finds a way."""
    return g.plan_path(grid, info, a, b) or g.plan_path(grid, info, a, b, 0.2, WIDE_M)


def _plan(level: int, a: tuple, b: tuple) -> list:
    return plan_on(_GRIDS["grids"][level], _GRIDS["ginfo"][level], a, b)


class Planner:
    """game.plan_path in a process of its own: on the ground floor's big map the search takes up
    to ~1.5 s, all of it holding the interpreter's lock, which would freeze the game's video."""

    def __init__(self, grids: dict, ginfo: dict):
        self.pool = ProcessPoolExecutor(1, get_context("spawn"), _init, (grids, ginfo))

    def __call__(self, level: int, a: tuple, b: tuple) -> list:
        return self.pool.submit(_plan, level, tuple(a), tuple(b)).result(timeout=30)


def free_near(grid, info: dict, x: float, y: float, within_m: float = 1.5):
    """(x, y) itself if it is free on the level's map, else the nearest free point within
    within_m, else None (a click on a wall, a desk or off the building)."""
    res, (ox, oy) = info["resolution"], info["origin"]
    h, w = grid.shape
    r0, c0 = h - 1 - int((y - oy) / res), int((x - ox) / res)
    n = int(within_m / res)
    best = None
    for dr in range(-n, n + 1, 2):
        for dc in range(-n, n + 1, 2):
            r, c = r0 + dr, c0 + dc
            if 0 <= r < h and 0 <= c < w and not grid[r, c]:
                d = dr * dr + dc * dc
                if d <= n * n and (best is None or d < best[0]):
                    best = (d, r, c)
    if best is None:
        return None
    _, r, c = best
    return round(ox + (c + 0.5) * res, 2), round(oy + (h - 1 - r + 0.5) * res, 2)


# ---- the stand-in driver for the old stack


class Navigator:
    """The destination, the route to it and the autopilot on the old game stack. set_goal plans
    in the background (state "planning"); update gives the page's `nav` each tick; command is the
    autopilot's (m/s, rad/s) on the chair's level, None when it is not driving. The keys take
    over (auto off) but keep the route, as a car's satnav does; cancel drops it."""

    def __init__(self, graph: FloorGraph, plan, place_list: list[dict], levels: dict, grids=None,
                 ginfo=None, note=lambda text: None):  # fmt: skip
        self.graph, self.plan, self.places, self.levels = graph, plan, place_list, levels
        self.grids, self.ginfo, self.note = grids or {}, ginfo or {}, note
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.goal: dict | None = None  # name, label, level, x, y
        self.route: list[dict] = []
        self.state = "idle"
        self.auto = False
        self.answer: str | None = None  # the user's last yes or no (go_to asks before stairs down)
        self.via: str | None = None  # the user's choice of the lift or the stairs (None: quickest)
        self.gen = 0
        self.planned_at = 0.0
        self.done_at = 0.0
        self.path: list = []  # what the autopilot follows on the chair's level (dense)
        self.path_leg = -1
        self.last: dict = {}

    # ---- from the page
    def set_goal(self, here: tuple, target, auto: bool = False, via: str | None = None) -> str:
        """target: a place's name or typed text, or (level, x, y); via: "lift" or "stairs" only
        (None: the quickest). Returns why it cannot be ("" if it is being planned)."""
        level = here[0]
        if isinstance(target, str):
            name = resolve(target, self.places, level, self.graph)
            if name is None:
                return f"No place called '{target}'"
            p = next(p for p in self.places if p["name"] == name)
            goal = {
                "name": name,
                "label": p["label"],
                "level": p["level"],
                "x": p["x"],
                "y": p["y"],
            }
        else:
            gl, gx, gy = int(target[0]), float(target[1]), float(target[2])
            if gl not in self.levels:
                return "No such floor"
            if gl in self.grids:
                at = free_near(self.grids[gl], self.ginfo[gl], gx, gy)
                if at is None:
                    return "The chair cannot go there (a wall or off the map)"
                gx, gy = at
            floor = self.levels[gl]["name"]
            goal = {"name": None, "label": f"the point on {floor}", "level": gl, "x": gx, "y": gy}
        with self.lock:
            self.gen += 1
            self.goal, self.route, self.state, self.auto = goal, [], "planning", auto
            self.path, self.path_leg = [], -1
            self.via = via if via in ("lift", "stairs") else None
        self._submit(here)
        return ""  # the page shows "planning"; the route's note follows

    def _submit(self, here: tuple) -> None:
        with self.lock:
            gen, goal = self.gen, self.goal
            self.planned_at = time.time()
        target = goal["name"] or (goal["level"], goal["x"], goal["y"])
        self.pool.submit(self._plan, gen, here, target)

    def _plan(self, gen: int, here: tuple, target) -> None:
        try:
            use = (self.via,) if self.via else None
            route = plan_route(self.graph, self.plan, here[0], here[1], here[2], target, use,
                               levels=self.levels)  # fmt: skip
        except (NoRoute, KeyError) as e:
            with self.lock:
                if gen == self.gen:
                    self.state, self.auto = "failed", False
            self.note(f"No way to {self.goal['label'] if self.goal else 'there'}: {e}")
            return
        except Exception as e:  # the planner process died: say so, never hang in "planning"
            with self.lock:
                if gen == self.gen:
                    self.state, self.auto = "failed", False
            self.note(f"Route planning failed: {e!r}")
            return
        with self.lock:
            if gen != self.gen:
                return
            first = self.state == "planning"
            self.route, self.state = route, "driving"
            self.path, self.path_leg = [], -1
        if first:
            dist = sum(leg.get("dist_m", 0.0) for leg in route)
            self.note(f"Route to {self.goal['label']}: {dist:.0f} m"
                      + (", through MANA" if self.auto else ""))  # fmt: skip

    def cancel(self, why: str = "Cancelled") -> bool:
        with self.lock:
            had = self.goal is not None
            self.gen += 1
            self.goal, self.route, self.state, self.auto = None, [], "idle", False
            self.path, self.path_leg = [], -1
        if had:
            self.note(f"{why}: route cleared")
        return had

    def set_auto(self, on: bool, why: str = "") -> None:
        with self.lock:
            if on and (self.goal is None or self.state in ("failed", "arrived")):
                return
            was, self.auto = self.auto, bool(on)
        if was and not on and why:
            self.note(f"{why}: the autopilot is off, the route stays")
        elif on and not was:
            self.note("Autopilot on: MANA drives the route")

    # ---- each tick
    def update(self, level: int, x: float, y: float, heading: float) -> dict:
        with self.lock:
            goal, route, state = self.goal, self.route, self.state
        nav = {"goal": goal["label"] if goal else None, "goal_name": goal["name"] if goal else None,
               "via": self.via,
               "goal_at": [goal["level"], goal["x"], goal["y"]] if goal else None, "state": state,
               "auto": self.auto, "leg": "", "leg_i": -1, "eta_s": None, "dist_m": None,
               "next": "", "turn": ""}  # fmt: skip
        if goal is None:
            self.last = nav
            return nav
        if state == "arrived" and time.time() - self.done_at > 8.0:
            with self.lock:  # the "arrived" card has been shown: the map is clear again
                self.gen += 1
                self.goal, self.route, self.state = None, [], "idle"
            return self.update(level, x, y, heading)
        if route and state not in ("arrived", "failed"):
            s = nav_status(route, level, x, y, heading)
            nav.update({k: s[k] for k in ("leg", "leg_i", "eta_s", "dist_m", "next", "turn")})
            i = s["leg_i"]
            if i >= 0 and route[i]["kind"] != "drive":
                nav["state"] = route[i]["kind"]
            here = level == goal["level"] and math.dist((x, y), (goal["x"], goal["y"])) < ARRIVE_M
            stray = i < 0 or (route[i]["kind"] == "drive" and (s["off_m"] or 0) > OFF_ROUTE_M)
            if here:
                with self.lock:
                    self.state, self.auto, self.done_at = "arrived", False, time.time()
                nav.update(state="arrived", auto=False, next=f"Arrived at {goal['label']}",
                           turn="arrive", dist_m=0.0, eta_s=0)  # fmt: skip
                self.note(f"Arrived at {goal['label']}")
            elif stray and time.time() - self.planned_at > REPLAN_S:
                self._submit((level, x, y))  # off the line or on another floor: the way from here
        elif state == "arrived":
            nav.update(next=f"Arrived at {goal['label']}", turn="arrive", dist_m=0.0, eta_s=0)
        self.last = nav
        return nav

    def command(self, level: int, x: float, y: float, heading: float):
        """The autopilot's (m/s, rad/s), or None: off, or not on a drive leg of this level (the
        lift and the stairs are go_to's on the SAHARA stack; here the chair waits at them). A leg
        the planner did not plan all through (straight lines between graph nodes) is not driven:
        the autopilot turns off and says so."""
        with self.lock:
            if not self.auto or not self.route or self.state != "driving":
                return None
            i, _, _ = where_on(self.route, level, x, y)
            if i < 0:
                return 0.0, 0.0
            leg = self.route[i]
            if leg["kind"] != "drive":
                return 0.0, 0.0
            if not leg.get("planned", True):
                self.auto = False
                unplanned = True
            else:
                unplanned = False
                if self.path_leg != i:
                    self.path, self.path_leg = list(leg.get("_follow") or leg["pts"]), i
        if unplanned:
            self.note("No planned path for the autopilot on this floor: drive it with the keys")
            return 0.0, 0.0
        with self.lock:
            v, w, self.path = g.pursue(self.path, (x, y, heading))
            if not self.path:
                self.path = [tuple(leg["pts"][-1])]
            return v, w

    def state_fields(self) -> dict:
        """The state's `route` and `nav` (as update last gave it)."""
        with self.lock:
            return {"route": public(self.route), "nav": self.last}


class GoToView:
    """The page's `route` and `nav` from go_to (mana_sim.go_to.GoTo) on the SAHARA stack: its
    legs drawn with each level's path (planned again only when go_to's legs change), its state
    as the map's. update(go_to, level, x, y, heading) each tick; state_fields() for the state."""

    STATES = {"asking": "asking", "arrived": "arrived", "failed": "failed"}

    def __init__(self, plan, place_list: list[dict], levels: dict):
        self.plan, self.places, self.levels = plan, place_list, levels
        self.route: list[dict] = []
        self.legs = None
        self.last: dict = {"goal": None, "state": "idle", "auto": False}

    def update(self, go_to, level: int, x: float, y: float, heading: float) -> dict:
        state = go_to.state if go_to.goal else "idle"
        if state in ("idle", "cancelled"):
            self.route, self.legs = [], None
            self.last = {"goal": None, "state": "idle", "auto": False}
            return self.last
        if go_to.legs is not self.legs:  # a new plan (or a new way round something blocked)
            self.legs = go_to.legs
            self.route = route_from_legs(list(go_to.legs), self.plan, (x, y), self.levels)
        p = next((p for p in self.places if p["name"] == go_to.goal), None)
        nav = {"goal": p["label"] if p else label(go_to.goal), "goal_name": go_to.goal,
               "goal_at": [p["level"], p["x"], p["y"]] if p else None, "via": None,
               "auto": state in ("running", "asking"),
               "state": self.STATES.get(state, "driving")}  # fmt: skip
        s = nav_status(self.route, level, x, y, heading) if self.route else {}
        nav.update({k: s.get(k) for k in ("leg", "leg_i", "eta_s", "dist_m", "next", "turn")})
        if state == "running" and s.get("leg_i", -1) >= 0:
            kind = self.route[s["leg_i"]]["kind"]
            nav["state"] = "driving" if kind == "drive" else kind
        if state == "asking":
            nav["question"] = go_to.text
        if state == "arrived":
            nav.update(next=f"Arrived at {nav['goal']}", turn="arrive", dist_m=0.0, eta_s=0)
        if state == "failed":
            nav["next"] = go_to.text
        self.last = nav
        return nav

    def state_fields(self) -> dict:
        return {"route": public(self.route), "nav": self.last}


def page_message(m: dict):
    """The page's map messages, in either form: {"t": "goto", "goto": {...}} or the plan's bare
    {"goto": {...}}; the same for "auto" and "answer". Returns (kind, value) or None:
    ("goto", "cancel"), ("goto", {"place": ...}), ("goto", {"level", "x", "y"}), ("auto", bool),
    ("answer", "yes" | "no"); the old {"t": "goto", "name": text} is a place with the autopilot.
    A goto may say "via": "lift" or "stairs" (kept in the value only when it is one of them)."""
    t = m.get("t")
    for kind in ("goto", "auto", "answer"):
        if t not in (None, kind) or kind not in m and not (kind == "goto" and t == "goto"):
            continue
        v = m.get(kind)
        if kind == "goto":
            if v is None and isinstance(m.get("name"), str):
                return "goto", {"place": m["name"], "auto": True}
            if v == "cancel":
                return "goto", "cancel"
            if isinstance(v, dict):
                via = {"via": v["via"]} if v.get("via") in ("lift", "stairs") else {}
                if isinstance(v.get("place"), str):
                    return "goto", {"place": v["place"], "auto": bool(v.get("auto")), **via}
                try:
                    lv, x, y = int(v["level"]), float(v["x"]), float(v["y"])
                except (KeyError, TypeError, ValueError):
                    return None
                if math.isfinite(x) and math.isfinite(y):
                    return "goto", {"level": lv, "x": x, "y": y, "auto": bool(v.get("auto")), **via}
            return None
        if kind == "auto" and isinstance(v, bool):
            return "auto", v
        if kind == "answer" and v in ("yes", "no"):
            return "answer", v
        return None
    return None
