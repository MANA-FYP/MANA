"""A building as a graph, and the way from where the chair is to a named place. No ROS.

The places come from a world's `destinations.yaml` (mana_sim.campus_world writes it); beside it,
`floor_graph.yaml` says how they hang together: the corridor junctions of each level and the
corridor pieces between them, doors between rooms, and the connectors that join the levels (a
lift, a stairwell). `route` finds the quickest way (Dijkstra, cost in seconds) and gives it as
legs: drive on one level (a Nav2 goal), ride the lift, take the stairs one storey.

A corridor piece or a connector that turned out to be blocked is left out by naming it in
`blocked`; the lift is preferred because it is quicker in this cost, the stairs are the other way
and what is left when the lift is blocked.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from pathlib import Path

DRIVE_MPS = 0.4  # the cost of a metre driven, as the chair does it with its turns
LIFT_S = 60.0  # calling the lift, the doors, going in and out
LIFT_LEVEL_S = 12.0  # and each level it rides
STAIRS_UP_S = 240.0  # a storey on tracks at 0.15 m/s, two flights and the turn between
STAIRS_DOWN_S = 270.0  # and down: the question first


class NoRoute(Exception):
    """Nothing joins the two places with what is allowed and not blocked."""


@dataclass(frozen=True)
class Node:
    name: str
    level: int
    x: float
    y: float
    yaw: float | None = None  # the way to face on arrival; None: any
    kind: str = ""


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    cost_s: float
    kind: str  # "drive", "door" (a drive straight through a doorway), "lift", "stairs"
    name: str  # what `blocked` names: "c13@1-c21@1", "lift", "stairs"


@dataclass(frozen=True)
class Leg:
    kind: str  # "drive", "lift", "stairs"
    level: int  # where it starts
    to_level: int
    nodes: tuple[Node, ...]  # drive: the points passed, the last one the goal
    edges: tuple[str, ...]  # the edge names used, for blocking one of them
    connector: str = ""  # lift, stairs: its name in the graph's `connectors`
    cost_s: float = 0.0
    start: Node | None = None  # drive: where it begins
    hops: tuple[str, ...] = ()  # drive: each hop's kind, "drive" or "door"

    @property
    def goal(self) -> Node:
        return self.nodes[-1]


@dataclass
class FloorGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    adj: dict[str, list[Edge]] = field(default_factory=dict)
    connectors: dict[str, dict] = field(default_factory=dict)
    levels: dict[int, dict] = field(default_factory=dict)
    places: tuple[str, ...] = ()  # what a user may ask for
    inner: set[str] = field(default_factory=set)  # nodes reached only through their doorway
    gates: list = field(default_factory=list)  # (level, x0, y0, x1, y1, span) of each crossing
    ramps: list = field(default_factory=list)  # (level, x0, x1, y0, y1): each ramp's box
    # edge name -> ((x0, y0), (x1, y1)): the face of a straight wall along a straight hop
    guides: dict[str, tuple] = field(default_factory=dict)

    # ---- building it
    def add(self, node: Node) -> None:
        self.nodes[node.name] = node
        self.adj.setdefault(node.name, [])

    def join(self, a: str, b: str, kind: str = "drive", name: str = "", cost_s=None, back_s=None):
        """Both ways; a drive's cost is its length at DRIVE_MPS."""
        na, nb = self.nodes[a], self.nodes[b]
        if cost_s is None:
            cost_s = math.hypot(na.x - nb.x, na.y - nb.y) / DRIVE_MPS
        name = name or "-".join(sorted((a, b)))
        self.adj[a].append(Edge(a, b, cost_s, kind, name))
        self.adj[b].append(Edge(b, a, cost_s if back_s is None else back_s, kind, name))

    def nearest(self, level: int, x: float, y: float, count: int = 1):
        """The nearest corridor junction on a level (None: it has none), or the nearest few."""
        on = [n for n in self.nodes.values() if n.level == level and n.kind == "junction"]
        on.sort(key=lambda n: math.hypot(n.x - x, n.y - y))
        return on[:count] if count > 1 else (on[0] if on else None)

    def piece(self, level: int, x: float, y: float) -> str | None:
        """The corridor piece a point is on: the one between its two nearest junctions."""
        near = self.nearest(level, x, y, 2)
        if len(near) == 2:
            for e in self.adj[near[0].name]:
                if e.b == near[1].name:
                    return e.name
        return None

    def _to_junction(self, name: str, junction: str | None = None, kind: str = "drive") -> None:
        n = self.nodes[name]
        near = self.nodes.get(f"{junction}@{n.level}") or self.nearest(n.level, n.x, n.y)
        if near is not None:
            self.join(name, near.name, kind)

    @classmethod
    def from_dicts(cls, destinations: dict, graph: dict) -> FloorGraph:
        g = cls(levels={int(k): v for k, v in destinations["levels"].items()})
        top = max(g.levels)
        roles = {
            "all": sorted(g.levels),
            "storeys": [k for k in sorted(g.levels) if k != top],  # every level under the roof
            "upper": [k for k in sorted(g.levels) if k not in (0, top)],
            "ground": [0],
            "roof": [top],
        }

        def levels(spec) -> list[int]:
            if isinstance(spec, str):
                return roles[spec]
            # ascending, whatever order they were given in: a connector joins each to the next
            return sorted(k for k in spec if k in g.levels)

        # corridor junctions, one node for each level they are on
        for name, j in graph.get("junctions", {}).items():
            for level in levels(j["levels"]):
                g.add(Node(f"{name}@{level}", level, j["x"], j["y"], None, "junction"))
        for e in graph.get("edges", []):
            a, b = e["between"]
            # a crossing (a zebra over a road) is driven straight like a doorway, and no straight
            # drive goes over the road it crosses (its gate: the line across it, span m each way).
            # So is a ramp: Nav2's lidar, level at its foot, meets the slope and the top's floor
            # as a wall across it (Gazebo, 9 Dec: no plan from the entrance ramp's foot)
            kind = "door" if e.get("kind") in ("crossing", "ramp") else "drive"
            for level in levels(e.get("levels", "all")):
                if f"{a}@{level}" in g.nodes and f"{b}@{level}" in g.nodes:
                    g.join(f"{a}@{level}", f"{b}@{level}", kind)
                    if "box" in e:  # a ramp's surface and side wall: no straight way across it
                        g.ramps.append((level, *map(float, e["box"])))
                    if "guide" in e:  # a straight wall beside the hop (_through steers by it)
                        name = "-".join(sorted((f"{a}@{level}", f"{b}@{level}")))
                        g.guides[name] = tuple(tuple(map(float, p)) for p in e["guide"])
                    if e.get("kind") == "crossing":
                        p, q = g.nodes[f"{a}@{level}"], g.nodes[f"{b}@{level}"]
                        g.gates.append((level, p.x, p.y, q.x, q.y, float(e.get("span", 50.0))))
        # the named places, each joined to the nearest junction of its level; a room off the
        # corridor through a point before its door, on the line its place faces along
        skip = set(graph.get("not_destinations", []))
        rooms = set(graph.get("rooms", []))
        places = []
        for name, p in destinations["destinations"].items():
            node = Node(name, p["level"], p["x"], p["y"], p.get("yaw"), p.get("kind", "place"))
            g.add(node)
            if name not in skip and "hazard" not in p.get("kind", ""):
                places.append(name)
            near = g.nearest(node.level, node.x, node.y)
            if node.kind in rooms and node.yaw is not None and near is not None:
                dx, dy = math.cos(node.yaw), math.sin(node.yaw)
                t = (near.x - node.x) * dx + (near.y - node.y) * dy
                door = Node(
                    f"door:{name}", node.level, node.x + t * dx, node.y + t * dy, None, "door"
                )
                g.add(door)
                g.join(door.name, name, "door")
                g.inner.add(name)
                g.join(door.name, g.nearest(node.level, door.x, door.y).name)
            else:
                g._to_junction(name)
        for link in graph.get("links", []):  # a door between two rooms: a way round a corridor
            for level in levels(link.get("levels", "all")):
                a, b = (s.format(f=level + 1) for s in link["between"])
                if a in g.nodes and b in g.nodes:
                    g.join(a, b)
        # connectors: a stop node on each level, joined to a junction and to the other stops
        for cname, c in graph.get("connectors", {}).items():
            g.connectors[cname] = c
            stops = []
            for level in levels(c["levels"]):
                at = c["stop"]
                stop = Node(f"{cname}@{level}", level, at["x"], at["y"], at.get("yaw"), c["kind"])
                g.add(stop)
                # door: the stop lies behind a doorway, straight on from its junction
                behind = at.get("door") and f"{at.get('junction')}@{level}" in g.nodes
                g._to_junction(stop.name, at.get("junction"), "door" if behind else "drive")
                if behind:
                    g.inner.add(stop.name)
                stops.append(stop)
            for i, a in enumerate(stops):
                for b in stops[i + 1 :]:
                    rise = b.level - a.level
                    if c["kind"] == "lift":
                        g.join(a.name, b.name, "lift", cname, LIFT_S + LIFT_LEVEL_S * rise)
                    elif rise == 1:  # stairs: one storey at a time
                        g.join(a.name, b.name, "stairs", cname, STAIRS_UP_S, STAIRS_DOWN_S)
        # a level with no junctions is one open space: each of its nodes joined to the others
        for level in g.levels:
            on = [n.name for n in g.nodes.values() if n.level == level]
            if not any(g.nodes[n].kind == "junction" for n in on):
                for i, a in enumerate(on):
                    for b in on[i + 1 :]:
                        g.join(a, b)
        g.places = tuple(sorted(places))
        return g

    @classmethod
    def load(cls, folder: str | Path) -> FloorGraph:
        import yaml

        folder = Path(folder)
        return cls.from_dicts(
            yaml.safe_load((folder / "destinations.yaml").read_text()),
            yaml.safe_load((folder / "floor_graph.yaml").read_text()),
        )

    def set_point(self, name: str, level: int, x: float, y: float) -> None:
        """A place of the user's own (a point clicked on the map): `name` on that level, joined
        to its nearest junction (on a level without junctions, to everything there), in place
        of the one before."""
        self.inner.discard(name)
        if name in self.nodes:
            for e in self.adj.pop(name):
                self.adj[e.b] = [f for f in self.adj[e.b] if f.b != name]
            del self.nodes[name]
        self.add(Node(name, level, x, y, None, "point"))
        room = [
            f"{c}@{level}"
            for c, v in self.connectors.items()
            if f"{c}@{level}" in self.nodes and (b := v.get("box"))
            and b[0] <= x <= b[1] and b[2] <= y <= b[3]
        ]  # fmt: skip
        node = self.nodes[name]  # the nearest junction on this side of any road
        near = [n for n in self.nearest(level, x, y, 99) if not self.over_gate(level, node, n)]
        if room:  # in a stairwell: on its landing, reached from its stop, not the corridor
            self.join(name, room[0])
            self.inner.add(name)
        elif near:
            self.join(name, near[0].name)
        else:
            for n in [n for n in self.nodes.values() if n.level == level and n.name != name]:
                self.join(name, n.name)
        if name not in self.places:
            self.places = tuple(sorted((*self.places, name)))

    # ---- asking it
    def find(self, text: str) -> str | None:
        """The place a user means: "room 305", "Room_305", "305", "lift 3", "the roof"."""
        want = text.strip().lower().replace("the ", "").replace(" ", "_").replace("-", "_")
        if want in self.places:
            return want
        for name in (f"room_{want}", want.replace("floor_", "corridor_west_")):
            if name in self.places:
                return name
        return None

    def path(self, start: str, goal: str, blocked=frozenset(), use=("lift", "stairs")):
        """The edges of the quickest way from node start to node goal."""
        best = {start: 0.0}
        back: dict[str, Edge] = {}
        heap = [(0.0, start)]
        while heap:
            cost, at = heapq.heappop(heap)
            if at == goal:
                break
            if cost > best.get(at, math.inf):
                continue
            for e in self.adj[at]:
                if e.name in blocked or (e.kind in ("lift", "stairs") and e.kind not in use):
                    continue
                c = cost + e.cost_s
                if c < best.get(e.b, math.inf):
                    best[e.b], back[e.b] = c, e
                    heapq.heappush(heap, (c, e.b))
        if goal not in back and goal != start:
            raise NoRoute(f"no way from {start} to {goal}")
        edges = []
        while goal != start:
            edges.append(back[goal])
            goal = back[goal].a
        return edges[::-1]

    def route(
        self, level, x, y, goal: str, blocked=frozenset(), use=None, direct=True, cut=frozenset()
    ) -> list[Leg]:
        """The legs from where the chair is (level, x, y) to the place `goal`. direct: a goal on
        the same level may be driven to straight, not along the corridor's junctions. cut:
        junctions that cannot be reached from where the chair stands."""
        use = ("lift", "stairs") if use is None else use
        here = Node("here", level, x, y, None, "here")
        g = FloorGraph(dict(self.nodes), {k: list(v) for k, v in self.adj.items()})
        g.add(here)
        on = [n for n in self.nodes.values() if n.level == level]
        at = [
            n
            for n in on
            if n.name in self.inner and (math.hypot(n.x - x, n.y - y) < 0.6 or self.within(n, x, y))
        ]
        # not straight over a road (a crossing's gate), nor over a ramp: at the ramp's foot the
        # lobby's junction was the second nearest, joined straight past the ramp's side
        sides = [
            n
            for n in self.nearest(level, x, y, 99)
            if not self.over_gate(level, here, n) and not self.over_ramp(level, here, n)
        ]
        near = [n for n in sides[:2] if n.name not in cut]
        if at:
            # in a room or on the stairwell's landing: the way on is out through its door
            g.join("here", min(at, key=lambda n: math.hypot(n.x - x, n.y - y)).name)
        else:
            # onto the corridor at the two junctions the chair is between, or straight to this
            # level's lift, or (no junctions: an open space) to anything on the level. Straight
            # only to what is reached without a ramp or a crossing on the way: those are driven
            # straight along them (a Nav2 goal past one is not planned: Gazebo, 9 Dec)
            region = self.region(near[0].name) if near else None
            for n in on:
                # straight to the lift's or the stairs' stop only where the level is driven
                # straight (direct): driven junction by junction, a far stop is not one goal
                stop = direct and n.kind in ("lift", "stairs") and n.name not in self.inner
                stop = stop and (region is None or n.name in region)
                if n in near or stop or self.nearest(level, x, y) is None:
                    g.join("here", n.name)
            same = region is None or goal in region
            if (
                direct
                and near
                and same
                and self.nodes[goal].level == level
                and goal not in self.inner
            ):
                # the same level: straight there is one Nav2 goal, unless a blocked piece is
                # between; a room is entered through its door's point, never straight
                goal_node = self.nodes[goal]
                if not self._crosses_blocked(here, goal_node, blocked) and not self.over_gate(
                    level, here, goal_node
                ):
                    g.join("here", goal)
        return g._legs(g.path("here", goal, blocked, use))

    def region(self, start: str) -> set[str]:
        """What is reached on start's level without a lift, stairs, a ramp or a crossing (a
        straight hop between two junctions): the open ground, the building, the far pavement."""
        seen, todo = {start}, [start]
        while todo:
            for e in self.adj.get(todo.pop(), []):
                a, b = self.nodes[e.a], self.nodes[e.b]
                hop = e.kind == "door" and a.kind == b.kind == "junction"
                if e.kind in ("drive", "door") and not hop and e.b not in seen:
                    seen.add(e.b)
                    todo.append(e.b)
        return seen

    def within(self, stop: Node, x: float, y: float) -> bool:
        """(x, y) lies in the room of a connector's stop (the stairwell: on its landing), 0.8 m
        or more from its walls: room to turn, and not still in its doorway."""
        box = self.connectors.get(stop.name.split("@")[0], {}).get("box")
        m = 0.8
        return bool(box) and box[0] + m <= x <= box[1] - m and box[2] + m <= y <= box[3] - m

    def over_gate(self, level: int, a: Node, b: Node) -> bool:
        """The straight way from a to b goes over a road a crossing crosses (its gate: the line
        through the crossing's middle, along the road, span m each way)."""
        for lv, x0, y0, x1, y1, span in self.gates:
            if lv != level:
                continue
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ux, uy = x1 - x0, y1 - y0  # across the road
            n = math.hypot(ux, uy) or 1.0
            ux, uy = ux / n, uy / n
            sa = (a.x - mx) * ux + (a.y - my) * uy
            sb = (b.x - mx) * ux + (b.y - my) * uy
            if sa * sb >= 0:
                continue  # the same side of the road
            t = sa / (sa - sb)  # where the way meets the road's line, along it
            px, py = a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)
            if abs((px - mx) * -uy + (py - my) * ux) <= span:
                return True
        return False

    def over_ramp(self, level: int, a: Node, b: Node) -> bool:
        """The straight way from a to b goes over a ramp (its box: its surface and its side
        wall) that a is not on: the ramp is driven along its middle by its hop, never across or
        down its side."""
        for lv, x0, x1, y0, y1 in self.ramps:
            if lv != level or (x0 <= a.x <= x1 and y0 <= a.y <= y1):
                continue
            lo, hi = 0.0, 1.0  # the part of the segment inside the box (Liang-Barsky)
            for p, q in (
                (a.x - b.x, a.x - x0),
                (b.x - a.x, x1 - a.x),
                (a.y - b.y, a.y - y0),
                (b.y - a.y, y1 - a.y),
            ):
                if p == 0.0:
                    if q < 0.0:
                        break  # parallel to this side and outside it
                    continue
                t = q / p
                lo, hi = (max(lo, t), hi) if p < 0.0 else (lo, min(hi, t))
            else:
                if lo <= hi:
                    return True
        return False

    def _crosses_blocked(self, a: Node, b: Node, blocked) -> bool:
        """A straight drive from a to b on one level would use a blocked corridor piece: its
        junctions lie between the two along the corridor."""
        for edges in self.adj.values():
            for e in edges:
                if e.name in blocked and e.kind == "drive":
                    p, q = self.nodes[e.a], self.nodes[e.b]
                    if p.level == a.level and _between(a, b, p, q):
                        return True
        return False

    def _legs(self, edges: list[Edge]) -> list[Leg]:
        legs: list[Leg] = []
        run: list[Edge] = []

        def flush():
            if run:
                nodes = tuple(self.nodes[e.b] for e in run)
                start = self.nodes[run[0].a]
                names, cost = tuple(e.name for e in run), sum(e.cost_s for e in run)
                hops = tuple(e.kind for e in run)
                level = start.level
                legs.append(Leg("drive", level, level, nodes, names, "", cost, start, hops))
                run.clear()

        for e in edges:
            if e.kind in ("drive", "door"):
                run.append(e)
                continue
            flush()
            a, b = self.nodes[e.a], self.nodes[e.b]
            legs.append(Leg(e.kind, a.level, b.level, (a, b), (e.name,), e.name, e.cost_s))
        flush()
        return legs


def _between(a: Node, b: Node, p: Node, q: Node) -> bool:
    """The segment p-q lies on the straight way from a to b (within 2 m of it, inside its span)."""
    dx, dy = b.x - a.x, b.y - a.y
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return False
    for n in (p, q):
        t = ((n.x - a.x) * dx + (n.y - a.y) * dy) / length
        off = abs((n.x - a.x) * dy - (n.y - a.y) * dx) / length
        if not (-0.5 <= t <= length + 0.5 and off < 2.0):
            return False
    return True
