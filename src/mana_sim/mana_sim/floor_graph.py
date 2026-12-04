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
    kind: str  # "drive", "lift", "stairs"
    name: str  # what `blocked` names: "c13-c21@1", "lift", "stairs"


@dataclass(frozen=True)
class Leg:
    kind: str  # "drive", "lift", "stairs"
    level: int  # where it starts
    to_level: int
    nodes: tuple[Node, ...]  # drive: the junctions passed, the last one the goal
    edges: tuple[str, ...]  # the edge names used, for blocking one of them
    connector: str = ""  # lift, stairs: its name in the graph's `connectors`
    cost_s: float = 0.0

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

    def _to_junction(self, name: str, junction: str | None = None) -> None:
        n = self.nodes[name]
        near = self.nodes.get(f"{junction}@{n.level}") or self.nearest(n.level, n.x, n.y)
        if near is not None:
            self.join(name, near.name)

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
            return roles[spec] if isinstance(spec, str) else [k for k in spec if k in g.levels]

        # corridor junctions, one node for each level they are on
        for name, j in graph.get("junctions", {}).items():
            for level in levels(j["levels"]):
                g.add(Node(f"{name}@{level}", level, j["x"], j["y"], None, "junction"))
        for e in graph.get("edges", []):
            a, b = e["between"]
            for level in levels(e.get("levels", "all")):
                if f"{a}@{level}" in g.nodes and f"{b}@{level}" in g.nodes:
                    g.join(f"{a}@{level}", f"{b}@{level}")
        # the named places, each joined to the nearest junction of its level
        skip = set(graph.get("not_destinations", []))
        places = []
        for name, p in destinations["destinations"].items():
            g.add(Node(name, p["level"], p["x"], p["y"], p.get("yaw"), p.get("kind", "place")))
            if name not in skip and "hazard" not in p.get("kind", ""):
                places.append(name)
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
                g._to_junction(stop.name, at.get("junction"))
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
                if e.name in blocked or (e.kind != "drive" and e.kind not in use):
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
        near = [n for n in self.nearest(level, x, y, 2) if n.name not in cut]
        # onto the corridor at the two junctions the chair is between, or straight to this
        # level's lift and stairs, or (no junctions: an open space) to anything on the level
        for n in on:
            if n in near or n.kind in ("lift", "stairs") or self.nearest(level, x, y) is None:
                g.join("here", n.name)
        if direct and near and self.nodes[goal].level == level:
            # the same level: straight there is one Nav2 goal, unless a blocked piece is between
            if not self._crosses_blocked(here, self.nodes[goal], blocked):
                g.join("here", goal)
        return g._legs(g.path("here", goal, blocked, use))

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
                level = self.nodes[run[0].a].level
                names, cost = tuple(e.name for e in run), sum(e.cost_s for e in run)
                legs.append(Leg("drive", level, level, nodes, names, "", cost))
                run.clear()

        for e in edges:
            if e.kind == "drive":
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
