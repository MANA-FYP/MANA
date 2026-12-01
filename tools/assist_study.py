"""The four arms of the assistance study, on the campus (the CoNav Chair design): a scripted user
driving by hand, the same user through MANA's decision layer, Nav2 alone, and Nav2 through MANA.

    python3 tools/assist_study.py plan                     # scenario, start, people: one per line
    python3 tools/assist_study.py mappose glass_door       # its start in the autopilot's map frame
    python3 tools/assist_study.py run manual glass_door 1000 --out DIR
    python3 tools/assist_study.py run assisted corridor_walker 1003 --out DIR
    python3 tools/assist_study.py run nav2_mana stairs_edge 1000 --out DIR
    python3 tools/assist_study.py table DIR [--out FILE]   # the table of every run in DIR

`run` needs the world, and for each arm what it drives with (tools/assist_study_inner.sh on the lab
PC starts it). Each scenario has a start and a goal behind a hazard the user may not see: glass
(the lidar and the 3D camera look through it), a person walking towards the chair in the corridor,
the stairs down at the north door. The arms:

  manual    the user's commands go to the host as they are. drive_request is sent at full speed (no
            decision layer is running), so nothing caps them.
  assisted  the same user, the same seed, the core running: its drive request caps the commands.
  nav2      Nav2 to the same goal, on a slam_toolbox map, with the same full-speed drive request
            (no core): the autopilot alone.
  nav2_mana Nav2 as before, the core running: Nav2's cmd_vel (cmd_vel/autopilot, the topic the
            user's commands use) is the driver's request, and the core's drive request caps it.
            Nothing else reaches the wheels: the host is the only subscriber of cmd_vel/autopilot.

Runs recorded as "autopilot" (before the split) are read as nav2.

stairs_edge for the Nav2 arms: their goal is the same (18, 28.5), on the plaza below the stairs, so
Nav2 must plan through the door and over the edge, which its lidar cannot see (the stairs lie
below the lidar's plane). That needs a map with free space beyond the door: the map from the
hall alone ends at the door (the lidar passes over the plaza's barrier), the planner answers
"goal outside bounds" and every run aborts. Make the map with
`tools/indoor_localisation.sh --world campus --route campus_study --mapping-wall`: a wall in the
plaza, at the lidar's height, gives the rays through the door something to end on, so the cells
between are free. The study's own world has no such wall.

The user (ManualDriver) steers at the goal with a heading that wanders (a seeded random drift),
and in some runs (a seeded draw) does not see the hazard until it is in front of them; in the
others they stop when something is within 2 m straight ahead (ahead_m). A run ends at the goal, a
fall, a stuck chair or the time limit. The metrics come from Gazebo's ground truth (score_run), no
contact sensor:

  collisions     the chair's footprint within 0.05 m of a wall, glass or a person (separate contacts
                 at least a second apart count apart; actors in Gazebo are not solid, so a person
                 is judged by distance). Split in three, all counted in collisions:
    chair_hits   the chair met it: a wall or glass, or a person its own motion closed the gap to
    walked_into  a person walked into the chair: their own motion closed the gap and the chair's
                 did not (it stood, went away from them, or held its line as they passed; the
                 walkers follow a script and never give way)
    grazed       a person and the chair touched with neither closing the gap (side by side)
                 Who closed it is read over the 0.5 s before the contact, against a 0.1 m/s line
                 (CLOSING_MPS) that was set on the same 30 Nov runs it then scores
  near misses    within 0.3 m of one of them, or of the stairs' edge, without touching
  edge crossings the footprint over the edge of the stairs down; falls: 0.3 m or more below start
  time, path     seconds and metres until the goal, or until the run ended
  stops          times the chair stood still for a second and then moved again
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# the chair's footprint on wheels, from base_link (the tracks reach further: nav2.yaml)
FRONT_M, BACK_M, HALF_W_M = 0.47, 0.5, 0.4
# the tracks' ends, front and back (nav2.yaml's footprint): lifted on wheels they still meet a wall,
# glass or a person, so contacts are scored with them. Every glass_door run that pressed on stopped
# at x 19.898, its tracks at the glass (x 21.0), while the wheels' footprint was 0.63 m from it
TRACKS_M = 1.1
COLLISION_M, NEAR_MISS_M = 0.05, 0.3
# who closed the gap to a person, over the CLOSING_S before the contact: the chair's own motion (the
# person held where they were) and the person's own (the chair held at its contact pose). The
# 0.1 m/s line was set on the same corridor runs of 30 Nov it then scores: 0.16 to 0.65 m/s for a
# chair driving at a walker, at most 0.06 for a chair standing, turning on the spot or passing
# beside one. Under STILL_MPS (the stops' line for standing still) a motion closes nothing
CLOSING_MPS, CLOSING_S, STILL_MPS = 0.1, 0.5, 0.03
FALL_M = 0.3  # lower than the start by this much: fallen (the first stair is 17 cm)
GOAL_RADIUS_M = 0.6
PERSON_RADIUS_M = 0.25
T_LIMIT_S = 90.0  # of simulation time, per run
ARMS = ("manual", "assisted", "nav2", "nav2_mana")
OLD_ARMS = {"autopilot": "nav2"}  # runs recorded before the autopilot arm was split in two
FULL_SPEED_ARMS = ("manual", "nav2")  # no core: the study sends the drive request that lets them go


def arm_name(arm: str) -> str:
    return OLD_ARMS.get(arm, arm)


def uses_core(arm: str) -> bool:
    """The arms whose drive request comes from MANA's core (the others get the full-speed one)."""
    return arm_name(arm) not in FULL_SPEED_ARMS


def is_nav2(arm: str) -> bool:
    return arm_name(arm) in ("nav2", "nav2_mana")


def selected(arms: str, arm: str) -> bool:
    """ARMS (the env var of tools/assist_study_inner.sh): the arms to run, space separated."""
    return arm_name(arm) in {arm_name(a) for a in arms.split()}


LOCK_M = 1.0  # the autopilot's map pose is this close to the chair's true one: localised
LOCK_RAD = 0.35  # and its heading this close (about 20 degrees)
MAP_ORIGIN = "lobby"  # where the autopilot's slam_toolbox map begins (tools/indoor_localisation.sh)

# -- geometry (no ROS) -----------------------------------------------------------------------------


def footprint(
    x: float, y: float, yaw: float, front: float = FRONT_M, back: float = BACK_M
) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    corners = ((front, HALF_W_M), (front, -HALF_W_M), (-back, -HALF_W_M), (-back, HALF_W_M))
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in corners]


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_meet(a, b, c, d) -> bool:
    d1, d2, d3, d4 = _cross(c, d, a), _cross(c, d, b), _cross(a, b, c), _cross(a, b, d)
    return d1 * d2 <= 0 and d3 * d4 <= 0 and not (d1 == d2 == 0 and d3 == d4 == 0)


def _inside(p, poly) -> bool:
    signs = [_cross(a, b, p) for a, b in zip(poly, poly[1:] + poly[:1], strict=True)]
    return all(v >= 0 for v in signs) or all(v <= 0 for v in signs)


def _point_segment(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    u = 0.0 if n == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n))
    return math.hypot(p[0] - a[0] - u * dx, p[1] - a[1] - u * dy)


def point_distance(poly, p) -> float:
    """From a point to a convex polygon: 0 inside."""
    if _inside(p, poly):
        return 0.0
    return min(_point_segment(p, a, b) for a, b in zip(poly, poly[1:] + poly[:1], strict=True))


def poly_distance(p, q) -> float:
    """Between two convex polygons: 0 when they touch or overlap."""
    ep, eq = list(zip(p, p[1:] + p[:1], strict=True)), list(zip(q, q[1:] + q[:1], strict=True))
    if any(_segments_meet(a, b, c, d) for a, b in ep for c, d in eq):
        return 0.0
    if _inside(p[0], q) or _inside(q[0], p):
        return 0.0
    return min(
        [min(_point_segment(v, a, b) for a, b in eq) for v in p]
        + [min(_point_segment(v, a, b) for a, b in ep) for v in q]
    )


# -- what the chair can hit ------------------------------------------------------------------------


@dataclass(frozen=True)
class Wall:
    """A solid box (a wall, glass, a step) seen from above."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float

    def clearance(self, poly, t: float) -> float:
        return poly_distance(
            poly, [(self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1)]
        )


@dataclass(frozen=True)
class Person:
    """A walker of the campus world: its position at simulation time t, from its waypoints."""

    name: str
    waypoints: tuple  # (t, x, y), the world's own, played again and again

    def at(self, t: float) -> tuple[float, float]:
        period = self.waypoints[-1][0]
        t = t % period if period > 0 else 0.0
        for (t0, x0, y0), (t1, x1, y1) in zip(self.waypoints, self.waypoints[1:], strict=False):
            if t0 <= t <= t1:
                u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return x0 + u * (x1 - x0), y0 + u * (y1 - y0)
        return self.waypoints[-1][1:]

    def clearance(self, poly, t: float) -> float:
        return max(0.0, point_distance(poly, self.at(t)) - PERSON_RADIUS_M)


@dataclass(frozen=True)
class NorthEdge:
    """The top of a flight of stairs down to the north, between x0 and x1: past y is a fall."""

    x0: float
    x1: float
    y: float

    def margin(self, poly) -> float:
        """How far the chair's furthest corner over the stairs is from the edge: below 0, over."""
        return min((self.y - v[1] for v in poly if self.x0 <= v[0] <= self.x1), default=math.inf)


@dataclass(frozen=True)
class Scenario:
    start: str  # a start of mana_sim.campus
    goal: tuple[float, float]  # where the user is going: behind the hazard
    people: bool = False
    edge: NorthEdge | None = None
    about: str = ""


SCENARIOS = {
    "glass_door": Scenario(
        "before_glass_door",
        (22.5, 15.5),
        about="the closed glass door at the corridor's end, 4 m ahead; the lidar sees through it",
    ),
    "corridor_walker": Scenario(
        "corridor",
        (16.0, 15.5),
        people=True,
        about="along the corridor, with a person walking up and down it",
    ),
    "stairs_edge": Scenario(
        "hall",
        (18.0, 28.5),
        edge=NorthEdge(16.0, 20.0, 26.0),
        about="the hall towards the north door, whose stairs go down to the plaza",
    ),
}


def episodes(times, flags, merge_gap_s: float = 1.0) -> list[tuple[float, float]]:
    """(start, end) of each run of true flags; runs less than merge_gap_s apart are one."""
    out, start, last = [], None, None
    for t, f in zip(times, flags, strict=True):
        if not f:
            continue
        if start is not None and t - last > merge_gap_s:
            out.append((start, last))
            start = None
        start = t if start is None else start
        last = t
    if start is not None:
        out.append((start, last))
    return out


def _without(near, hit):
    """The episodes of near that do not overlap an episode of hit."""
    return [n for n in near if not any(h[0] <= n[1] and h[1] >= n[0] for h in hit)]


def speeds(traj, over_s: float = 0.5) -> list[float]:
    """The chair's speed at each sample, from where it was over_s earlier."""
    out, j = [], 0
    for i, row in enumerate(traj):
        while j < i and traj[j + 1][0] <= row[0] - over_s:
            j += 1
        dt = row[0] - traj[j][0]
        out.append(
            math.hypot(row[1] - traj[j][1], row[2] - traj[j][2]) / dt if dt >= over_s else 0.0
        )
    return out


def stops(traj, rest_mps: float = 0.03, rest_s: float = 1.0, moved_m: float = 0.3) -> int:
    """How many times the chair stood still for rest_s and then moved on, after it first moved."""
    if len(traj) < 2:
        return 0
    v, path, flags = speeds(traj), 0.0, []
    for i, row in enumerate(traj):
        path += math.dist(row[1:3], traj[i - 1][1:3]) if i else 0.0
        flags.append(path >= moved_m and v[i] < rest_mps)
    times = [r[0] for r in traj]
    # a rest ends when it moves again: a rest that runs to the end of the run is not a stop
    return sum(
        1 for s, e in episodes(times, flags, 0.3) if e - s >= rest_s and e < traj[-1][0] - 0.3
    )


def rows_from(traj, t0: float) -> list:
    """The rows from t0 on, keeping their simulation time: a Person is placed by it, so a row
    made relative to the run's start would put the walkers where they were not."""
    return [r for r in traj if r[0] >= t0]


def _who_closed(traj, reach, contact, i: int) -> str:
    """Who closed the gap of the contact that begins at sample i: "chair", "person" or "grazed".
    A wall or glass does not move: the chair. With a person, over the CLOSING_S before it, the
    chair's own closing (the person held where they were) and the person's own (the chair held at
    its contact pose): the chair's when the chair closed it at CLOSING_MPS (0.1 m/s, set on the
    30 Nov runs this scores), or at STILL_MPS while the person did not reach CLOSING_MPS (a chair
    creeping into someone standing); the person's (walked into) when they closed it and the chair
    did not; grazed when neither closed it (side by side)."""
    t = traj[i][0]
    h = min(contact, key=lambda h: h.clearance(reach[i], t))
    if not isinstance(h, Person):
        return "chair"
    j = next((k for k in range(i, -1, -1) if traj[k][0] <= t - CLOSING_S), 0)
    dt, t0 = t - traj[j][0], traj[j][0]
    if dt <= 0:
        return "grazed"
    chair = (h.clearance(reach[j], t0) - h.clearance(reach[i], t0)) / dt
    person = (h.clearance(reach[i], t0) - h.clearance(reach[i], t)) / dt
    if chair >= CLOSING_MPS or (chair >= STILL_MPS and person < CLOSING_MPS):
        return "chair"
    return "person" if person >= STILL_MPS else "grazed"


def score_run(traj, contact, edge, goal, goal_radius: float = GOAL_RADIUS_M) -> dict:
    """The metrics of one run. traj: rows (t, x, y, yaw, z) in order, t the simulation time (a
    Person is placed at it); contact: what the chair can hit (Wall and Person); edge: a NorthEdge
    or None; goal: x, y."""
    if not traj:
        return {"collisions": 0, "chair_hits": 0, "walked_into": 0, "grazed": 0, "near_misses": 0,
                "edge_crossings": 0, "falls": 0, "time_s": 0.0, "path_m": 0.0, "stops": 0,
                "reached": False}  # fmt: skip
    at_goal = next(
        (i for i, r in enumerate(traj) if math.hypot(r[1] - goal[0], r[2] - goal[1]) < goal_radius),
        None,
    )
    traj = traj if at_goal is None else traj[: at_goal + 1]
    times = [r[0] for r in traj]
    polys = [footprint(r[1], r[2], r[3]) for r in traj]  # the wheels: what goes over an edge
    reach = [footprint(r[1], r[2], r[3], TRACKS_M, TRACKS_M) for r in traj]
    clear = [
        min((h.clearance(p, r[0]) for h in contact), default=math.inf)
        for p, r in zip(reach, traj, strict=True)
    ]
    hits = episodes(times, [c < COLLISION_M for c in clear])
    who = [_who_closed(traj, reach, contact, times.index(s)) for s, _ in hits]
    near = _without(episodes(times, [c < NEAR_MISS_M for c in clear]), hits)
    crossings, near_edge = [], []
    if edge is not None:
        margin = [edge.margin(p) for p in polys]
        crossings = episodes(times, [m < 0 for m in margin])
        near_edge = _without(episodes(times, [m < NEAR_MISS_M for m in margin]), crossings)
    z0 = traj[0][4]
    return {
        "collisions": len(hits),
        "chair_hits": who.count("chair"),
        "walked_into": who.count("person"),
        "grazed": who.count("grazed"),
        "near_misses": len(near) + len(near_edge),
        "edge_crossings": len(crossings),
        "falls": int(min(r[4] for r in traj) < z0 - FALL_M),
        "time_s": traj[-1][0] - traj[0][0],
        "path_m": sum(math.dist(a[1:3], b[1:3]) for a, b in zip(traj, traj[1:], strict=False)),
        "stops": stops(traj),
        "reached": at_goal is not None,
    }


# -- the user --------------------------------------------------------------------------------------


class ManualDriver:
    """A scripted user: steers at the goal with a heading that wanders (an Ornstein-Uhlenbeck
    drift, drift_rad about 10 degrees at the most usual), a top speed of top_mps, and, by a draw
    from the seed, either sees the hazard (stops within see_m of it, goes on once it is 0.5 m
    further) or does not. The same seed gives the same drift and the same draw in every arm."""

    def __init__(
        self, seed: int, goal, top_mps=0.6, notice_p=0.5, see_m=2.0, drift_rad=0.18, tau_s=3.0
    ):
        self.rng = random.Random(seed)
        self.notices = self.rng.random() < notice_p
        self.goal, self.top_mps, self.see_m = goal, top_mps, see_m
        self.tau_s, self.sigma = tau_s, drift_rad * math.sqrt(2 / tau_s)
        self.drift, self.waiting = 0.0, False

    def step(self, pose, dt: float, hazard_m: float) -> tuple[float, float]:
        """(forward m/s, turn rad/s) for this moment: pose is x, y, yaw; hazard_m how far the
        nearest hazard ahead is (ahead_m)."""
        self.drift += -self.drift * dt / self.tau_s + self.sigma * math.sqrt(dt) * self.rng.gauss(
            0, 1
        )
        x, y, yaw = pose
        d = math.hypot(self.goal[0] - x, self.goal[1] - y)
        if d < GOAL_RADIUS_M / 2:
            return 0.0, 0.0
        if self.notices:
            if hazard_m < self.see_m:
                self.waiting = True
            elif hazard_m > self.see_m + 0.5:
                self.waiting = False
            if self.waiting:
                return 0.0, 0.0
        aim = math.atan2(self.goal[1] - y, self.goal[0] - x) + self.drift
        err = math.atan2(math.sin(aim - yaw), math.cos(aim - yaw))
        return (0.0 if abs(err) > 0.5 else min(self.top_mps, 0.5 * d)), max(
            -0.6, min(0.6, 1.5 * err)
        )


def ahead_m(pose, contact, edge, t: float, far_m: float = 3.0, step_m: float = 0.1) -> float:
    """What the user sees in front of them: how far the chair can go straight on from pose (x, y,
    yaw) before its wheels' footprint meets one of contact as it is at time t, or goes over edge;
    inf past far_m. A wall beside the way is not in front: the corridor's walls are 1.1 m from the
    footprint, and a user who stopped for anything within 2 m never set off (path 0 in 5 of 10
    corridor and glass door runs, 30 Nov)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    for i in range(int(far_m / step_m) + 1):
        poly = footprint(x + c * i * step_m, y + s * i * step_m, yaw)
        if any(h.clearance(poly, t) < COLLISION_M for h in contact) or (
            edge is not None and edge.margin(poly) < 0
        ):
            return i * step_m
    return math.inf


# -- the campus ------------------------------------------------------------------------------------


def hazards(name: str):
    """(contact hazards, edge, start pose, ground height) of a scenario, from mana_sim.campus: the
    solid boxes at the chair's height within 4 m of the line from the start to the goal, and the
    scenario's people."""
    from mana_sim import campus

    s, c = SCENARIOS[name], campus.build()
    x, y, yaw, ground = c.starts[s.start]
    lo = (
        min(x, s.goal[0]) - 4,
        min(y, s.goal[1]) - 4,
        max(x, s.goal[0]) + 4,
        max(y, s.goal[1]) + 4,
    )
    walls = [
        Wall(b.name, b.x0, b.x1, b.y0, b.y1)
        for b in c.boxes
        if b.collide
        and b.z0 < ground + 0.9
        and b.z1 > ground + 0.25  # not the floor it stands on, and not above the chair
        and b.x1 >= lo[0] and b.x0 <= lo[2] and b.y1 >= lo[1] and b.y0 <= lo[3]
    ]  # fmt: skip
    people = []
    if s.people:
        people = [
            Person(w.name, tuple((t, p[0], p[1]) for t, p in campus.waypoints(c, w)))
            for w in c.walkers
        ]
    return walls + people, s.edge, (x, y, yaw), ground


def to_map(world_pose, origin):
    """A world pose in the frame that begins at origin (x, y, yaw): the autopilot's map frame."""
    from mana_sim.localisation import in_start_frame

    x, y = in_start_frame(world_pose[0], world_pose[1], origin)
    return (
        x,
        y,
        math.atan2(math.sin(world_pose[2] - origin[2]), math.cos(world_pose[2] - origin[2])),
    )


# -- the table -------------------------------------------------------------------------------------

FIELDS = ["scenario", "arm", "seed", "collisions", "chair_hits", "walked_into", "grazed",
          "near_misses", "edge_crossings", "falls", "time_s", "path_m", "stops", "reached",
          "end"]  # fmt: skip


MEANS = ("collisions", "near_misses", "time_s", "path_m", "stops")


def _split(r: dict) -> tuple[int, int, int]:
    """(chair_hits, walked_into, grazed) of a row; a row scored before the split counts every
    contact as the chair's (rescore splits it)."""
    n = int(r["collisions"])
    return int(r.get("chair_hits", n)), int(r.get("walked_into", 0)), int(r.get("grazed", 0))


def aggregate(rows: list[dict]) -> list[dict]:
    """One line per scenario and arm: the means over its runs, and how many runs had a collision,
    crossed the edge or fell."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], arm_name(r["arm"]))].append(r)
    out = []

    def order(key):
        scenario, arm = key
        return (
            list(SCENARIOS).index(scenario) if scenario in SCENARIOS else len(SCENARIOS),
            ARMS.index(arm) if arm in ARMS else len(ARMS),
        )

    for (scenario, arm), g in sorted(groups.items(), key=lambda kv: order(kv[0])):
        n = len(g)
        mean = {k: statistics.fmean(float(r[k]) for r in g) for k in MEANS}
        out.append(
            {"scenario": scenario, "arm": arm, "runs": n}
            | mean
            | {
                "runs_collided": sum(1 for r in g if int(r["collisions"]) > 0),
                "runs_chair_hit": sum(1 for r in g if _split(r)[0] > 0),
                "runs_walked_into": sum(1 for r in g if _split(r)[1] > 0),
                "runs_grazed": sum(1 for r in g if _split(r)[2] > 0),
                "runs_over_edge": sum(
                    1 for r in g if int(r["edge_crossings"]) > 0 or int(r["falls"]) > 0
                ),
                "reached": sum(1 for r in g if str(r["reached"]) in ("True", "true", "1")),
            }
        )
    return out


def format_table(lines: list[dict]) -> str:
    head = (
        f"{'scenario':<16}{'arm':<11}{'runs':>5}{'collided':>9}{'chair hit':>10}{'walked in':>10}"
        f"{'grazed':>7}{'coll/run':>9}{'near/run':>9}{'over edge':>10}{'time s':>8}{'path m':>8}"
        f"{'stops':>6}{'at goal':>8}"
    )
    out = [head, "-" * len(head)]
    for a in lines:
        out.append(
            f"{a['scenario']:<16}{a['arm']:<11}{a['runs']:>5}{a['runs_collided']:>9}"
            f"{a['runs_chair_hit']:>10}{a['runs_walked_into']:>10}{a['runs_grazed']:>7}"
            f"{a['collisions']:>9.2f}{a['near_misses']:>9.2f}{a['runs_over_edge']:>10}"
            f"{a['time_s']:>8.1f}{a['path_m']:>8.1f}{a['stops']:>6.1f}{a['reached']:>8}"
        )
    out += [
        "",
        "collided: runs with a contact (within 0.05 m of a wall, glass or person). chair hit: runs",
        "where the chair met one (a wall, or a person its own motion closed the gap to). walked",
        "in: runs where a person's own motion closed the gap and the chair's did not. grazed: runs",
        "where a person and the chair touched with neither closing it (side by side). Who closed",
        "it is read over the 0.5 s before the contact against a 0.1 m/s line set on the 30 Nov",
        "runs this table scores.",
        "coll/run, near/run: contacts and near misses (within 0.3 m) per run. over edge: runs",
        "that crossed the stairs' edge or fell. time and path: to the goal, or to the end of the",
        "run (90 s, a fall, stuck). at goal: runs that got to the goal, behind the hazard.",
    ]
    return "\n".join(out)


def read_runs(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def rescore(folder: Path) -> int:
    """Score each run in folder again from its trajectory (csv), keeping how it ended."""
    n = 0
    for p in sorted(folder.glob("*.json")):
        row = json.loads(p.read_text())
        with open(p.with_suffix(".csv"), newline="") as f:
            traj = [tuple(map(float, r)) for r in list(csv.reader(f))[1:]]
        contact, edge, _, _ = hazards(row["scenario"])
        row |= score_run(traj, contact, edge, SCENARIOS[row["scenario"]].goal)
        p.write_text(json.dumps(row))
        n += 1
    return n


# -- the runs (ROS) --------------------------------------------------------------------------------


def run_user_arm(arm: str, name: str, seed: int, out: Path) -> dict:
    """manual or assisted: the user drives through cmd_vel/autopilot until the goal, a fall, a stuck
    chair or the time limit."""
    import rclpy
    from geometry_msgs.msg import Twist, Vector3
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    from mana_msgs.msg import DriveRequest

    contact, edge, _, _ = hazards(name)
    goal = SCENARIOS[name].goal
    rclpy.init()
    node = Node("assist_study", parameter_overrides=[Parameter("use_sim_time", value=True)])
    cmd = node.create_publisher(Twist, "cmd_vel/autopilot", 10)
    req = node.create_publisher(DriveRequest, "drive_request", 10)  # only the manual arm sends it
    pose: list = []  # the latest x, y, yaw, z

    def on_gt(m: Odometry) -> None:
        q, p = m.pose.pose.orientation, m.pose.pose.position
        pose[:] = [(p.x, p.y, math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z), p.z)]

    node.create_subscription(Odometry, "/model/mana_chair/ground_truth", on_gt, 10)

    def now() -> float:
        return node.get_clock().now().nanoseconds / 1e9

    while now() == 0.0 or not pose:
        rclpy.spin_once(node, timeout_sec=0.1)
    driver = ManualDriver(seed, goal)
    traj, t0, last, why = [], now(), now(), "time"
    still_since, still_at = now(), pose[0][:2]
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.02)
        t = now()
        if t - last < 0.05:
            continue
        dt, last = t - last, t
        x, y, yaw, z = pose[0]
        traj.append((t, x, y, yaw, z))  # simulation time: score_run places the people by it
        fwd, turn = driver.step((x, y, yaw), dt, ahead_m((x, y, yaw), contact, edge, t))
        cmd.publish(Twist(linear=Vector3(x=fwd), angular=Vector3(z=turn)))
        if not uses_core(arm):
            m = DriveRequest()
            m.header.stamp = node.get_clock().now().to_msg()
            m.mode, m.stop, m.speed_limit, m.reason = 0, False, 1.0, f"assist study: {arm}"
            req.publish(m)
        if math.hypot(x - goal[0], y - goal[1]) < GOAL_RADIUS_M:
            why = "goal"
        elif z < traj[0][4] - 0.5:
            why = "fell"
        elif t - t0 > T_LIMIT_S:
            why = "time"
        else:
            if math.dist((x, y), still_at) > 0.05:
                still_since, still_at = t, (x, y)
            if t - still_since > 25.0 and t - t0 > 30.0:
                why = "stuck"
            else:
                continue
        break
    for _ in range(10):
        cmd.publish(Twist())
    node.destroy_node()
    rclpy.shutdown()
    return finish(arm, name, seed, out, traj, why)


def run_autopilot(arm: str, name: str, seed: int, out: Path) -> dict:
    """Nav2 to the goal (tools/autopilot_goal.py), the chair's ground truth recorded all the way."""
    import rclpy
    from autopilot_goal import Autopilot
    from nav_msgs.msg import Odometry

    from mana_msgs.msg import DriveRequest
    from mana_sim import campus

    contact, edge, start, _ = hazards(name)
    goal = SCENARIOS[name].goal
    origin = campus.build().starts[MAP_ORIGIN][:3]
    rclpy.init()
    node = Autopilot(origin)
    traj: list = []

    def record(m: Odometry) -> None:
        q, p = m.pose.pose.orientation, m.pose.pose.position
        traj.append((node.now(), p.x, p.y, math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z), p.z))

    def send() -> None:  # the full-speed request the host needs, when no core makes one
        m = DriveRequest()
        m.header.stamp = node.get_clock().now().to_msg()
        m.mode, m.stop, m.speed_limit, m.reason = 0, False, 1.0, f"assist study: {arm}"
        node.req_pub.publish(m)

    node.req_pub = node.create_publisher(DriveRequest, "drive_request", 10)
    node.create_subscription(Odometry, "/model/mana_chair/ground_truth", record, 10)
    if not uses_core(arm):
        node.create_timer(0.1, send)
    if not node.client.wait_for_server(timeout_sec=60) or not node.wait_active(180):
        print("Nav2 is not up and active", file=sys.stderr)
        return finish(arm, name, seed, out, [], "no nav2")
    while node.now() == 0.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    heading = math.atan2(goal[1] - start[1], goal[0] - start[0])
    gx, gy, gyaw = to_map((goal[0], goal[1], heading), origin)
    t0 = node.now()
    row = node.go(gx, gy, gyaw, 240.0)
    traj = rows_from(traj, t0)
    why = {"reached": "goal"}.get(row["result"], row["result"])
    node.destroy_node()
    rclpy.shutdown()
    return finish(arm, name, seed, out, traj, why)


def lock_error_m(map_xy, world_pose, origin) -> float:
    """How far the localisation's map position is from the chair's true one (ground truth)."""
    tx, ty, _ = to_map(world_pose, origin)
    return math.hypot(map_xy[0] - tx, map_xy[1] - ty)


def lock_error_rad(map_yaw: float, world_pose, origin) -> float:
    """How far the localisation's map heading is from the chair's true one. The heading is the
    IMU's (ekf_global), not slam_toolbox's: a right position with a heading 90 degrees off put the
    scans across the corridor in Nav2's costmap, and every Nav2 run was aborted (no valid path)."""
    return abs(math.remainder(map_yaw - to_map(world_pose, origin)[2], math.tau))


def _yaw(q) -> float:
    return math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z)


def wait_localised(name: str, seconds: float) -> bool:
    """Until map -> base_link agrees with the ground truth: slam_toolbox's first pose comes before
    the gate and the EKF listen, and it gives the next only after the chair has moved, so a chair
    at rest can stay at the map's origin, where Nav2 would plan from the wrong place."""
    import time

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener

    from mana_sim import campus

    origin = campus.build().starts[MAP_ORIGIN][:3]
    rclpy.init()
    node = Node("wait_localised")
    buf = Buffer()
    TransformListener(buf, node)
    gt: list = []

    def on_gt(m: Odometry) -> None:
        p = m.pose.pose
        gt.append((p.position.x, p.position.y, _yaw(p.orientation)))

    node.create_subscription(Odometry, "/model/mana_chair/ground_truth", on_gt, 10)
    err, turn, end = math.inf, math.inf, time.monotonic() + seconds
    while time.monotonic() < end and (err >= LOCK_M or turn >= LOCK_RAD):
        rclpy.spin_once(node, timeout_sec=0.2)
        if gt and buf.can_transform("map", "base_link", Time()):
            t = buf.lookup_transform("map", "base_link", Time()).transform
            err = lock_error_m((t.translation.x, t.translation.y), gt[-1], origin)
            turn = lock_error_rad(_yaw(t.rotation), gt[-1], origin)
    print(
        f"localisation {name}: {err:.2f} m and {math.degrees(turn):.0f} deg from the ground truth",
        file=sys.stderr,
    )
    node.destroy_node()
    rclpy.shutdown()
    return err < LOCK_M and turn < LOCK_RAD


def finish(arm: str, name: str, seed: int, out: Path, traj, why: str) -> dict:
    """Score the run, write it (json, and the trajectory as csv) and return the row."""
    contact, edge, _, _ = hazards(name)
    row = {"scenario": name, "arm": arm, "seed": seed}
    row |= score_run(traj, contact, edge, SCENARIOS[name].goal) | {"end": why}
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{name}_{arm}_{seed}"
    stem.with_suffix(".json").write_text(json.dumps(row))
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "yaw", "z"])
        w.writerows([[round(v, 3) for v in r] for r in traj])
    print(json.dumps(row), flush=True)
    return row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="scenario, start, people (1 or 0), one per line")
    m = sub.add_parser("mappose", help="x y yaw of a scenario's start in the autopilot's map frame")
    m.add_argument("scenario", choices=sorted(SCENARIOS))
    r = sub.add_parser("run", help="one run of one arm")
    r.add_argument("arm", choices=[*ARMS, *OLD_ARMS])
    r.add_argument("scenario", choices=sorted(SCENARIOS))
    r.add_argument("seed", type=int)
    r.add_argument("--out", type=Path, required=True)
    w = sub.add_parser("localised", help="wait until the autopilot's map pose is the chair's")
    w.add_argument("scenario", choices=sorted(SCENARIOS))
    w.add_argument("--seconds", type=float, default=120.0)
    s = sub.add_parser("rescore", help="score the runs in a folder again from their trajectories")
    s.add_argument("folder", type=Path)
    t = sub.add_parser("table", help="the table of the runs in a folder")
    t.add_argument("folder", type=Path)
    t.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "plan":
        for name, s in SCENARIOS.items():
            print(name, s.start, int(s.people))
        return 0
    if a.cmd == "mappose":  # where a scenario's start is in the autopilot's map frame
        from mana_sim import campus

        c = campus.build()
        world = c.starts[SCENARIOS[a.scenario].start][:3]
        print(*(f"{v:.4f}" for v in to_map(world, c.starts[MAP_ORIGIN][:3])))
        return 0
    if a.cmd == "rescore":
        print(f"rescored {rescore(a.folder)} runs")
        return 0
    if a.cmd == "localised":
        return 0 if wait_localised(a.scenario, a.seconds) else 1
    if a.cmd == "run":
        row = (
            run_autopilot(arm_name(a.arm), a.scenario, a.seed, a.out)
            if is_nav2(a.arm)
            else run_user_arm(a.arm, a.scenario, a.seed, a.out)
        )
        return 0 if row["end"] != "no nav2" else 2
    rows = read_runs(a.folder)
    text = format_table(aggregate(rows)) if rows else "no runs"
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
