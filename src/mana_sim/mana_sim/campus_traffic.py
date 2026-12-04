"""The moving traffic of the campus5 world (mana_sim.campus_world): two cars on the westbound
lane and a cyclist on the plaza's path, moved along their lines in simulation time.

    python3 -m mana_sim.campus_traffic [robot model names, default megabot mana_chair]

A car stops before a zebra crossing while a walker (the world's scripted people, whose
positions follow from simulation time) or anything else that moves (the robot) is on it or about
to step onto it, and before anything that moves in its lane ahead; it then drives on. Poses
are set with the world's set_pose_vector service, about 20 times a second of wall time.
"""

import math
import time

from mana_sim.campus_world import CROSSINGS, MOVERS, ROAD_Y, WORLD, Mover, build, mover_pose

LOOK_AHEAD = 14.0  # m: a car stops if its way is blocked this close ahead
STOP_SHORT = 3.0  # m before the crossing's near edge
CROSSING_HALF = 2.0  # zebra stripes are 4 m wide
KERB_MARGIN = 1.0  # a walker this close to the road at a crossing is about to step onto it
LANE_AHEAD = 10.4  # m from a car's origin: its front (2.6 m), the next car's back (2.5 m), 5 m


def on_crossing(x: float, y: float) -> float | None:
    """The crossing's x if (x, y) is on a zebra crossing or just at its kerbs, else None."""
    for c in CROSSINGS:
        if (
            abs(x - c) <= CROSSING_HALF + 0.5
            and ROAD_Y[0] - KERB_MARGIN <= y <= ROAD_Y[1] + KERB_MARGIN
        ):
            return c
    return None


def blocked(mv: Mover, dist: float, others: list, vehicles: list = ()) -> bool:
    """Whether the car at `dist` along its line must wait: something (`others`: walkers, the
    robot) on a crossing ahead within LOOK_AHEAD of its stop line, or anything (`others` or
    `vehicles`, the other cars' positions) in its lane from its origin to LANE_AHEAD ahead.
    The car's front is at most 2.6 m ahead of its origin, so the lane check starts at the
    origin; the other cars only count in the lane."""
    if not mv.car:
        return False
    x, y, yaw = mover_pose(mv, dist)
    yaw -= mv.yaw_offset
    hx, hy = math.cos(yaw), math.sin(yaw)
    for ox, oy in others:
        c = on_crossing(ox, oy)
        if c is not None:
            ahead = (c - x) * hx - CROSSING_HALF - STOP_SHORT
            if 0.0 <= ahead <= LOOK_AHEAD:
                return True
    for ox, oy in list(others) + list(vehicles):
        along = (ox - x) * hx + (oy - y) * hy
        across = -(ox - x) * hy + (oy - y) * hx
        if 0.0 <= along <= LANE_AHEAD and abs(across) <= 1.8:
            return True
    return False


class Traffic:
    """The movers' distances along their lines, advanced by simulation time."""

    def __init__(self, movers=MOVERS, walkers=None):
        self.movers = movers
        self.walkers = [
            w for w in (walkers if walkers is not None else build().walkers) if w.level == 0
        ]
        self.dist = {m.name: 0.0 for m in movers}
        self.t = None

    def step(self, t: float, robots: list) -> list:
        """Advance to simulation time t; return (name, x, y, z, yaw) for each model to place."""
        dt = 0.0 if self.t is None else max(0.0, min(0.5, t - self.t))
        self.t = t
        people = [w.where(t) for w in self.walkers] + list(robots)
        out = []
        cars = {m.name: mover_pose(m, self.dist[m.name])[:2] for m in self.movers if m.car}
        for mv in self.movers:
            vehicles = [xy for name, xy in cars.items() if name != mv.name]
            if not blocked(mv, self.dist[mv.name], people, vehicles):
                self.dist[mv.name] += mv.speed * dt
            x, y, yaw = mover_pose(mv, self.dist[mv.name])
            out.append((mv.name, x, y, mv.z, yaw))
            if mv.rider:
                f, s, u = mv.rider_offset
                h = yaw - mv.yaw_offset
                rx = x + f * math.cos(h) - s * math.sin(h)
                ry = y + f * math.sin(h) + s * math.cos(h)
                out.append((mv.name + "_rider", rx, ry, mv.z + u, yaw + mv.rider_yaw))
        return out


def main(argv=None) -> int:
    import sys

    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.clock_pb2 import Clock
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    node = Node()
    state = {"t": None, "robots": []}
    names = set((sys.argv[1:] if argv is None else argv) or ("megabot", "mana_chair"))

    def on_clock(msg):
        state["t"] = msg.sim.sec + msg.sim.nsec * 1e-9

    def on_poses(msg):
        state["robots"] = [(p.position.x, p.position.y) for p in msg.pose if p.name in names]

    node.subscribe(Clock, f"/world/{WORLD}/clock", on_clock)
    node.subscribe(Pose_V, f"/world/{WORLD}/dynamic_pose/info", on_poses)
    traffic = Traffic()
    service = f"/world/{WORLD}/set_pose_vector"
    while True:
        if state["t"] is not None:
            req = Pose_V()
            for name, x, y, z, yaw in traffic.step(state["t"], state["robots"]):
                p = req.pose.add()
                p.name = name
                p.position.x, p.position.y, p.position.z = x, y, z
                p.orientation.w, p.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
            node.request(service, req, Pose_V, Boolean, 1000)
        time.sleep(0.05)


if __name__ == "__main__":
    raise SystemExit(main())
