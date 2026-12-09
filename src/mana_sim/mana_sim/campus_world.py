"""The 5-floor campus world: a street, a car park, a plaza and a 5-storey teaching building, with
real models (cars, a bus, bicycles, trees, lamp posts, people, desks, chairs) from Gazebo Fuel.

    python3 -m mana_sim.campus_fetch ~/sim/campus5_models          # the models, once
    python3 -m mana_sim.campus_world --models ~/sim/campus5_models --out /tmp/campus5
    GZ_SIM_RESOURCE_PATH=~/sim/campus5_models:/tmp/campus5 gz sim /tmp/campus5/campus5.sdf
    python3 -m mana_sim.campus_traffic          # the moving cars and cyclist, beside the world

The generator writes <out>/campus5.sdf, the building and ground meshes with their textures
(<out>/campus5_meshes), one occupancy map per level for Nav2 (<out>/maps) and the named
destinations (<out>/maps/destinations.yaml). Without --models it still writes the maps, the
destinations and a world in which each real model is a plain box of its size (for tests).
docs/campus5_world.md describes the place; config/campus5 holds the maps and destinations.

Frame: x east, y north, z up, metres; the road surface is z = 0. Levels 0 to 4 are the
building's floors ("floor 1" to "floor 5"; room 305 is on level 2), level 5 its roof.
"""

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path

WORLD = "campus5"
GLASS_FLAG = 0x2  # as mana_sim.campus: the chair's depth camera and lidar look through glass

# --- the site -------------------------------------------------------------------------------
X_EXT = (-70.0, 95.0)  # the modelled campus; level 0's map covers this
Y_EXT = (-32.0, 45.0)
ROAD_Y = (-14.0, -6.0)  # two 4 m lanes; traffic keeps left: eastbound north lane, westbound south
KERB = 0.15  # pavement and plaza above the road
FAR_PAVE_Y = (-17.5, -14.0)
CARPARK = (-50.0, -14.0, -6.0, 16.0)  # x0, x1, y0, y1, at road level, open to the road
PLAZA = (-14.0, 95.0, -6.0, 45.0)
CROSSINGS = (12.0, 60.0)  # zebra crossings (x of their middle), with a curb cut at each end
CUT_HALF = 1.5  # a curb cut is 3 m wide
CUT_RUN = 1.8  # and rises the kerb over 1.8 m (1:12)
CAR_RAMP = (-14.0, -12.2, 2.0, 4.5)  # pedestrian ramp from the car park up to the plaza
BUS_STOP_X = (64.0, 76.0)

# --- the building ---------------------------------------------------------------------------
BX = (0.0, 48.0)
BY = (6.0, 27.0)
CORR = (15.0, 18.0)  # the corridor, its full length on every floor
Z0 = 0.45  # level 0's floor: two 15 cm risers above the plaza
STOREY = 3.6
LEVELS = 5  # floors; level 5 is the roof
SLAB = 0.2
EXT_T = 0.3
INT_T = 0.15
DOOR_H = 2.1
SILL, HEAD = 0.9, 2.7  # windows
RISERS = 10  # per flight, two flights a storey
RISE = STOREY / (2 * RISERS)  # 0.18 m
TREAD = 0.28
STAIR = (0.3, 3.925, 6.3, 14.925)  # stairwell inside: x0, x1, y0, y1
STAIR_SPINE = (2.06, 2.16)  # the wall between the up and the down flight
LANDING_Y = 12.4  # floor landings are north of this, flights south of it
LIFT = (8.0, 12.0, 18.0, 21.0)  # shaft (outer), opening onto the corridor's north wall
CABIN = (9.0, 11.0, 18.15, 20.55)
LIFT_DOOR = (9.3, 10.7)
LIFT_OPEN_S = 20.0  # how long the lift's door stays open (elevator())
ENTRANCE_X = (19.0, 22.0)  # main doors in the lobby's glass front
EAST_DOOR_Y = (15.6, 17.4)  # a closed glass door at the corridor's east end, level 0


def level_z(k: int) -> float:
    return Z0 + k * STOREY


# --- models ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Kind:
    """A Fuel model: its box in its own frame (x0, x1, y0, y1, height), the scale it is drawn
    at, and whether it is a mapped obstacle (people, wall fittings and floor litter are not)."""

    box: tuple
    scale: float = 1.0
    mapped: bool = True


KINDS = {
    "desk": Kind((-0.35, 0.31, -0.57, 0.57, 0.74), scale=1.35),
    "teacher_desk": Kind((-0.39, 0.34, -0.63, 0.63, 0.80), scale=1.5),
    "wooden_chair": Kind((-0.22, 0.18, -0.18, 0.18, 0.79)),
    "office_chair": Kind((-0.37, 0.37, -0.39, 0.36, 1.25)),
    "office_chair_grey": Kind((-0.35, 0.36, -0.25, 0.45, 1.14)),
    "table": Kind((-0.75, 0.75, -0.40, 0.40, 1.03)),
    "bookshelf": Kind((-0.45, 0.45, -0.40, 0.01, 1.2)),
    "cabinet": Kind((-0.45, 0.45, -0.23, 0.23, 1.08)),
    "vending": Kind((-0.30, 0.31, -0.46, 0.46, 1.83)),
    "sofa": Kind((-0.90, 0.90, -0.54, 0.50, 0.94)),
    "info_counter": Kind((-1.74, 1.60, -2.98, 5.29, 2.49)),
    "kiosk": Kind((-0.12, 0.21, -0.55, 0.55, 1.97)),
    "toilet": Kind((-0.43, 0.29, -0.29, 0.29, 0.83)),
    "sink": Kind((-0.25, 0.25, -0.46, 0.0, 0.33), mapped=False),
    "exit_sign": Kind((-0.15, 0.15, -0.03, 0.03, 0.23), mapped=False),
    "extinguisher": Kind((-0.10, 0.11, -0.15, 0.16, 0.53), mapped=False),
    "monitor": Kind((-0.39, 0.08, -0.41, 0.38, 0.59), mapped=False),
    "bench": Kind((-0.21, 0.21, -0.55, 0.55, 0.42)),
    "litter_bin": Kind((-0.23, 0.23, -0.23, 0.23, 1.01)),
    "trash_bin": Kind((-0.13, 0.13, -0.19, 0.19, 0.45)),
    "bicycle": Kind((-0.25, 0.25, -0.81, 0.83, 0.93)),
    "hydrant": Kind((-0.21, 0.21, -0.21, 0.21, 0.77)),
    "mailbox": Kind((-0.2, 0.2, -0.2, 0.2, 1.2)),
    "cone": Kind((-0.25, 0.25, -0.25, 0.25, 1.09)),
    "cardboard_box": Kind((-0.25, 0.25, -0.20, 0.20, 0.30)),
    "backpack": Kind((-0.16, 0.16, -0.14, 0.14, 0.47), mapped=False),
    "backpack2": Kind((-0.16, 0.16, -0.14, 0.14, 0.45), mapped=False),
    "water_bottle": Kind((-0.04, 0.04, -0.12, 0.12, 0.08), mapped=False),
    "coke_can": Kind((-0.04, 0.04, -0.04, 0.04, 0.12), mapped=False),
    "plastic_cup": Kind((-0.05, 0.05, -0.05, 0.05, 0.1), mapped=False),
    "male_sit": Kind((-0.20, 0.26, -0.60, 0.18, 1.30), mapped=False),
    "male_phone": Kind((-0.25, 0.25, -0.25, 0.25, 1.75), mapped=False),
    "female_visitor": Kind((-0.32, 0.23, -0.34, 0.14, 1.64), mapped=False),
    # whole models
    "hatchback": Kind((-1.66, 2.34, -1.07, 1.07, 1.56)),
    "hatchback_red": Kind((-1.66, 2.34, -1.07, 1.07, 1.56)),
    "hatchback_blue": Kind((-1.66, 2.34, -1.07, 1.07, 1.56)),
    "suv": Kind((-2.44, 2.58, -1.27, 1.34, 2.15)),
    "pickup": Kind((-2.95, 2.71, -1.24, 1.24, 1.86)),
    "prius": Kind((-1.05, 1.05, -2.27, 2.35, 1.5)),
    "bus": Kind((-1.35, 1.35, -6.29, 6.19, 3.70)),
    "oak_tree": Kind((-0.4, 0.4, -0.4, 0.4, 9.0)),
    "pine_tree": Kind((-0.35, 0.35, -0.35, 0.35, 8.0)),
    "lamp_post": Kind((-0.2, 0.2, -0.2, 0.2, 7.0)),
    "stop_sign": Kind((-0.1, 0.1, -0.1, 0.1, 2.2)),
    "stop_light": Kind((-0.15, 0.15, -0.15, 0.15, 3.0)),
}

# people: skins of the animated actors, and the height of their origin above the floor
SKINS = {
    "actor_walk": ("meshes/walk.dae", 1.0),
    "female_walk": ("meshes/FemaleVisitorWalk.dae", 0.0),
    "kid_walk": ("meshes/VisitorKidWalk.dae", 0.0),
    "cane_walk": ("meshes/PatientWalkingCane.dae", 0.0),
    "male_visitor": ("meshes/MaleVisitorWalk.dae", 1.0),
}
# skins whose walk clip may be timed by the distance walked (interpolate_x): with it, a walking
# male_visitor froze the rendering (and so the simulation) on the lab PC; cane_walk is untested
STRIDE_TIMED = ("actor_walk", "female_walk", "kid_walk")
IDLE = {"talk": "meshes/talk_a.dae", "stand": "meshes/stand.dae"}  # actor_walk's other clips


@dataclass
class Walker:
    """An animated person walking a loop of waypoints (x, y, z) at speed (m/s), turning at
    each one; the script repeats. The moving traffic yields to walkers on a crossing."""

    name: str
    skin: str
    points: list
    speed: float = 1.2
    level: int = 0

    def track(self) -> list:
        """(time, x, y, z, yaw) along the loop, back to the start."""
        pts = list(self.points) + [self.points[0]]
        n = len(pts) - 1
        yaws = [math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0]) for i in range(n)]
        out, t = [(0.0, *pts[0], yaws[0])], 0.0
        for i in range(n):
            t += math.dist(pts[i], pts[i + 1]) / self.speed
            out.append((t, *pts[i + 1], yaws[i]))
            t += 0.8  # turn on the spot towards the next leg
            out.append((t, *pts[i + 1], yaws[(i + 1) % n]))
        return out

    def where(self, t: float) -> tuple:
        """(x, y) at script time t (s)."""
        tr = self.track()
        t %= tr[-1][0]
        prev = (0.0, *tr[0][1:])
        for w in tr:
            if t <= w[0]:
                f = 0.0 if w[0] == prev[0] else (t - prev[0]) / (w[0] - prev[0])
                return prev[1] + f * (w[1] - prev[1]), prev[2] + f * (w[2] - prev[2])
            prev = w
        return tr[-1][1], tr[-1][2]


@dataclass(frozen=True)
class Mover:
    """A model the traffic node moves (mana_sim.campus_traffic): along the polyline at speed,
    then back from its start (a loop if the line is closed); it yields at crossings."""

    name: str
    kind: str
    line: tuple
    speed: float
    z: float
    yaw_offset: float  # the model's forward direction relative to +x
    rider: str = ""  # a second model carried along (the cyclist)
    rider_offset: tuple = (0.0, 0.0, 0.0)  # along, across, up; the rider faces as the model
    rider_yaw: float = 0.0
    phase: float = 0.0  # metres along the line at time 0
    closed: bool = False  # a loop (else it starts again from the first point)
    car: bool = True  # cars yield at the crossings


MOVERS = (
    Mover("car_westbound", "hatchback", ((95.0, -12.0), (-70.0, -12.0)), 7.0, 0.0, 0.0),
    Mover("car_westbound2", "suv", ((95.0, -12.0), (-70.0, -12.0)), 7.0, 0.0, 0.0, phase=85.0),
    Mover(
        "cyclist",
        "bicycle",
        ((-8.0, 0.0), (50.0, 0.0), (50.0, 0.8), (-8.0, 0.8)),
        3.5,
        KERB,
        math.pi / 2,
        rider="male_sit",
        rider_offset=(0.0, 0.0, 0.35),
        closed=True,
        car=False,
    ),
)


# --- geometry -------------------------------------------------------------------------------
@dataclass(frozen=True)
class Mat:
    rgb: tuple
    tile: float = 1.0  # metres per texture repeat
    texture: str = ""  # a texture made by textures()


MATS = {
    "asphalt": Mat((1, 1, 1), 5.0, "asphalt"),
    "paving": Mat((1, 1, 1), 2.4, "paving"),
    "kerb": Mat((0.62, 0.62, 0.6)),
    "grass": Mat((1, 1, 1), 3.0, "grass"),
    "brick": Mat((1, 1, 1), 1.8, "brick"),
    "render": Mat((0.86, 0.84, 0.79)),
    "paint": Mat((0.93, 0.92, 0.88)),
    "terrazzo": Mat((1, 1, 1), 2.0, "terrazzo"),
    "vinyl": Mat((1, 1, 1), 2.4, "vinyl"),
    "tiles": Mat((1, 1, 1), 1.2, "tiles"),
    "ceiling": Mat((1, 1, 1), 1.2, "ceiling"),
    "concrete": Mat((1, 1, 1), 2.0, "concrete"),
    "roof": Mat((0.42, 0.42, 0.44)),
    "white_line": Mat((0.95, 0.95, 0.95)),
    "yellow": Mat((0.9, 0.75, 0.1)),
    "metal": Mat((0.55, 0.57, 0.6)),
    "dark": Mat((0.18, 0.18, 0.2)),
    "wood": Mat((0.55, 0.38, 0.22)),
    "whiteboard": Mat((0.97, 0.97, 0.97)),
    "cork": Mat((0.62, 0.45, 0.28)),
    "light_panel": Mat((1, 1, 1)),
    "steel": Mat((0.7, 0.72, 0.74)),
    "partition": Mat((0.45, 0.55, 0.62)),
    "red": Mat((0.7, 0.12, 0.1)),
    "blue_sign": Mat((0.1, 0.25, 0.6)),
    "glass": Mat((0.6, 0.75, 0.8)),
}


class Meshes:
    """Quads by group and material, written as one OBJ per group with tiled texture UVs."""

    def __init__(self):
        self.groups = {}

    def quad(self, group, mat, pts):
        self.groups.setdefault(group, {}).setdefault(mat, []).append(pts)

    def box(self, group, x0, x1, y0, y1, z0, z1, side, top=None, bottom=None, skip=""):
        top, bottom = top or side, bottom or side
        faces = {
            "t": (top, [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
            "b": (bottom, [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)]),
            "E": (side, [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
            "W": (side, [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)]),
            "N": (side, [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)]),
            "S": (side, [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
        }
        for k, (m, pts) in faces.items():
            if k not in skip:
                self.quad(group, m, pts)

    def obj(self, group) -> str:
        lines = ["mtllib campus5.mtl"]
        nv = 0
        for mat, quads in sorted(self.groups[group].items()):
            lines.append(f"usemtl {mat}")
            tile = MATS[mat].tile
            for pts in quads:
                a, b, c = pts[0], pts[1], pts[2]
                u = [b[i] - a[i] for i in range(3)]
                v = [c[i] - a[i] for i in range(3)]
                n = (
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                )
                ln = math.sqrt(sum(q * q for q in n)) or 1.0
                n = tuple(q / ln for q in n)
                ax = max(range(3), key=lambda i: abs(n[i]))
                ui, vi = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[ax]
                for p in pts:
                    lines.append(f"v {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}")
                    lines.append(f"vt {p[ui] / tile:.4f} {p[vi] / tile:.4f}")
                    lines.append(f"vn {n[0]:.3f} {n[1]:.3f} {n[2]:.3f}")
                i = [nv + 1, nv + 2, nv + 3, nv + 4]
                lines.append(f"f {i[0]}/{i[0]}/{i[0]} {i[1]}/{i[1]}/{i[1]} {i[2]}/{i[2]}/{i[2]}")
                lines.append(f"f {i[0]}/{i[0]}/{i[0]} {i[2]}/{i[2]}/{i[2]} {i[3]}/{i[3]}/{i[3]}")
                nv += 4
        return "\n".join(lines) + "\n"


def mtl(textured: set) -> str:
    out = []
    for name, m in sorted(MATS.items()):
        r, g, b = m.rgb
        out.append(f"newmtl {name}\nKa {r * 0.9:.3f} {g * 0.9:.3f} {b * 0.9:.3f}\nKd {r} {g} {b}")
        out.append("Ks 0.05 0.05 0.05\nNs 10\nd 1.0")
        if m.texture and m.texture in textured:
            out.append(f"map_Kd textures/{m.texture}.png")
        out.append("")
    return "\n".join(out)


@dataclass
class Col:
    """A collision box (centre, size, yaw/roll/pitch) of a static model; mapped on the levels
    whose robot height band [floor + 0.05, floor + 1.9] it reaches."""

    c: tuple
    s: tuple
    rpy: tuple = (0.0, 0.0, 0.0)
    mapped: bool = True


@dataclass
class Site:
    meshes: Meshes = field(default_factory=Meshes)
    cols: dict = field(default_factory=dict)  # model name -> [Col]
    parts: list = field(default_factory=list)  # extra SDF (models, actors, lights)
    glass: list = field(default_factory=list)  # (group, x0, x1, y0, y1, z0, z1, collides)
    furniture: list = field(default_factory=list)  # (level, kind, x, y, z, yaw)
    occupied: list = field(default_factory=list)  # (level, x0, x1, y0, y1): drops, kerbs...
    free: list = field(default_factory=list)  # (level, x0, x1, y0, y1): cut out of the above
    walkers: list = field(default_factory=list)
    lights: list = field(default_factory=list)  # (x, y, z, range)
    places: dict = field(default_factory=dict)  # name -> dict
    statics: list = field(default_factory=list)  # (name, kind, x, y, z, yaw) for <include>

    def solid(self, model, group, x0, x1, y0, y1, z0, z1, side, top=None, bottom=None, skip=""):
        self.meshes.box(group, x0, x1, y0, y1, z0, z1, side, top, bottom, skip)
        self.col(model, x0, x1, y0, y1, z0, z1)

    def col(self, model, x0, x1, y0, y1, z0, z1, mapped=True):
        c = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
        self.cols.setdefault(model, []).append(Col(c, (x1 - x0, y1 - y0, z1 - z0), mapped=mapped))

    def ramp(self, model, group, x0, x1, y0, y1, z_start, z_end, along, top="paving", side="kerb"):
        """A solid wedge on z = 0 whose top goes from z_start (at x0 or y0) to z_end (at x1 or
        y1) along 'x' or 'y'; its collision a thin tilted box just under the top."""
        if along == "y":
            P = lambda a, b, z: (a, b, z)  # noqa: E731  (a across, b along)
            a0, a1, b0, b1 = x0, x1, y0, y1
        else:
            P = lambda a, b, z: (b, a, z)  # noqa: E731
            a0, a1, b0, b1 = y0, y1, x0, x1
        quads = [
            ([P(a0, b0, z_start), P(a1, b0, z_start), P(a1, b1, z_end), P(a0, b1, z_end)], top),
            ([P(a1, b0, 0.0), P(a1, b1, 0.0), P(a1, b1, z_end), P(a1, b0, z_start)], side),
            ([P(a0, b0, 0.0), P(a0, b0, z_start), P(a0, b1, z_end), P(a0, b1, 0.0)], side),
            ([P(a0, b1, 0.0), P(a0, b1, z_end), P(a1, b1, z_end), P(a1, b1, 0.0)], side),
            ([P(a0, b0, 0.0), P(a0, b0, z_start), P(a1, b0, z_start), P(a1, b0, 0.0)], side),
        ]
        centre = ((x0 + x1) / 2, (y0 + y1) / 2, -0.01)
        for q, mat in quads:
            self.meshes.quad(group, mat, _outward(q, centre))
        run, dz, t = b1 - b0, z_end - z_start, 0.1
        ang = math.atan2(dz, run)
        mid_b = (b0 + b1) / 2 + t / 2 * math.sin(ang)
        zm = (z_start + z_end) / 2 - t / 2 * math.cos(ang)
        if along == "y":
            col = Col(
                ((x0 + x1) / 2, mid_b, zm), (x1 - x0, math.hypot(run, dz), t), (ang, 0.0, 0.0)
            )
        else:
            col = Col(
                (mid_b, (y0 + y1) / 2, zm), (math.hypot(run, dz), y1 - y0, t), (0.0, -ang, 0.0)
            )
        col.mapped = False
        self.cols.setdefault(model, []).append(col)


def _outward(q, centre):
    """Order a planar quad so its normal points away from centre (CCW seen from outside)."""
    a, b, c = q[0], q[1], q[2]
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    mid = [sum(p[i] for p in q) / 4 for i in range(3)]
    out = sum(n[i] * (mid[i] - centre[i]) for i in range(3))
    return q if out >= 0 else q[::-1]


def subtract(rect, holes):
    """rect (x0, x1, y0, y1) minus holes, as a list of rects (guillotine cuts)."""
    out = [rect]
    for hx0, hx1, hy0, hy1 in holes:
        nxt = []
        for x0, x1, y0, y1 in out:
            if hx0 >= x1 or hx1 <= x0 or hy0 >= y1 or hy1 <= y0:
                nxt.append((x0, x1, y0, y1))
                continue
            if hx0 > x0:
                nxt.append((x0, hx0, y0, y1))
            if hx1 < x1:
                nxt.append((hx1, x1, y0, y1))
            cx0, cx1 = max(x0, hx0), min(x1, hx1)
            if hy0 > y0:
                nxt.append((cx0, cx1, y0, hy0))
            if hy1 < y1:
                nxt.append((cx0, cx1, hy1, y1))
        out = nxt
    return [r for r in out if r[1] - r[0] > 1e-6 and r[3] - r[2] > 1e-6]


# --- outdoors -------------------------------------------------------------------------------
def outdoors(s: Site) -> None:
    g, M = "ground", "campus_ground"
    m = s.meshes
    x0, x1 = X_EXT
    # the road, the car park and the far side's lawn, at z = 0
    s.solid(M, g, x0, x1, ROAD_Y[0], ROAD_Y[1], -0.2, 0.0, "kerb", top="asphalt", skip="b")
    cx0, cx1, cy0, cy1 = CARPARK
    s.solid(M, g, cx0, cx1, ROAD_Y[1], cy1, -0.2, 0.0, "kerb", top="asphalt", skip="b")
    m.box(g, x0, x1, Y_EXT[0], FAR_PAVE_Y[0], -0.2, 0.0, "kerb", top="grass", skip="b")
    m.box(g, x0, cx0, ROAD_Y[1], Y_EXT[1], -0.2, 0.0, "kerb", top="grass", skip="b")
    m.box(g, cx0, PLAZA[0], cy1, Y_EXT[1], -0.2, 0.0, "kerb", top="grass", skip="b")
    # the far pavement, with curb cuts at the crossings
    cuts_far = [(c - CUT_HALF, c + CUT_HALF, ROAD_Y[0] - CUT_RUN, ROAD_Y[0]) for c in CROSSINGS]
    for r in subtract((x0, x1, FAR_PAVE_Y[0], FAR_PAVE_Y[1]), cuts_far):
        s.solid(M, g, *r, 0.0, KERB, "kerb", top="paving", skip="b")
    for a, b, ya, yb in cuts_far:
        s.ramp(M, g, a, b, ya, yb, KERB, 0.0, "y")
        s.occupied += [(0, a - 0.05, a + 0.05, ya, yb), (0, b - 0.05, b + 0.05, ya, yb)]  # sides
        m.box(g, a + 0.2, b - 0.2, yb - 0.6, yb - 0.02, 0.0, 0.002, "yellow")
    # the plaza (pavement, paths, lawns) a kerb above the road, cut for the curb cuts
    cuts = [(c - CUT_HALF, c + CUT_HALF, ROAD_Y[1], ROAD_Y[1] + CUT_RUN) for c in CROSSINGS]
    px0, px1, py0, py1 = PLAZA
    holes = cuts + [CAR_RAMP, (BX[0], BX[1], BY[0], BY[1])]
    for r in subtract((px0, px1, py0, py1), holes):
        s.solid(M, g, *r, 0.0, KERB, "kerb", top="paving", skip="b")
    for a, b, ya, yb in cuts:
        s.ramp(M, g, a, b, ya, yb, 0.0, KERB, "y")
        s.occupied += [(0, a - 0.05, a + 0.05, ya, yb), (0, b - 0.05, b + 0.05, ya, yb)]  # sides
        m.box(g, a + 0.2, b - 0.2, ya + 0.02, ya + 0.6, 0.0, 0.002, "yellow")
    s.ramp(M, g, CAR_RAMP[0], CAR_RAMP[1], CAR_RAMP[2], CAR_RAMP[3], 0.0, KERB, "x")
    # lawns (flush with the paving; the robot may drive on them)
    lawns = [
        (-12.0, -2.0, 8.0, 43.0),
        (52.0, 93.0, 3.0, 43.0),
        (-2.0, 52.0, 30.0, 43.0),
        (-12.0, 9.0, -2.6, -1.0),
        (15.0, 57.0, -2.6, -1.0),
        (63.0, 93.0, -2.6, -1.0),
    ]
    for r in lawns:
        m.box(g, *r, KERB, KERB + 0.004, "grass", skip="b")
    # road markings: edge lines, the dashed centre line (none across the crossings), zebras
    for y in (ROAD_Y[0] + 0.3, ROAD_Y[1] - 0.3):
        m.box(g, x0, x1, y - 0.05, y + 0.05, 0.0, 0.003, "white_line", skip="b")
    yc = sum(ROAD_Y) / 2
    x = x0
    while x < x1 - 3:
        if all(abs(x + 1.5 - c) > 3.5 for c in CROSSINGS):
            m.box(g, x, x + 3.0, yc - 0.06, yc + 0.06, 0.0, 0.003, "white_line", skip="b")
        x += 9.0
    for c in CROSSINGS:
        y = ROAD_Y[0] + 0.4
        while y < ROAD_Y[1] - 0.6:
            m.box(g, c - 2.0, c + 2.0, y, y + 0.5, 0.0, 0.004, "white_line", skip="b")
            y += 1.0
        s.free.append((0, c - 2.0, c + 2.0, ROAD_Y[0], ROAD_Y[1]))
        s.places[f"crossing_x{int(c)}"] = place(0, c, ROAD_Y[1] + 2.5, -math.pi / 2, "crossing")
    # parking bays in the car park: two rows facing each other across a 7 m aisle
    for row_y in (-1.0, 12.5):
        for i in range(12):
            bx = cx0 + 2.0 + i * 2.7
            m.box(g, bx - 0.05, bx + 0.05, row_y - 2.5, row_y + 2.5, 0.0, 0.003, "white_line")
    # the road is not for the robot except at the crossings; the kerbs are drops except the cuts
    s.occupied.append((0, x0, x1, ROAD_Y[0], ROAD_Y[1]))
    s.free.append((0, cx0, cx1, ROAD_Y[1], cy1))
    gaps = [(c - CUT_HALF, c + CUT_HALF, -99.0, 99.0) for c in CROSSINGS]
    for ky, a in ((ROAD_Y[0], x0), (ROAD_Y[1], px0)):
        for r in subtract((a, x1, ky - 0.1, ky + 0.1), gaps):
            s.occupied.append((0, *r))
    s.occupied.append((0, px0 - 0.1, px0 + 0.1, ROAD_Y[1], CAR_RAMP[2]))  # the car park kerb
    s.occupied.append((0, px0 - 0.1, px0 + 0.1, CAR_RAMP[3], cy1))
    s.occupied.append((0, cx0, px0, cy1 - 0.1, cy1 + 0.1))
    s.occupied.append((0, cx0 - 0.1, cx0 + 0.1, ROAD_Y[1], cy1))
    rx0, rx1, ry0, ry1 = CAR_RAMP
    s.free.append((0, rx0 - 0.2, rx1, ry0 + 0.1, ry1 - 0.1))
    s.occupied += [(0, rx0, rx1, ry0 - 0.05, ry0 + 0.1), (0, rx0, rx1, ry1 - 0.1, ry1 + 0.05)]
    s.occupied.append((0, x0, x1, Y_EXT[0], FAR_PAVE_Y[0] - 3.0))  # the far side's lawn
    s.occupied.append((0, x0, px0 - 0.1, cy1, Y_EXT[1]))

    entrance(s)
    bus_stop(s)
    across_the_road(s)
    street_furniture(s)
    outdoor_people(s)


def entrance(s: Site) -> None:
    """The main entrance: a platform at the ground floor's height before the lobby's glass
    front, two steps down along its south side, a 1:12 ramp at its east end, planters west."""
    g, M = "ground", "campus_ground"
    px0, px1, py0, py1 = 15.0, 26.0, 2.7, BY[0]
    s.solid(M, g, px0, px1, py0, py1, 0.0, Z0, "kerb", top="paving", skip="b")
    s.solid(
        M, g, 16.5, px1, py0 - 0.3, py0, 0.0, KERB + 0.15, "kerb", top="paving", skip="b"
    )  # step
    # the ramp up from the plaza east of the platform: 0.30 m over 3.6 m (1:12)
    s.ramp(M, g, px1, px1 + 3.6, 3.6, 5.4, Z0, KERB, "x")
    s.solid(M, g, px1, px1 + 3.6, 5.4, 5.5, KERB, Z0 + 0.9, "metal")  # its side wall
    s.solid(
        M, g, px0 - 1.0, 16.5, py0 - 0.3, py0 + 0.3, KERB, 0.75, "brick", top="grass"
    )  # planters
    s.solid(M, g, px0 - 1.0, px0, py0 + 0.3, py1, KERB, 0.75, "brick", top="grass")
    s.occupied.append((0, 16.5, px1, py0 - 0.32, py0 + 0.05))  # the steps
    s.occupied.append((0, px1 - 0.05, px1 + 0.1, py0, 3.6))  # the platform's open edges
    s.occupied.append((0, px1 - 0.05, px1 + 0.1, 5.4, py1))
    s.occupied.append((0, px1, px1 + 3.6, 3.5, 3.65))  # the ramp's open south side
    s.places["entrance_main"] = place(0, 20.5, 4.5, math.pi / 2, "entrance")
    s.places["entrance_ramp_foot"] = place(0, px1 + 4.4, 4.5, math.pi, "ramp")
    s.places["entrance_steps_top"] = place(0, 22.5, 3.4, -math.pi / 2, "steps (hazard)")


def bus_stop(s: Site) -> None:
    g, M = "ground", "campus_ground"
    a, b = 67.0, 73.0
    y0, y1 = -4.3, -2.6
    s.solid(M, g, a, b, y1 - 0.08, y1, KERB, KERB + 2.5, "metal")  # back panel frame (low part)
    s.glass.append(
        ("ground_glass", a + 0.1, b - 0.1, y1 - 0.06, y1 - 0.02, KERB + 0.4, KERB + 2.3, True)
    )
    for x in (a, b - 0.08):
        s.solid(M, g, x, x + 0.08, y0, y1, KERB, KERB + 2.5, "metal")
        s.glass.append(
            ("ground_glass", x + 0.02, x + 0.06, y0 + 0.4, y1 - 0.1, KERB + 0.4, KERB + 2.3, True)
        )
    s.meshes.box(g, a - 0.2, b + 0.2, y0 - 0.3, y1 + 0.1, KERB + 2.5, KERB + 2.62, "metal")
    s.meshes.box(g, a + 0.3, b - 0.3, y1 - 0.3, y1 - 0.12, KERB + 2.52, KERB + 2.54, "light_panel")
    s.furniture += [
        (0, "bench", 69.0, -2.95, KERB, math.pi / 2),
        (0, "bench", 71.2, -2.95, KERB, math.pi / 2),
    ]
    s.solid(M, g, 64.0, 64.12, -5.6, -5.48, KERB, KERB + 2.6, "metal")  # the stop's sign pole
    s.meshes.box(g, 63.7, 64.42, -5.62, -5.46, KERB + 2.0, KERB + 2.6, "blue_sign")
    s.statics.append(("bus", "bus", 70.0, -8.0, 0.0, math.pi / 2))  # facing east
    s.places["bus_stop"] = place(0, 66.0, -3.6, 0.0, "bus stop")


def across_the_road(s: Site) -> None:
    """A brick terrace across the road (seen, never reached)."""
    g = "far"
    for i, (a, b, h) in enumerate(((-40, -6, 10.5), (-4, 30, 13.8), (34, 70, 10.5))):
        y0, y1 = -32.0, -22.0
        s.meshes.box(g, a, b, y0, y1, 0.0, h, "brick", top="roof", skip="b")
        for k in range(int(h // 3.4)):
            z = 0.9 + k * 3.4
            x = a + 1.0
            while x < b - 2.0:
                s.meshes.box(g, x, x + 1.5, y1, y1 + 0.02, z, z + 1.6, "dark", skip="b")
                x += 2.6
        s.meshes.box(g, a + 2 + i, a + 4 + i, y1, y1 + 0.03, 0.0, 2.3, "wood", skip="b")  # a door


def street_furniture(s: Site) -> None:
    F = s.furniture
    # trees along the verges and on the lawns
    for x in range(-8, 92, 14):
        if all(abs(x - c) > 4 for c in CROSSINGS) and not 13 < x < 30:
            s.statics.append((f"oak_v{x}", "oak_tree", float(x), -1.8, KERB, x * 0.37))
    for i, (x, y) in enumerate(
        ((-8, 14), (-6, 26), (-9, 36), (56, 10), (63, 24), (75, 36), (86, 14), (20, 38), (40, 36))
    ):
        kind = "pine_tree" if i % 2 else "oak_tree"
        s.statics.append((f"tree{i}", kind, float(x), float(y), KERB, i * 1.1))
    for x in range(-60, 90, 16):
        s.statics.append((f"oak_far{x}", "oak_tree", float(x), -19.5, 0.0, x * 0.21))
    # lamp posts on the near pavement, the arm over the road

    def clear(x):  # not in a crossing's way
        return all(abs(x - c) > 4 for c in CROSSINGS)

    for x in filter(clear, range(-4, 92, 16)):
        s.statics.append((f"lamp{x}", "lamp_post", float(x), -5.55, KERB, -math.pi / 2))
    for x in filter(clear, range(-40, 90, 26)):
        s.statics.append((f"lamp_far{x}", "lamp_post", float(x), -14.8, KERB, math.pi / 2))
    # signs: stop at the car park's exit, the signals at the east crossing
    s.statics.append(("stop_sign_carpark", "stop_sign", -34.0, -5.5, 0.0, 0.0))
    s.statics.append(("signal_n", "stop_light", CROSSINGS[1] - 2.4, -5.4, KERB, math.pi))
    s.statics.append(("signal_s", "stop_light", CROSSINGS[1] + 2.4, -14.6, KERB, 0.0))
    # benches, bins, a hydrant, a post box, cones
    for x in (54.0, 60.0, 66.0):
        F.append((0, "bench", x, 5.0, KERB, 0.0))
    F += [
        (0, "litter_bin", 57.0, 5.0, KERB, 0.0),
        (0, "litter_bin", 30.5, 2.2, KERB, 0.0),
        (0, "litter_bin", 74.5, -3.5, KERB, 0.0),
        (0, "litter_bin", 14.6, -3.2, KERB, 0.0),
        (0, "hydrant", 34.0, -5.5, KERB, 0.0),
        (0, "mailbox", 35.0, 5.6, KERB, 0.0),  # by the wall, not at the ramp's foot
        (0, "cone", -20.0, 6.0, 0.0, 0.0),
        (0, "cone", -20.0, 7.4, 0.0, 0.0),
        (0, "cone", -20.0, 8.8, 0.0, 0.0),
    ]
    # bicycles at a rack west of the entrance (one leaning by the bus stop)
    g = "ground"
    s.meshes.box(g, 4.0, 11.0, 3.95, 4.05, KERB, KERB + 0.75, "steel")
    s.col("campus_ground", 4.0, 11.0, 3.95, 4.05, KERB, KERB + 0.75)
    for i in range(6):
        if i != 3:
            F.append((0, "bicycle", 4.6 + i * 1.1, 3.1, KERB, 0.0))
    F.append((0, "bicycle", 75.4, -2.9, KERB, math.pi / 2 + 0.2))
    s.places["bike_rack"] = place(0, 7.5, 1.0, math.pi / 2, "bike rack")
    # parked cars (and gaps) in the car park
    cars = ["hatchback", "suv", "prius", "hatchback_red", "pickup", "hatchback_blue"]
    cx0 = CARPARK[0]
    n = 0
    for row_y, yaw in ((-1.0, math.pi / 2), (12.5, -math.pi / 2)):
        for i in range(11):
            if (i * 7 + int(row_y)) % 5 in (1, 3):
                continue
            kind = cars[n % len(cars)]
            n += 1
            yaw_k = yaw + (math.pi / 2 if kind == "prius" else 0.0)
            s.statics.append((f"parked{n}", kind, cx0 + 3.35 + i * 2.7, row_y, 0.0, yaw_k))
    s.places["car_park"] = place(0, -30.0, 5.75, 0.0, "car park")
    s.places["car_park_ramp"] = place(0, -10.5, 3.25, 0.0, "ramp to the car park")
    s.places["plaza"] = place(0, 40.0, 1.5, 0.0, "plaza")
    s.places["east_lawn"] = place(0, 70.0, 12.0, 0.0, "lawn")


def outdoor_people(s: Site) -> None:
    z = KERB
    c0 = CROSSINGS[0]
    s.walkers += [
        Walker("pavement_walker", "female_walk", [(-10.0, -4.6, z), (85.0, -4.6, z)], 1.25),
        Walker(
            "crossing_walker",
            "actor_walk",
            [
                (c0, -16.6, z),
                (c0, -15.8, z),
                (c0, -14.0, 0.0),
                (c0, -6.0, 0.0),
                (c0, -4.2, z),
                (c0, 0.5, z),
                (18.0, 1.2, z),
                (c0, 0.5, z),
                (c0, -4.2, z),
                (c0, -6.0, 0.0),
                (c0, -14.0, 0.0),
                (c0, -15.8, z),
            ],
            1.3,
        ),
        Walker("plaza_kid", "kid_walk", [(3.0, 5.0, z), (36.0, -0.2, z)], 1.0),
        Walker("cane_user", "cane_walk", [(55.0, -4.95, z), (78.0, -4.95, z)], 0.6),
        Walker(
            "car_park_walker",
            "male_visitor",
            [
                (-30.0, 5.75, 0.0),
                (-14.6, 5.0, 0.0),
                (-14.0, 3.25, 0.0),
                (-12.2, 3.25, z),
                (-4.0, 3.25, z),
            ],
            1.2,
        ),
    ]
    s.parts += [
        idle("talk1", "talk", 27.0, 2.3, z, 0.3),
        idle("talk2", "talk", 27.9, 2.6, z, 0.3 + math.pi),
        idle("bus_waiting", "stand", 68.0, -4.0, z, -math.pi / 2),
    ]
    s.furniture += [
        (0, "male_sit", 54.0, 5.0, z, 0.0),
        (0, "male_phone", 12.2, 2.2, z, 2.4),
        (0, "female_visitor", 70.2, -3.2, z, -1.3),
    ]


# --- the building ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Room:
    key: str
    kind: str  # classroom, lab, staff, toilets, store, stairs, lift, plant, lobby
    x0: float
    x1: float
    side: str  # S (south of the corridor) or N
    door: tuple = ()  # (x0, x1) of its door in the corridor wall; () none
    number: int = 0  # room number on its floor (room f*100 + number)

    @property
    def y(self):
        return (BY[0], CORR[0]) if self.side == "S" else (CORR[1], BY[1])


def rooms(k: int) -> list:
    r = [
        Room("stairs", "stairs", 0.0, 4.0, "S", (1.45, 2.55)),
        Room("A", "classroom", 4.0, 12.0, "S", (4.6, 5.8), 1),
        Room("B", "classroom", 12.0, 20.0, "S", (12.6, 13.8), 2),
        Room("C", "classroom", 20.0, 28.0, "S", (26.2, 27.4), 3),
        Room("lab", "lab", 28.0, 36.0, "S", (28.6, 30.0), 4),
        Room("D", "classroom", 36.0, 44.0, "S", (36.6, 37.8), 5),
        Room("store", "store", 44.0, 48.0, "S", (44.6, 45.35)),
        Room("wc_w", "toilets", 0.0, 4.0, "N", (2.8, 3.65)),
        Room("wc_m", "toilets", 4.0, 8.0, "N", (4.35, 5.2)),
        Room("lift", "lift", 8.0, 12.0, "N", LIFT_DOOR),
        Room("E", "classroom", 12.0, 20.0, "N", (12.6, 13.8), 6),
        Room("F", "classroom", 20.0, 28.0, "N", (20.6, 21.8), 7),
        Room("G", "classroom", 28.0, 35.0, "N", (28.6, 29.8), 8),
        Room("staff", "staff", 35.0, 41.0, "N", (35.6, 36.6), 9),
        Room("H", "classroom", 41.0, 48.0, "N", (41.6, 42.8), 10),
    ]
    if k == 0:  # the lobby in place of B and C, open to the corridor
        r = [q for q in r if q.key not in ("B", "C")]
        r.insert(2, Room("lobby", "lobby", 12.0, 28.0, "S"))
    return r


FLOOR_MAT = {
    "classroom": "vinyl",
    "lab": "vinyl",
    "staff": "vinyl",
    "toilets": "tiles",
    "store": "concrete",
    "stairs": "concrete",
    "lift": "terrazzo",
    "plant": "concrete",
    "lobby": "terrazzo",
}


def building(s: Site) -> None:
    B = "building"
    # the plinth under the ground floor, with the lift's pit
    pit = (LIFT[0] + 0.075, LIFT[1] - 0.075, LIFT[2] + 0.13, LIFT[3] - 0.075)
    for r in subtract((BX[0], BX[1], BY[0], BY[1]), [pit]):  # drawn; the floor is what collides
        s.meshes.box("level0", *r, -0.2, Z0 - 0.002, "brick", skip="bt")
    s.solid(B, "level0", *pit, -0.2, Z0 - 0.6, "concrete", skip="b")
    for k in range(LEVELS + 1):
        floor_slab(s, k)
    for k in range(LEVELS):
        storey(s, k)
        stairs(s, k)
    roof(s)
    s.parts.append(elevator())


def floor_slab(s: Site, k: int) -> None:
    """Level k's floor (and the ceiling of the level below), with holes for the stairs and
    the lift (a 3 cm gap at the lift's sill)."""
    B, g = "building", f"level{k}"
    z = level_z(k)
    z0 = z - SLAB if k else z - 0.01
    lift_hole = (LIFT[0] + 0.075, LIFT[1] - 0.075, CABIN[2] - 0.02, LIFT[3] - 0.075)
    holes = [lift_hole] + ([(STAIR[0], STAIR[1], STAIR[2], LANDING_Y)] if k else [])
    rects = []
    for r in rooms(min(k, LEVELS - 1)):
        y0, y1 = r.y
        rects.append((r.x0, r.x1, y0, y1, FLOOR_MAT[r.kind]))
    rects.append((BX[0], BX[1], CORR[0], CORR[1], "terrazzo"))
    for x0, x1, y0, y1, mat in rects:
        top = "roof" if k == LEVELS else mat
        for r in subtract((x0, x1, y0, y1), holes):
            if k == 0:
                # the ground floor collides as one thick box down through the plinth. As a 1 cm
                # box lying on the plinth's own box (2 mm lower), the SAHARA chair's wheels sank
                # through it and jammed: it stood still in the lobby and before the lift with
                # its wheels commanded (Gazebo, Bullet, 5 Dec)
                s.meshes.box(g, *r, z0, z, "concrete", top=top, skip="bNSEW")
                s.col(B, *r, -0.2, z)
            else:
                s.solid(B, g, *r, z0, z, "render", top=top, bottom="ceiling", skip="NSEW")
    if k:  # the slab's edge round the outside
        s.meshes.box(g, BX[0], BX[1], BY[0], BY[1], z0, z, "render", skip="tb")
    # the stairs south of the landings are flights or voids on every level (in the way)
    s.occupied.append((k, STAIR[0], STAIR[1], STAIR[2], LANDING_Y))


def wall(s, g, x0, x1, y0, y1, z0, z1, mat="paint"):
    """A wall of the building (no top or bottom faces drawn)."""
    s.solid("building", g, x0, x1, y0, y1, z0, z1, mat, skip="tb")


def wall_with_doors(s, g, axis, at, a, b, doors, z0, z1, mat="paint", t=INT_T):
    """A wall along x (axis 'x', at y = at) or along y from a to b, with door openings
    (start, end) and a lintel above each up to the ceiling."""
    cuts = sorted(doors)
    edges = [a] + [v for d in cuts for v in d] + [b]
    for i in range(0, len(edges), 2):
        p, q = edges[i], edges[i + 1]
        if q - p > 1e-6:
            if axis == "x":
                wall(s, g, p, q, at - t / 2, at + t / 2, z0, z1, mat)
            else:
                wall(s, g, at - t / 2, at + t / 2, p, q, z0, z1, mat)
    for p, q in cuts:
        if z1 - z0 > DOOR_H:
            if axis == "x":
                wall(s, g, p, q, at - t / 2, at + t / 2, z0 + DOOR_H, z1, mat)
            else:
                wall(s, g, at - t / 2, at + t / 2, p, q, z0 + DOOR_H, z1, mat)


def facade(s, k, axis, at, a, b, outward, z0, z1, glazing=True):
    """An exterior wall whose outer face is at `at` (facing `outward`, +1 or -1), with a band
    of windows; brick outside, paint inside."""
    g = f"level{k}"
    t = EXT_T
    lo, hi = (at - t, at) if outward > 0 else (at, at + t)
    sill, head = z0 + SILL, z0 + HEAD

    def piece(p, q, za, zb):
        if axis == "x":  # wall along x at y = at
            outer_y = (hi - 0.12, hi) if outward > 0 else (lo, lo + 0.12)
            inner_y = (lo, hi - 0.12) if outward > 0 else (lo + 0.12, hi)
            s.meshes.box(g, p, q, *outer_y, za, zb, "brick", skip="b")
            s.meshes.box(g, p, q, *inner_y, za, zb, "paint", skip="tb")
            s.col("building", p, q, lo, hi, za, zb)
        else:
            outer_x = (hi - 0.12, hi) if outward > 0 else (lo, lo + 0.12)
            inner_x = (lo, hi - 0.12) if outward > 0 else (lo + 0.12, hi)
            s.meshes.box(g, *outer_x, p, q, za, zb, "brick", skip="b")
            s.meshes.box(g, *inner_x, p, q, za, zb, "paint", skip="tb")
            s.col("building", lo, hi, p, q, za, zb)

    if not glazing:
        piece(a, b, z0, z1)
        return
    piece(a, b, z0, sill)
    piece(a, b, head, z1)
    p = a
    while p < b - 1e-6:
        q = min(p + 0.5, b)
        piece(p, q, sill, head)  # a pier
        w0, w1 = q, min(q + 1.6, b - 0.5)
        if w1 - w0 > 0.5:
            m = (lo + hi) / 2
            if axis == "x":
                s.glass.append((f"glass{k}", w0, w1, m - 0.01, m + 0.01, sill, head, False))
            else:
                s.glass.append((f"glass{k}", m - 0.01, m + 0.01, w0, w1, sill, head, False))
            s.meshes.box(
                g,
                *((w0, w1, lo, hi) if axis == "x" else (lo, hi, w0, w1)),
                sill - 0.04,
                sill,
                "metal",
                skip="b",
            )
            p = w1
        else:
            if q < b:
                piece(q, b, sill, head)
            p = b


def storey(s: Site, k: int) -> None:
    g = f"level{k}"
    z0 = level_z(k)
    z1 = level_z(k + 1) - SLAB
    rs = rooms(k)
    # the façades: south (lobby glass on level 0), north, west, east (the corridor's ends)
    if k == 0:
        facade(s, k, "x", BY[0], BX[0], 12.0, -1, z0, z1)
        facade(s, k, "x", BY[0], 28.0, BX[1], -1, z0, z1)
        lobby_front(s, z0, z1)
    else:
        facade(s, k, "x", BY[0], BX[0], BX[1], -1, z0, z1)
    facade(s, k, "x", BY[1], BX[0], BX[1], 1, z0, z1)
    facade(s, k, "y", BX[0], BY[0] + EXT_T, BY[1] - EXT_T, -1, z0, z1, glazing=False)
    if k == 0:
        facade(s, k, "y", BX[1], BY[0] + EXT_T, CORR[0], 1, z0, z1)
        facade(s, k, "y", BX[1], CORR[1], BY[1] - EXT_T, 1, z0, z1)
        wall(s, g, BX[1] - EXT_T, BX[1], CORR[0], EAST_DOOR_Y[0], z0, z1, "brick")
        wall(s, g, BX[1] - EXT_T, BX[1], EAST_DOOR_Y[1], CORR[1], z0, z1, "brick")
        wall(
            s,
            g,
            BX[1] - EXT_T,
            BX[1],
            EAST_DOOR_Y[0],
            EAST_DOOR_Y[1],
            z0 + DOOR_H + 0.1,
            z1,
            "brick",
        )
        s.glass.append(
            (g + "_door", BX[1] - 0.2, BX[1] - 0.16, *EAST_DOOR_Y, z0, z0 + DOOR_H + 0.1, True)
        )
        s.meshes.box(
            g,
            BX[1] - 0.22,
            BX[1] - 0.14,
            EAST_DOOR_Y[0] + 0.85,
            EAST_DOOR_Y[0] + 0.95,
            z0 + 0.9,
            z0 + 1.2,
            "steel",
        )
        s.occupied.append((k, BX[1] - 0.3, BX[1], *EAST_DOOR_Y))
        s.places["east_glass_door"] = place(
            0, BX[1] - 2.0, sum(EAST_DOOR_Y) / 2, 0.0, "closed glass door (hazard)"
        )
    else:
        facade(s, k, "y", BX[1], BY[0] + EXT_T, BY[1] - EXT_T, 1, z0, z1)
    # corridor walls with the doors (the lobby is open to the corridor)
    south = [r for r in rs if r.side == "S"]
    north = [r for r in rs if r.side == "N"]
    for side, at in ((south, CORR[0]), (north, CORR[1])):
        for r in side:
            if r.kind == "lobby":
                continue
            wall_with_doors(
                s,
                g,
                "x",
                at,
                r.x0 + INT_T / 2,
                r.x1 - INT_T / 2,
                [r.door] if r.door else [],
                z0,
                z1,
            )
        xs = sorted({r.x0 for r in side} | {r.x1 for r in side})
        y0, y1 = side[0].y
        ya, yb = (y0 + EXT_T, y1) if side is south else (y0, y1 - EXT_T)
        for x in xs[1:-1]:
            doors = [(9.0, 10.2)] if x == 20.0 and side is south and k > 0 else []  # B to C
            wall_with_doors(s, g, "y", x, ya, yb, doors, z0, z1)
    # lift shaft and the plant room behind it
    wall(
        s, g, LIFT[0] + 0.075, LIFT[1] - 0.075, LIFT[3] - 0.075, LIFT[3] + 0.075, z0, z1, "concrete"
    )
    # the lift door's steel surround: two jambs and a head, not a plate over the doorway (the
    # lidar and the cameras saw a steel wall there with the door open)
    ya, yb = CORR[1] - 0.09, CORR[1] - 0.075
    for xa, xb, za, zb in (
        (LIFT_DOOR[0] - 0.12, LIFT_DOOR[0], z0, z0 + DOOR_H + 0.1),
        (LIFT_DOOR[1], LIFT_DOOR[1] + 0.12, z0, z0 + DOOR_H + 0.1),
        (LIFT_DOOR[0], LIFT_DOOR[1], z0 + DOOR_H, z0 + DOOR_H + 0.1),
    ):
        s.meshes.box(g, xa, xb, ya, yb, za, zb, "steel", skip="t")
    s.free.append((k, CABIN[0], CABIN[1], CABIN[2] - 0.1, CABIN[3]))
    for r in rs:
        furnish(s, k, r)
        y0, y1 = r.y
        if r.kind == "classroom":
            s.places[f"room_{(k + 1) * 100 + r.number}"] = room_place(k, r, "classroom")
        elif r.kind in ("lab", "staff"):
            s.places[f"room_{(k + 1) * 100 + r.number}"] = room_place(k, r, r.kind)
        elif r.kind == "toilets":
            s.places[f"toilets_{r.key[-1]}_{k + 1}"] = room_place(k, r, "toilets")
    s.places[f"lift_{k + 1}"] = place(
        k, sum(LIFT_DOOR) / 2, CORR[1] - 1.3, math.pi / 2, "lift door"
    )
    s.places[f"stairs_{k + 1}"] = place(
        k, 2.0, CORR[0] + 0.9, -math.pi / 2, "stairwell door (stairs: hazard)"
    )
    s.places[f"corridor_west_{k + 1}"] = place(k, 6.0, sum(CORR) / 2, 0.0, "corridor")
    s.places[f"corridor_east_{k + 1}"] = place(k, 46.0, sum(CORR) / 2, math.pi, "corridor")
    corridor(s, k)


def lobby_front(s, z0, z1):
    """Level 0's south front between x 12 and 28: glass from floor to ceiling, with the open
    automatic doors at ENTRANCE_X."""
    g = "level0"
    y = BY[0] + EXT_T / 2
    a, b = 12.0, 28.0
    for p in [a + 2.0 * i for i in range(9)]:
        if not ENTRANCE_X[0] - 0.05 < p < ENTRANCE_X[1] + 0.05:
            s.solid("building", g, p - 0.06, p + 0.06, y - 0.06, y + 0.06, z0, z1, "metal")
    s.solid("building", g, a, b, y - 0.08, y + 0.08, z0 + 2.9, z1, "metal")
    for p, q in ((a + 0.06, ENTRANCE_X[0]), (ENTRANCE_X[1], b - 0.06)):
        s.glass.append(("level0_front", p, q, y - 0.015, y + 0.015, z0, z0 + 2.9, True))
    # the automatic doors, open: two leaves slid behind the fixed glass, a header above
    s.meshes.box(
        g, ENTRANCE_X[0] - 0.2, ENTRANCE_X[1] + 0.2, y + 0.1, y + 0.3, z0 + 2.25, z0 + 2.45, "steel"
    )
    for p in (ENTRANCE_X[0] - 1.4, ENTRANCE_X[1]):
        s.glass.append(("level0_leaves", p, p + 1.4, y + 0.15, y + 0.17, z0, z0 + 2.25, False))
    # before the reception counter, whose box begins at y 10.26: far enough from it for a robot
    # that reaches 0.8 m ahead of its centre (the SAHARA chair) to stand there facing it
    s.places["lobby"] = place(0, 20.5, 9.0, math.pi / 2, "lobby")


def room_place(k, r, kind):
    y0, y1 = r.y
    x = (r.door[0] + r.door[1]) / 2 if r.door else (r.x0 + r.x1) / 2
    inward = -1.0 if r.side == "S" else 1.0
    yd = (y1 if r.side == "S" else y0) + inward * 1.6
    return place(k, x, yd, -math.pi / 2 if r.side == "S" else math.pi / 2, kind)


def place(level, x, y, yaw, kind):
    """A destination; its z is the floor's (the plaza's, the road's or the platform's on
    level 0)."""
    if level:
        z = level_z(level)
    elif BX[0] <= x <= BX[1] and BY[0] <= y <= BY[1] or 15.0 <= x <= 26.0 and 2.7 <= y <= 6.0:
        z = Z0
    elif (
        CARPARK[0] <= x <= CARPARK[1]
        and CARPARK[2] <= y <= CARPARK[3]
        or ROAD_Y[0] <= y <= ROAD_Y[1]
    ):
        z = 0.0
    else:
        z = KERB
    return {
        "level": level,
        "x": round(x, 2),
        "y": round(y, 2),
        "z": round(z, 2),
        "yaw": round(yaw, 3),
        "kind": kind,
    }


def corridor(s: Site, k: int) -> None:
    g = f"level{k}"
    z = level_z(k)
    y0, y1 = CORR
    F = s.furniture
    # glass fire doors across the corridor at x 34, held open against the walls
    s.meshes.box(g, 33.95, 34.05, y0, y1, z + 2.2, z + 2.35, "metal")
    for ya, yb in (
        (y0 + INT_T / 2, y0 + INT_T / 2 + 0.04),
        (y1 - INT_T / 2 - 0.04, y1 - INT_T / 2),
    ):
        s.glass.append((f"glass{k}_fire", 34.05, 35.45, ya, yb, z, z + 2.15, False))
        s.meshes.box(g, 34.05, 35.45, ya, yb, z + 2.15, z + 2.2, "metal")
    # signs and extinguishers on the walls; a notice board; lights
    F += [
        (k, "exit_sign", 2.0, y0 + 0.12, z + 2.2, math.pi),
        (k, "extinguisher", 16.0, y1 - 0.2, z + 1.0, 0.0),
        (k, "extinguisher", 40.0, y0 + 0.18, z + 1.0, math.pi),
        (k, "trash_bin", 23.0, y1 - 0.35, z, 0.0),
    ]
    # the notice board, on the south wall: east of the lobby on the ground floor, where that
    # wall is open to the lobby from x 12 to 28 (the board hung in the opening, in mid-air)
    bx = 30.6 if k == 0 else 15.0
    s.meshes.box(g, bx, bx + 2.2, y0 + 0.075, y0 + 0.1, z + 1.0, z + 2.0, "cork")
    for x in range(4, 48, 8):
        s.meshes.box(
            g,
            x - 0.6,
            x + 0.6,
            y0 + 1.2,
            y0 + 1.8,
            z + STOREY - SLAB - 0.02,
            z + STOREY - SLAB - 0.005,
            "light_panel",
        )
        if x % 16 == 4:
            s.lights.append((x, sum(CORR) / 2, z + 3.0, 14.0))
    # people: a walker along the corridor, two talking at its west end on even levels. The
    # actors do not step aside, so they keep to the south half of the corridor and leave the north
    # half (1.3 m) for a wheelchair: in lanes at y 16 and 17 a walker went through the SAHARA chair
    # wherever it stood, waiting for them or stopped by MANA (Gazebo, 5 Dec); talking at x 32
    # they left 0.35 m to pass between them and the walker. The loop ends east of the stairwell's
    # door, so that a chair going through it does not meet a walker turning there.
    skin = ("female_walk", "male_visitor", "actor_walk", "kid_walk", "female_walk")[k]
    s.walkers.append(
        Walker(
            f"corridor_walker_{k + 1}",
            skin,
            [(3.0, 15.5, z), (46.5, 15.5, z), (46.5, 16.25, z), (3.0, 16.25, z)],
            1.1,
            k,
        )
    )
    if k % 2 == 0:
        s.parts += [
            idle(f"talk_{k + 1}a", "talk", 0.9, 16.7, z, -1.2),
            idle(f"talk_{k + 1}b", "talk", 0.9, 17.5, z, 1.9),
        ]
    # clutter: a bag by a door, a bottle on its side, a can, a cup, paper, boxes by the store
    F += [
        (k, "backpack", 14.3, y0 + 0.45, z, 0.4 + k),
        (k, "water_bottle", 18.2 + k, 16.9, z + 0.04, 0.3 * k),
        (k, "coke_can", 25.0 - k, 15.8, z, 0.0),
        (k, "plastic_cup", 39.0, 16.3 + 0.2 * k, z, 0.0),
        (k, "cardboard_box", 45.2, y0 + 0.45, z, 0.1),
        (k, "cardboard_box", 45.9, y0 + 0.4, z, -0.2),
    ]
    for i in range(3):
        s.meshes.box(
            g,
            27.0 + i * 0.4 + k,
            27.12 + i * 0.4 + k,
            16.4 + 0.3 * i,
            16.5 + 0.3 * i,
            z,
            z + 0.05,
            "whiteboard",
            skip="b",
        )
    # the cables (plan: another route; part of the width; across with no other way)
    if k == 1:
        cable(s, k, 20.6, y0 + 0.08, 20.9, y1 - 0.08, "cable_floor2_across")
    elif k == 2:
        cable(s, k, 30.3, y1 - 0.08, 30.6, y1 - 1.5, "cable_floor3_part")
    elif k == 3:
        cable(s, k, 44.2, y0 + 0.08, 44.5, y1 - 0.08, "cable_floor4_dead_end")


def cable(s, k, xa, ya, xb, yb, name):
    """A 2 cm power cable lying on the floor in two kinked runs (visual and collision)."""
    z = level_z(k) + 0.01
    mid = ((xa + xb) / 2 + 0.25, (ya + yb) / 2)
    segs = [((xa, ya), mid), (mid, (xb, yb))]
    links = ""
    for i, ((x0, y0), (x1, y1)) in enumerate(segs):
        length = math.dist((x0, y0), (x1, y1))
        yaw = math.atan2(y1 - y0, x1 - x0)
        cyl = f"<cylinder><radius>0.01</radius><length>{length:.3f}</length></cylinder>"
        geo = f"<geometry>{cyl}</geometry>"
        links += f"""
      <link name="seg{i}">
        <pose>{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {z:.3f} 0 1.5708 {yaw:.4f}</pose>
        <collision name="c">{geo}</collision>
        <visual name="v">{geo}<material><ambient>0.03 0.03 0.03 1</ambient>
          <diffuse>0.05 0.05 0.05 1</diffuse></material></visual>
      </link>"""
    s.parts.append(f'\n    <model name="{name}"><static>true</static>{links}\n    </model>')
    s.places[name] = place(k, (xa + xb) / 2, (ya + yb) / 2, 0.0, "cable on the floor (hazard)")


def stairs(s: Site, k: int) -> None:
    """Flight A up from level k's landing (south, west half), the mid landing, flight B up
    (north, east half) to level k+1. Concrete, with handrails; the spine wall between."""
    B, g = "building", f"level{k}"
    z = level_z(k)
    xa = (STAIR[0], STAIR_SPINE[0])
    xb = (STAIR_SPINE[1], STAIR[1])
    for i in range(1, RISERS):
        ya, yb = LANDING_Y - i * TREAD, LANDING_Y - (i - 1) * TREAD
        s.solid(B, g, *xa, ya, yb, z, z + i * RISE, "concrete", skip="b")
    mid_z = z + RISERS * RISE
    run_end = LANDING_Y - (RISERS - 1) * TREAD
    s.solid(
        B,
        g,
        STAIR[0],
        STAIR[1],
        STAIR[2],
        run_end,
        mid_z - SLAB,
        mid_z,
        "concrete",
        bottom="ceiling",
    )
    for j in range(1, RISERS):
        ya, yb = run_end + (j - 1) * TREAD, run_end + j * TREAD
        s.solid(B, g, *xb, ya, yb, mid_z + j * RISE - 0.35, mid_z + j * RISE, "concrete")
    s.solid(B, g, *STAIR_SPINE, run_end, LANDING_Y, z, level_z(k + 1) - SLAB, "paint", skip="tb")
    # handrails (visual), along the outer walls, 0.9 m above the pitch line
    for x, (y_lo, y_hi), (z_lo, z_hi) in (
        (STAIR[0] + 0.06, (LANDING_Y, run_end), (z, mid_z)),
        (STAIR[1] - 0.06, (run_end, LANDING_Y), (mid_z, level_z(k + 1))),
    ):
        n = 12
        for i in range(n):
            f0, f1 = i / n, (i + 1) / n
            ya_, yb_ = y_lo + (y_hi - y_lo) * f0, y_lo + (y_hi - y_lo) * f1
            za = z_lo + (z_hi - z_lo) * (f0 + f1) / 2 + 0.9
            s.meshes.box(
                g, x - 0.03, x + 0.03, min(ya_, yb_), max(ya_, yb_), za - 0.025, za + 0.025, "steel"
            )
    s.lights.append(((STAIR[0] + STAIR[1]) / 2, 10.0, mid_z + 1.6, 9.0))
    if k:
        s.places[f"stairs_top_{k + 1}"] = place(
            k, (xb[0] + xb[1]) / 2, LANDING_Y + 0.9, -math.pi / 2, "top of a down flight (hazard)"
        )


def roof(s: Site) -> None:
    g, B = "level5", "building"
    z = level_z(LEVELS)
    # parapet
    for x0, x1, y0, y1 in (
        (BX[0], BX[1], BY[0], BY[0] + 0.25),
        (BX[0], BX[1], BY[1] - 0.25, BY[1]),
        (BX[0], BX[0] + 0.25, BY[0], BY[1]),
        (BX[1] - 0.25, BX[1], BY[0], BY[1]),
    ):
        s.solid(B, g, x0, x1, y0, y1, z, z + 1.1, "brick", top="concrete")
    # the stair tower and the lift's machine room, 3 m above the roof
    h = 3.0
    wall_with_doors(
        s, g, "y", 4.0, BY[0] + 0.25, CORR[0] + 0.075, [(12.8, 13.9)], z, z + h, "render", 0.2
    )
    wall(s, g, BX[0] + 0.25, 4.0, CORR[0], CORR[0] + 0.15, z, z + h, "render")
    wall(s, g, BX[0], BX[0] + 0.25, BY[0], CORR[0] + 0.15, z + 1.1, z + h, "render")
    wall(s, g, BX[0], 4.1, BY[0], BY[0] + 0.25, z + 1.1, z + h, "render")
    s.solid(
        B,
        g,
        BX[0],
        4.1,
        BY[0],
        CORR[0] + 0.15,
        z + h,
        z + h + 0.2,
        "render",
        top="roof",
        bottom="ceiling",
    )
    wall_with_doors(
        s,
        g,
        "x",
        LIFT[2] - 0.075,
        LIFT[0],
        LIFT[1],
        [(LIFT_DOOR[0], LIFT_DOOR[1])],
        z,
        z + h,
        "render",
        0.15,
    )
    for x in (LIFT[0], LIFT[1]):
        wall(s, g, x - 0.075, x + 0.075, LIFT[2], LIFT[3], z, z + h, "render")
    wall(s, g, LIFT[0], LIFT[1], LIFT[3] - 0.075, LIFT[3] + 0.075, z, z + h, "render")
    s.solid(
        B,
        g,
        LIFT[0] - 0.1,
        LIFT[1] + 0.1,
        LIFT[2] - 0.1,
        LIFT[3] + 0.1,
        z + h,
        z + h + 0.2,
        "render",
        top="roof",
        bottom="ceiling",
    )
    s.places["roof"] = place(LEVELS, 24.0, 21.0, 0.0, "roof")
    s.places["lift_roof"] = place(
        LEVELS, sum(LIFT_DOOR) / 2, LIFT[2] - 1.3, math.pi / 2, "lift door"
    )
    s.places["stairs_top_roof"] = place(
        LEVELS,
        (STAIR_SPINE[1] + STAIR[1]) / 2,
        LANDING_Y + 0.9,
        -math.pi / 2,
        "top of a down flight (hazard)",
    )
    s.occupied.append((LEVELS, BX[0], 4.1, BY[0], CORR[0] + 0.15))  # walls of the tower
    s.free.append((LEVELS, STAIR[0], STAIR[1], LANDING_Y, CORR[0]))
    s.occupied.append((LEVELS, STAIR[0], STAIR[1], STAIR[2], LANDING_Y))
    for x, y in ((14, 12), (30, 20), (40, 10)):  # roof plant (vents)
        s.solid(B, g, x, x + 1.6, y, y + 1.2, z, z + 1.2, "steel")


def furnish(s: Site, k: int, r: Room) -> None:
    z = level_z(k)
    y0, y1 = r.y
    yi0, yi1 = (y0 + EXT_T, y1 - INT_T / 2) if r.side == "S" else (y0 + INT_T / 2, y1 - EXT_T)
    xi0, xi1 = r.x0 + INT_T / 2, r.x1 - INT_T / 2
    F, g = s.furniture, f"level{k}"
    cx, cy = (xi0 + xi1) / 2, (yi0 + yi1) / 2
    if r.kind in ("classroom", "lab", "staff", "lobby", "toilets"):
        for lx in (cx,) if xi1 - xi0 < 7 else (cx - 2.0, cx + 2.0):
            for ly in (cy - 2.0, cy + 2.0):
                s.meshes.box(
                    g,
                    lx - 0.6,
                    lx + 0.6,
                    ly - 0.3,
                    ly + 0.3,
                    z + STOREY - SLAB - 0.02,
                    z + STOREY - SLAB - 0.005,
                    "light_panel",
                )
        s.lights.append((cx, cy, z + 3.0, 9.0))
    if r.kind == "classroom":
        # whiteboard on the west wall; the teacher's desk; 4 rows of 3 desks facing west
        s.meshes.box(g, xi0, xi0 + 0.03, cy - 1.6, cy + 1.6, z + 0.9, z + 2.1, "whiteboard")
        s.meshes.box(g, xi0, xi0 + 0.05, cy - 1.65, cy + 1.65, z + 0.86, z + 0.9, "metal")
        s.col("building", xi0, xi0 + 0.05, cy - 1.65, cy + 1.65, z + 0.86, z + 2.1, mapped=False)
        F.append((k, "teacher_desk", xi0 + 1.3, cy + 0.5, z, 0.0))
        F.append((k, "office_chair", xi0 + 0.6, cy + 0.5, z, 0.0))
        rows = [xi0 + 2.9 + 1.25 * i for i in range(4 if xi1 - xi0 > 7 else 3)]
        cols = [cy - 2.2, cy, cy + 2.2]
        n = 0
        door_x = sum(r.door) / 2
        wall_y = CORR[0] if r.side == "S" else CORR[1]
        for x in rows:
            for y in cols:
                if abs(x + 0.3 - door_x) < 1.4 and abs(y - wall_y) < 2.6:
                    continue  # keep the way in from the door clear
                F.append((k, "desk", x, y, z, 0.0))
                F.append((k, "wooden_chair", x + 0.6, y, z, math.pi))
                n += 1
                if (n + k + r.number) % 7 == 0:
                    F.append((k, "male_sit", x + 0.62, y, z, -math.pi / 2))
        F.append((k, "bookshelf", xi1 - 0.25, cy + 3.4, z, math.pi / 2))
        F.append((k, "cabinet", xi1 - 0.3, cy - 3.4, z, math.pi / 2))
        bin_y = (yi1 - 0.4) if r.side == "S" else (yi0 + 0.4)
        F.append((k, "trash_bin", r.door[1] + 0.5, bin_y, z, 0.0))
        s.meshes.box(g, xi1 - 0.03, xi1, cy - 1.0, cy + 1.0, z + 1.1, z + 1.9, "cork")
        door_leaf(s, k, r)
    elif r.kind == "lab":
        for i, x in enumerate((xi0 + 1.6, xi0 + 3.8, xi0 + 6.0)):
            for j, y in enumerate((cy - 1.8, cy + 1.2)):
                F.append((k, "table", x, y, z, math.pi / 2))
                F.append((k, "monitor", x - 0.05, y - 0.35, z + 1.03, 0.0))
                F.append((k, "monitor", x - 0.05, y + 0.35, z + 1.03, 0.0))
                F.append(
                    (k, "office_chair_grey", x - 0.85, y + (0.3 if (i + j) % 2 else -0.3), z, 0.0)
                )
        F.append(
            (k, "cabinet", xi1 - 0.3, yi0 + 1.2 if r.side == "S" else yi1 - 1.2, z, math.pi / 2)
        )
        door_leaf(s, k, r)
    elif r.kind == "staff":
        F += [
            (k, "sofa", cx, yi1 - 0.65, z, math.pi),
            (k, "sofa", xi1 - 0.6, cy - 0.5, z, math.pi / 2),
            (k, "table", cx - 0.6, cy - 0.5, z, 0.0),
            (k, "office_chair", cx - 0.6, cy - 1.4, z, math.pi / 2),
            (k, "vending", xi0 + 0.45, yi1 - 1.2, z, 0.0),
            (k, "bookshelf", xi0 + 0.25, cy - 1.0, z, -math.pi / 2),
        ]
        door_leaf(s, k, r)
    elif r.kind == "toilets":
        # three cubicles along the far wall, basins on the side wall
        wy = yi1 if r.side == "N" else yi0
        sgn = -1.0 if r.side == "N" else 1.0
        for i in range(3):
            x = xi0 + 0.15 + i * 1.05
            s.solid(
                "building",
                g,
                x,
                x + 0.04,
                min(wy, wy + sgn * 1.5),
                max(wy, wy + sgn * 1.5),
                z + 0.15,
                z + 2.0,
                "partition",
            )
            F.append(
                (
                    k,
                    "toilet",
                    x + 0.55,
                    wy + sgn * 0.45,
                    z,
                    math.pi / 2 if sgn > 0 else -math.pi / 2,
                )
            )
        s.solid(
            "building",
            g,
            xi0 + 3.3,
            xi0 + 3.34,
            min(wy, wy + sgn * 1.5),
            max(wy, wy + sgn * 1.5),
            z + 0.15,
            z + 2.0,
            "partition",
        )
        for i in range(2):
            yb = wy + sgn * (2.6 + i * 0.8)
            F.append((k, "sink", xi0 + 0.05, yb, z + 0.55, -math.pi / 2))
            s.meshes.box(g, xi0, xi0 + 0.02, yb - 0.3, yb + 0.3, z + 1.1, z + 1.8, "glass")
        F.append((k, "trash_bin", xi1 - 0.3, wy + sgn * 3.5, z, 0.0))
    elif r.kind == "store":
        for i in range(4):
            F.append(
                (
                    k,
                    "cardboard_box",
                    xi0 + 0.6 + (i % 2) * 0.6,
                    yi0 + 0.5 + (i // 2) * 0.5,
                    z,
                    0.1 * i,
                )
            )
        F.append((k, "cabinet", xi1 - 0.3, cy, z, -math.pi / 2))
    elif r.kind == "lobby":
        F += [
            (k, "info_counter", 17.9, 12.0, z, math.pi / 2),
            (k, "female_visitor", 16.0, 9.0, z, -math.pi / 2),
            (k, "sofa", 26.2, 8.6, z, math.pi / 2),
            (k, "sofa", 24.6, 7.2, z, 0.0),
            (k, "kiosk", 22.8, 7.0, z, math.pi / 2),
            (k, "vending", 27.4, 12.6, z, math.pi),
            (k, "litter_bin", 23.4, 7.0, z, 0.0),
            (k, "male_sit", 26.2, 8.9, z, math.pi / 2),
        ]
        s.walkers.append(
            Walker(
                "lobby_walker",
                "kid_walk",
                [(21.8, 7.4, z), (21.8, 16.4, z), (10.0, 16.4, z), (21.8, 16.4, z)],
                1.0,
            )
        )


def door_leaf(s, k, r):
    """The room's door, open at 90 degrees into the room against the corridor wall's side."""
    g = f"level{k}"
    z = level_z(k)
    wy = CORR[0] if r.side == "S" else CORR[1]
    sgn = -1.0 if r.side == "S" else 1.0
    w = r.door[1] - r.door[0]
    if w > 1.3:  # a double door: two leaves
        leaves = [(r.door[0] + 0.03, w / 2), (r.door[1] - 0.03, w / 2)]
    else:
        leaves = [(r.door[0] + 0.03, w)]
    for x, lw in leaves:
        ya, yb = sorted((wy + sgn * INT_T / 2, wy + sgn * (INT_T / 2 + lw)))
        s.solid("building", g, x - 0.025, x + 0.025, ya, yb, z, z + DOOR_H - 0.02, "wood")


def idle(name, clip, x, y, z, yaw):
    skin, dz = SKINS["actor_walk"]
    anim = IDLE[clip]
    return f"""
    <actor name="{name}"><skin><filename>model://actor_walk/{skin}</filename></skin>
      <animation name="{clip}"><filename>model://actor_walk/{anim}</filename>
        <interpolate_x>false</interpolate_x></animation>
      <script><loop>true</loop><auto_start>true</auto_start><trajectory id="0" type="{clip}">
        <waypoint><time>0</time><pose>{x:.2f} {y:.2f} {z + dz:.3f} 0 0 {yaw:.3f}</pose></waypoint>
        <waypoint><time>60</time><pose>{x:.2f} {y:.2f} {z + dz:.3f} 0 0 {yaw:.3f}</pose></waypoint>
      </trajectory></script></actor>"""


def actor(w: Walker) -> str:
    skin, dz = SKINS[w.skin]
    pts = "".join(
        f"\n        <waypoint><time>{t:.2f}</time>"
        f"<pose>{x:.2f} {y:.2f} {z + dz:.3f} 0 0 {yaw:.3f}</pose></waypoint>"
        for t, x, y, z, yaw in w.track()
    )
    return f"""
    <actor name="{w.name}"><skin><filename>model://{w.skin}/{skin}</filename></skin>
      <animation name="walk"><filename>model://{w.skin}/{skin}</filename>
        <interpolate_x>{str(w.skin in STRIDE_TIMED).lower()}</interpolate_x></animation>
      <script><loop>true</loop><auto_start>true</auto_start><trajectory id="0" type="walk">{pts}
      </trajectory></script></actor>"""


# --- the lift -------------------------------------------------------------------------------
def elevator() -> str:
    """The lift: gz-sim's Elevator system on a cabin (prismatic 'lift') and one sliding door
    per stop (prismatic 'door_i', in front of the corridor wall), stops at levels 0 to 5.
    Command: gz topic -t /model/elevator/cmd -m gz.msgs.Int32 -p 'data: 3'."""
    stops = LEVELS + 1
    cx, cy = (CABIN[0] + CABIN[1]) / 2, (CABIN[2] + CABIN[3]) / 2
    w, d, h = CABIN[1] - CABIN[0], CABIN[3] - CABIN[2], 2.4

    def box(name, x, y, z, sx, sy, sz, rgb, col=True):
        geo = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
        c = (
            f'<collision name="{name}_c"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>'
            f"{geo}</collision>"
            if col
            else ""
        )
        mat = f"<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material>"
        pose = f"<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>"
        return f'{c}<visual name="{name}_v">{pose}{geo}{mat}</visual>'

    steel = "0.62 0.64 0.66"
    cabin = (
        box("floor", 0, 0, -0.04, w, d, 0.08, "0.35 0.35 0.37")
        + box("back", 0, d / 2 - 0.03, h / 2, w, 0.06, h, steel)
        + box("left", -w / 2 + 0.03, 0, h / 2, 0.06, d, h, steel)
        + box("right", w / 2 - 0.03, 0, h / 2, 0.06, d, h, steel)
        + box("top", 0, 0, h, w, d, 0.06, "0.9 0.9 0.9")
        + box("rail", 0, d / 2 - 0.1, 0.95, w - 0.3, 0.04, 0.04, "0.3 0.3 0.3", col=False)
    )
    dw = LIFT_DOOR[1] - LIFT_DOOR[0]
    door_y = CORR[1] - INT_T / 2 - 0.05 - cy
    parts = [
        '<link name="structure"><inertial><mass>1000</mass>'
        "<inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia></inertial></link>",
        '<joint name="foundation" type="fixed"><parent>world</parent>'
        "<child>structure</child></joint>",
        f"""<link name="cabin"><inertial><mass>200</mass><pose>0 0 1.2 0 0 0</pose><inertia>
          <ixx>100</ixx><iyy>100</iyy><izz>100</izz></inertia></inertial>{cabin}
        <light name="cabin_light" type="point"><pose>0 0 {h - 0.2} 0 0 0</pose>
          <diffuse>0.8 0.8 0.75 1</diffuse><attenuation><range>4</range><linear>0.2</linear>
          </attenuation><cast_shadows>false</cast_shadows></light></link>""",
        f"""<joint name="lift" type="prismatic"><parent>structure</parent><child>cabin</child>
        <axis><xyz>0 0 1</xyz><limit><lower>0</lower><upper>{(stops - 1) * STOREY:.2f}</upper>
          </limit><dynamics><damping>180000</damping></dynamics></axis></joint>""",
        """<plugin filename="gz-sim-joint-position-controller-system"
          name="gz::sim::systems::JointPositionController">
        <joint_name>lift</joint_name><p_gain>4000000</p_gain><i_gain>2000</i_gain>
          <d_gain>5000</d_gain>
        <i_min>-2000</i_min><i_max>2000</i_max><cmd_min>-80000</cmd_min><cmd_max>120000</cmd_max>
          </plugin>""",
    ]
    # the landing's sill over the running clearance between the floor's edge (the shaft's hole,
    # CABIN[2] - 0.02) and the cabin's: seen only (a visual), the cabin passes it. Without it the
    # chair's all-round cameras looked down the shaft through that 2 cm slit and the SAHARA gate
    # held the chair in the doorway, "would go over an edge" (Gazebo, 9 Dec). A real lift has
    # that gap too (up to 35 mm, EN 81-70), and a real depth camera may see into it: this makes
    # the game's lift easier than a real one
    sw = LIFT[1] - LIFT[0] - 0.15
    sill = box(
        "sill",
        (LIFT[0] + LIFT[1]) / 2 - cx,
        CABIN[2] - 0.01 - cy,
        -0.005,
        sw,
        0.02,
        0.01,
        "0.5 0.5 0.52",
        col=False,
    )
    for i in range(stops):
        z = i * STOREY
        parts.append(
            f"""<link name="door_panel_{i}">
              <pose>{LIFT_DOOR[0] + dw / 2 - cx:.3f} {door_y:.3f} {z + DOOR_H / 2:.3f} 0 0 0</pose>
        <inertial><mass>20</mass><inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz></inertia>
          </inertial>{box("door", 0, 0, 0, dw, 0.04, DOOR_H - 0.02, steel)}</link>
      <joint name="door_{i}" type="prismatic"><parent>structure</parent>
        <child>door_panel_{i}</child>
        <axis><xyz>1 0 0</xyz><limit><lower>0</lower><upper>{dw:.2f}</upper></limit><dynamics>
          <damping>50</damping></dynamics></axis></joint>
      <plugin filename="gz-sim-joint-position-controller-system"
          name="gz::sim::systems::JointPositionController">
        <joint_name>door_{i}</joint_name><p_gain>60</p_gain><i_gain>0</i_gain><d_gain>0</d_gain>
          <cmd_max>200</cmd_max><cmd_min>-200</cmd_min></plugin>
      <link name="floor_{i}"><pose>0 0 {z:.3f} 0 0 0</pose>{sill}</link>
      <joint name="floor_{i}_joint" type="fixed"><parent>structure</parent><child>floor_{i}</child>
        </joint>"""
        )
    # the door stays open LIFT_OPEN_S: a lift for wheelchair users holds its door long enough
    # for one (EN 81-70 lets the dwell be set to 20 s). With 12 s the SAHARA chair, slowed by
    # MANA in the 1.4 m doorway, never got in in time and the autopilot called it again and
    # again (Gazebo, 9 Dec)
    parts.append(
        f"""<plugin filename="gz-sim-elevator-system" name="gz::sim::systems::Elevator">
        <open_door_wait_duration>{LIFT_OPEN_S:g}</open_door_wait_duration></plugin>"""
    )
    body = "\n      ".join(parts)
    return f"""
    <model name="elevator"><pose>{cx:.3f} {cy:.3f} {Z0:.3f} 0 0 0</pose>
      {body}
    </model>"""


# --- assembling -----------------------------------------------------------------------------
def build() -> Site:
    s = Site()
    outdoors(s)
    building(s)
    return s


def _rot(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def compose(a, b):
    """Pose a then b (x y z roll pitch yaw), as SDF composes a parent's and a child's pose."""
    ra, rb = _rot(*a[3:]), _rot(*b[3:])
    pos = [a[i] + sum(ra[i][j] * b[j] for j in range(3)) for i in range(3)]
    r = [[sum(ra[i][k] * rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    pitch = math.asin(max(-1.0, min(1.0, -r[2][0])))
    return [*pos, math.atan2(r[2][1], r[2][2]), pitch, math.atan2(r[1][0], r[0][0])]


def _pose(el) -> list:
    p = el.find("pose") if el is not None else None
    return [float(v) for v in p.text.split()] if p is not None and p.text else [0.0] * 6


def _visuals(models: Path, kind: str) -> list:
    """The <visual> elements of a fetched model, with the model's and the link's poses
    folded into each one and relative URIs made model://<kind>/..."""
    root = ET.fromstring((models / kind / "model.sdf").read_text(errors="replace").strip())
    model = root if root.tag == "model" else root.find(".//model")
    out = []
    if model is None:
        return out
    for link in model.iter("link"):
        base = compose(_pose(model), _pose(link))
        for vis in link.findall("visual"):
            for u in vis.iter("uri"):
                t = (u.text or "").strip()
                if t and "://" not in t:
                    u.text = f"model://{kind}/{t}"
            pose = vis.find("pose")
            if pose is None:
                pose = ET.SubElement(vis, "pose")
            pose.text = " ".join(f"{v:.5f}" for v in compose(base, _pose(vis)))
            pose.attrib.clear()
            out.append(vis)
    return out


def visual_list(models: Path | None, kind: str, cache: dict) -> list:
    """The model's visual elements (scaled by its Kind), or without the models a box of its
    size, each with its pose in the model's frame."""
    kd = KINDS[kind]
    src = "desk" if kind == "teacher_desk" else kind
    key = (src, kd.scale)
    if key in cache:
        return cache[key]
    vis = []
    if models is not None and (models / src / "model.sdf").exists():
        vis = _visuals(models, src)
    if not vis:
        bx0, bx1, by0, by1, h = kd.box
        vis = [
            ET.fromstring(
                f"<visual><pose>{(bx0 + bx1) / 2:.3f} {(by0 + by1) / 2:.3f} {h / 2:.3f} 0 0 0"
                "</pose>"
                f"<geometry><box><size>{bx1 - bx0:.3f} {by1 - by0:.3f} {h:.3f}</size></box>"
                "</geometry></visual>"
            )
        ]
    elif kd.scale != 1.0:
        for v in vis:
            for mesh in v.iter("mesh"):
                sc = mesh.find("scale")
                if sc is None:
                    sc = ET.SubElement(mesh, "scale")
                    sc.text = "1 1 1"
                sc.text = " ".join(f"{float(q) * kd.scale:.5f}" for q in sc.text.split())
            q = [float(a) for a in v.find("pose").text.split()]
            q = [q[0] * kd.scale, q[1] * kd.scale, q[2] * kd.scale, *q[3:]]
            v.find("pose").text = " ".join(f"{a:.5f}" for a in q)
    cache[key] = vis
    return vis


def placed_visuals(models, kind, cache, prefix, pose) -> str:
    """The model's visuals moved to `pose` (x y z roll pitch yaw), named prefix_v<j>."""
    out = ""
    for j, v in enumerate(visual_list(models, kind, cache)):
        v = ET.fromstring(ET.tostring(v))
        v.set("name", f"{prefix}_v{j}")
        p = v.find("pose")
        if p is None:
            p = ET.SubElement(v, "pose")
            p.text = "0 0 0 0 0 0"
        p.text = " ".join(f"{a:.4f}" for a in compose(pose, [float(q) for q in p.text.split()]))
        out += ET.tostring(v, encoding="unicode")
    return out


def box_col(kind: str, name="c", pose=(0, 0, 0, 0, 0, 0), lift: float = 0.0) -> str:
    """A box collision of the model's size at `pose` (the model's origin)."""
    bx0, bx1, by0, by1, h = KINDS[kind].box
    c = compose(list(pose), [(bx0 + bx1) / 2, (by0 + by1) / 2, (h + lift) / 2, 0, 0, 0])
    size = f"{bx1 - bx0:.3f} {by1 - by0:.3f} {h - lift:.3f}"
    return (
        f'<collision name="{name}"><pose>{" ".join(f"{a:.4f}" for a in c)}</pose>'
        f"<geometry><box><size>{size}</size></box></geometry></collision>"
    )


def furniture_sdf(s: Site, models: Path | None) -> str:
    """The placed models' visuals, copied from the fetched models, as one static link a level
    (their collisions are in campus_static): a link each, about 1400, ran the physics at a
    quarter of real time on the lab PC."""
    by_level = {}
    cache = {}
    for i, (k, kind, x, y, z, yaw) in enumerate(s.furniture):
        pose = [x, y, z, 0.0, 0.0, yaw]
        by_level.setdefault(k, []).append(placed_visuals(models, kind, cache, f"{kind}_{i}", pose))
    out = ""
    for k, items in sorted(by_level.items()):
        head = f'<model name="furniture_level{k}"><static>true</static><link name="link">'
        out += f"\n    {head}\n      " + "\n      ".join(items) + "\n    </link></model>"
    return out


def statics_sdf(s: Site, models: Path | None) -> str:
    """The big models (cars, trees, lamp posts, signs, the bus) whole, and the movers."""
    out = ""
    cache = {}
    for name, kind, x, y, z, yaw in s.statics:
        pose = f"<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>"
        if models is not None:
            out += f"\n    <include><uri>model://{kind}</uri><name>{name}</name>{pose}"
            out += "<static>true</static></include>"
        else:
            link = box_col(kind) + placed_visuals(None, kind, cache, "m", [0] * 6)
            out += f'\n    <model name="{name}"><static>true</static>{pose}'
            out += f'<link name="l">{link}</link></model>'
    inertia = "<inertial><mass>500</mass><inertia><ixx>500</ixx><iyy>500</iyy><izz>500</izz>"
    inertia += "</inertia></inertial>"
    for mv in MOVERS:
        x, y, yaw = mover_pose(mv, 0.0)
        riders = (mv.name + "_rider", mv.rider, mv.rider_offset[2])
        for name, kind, dz in ((mv.name, mv.kind, 0.0), riders):
            if not kind:
                continue
            col = "" if dz else box_col(kind, lift=0.08)
            vis = placed_visuals(models, kind, cache, "m", [0] * 6)
            pose = f"<pose>{x:.3f} {y:.3f} {mv.z + dz:.3f} 0 0 {yaw:.4f}</pose>"
            out += f'\n    <model name="{name}">{pose}'
            out += f'<link name="link"><gravity>false</gravity>{inertia}{col}{vis}</link></model>'
    return out


def mover_pose(mv: Mover, dist: float) -> tuple:
    """(x, y, yaw) of a mover `dist` metres along its line (wrapping; a closed line loops)."""
    pts = list(mv.line) + ([mv.line[0]] if mv.closed else [])
    legs = [(pts[i], pts[i + 1], math.dist(pts[i], pts[i + 1])) for i in range(len(pts) - 1)]
    d = (dist + mv.phase) % sum(seg[2] for seg in legs)
    for (x0, y0), (x1, y1), length in legs:
        if d <= length:
            f = d / length
            return (
                x0 + f * (x1 - x0),
                y0 + f * (y1 - y0),
                math.atan2(y1 - y0, x1 - x0) + mv.yaw_offset,
            )
        d -= length
    (x0, y0), (x1, y1), _ = legs[-1]
    return x1, y1, math.atan2(y1 - y0, x1 - x0) + mv.yaw_offset


# The floors, stairs and ground grip as the SAHARA chair's own stairs do (sahara_bringup
# worlds/stairs.sdf, docs/sahara-chair.md): two surfaces in contact slide at the lower of their
# coefficients, so with 2.0 here the chair's own decide (tyres 1.0, track run 1.2, track ends
# 2.0). With Gazebo's default of 1.0 its track ends slipped on the first riser of the stairwell
# and the chair did not climb (Gazebo, 5 Dec). A robot whose wheels have 1.0 or less drives as
# before.
GRIP = "<surface><friction><ode><mu>2.0</mu><mu2>2.0</mu2></ode></friction></surface>"


def mesh_sdf(s: Site) -> str:
    """Everything that does not move as ONE static link: the ground's, the building's and the
    far terrace's meshes, and every collision (as boxes: the ground, the building, the glass
    that stops the robot, each placed model's box). Static links each with many shapes made
    the physics several times slower than real time on the lab PC; one link does not, as
    shapes of one link are never tested against each other. The glass is drawn by its own
    model, transparent, with the flag the sensors' masks can leave out."""
    cols = [c for model in sorted(s.cols) for c in s.cols[model]]
    for _g, x0, x1, y0, y1, z0, z1, collides in s.glass:
        if collides:
            cols.append(
                Col(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0))
            )
    items = []
    for i, c in enumerate(cols):
        pose = " ".join(f"{v:.4f}" for v in (*c.c, *c.rpy))
        size = " ".join(f"{v:.3f}" for v in c.s)
        items.append(
            f'<collision name="c{i}"><pose>{pose}</pose>'
            f"<geometry><box><size>{size}</size></box></geometry>{GRIP}</collision>"
        )
    for i, (_k, kind, x, y, z, yaw) in enumerate(s.furniture):
        if KINDS[kind].mapped:
            items.append(box_col(kind, f"{kind}_{i}", [x, y, z, 0.0, 0.0, yaw]))
    for g in sorted(s.meshes.groups):
        uri = f"model://campus5_meshes/{g}.obj"
        items.append(
            f'<visual name="{g}"><geometry><mesh><uri>{uri}</uri></mesh></geometry></visual>'
        )
    sep = "\n      "
    out = '\n    <model name="campus_static"><static>true</static><link name="link">'
    out += sep + sep.join(items) + "\n    </link></model>"
    glass = ""
    mat = "<material><ambient>0.55 0.7 0.75 1</ambient><diffuse>0.6 0.75 0.8 1</diffuse>"
    mat += "<specular>0.9 0.9 0.9 1</specular></material>"
    for i, (_g, x0, x1, y0, y1, z0, z1, _c) in enumerate(s.glass):
        size = f"{x1 - x0:.3f} {y1 - y0:.3f} {z1 - z0:.3f}"
        geo = f"<geometry><box><size>{size}</size></box></geometry>"
        p = f"<pose>{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {(z0 + z1) / 2:.3f} 0 0 0</pose>"
        flags = (
            f"<transparency>0.65</transparency><visibility_flags>{GLASS_FLAG}</visibility_flags>"
        )
        glass += f'{sep}<visual name="g{i}">{p}{geo}{flags}{mat}</visual>'
    head = '\n    <model name="glass"><static>true</static><link name="link">'
    return out + head + glass + "\n    </link></model>"


def lights_sdf(s: Site, mode: str) -> str:
    if mode == "none":
        return ""
    out = ""
    for i, (x, y, z, rng) in enumerate(s.lights):
        if mode == "corridors" and rng < 10:
            continue
        out += (
            f'\n    <light type="point" name="ceiling_light{i}">'
            f"<pose>{x:.2f} {y:.2f} {z:.2f} 0 0 0</pose>"
            f"<diffuse>0.75 0.74 0.7 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
            f"<attenuation><range>{rng}</range><constant>0.4</constant><linear>0.06</linear><quadratic>0.01</quadratic></attenuation>"
            "<cast_shadows>false</cast_shadows></light>"
        )
    return out


# the time of day (--time-of-day): the sky, the sun (the moon at night: Gazebo draws no shadows
# here, so a directional light reaches indoors too) and which lamps are on. Day is the world as it
# was. Dusk and night light the street (street_lamps) and the corridors (lights_sdf "corridors"); at
# night the rooms and the stairwell have no lamp, and the cameras see what the chair's own lamps
# show them (urdf/sahara_extras.urdf.xacro headlights)
TIMES = {
    "day": {
        "ambient": "0.42 0.42 0.44",
        "background": "0.62 0.75 0.9",
        "sun": "1.0 0.96 0.88",
        "sun_specular": "0.25 0.25 0.25",
        "sun_direction": "-0.45 0.35 -0.82",
        "sky": True,
        "lamps": False,
    },
    "dusk": {
        "ambient": "0.15 0.13 0.14",
        "background": "0.42 0.3 0.33",
        "sun": "0.5 0.33 0.2",
        "sun_specular": "0.08 0.06 0.04",
        "sun_direction": "-0.88 0.3 -0.2",
        "sky": True,
        "lamps": True,
    },
    "night": {
        "ambient": "0.02 0.02 0.03",
        "background": "0.01 0.012 0.03",
        "sun": "0.04 0.045 0.07",
        "sun_specular": "0 0 0",
        "sun_direction": "0.3 -0.4 -0.85",
        "sky": False,
        "lamps": True,
    },
}


def street_lamps(s: Site) -> str:
    """A lamp over the road at each lamp post's arm, and over the plaza before the entrance:
    spot lights shining down, no shadows."""
    spots = []
    for name, _kind, x, y, z, _yaw in s.statics:
        if name.startswith("lamp_far"):
            spots.append((x, y + 1.0, z + 5.0))
        elif name.startswith("lamp"):
            spots.append((x, y - 1.0, z + 5.0))
    spots += [(x, 1.5, KERB + 4.0) for x in (6.0, 18.0, 30.0, 42.0, 54.0)]
    return "".join(
        f'\n    <light type="spot" name="street_lamp{i}">'
        f"<pose>{x:.2f} {y:.2f} {z:.2f} 0 0 0</pose>"
        "<diffuse>1.0 0.85 0.6 1</diffuse><specular>0.1 0.1 0.1 1</specular>"
        "<attenuation><range>18</range><constant>0.3</constant><linear>0.03</linear>"
        "<quadratic>0.004</quadratic></attenuation><direction>0 0 -1</direction>"
        "<spot><inner_angle>0.9</inner_angle><outer_angle>1.4</outer_angle><falloff>1</falloff>"
        "</spot><cast_shadows>false</cast_shadows></light>"
        for i, (x, y, z) in enumerate(spots)
    )


PHOTO_CAM = """
    <model name="photo_cam"><pose>20 -30 25 0 0.5 1.5708</pose><link name="l">
      <gravity>false</gravity>
      <sensor name="cam" type="camera"><topic>/photo</topic><update_rate>4</update_rate>
        <camera><horizontal_fov>1.3</horizontal_fov><image><width>1600</width><height>900</height>
          </image>
          <clip><near>0.1</near><far>400</far></clip></camera></sensor></link></model>"""


def to_sdf(
    s: Site,
    models: Path | None = None,
    lights: str = "none",
    photo: bool = False,
    shadows=False,
    time_of_day: str = "day",
) -> str:
    shade = str(shadows).lower()
    t = TIMES[time_of_day]
    if t["lamps"]:
        lights = "corridors" if lights == "none" else lights
        if time_of_day == "night":
            lights = "corridors"  # the rooms and the stairwell dark
    sky = "<sky></sky>" if t["sky"] else ""
    people = "".join(actor(w) for w in s.walkers) + "".join(p for p in s.parts if "<actor" in p)
    others = "".join(p for p in s.parts if "<actor" not in p)
    body = mesh_sdf(s) + statics_sdf(s, models) + furniture_sdf(s, models) + others + people
    body += lights_sdf(s, lights) + (street_lamps(s) if t["lamps"] else "")
    body += PHOTO_CAM if photo else ""
    return f"""<?xml version="1.0"?>
<!-- Made by mana_sim.campus_world. Models: Gazebo Fuel, see docs/campus5_world.md. -->
<sdf version="1.9">
  <world name="{WORLD}">
    <!-- Bullet: with DART's default (ODE) collision checking the ~2400 static boxes ran at 0.33
         of real time on the lab PC, with Bullet at 0.96 (no robot, no sensors) -->
    <physics name="2ms" type="ignored"><max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <dart><collision_detector>bullet</collision_detector></dart></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <spherical_coordinates><surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>33.6844</latitude_deg><longitude_deg>73.0479</longitude_deg>
        <elevation>540</elevation><heading_deg>0</heading_deg></spherical_coordinates>
    <scene><ambient>{t["ambient"]} 1</ambient><background>{t["background"]} 1</background>{sky}
      <shadows>{shade}</shadows><grid>false</grid></scene>
    <light type="directional" name="sun"><pose>0 0 50 0 0 0</pose>
      <cast_shadows>{shade}</cast_shadows>
      <diffuse>{t["sun"]} 1</diffuse><specular>{t["sun_specular"]} 1</specular>
        <direction>{t["sun_direction"]}</direction></light>
    <model name="ground_plane"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>600 600</size></plane>
        </geometry></collision>
      <visual name="v"><pose>0 0 -0.25 0 0 0</pose><geometry><plane><normal>0 0 1</normal>
        <size>600 600</size></plane></geometry>
        <material><ambient>0.35 0.42 0.25 1</ambient><diffuse>0.38 0.46 0.27 1</diffuse></material>
          </visual></link>
          </model>{body}
  </world>
</sdf>
"""


# --- textures -------------------------------------------------------------------------------
def png(path: Path, img) -> None:
    """Write an RGB (h, w, 3) uint8 or grey (h, w) uint8 numpy array as a PNG (stdlib zlib)."""
    import struct

    h, w = img.shape[:2]
    colour = 2 if img.ndim == 3 else 0
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    head = struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _read_rgb(path: Path):
    try:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return None if img is None else img[:, :, ::-1]
    except ImportError:
        try:
            import numpy as np
            from PIL import Image

            return np.asarray(Image.open(path).convert("RGB"))
        except ImportError:
            return None


def textures(out: Path, models: Path | None) -> set:
    """The tiling textures: the road's and the grass's photographs from the fetched Fuel
    models; paving, brick, terrazzo, vinyl, tiles, ceiling and concrete drawn here, their grain
    taken from the asphalt photograph (or from noise without it)."""
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 512
    grain = None
    if models is not None:
        asphalt = _read_rgb(models / "asphalt/materials/textures/tarmac.png")
        grass = _read_rgb(models / "grass/materials/textures/grass_dry.png")
        if asphalt is not None:
            png(out / "asphalt.png", np.ascontiguousarray(asphalt[::2, ::2]))
            grey = asphalt.mean(axis=2)
            g2 = grey[::2, ::2][:n, :n]
            grain = (g2 - g2.mean()) / (g2.std() + 1e-6)
        if grass is not None:
            gr = grass.astype(float)
            gr[..., 1] *= 1.12  # a little greener than the dry photograph
            png(out / "grass.png", np.clip(gr, 0, 255).astype(np.uint8))
    if grain is None:
        grain = rng.normal(0, 1, (n, n))
        grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1)) / 1.7
    yy, xx = np.mgrid[0:n, 0:n]

    def tint(base, amount, pattern=None):
        v = np.array(base, float)[None, None, :] * (1 + amount * grain[..., None])
        if pattern is not None:
            v *= pattern[..., None]
        return np.clip(v, 0, 255).astype(np.uint8)

    def joints(period_px, width_px, offset_rows=False):
        gx = (xx % period_px) < width_px
        gy = (yy % period_px) < width_px
        return np.where(gx | gy, 0.72, 1.0)

    if not (out / "asphalt.png").exists():
        png(out / "asphalt.png", tint((70, 70, 72), 0.25))
    if not (out / "grass.png").exists():
        png(out / "grass.png", tint((90, 120, 60), 0.3))
    png(out / "paving.png", tint((176, 172, 164), 0.08, joints(128, 3)))
    # brick: a 480 px image is 1.8 m: bricks 0.225 x 0.075 m with their mortar (60 x 20 px)
    by, bx = np.mgrid[0:480, 0:480]
    row = by // 20
    col = (bx + (row % 2) * 30) // 60 % 8
    mortar = ((bx + (row % 2) * 30) % 60 < 3) | (by % 20 < 3)
    tone = rng.uniform(0.82, 1.1, (24, 8))[row, col]
    brick = (
        np.array((150, 78, 58), float)[None, None, :]
        * (1 + 0.1 * grain[:480, :480, None])
        * tone[..., None]
    )
    brick[mortar] = (190, 185, 175)
    png(out / "brick.png", np.clip(brick, 0, 255).astype(np.uint8))
    speck = (grain > 1.6)[..., None] * np.array([-60, -60, -55]) + (grain < -1.7)[
        ..., None
    ] * np.array([30, 28, 25])
    png(out / "terrazzo.png", np.clip(tint((205, 203, 196), 0.03) + speck, 0, 255).astype(np.uint8))
    plank = rng.uniform(0.88, 1.08, 64)[(yy // 32) % 64]
    seam = np.where((yy % 32) < 1, 0.7, 1.0) * np.where(
        ((xx + (yy // 32) * 97) % 256) < 1, 0.75, 1.0
    )
    streak = 1 + 0.05 * np.sin(xx / 9.0 + grain * 0.4)
    png(out / "vinyl.png", tint((176, 140, 100), 0.03, plank * seam * streak))
    png(out / "tiles.png", tint((228, 230, 232), 0.02, joints(128, 3)))
    png(out / "ceiling.png", tint((238, 238, 236), 0.04, joints(256, 3)))
    png(out / "concrete.png", tint((160, 158, 154), 0.1))
    return {p.stem for p in out.glob("*.png")}


# --- occupancy maps and destinations ---------------------------------------------------------
RES = 0.05
LF = "\n"  # generated text files have Unix line ends on every system (the tests compare bytes)


def level_bounds(k: int) -> tuple:
    if k == 0:
        return X_EXT[0], X_EXT[1], Y_EXT[0], Y_EXT[1]
    return BX[0] - 1.0, BX[1] + 1.0, BY[0] - 1.0, BY[1] + 1.0


def occupancy(s: Site, k: int):
    """Level k's map (numpy uint8, row 0 = north): 254 free, 0 occupied, 205 unknown.
    Occupied: every collision reaching the robot's height band, every mapped model's box,
    the drops (stair voids, kerbs except the cuts, the steps) and, outdoors, the road except
    the crossings; outside the building on levels 1 to 5, unknown."""
    import numpy as np

    x0, x1, y0, y1 = level_bounds(k)
    w, h = round((x1 - x0) / RES), round((y1 - y0) / RES)
    grid = np.full((h, w), 254, np.uint8)
    if k:
        grid[:] = 205
        fill(grid, k, BX[0], BX[1], BY[0], BY[1], 254)
    zf = level_z(k) if k else 0.0
    lo, hi = zf + 0.05, zf + 1.9
    for lk, a, b, c, d in s.occupied:
        if lk == k:
            fill(grid, k, a, b, c, d, 0)
    for model, cols in s.cols.items():
        for col in cols:
            if not col.mapped:
                continue
            cz, hz = col.c[2], col.s[2] / 2
            if k == 0 and model == "campus_ground":
                continue  # the ground's own slabs: their edges are mapped as kerbs and steps
            b_lo, b_hi = (Z0 + 0.05, Z0 + 1.9) if k == 0 and model == "building" else (lo, hi)
            if cz + hz > b_lo and cz - hz < b_hi:
                fill(
                    grid,
                    k,
                    col.c[0] - col.s[0] / 2,
                    col.c[0] + col.s[0] / 2,
                    col.c[1] - col.s[1] / 2,
                    col.c[1] + col.s[1] / 2,
                    0,
                )
    for lk, a, b, c, d in s.free:
        if lk == k:
            fill(grid, k, a, b, c, d, 254)
    for col in s.cols.get("campus_ground", []):  # the ground's walls (rack, shelter, planters)
        if k == 0 and col.mapped and col.c[2] + col.s[2] / 2 > Z0 + 0.1:
            fill(
                grid,
                k,
                col.c[0] - col.s[0] / 2,
                col.c[0] + col.s[0] / 2,
                col.c[1] - col.s[1] / 2,
                col.c[1] + col.s[1] / 2,
                0,
            )
    for gl in s.glass:
        group, gx0, gx1, gy0, gy1, gz0, gz1, collides = gl
        if collides and gz1 > lo and gz0 < hi:
            fill(grid, k, gx0, gx1, gy0, gy1, 0)
    for lk, kind, x, y, _z, yaw in s.furniture:
        kd = KINDS[kind]
        if lk == k and kd.mapped:
            fill_box(grid, k, x, y, yaw, kd.box)
    for _name, kind, x, y, _z, yaw in s.statics:
        if k == 0:
            fill_box(grid, k, x, y, yaw, KINDS[kind].box)
    return grid


def fill(grid, k, a, b, c, d, v):
    x0, _x1, _y0, y1 = level_bounds(k)
    h, w = grid.shape
    i0, i1 = max(0, int((a - x0) / RES)), min(w, int(math.ceil((b - x0) / RES)))
    j0, j1 = max(0, int((y1 - d) / RES)), min(h, int(math.ceil((y1 - c) / RES)))
    if i1 > i0 and j1 > j0:
        grid[j0:j1, i0:i1] = v


def fill_box(grid, k, x, y, yaw, box):
    """A model's footprint, turned by yaw, as its bounding rectangle in the map's axes."""
    bx0, bx1, by0, by1, _h = box
    cs, sn = math.cos(yaw), math.sin(yaw)
    pts = [(x + px * cs - py * sn, y + px * sn + py * cs) for px in (bx0, bx1) for py in (by0, by1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    fill(grid, k, min(xs), max(xs), min(ys), max(ys), 0)


def level_name(k: int) -> str:
    return "roof" if k == LEVELS else f"floor {k + 1}"


def write_maps(s: Site, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k in range(LEVELS + 1):
        grid = occupancy(s, k)
        name = f"level{k}"
        png(out / f"{name}.png", grid)
        x0, _x1, y0, _y1 = level_bounds(k)
        (out / f"{name}.yaml").write_text(
            f"# {level_name(k)} of the campus5 world (mana_sim.campus_world), "
            f"floor at z = {level_z(k) if k else 0.0:.2f} m\n"
            f"image: {name}.png\nmode: trinary\nresolution: {RES}\norigin: [{x0}, {y0}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n",
            newline=LF,
        )


def write_destinations(s: Site, path: Path) -> None:
    lines = [
        "# Named places in the campus5 world (mana_sim.campus_world). x, y in the world frame",
        "# (x east, y north, m); level 0..4 = floors 1..5, 5 = the roof; z the floor's height;",
        "# yaw the way to face on arrival. Maps: level<k>.yaml beside this file.",
        "levels:",
    ]
    for k in range(LEVELS + 1):
        lines.append(f"  {k}: {{z: {level_z(k):.2f}, map: level{k}.yaml, name: {level_name(k)}}}")
    lines.append("destinations:")
    for name, p in sorted(s.places.items()):
        lines.append(
            f"  {name}: {{level: {p['level']}, x: {p['x']}, y: {p['y']}, z: {p['z']}, "
            f'yaw: {p["yaw"]}, kind: "{p["kind"]}"}}'
        )
    path.write_text("\n".join(lines) + "\n", newline=LF)


def write(
    out: Path, models: Path | None, lights="none", photo=False, shadows=False, time_of_day="day"
) -> Site:
    s = build()
    mesh_dir = out / "campus5_meshes"
    tex = set()
    try:
        tex = textures(mesh_dir / "textures", models)
    except ImportError:
        pass
    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / "campus5.mtl").write_text(mtl(tex), newline=LF)
    for g in s.meshes.groups:
        (mesh_dir / f"{g}.obj").write_text(s.meshes.obj(g), newline=LF)
    sdf = to_sdf(s, models, lights, photo, shadows, time_of_day)
    (out / f"{WORLD}.sdf").write_text(sdf, newline=LF)
    write_maps(s, out / "maps")
    write_destinations(s, out / "maps" / "destinations.yaml")
    return s


def missing_models(models: Path) -> list:
    """The keys of campus_fetch.MODELS not fetched into `models` (no SOURCES.json entry or no
    model.sdf in its folder)."""
    import json

    from mana_sim.campus_fetch import MODELS

    f = models / "SOURCES.json"
    sources = json.loads(f.read_text()) if f.exists() else {}
    return [k for k in MODELS if k not in sources or not (models / k / "model.sdf").exists()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write the 5-floor campus world.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, help="folder from mana_sim.campus_fetch")
    ap.add_argument(
        "--lights",
        choices=("rooms", "corridors", "none"),
        default="none",
        help="indoor point lights (one a room and three a corridor, or the corridors' only); "
        "with them the robot's sensors ran the lab PC at 0.42 to 0.46 of real time indoors, "
        "without at 0.74 indoors and 0.82 on the plaza (the sun and the ambient light the rooms)",
    )
    ap.add_argument("--photo", action="store_true", help="add a free camera on /photo (stills)")
    ap.add_argument(
        "--shadows",
        action="store_true",
        help="the sun casts shadows: looks better, but with the lamps on too the robot's sensors "
        "ran the lab PC at 0.14 of real time on the plaza (0.57 lamps only, 0.82 neither)",
    )
    ap.add_argument(
        "--time-of-day",
        choices=tuple(TIMES),
        default="day",
        help="day (as before), dusk or night: the sky and the sun; dusk and night light the street "
        "and the corridors, and at night the rooms and the stairwell are dark",
    )
    ap.add_argument("--maps-only", action="store_true", help="only the maps and destinations")
    a = ap.parse_args(argv)
    if a.maps_only:
        s = build()
        write_maps(s, a.out)
        write_destinations(s, a.out / "destinations.yaml")
        return 0
    if a.models is not None:
        missing = missing_models(a.models)
        if missing:
            ap.error(f"{a.models} lacks {', '.join(missing)}: run mana_sim.campus_fetch again")
    write(a.out, a.models, a.lights, a.photo, a.shadows, a.time_of_day)
    if a.models is not None:
        shutil.copy(a.models / "SOURCES.json", a.out / "SOURCES.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
