"""The city world (#377): a street, a plaza, a terrace and a two-storey building, with every
hazard MANA must handle, made from simple shapes and textures of our own. It grows the campus
(#79, mana_sim.campus), which stays as it is. Pure Python, no ROS.

    python3 -m mana_sim.city > worlds/mana_city.sdf                 # the default city
    python3 -m mana_sim.city --start before_lift > /tmp/city.sdf    # the chair elsewhere
    python3 -m mana_sim.city --walkers > /tmp/city.sdf              # with people walking
    python3 -m mana_sim.city --ready ~/.mana/city_assets > ...      # and the fetched buildings

The layout (metres; x east, y north; the road at z = 0):

    y -19 to -15  the south pavement, a curb above the road
    y -15 to -7   the road, a kerb ramp and a crossing at x -2 to 0; it ends at x 30: a barrier
                  across half of it, and beyond x 30 a pit, so road and pavements end in a drop
    y -7 to 34    the north pavement and plaza: lamp poles, a pole in the walk, bollards,
                  benches, cafe tables and chairs, a planter
    floor lane    x -31 to -11, y -1.5 to 1.5: cables, flat boxes, bags, a carton, a bottle
    terrace       x -30 to -20, y 14 to 26: a drop, a ramp up from the south, stairs on the east
    building      x 0 to 36, y 6 to 26, its floor 3 risers above the plaza: steps and a ramp at
                  the south door, stairs down at the north door; a lobby, an office behind a
                  hinged PUSH door, a dark room, a corridor shut by a glass wall and door, a hall
                  with tables and chairs behind a hinged PULL door
    east wing     x 24 to 36: a flight of 16 risers and a lift up to an upper floor (y 19 to 26,
                  over a room), railed, open at the head of the stairs and at the lift
    ready lot     x 38 to 62: empty in the default world; where the fetched house stands

Gazebo has one ambient light for the whole world, so the dark room is dark by its roof and
near-black surfaces. The lift is a platform on a vertical slide:

    gz topic -t /city/lift/cmd_pos -m gz.msgs.Double -p "data: 2.72"     # up (0: down)
"""

import argparse
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from mana_sim.campus import (
    CHAIR_Z,
    GLASS_FLAG,
    TREAD,
    WALL_H,
    WALL_T,
    Box,
    Campus,
    Ramp,
    Variation,
    Walker,
    _actor,
    _f,
)
from mana_sim.city_art import MATERIALS, box_faces, obj

ASSETS = "model://mana_city"
RISERS_UP = 16  # the building's floor to its upper floor: 2.72 m at 17 cm
SLAB = 0.15  # the upper floor's thickness
ROAD_END_X = 30.0  # the road and the south pavement end here
PIT_M = 0.8  # the pit beyond the road's end, below the road
TERRACE_STAIRS = 6  # risers from the plaza up to the terrace
KERB_RAMP_DEG = 6.0
FLIGHT_X = (32.0, 34.0)  # the building's stairs between floors
FLIGHT_TOP_Y = 19.0
LIFT_X = (27.2, 29.0)  # the lift's shaft inside
LIFT_Y = (16.4, 19.0)
LIFT_GAP = 0.02  # round the platform
# the lift's slide is driven by force: a strong pull with a ceiling, and heavy damping that holds
# its speed near 0.3 m/s; the integral takes up the weight of whatever stands on it
LIFT_P, LIFT_I, LIFT_I_MAX, LIFT_FORCE, LIFT_DAMPING = 30000, 15000, 2500, 6000, 13000
LIFT_TOPIC = "/city/lift/cmd_pos"
SIGN_SIZE = (0.5, 0.25)  # a sign's plate, width and height
SIGN_Z = 1.1  # its middle above the floor, in the camera's view from 1.5 to 3 m
DOOR_L, DOOR_T, DOOR_H = 1.34, 0.05, 2.05  # a hinged door's leaf
DOOR_PLAY = 0.03  # between the hinge and the leaf, so it turns clear of the wall
DOOR_OPEN = 1.75  # radians
DOOR_MASS, DOOR_SPRING, DOOR_DAMPING = 8.0, 2.0, 4.0  # a light door with a weak closer
# the ready buildings (tools/fetch_city_assets.py): where they stand
HOUSE_AT = (50.0, 8.0)  # the AWS small house's origin, on the ready lot
HOUSE_PREFIX = "aws_robomaker_residential_"
HOUSE_LEFT_OUT = re.compile(r"(Portrait|RoomCeiling|_Door_01)")  # and its shut front door
STAIRWELL_AT = (120.0, 0.0, 0.0)  # the Fuel stairwell, a long way east of the city: on its own
# the starts the fetched buildings add: x, y, yaw, ground. In the stairwell it is the lower
# landing (0.94 m in its mesh), facing its first flight up
HOUSE_START = ("ready_house", (56.0, -0.5, math.pi / 2))  # before the house's front door
STAIRWELL_START = ("ready_stairwell", (STAIRWELL_AT[0] - 17.3, 9.0, math.pi / 2, 0.94))
STAIRWELL_LAMPS = ((-17.3, 10.0, 4.0), (-14.0, 16.5, 6.0))  # it has no light of its own

CHAIR_LENGTH, CHAIR_WIDTH = 2.2, 0.84  # with the tracks, for a start to be clear


@dataclass(frozen=True)
class Block(Box):
    """A box drawn with one of city_art.MATERIALS."""

    material: str = "concrete"


@dataclass(frozen=True)
class Slope(Ramp):
    material: str = "concrete"


@dataclass(frozen=True)
class Round:
    """A cylinder (radius, length) or, with radii, an ellipsoid, at (x, y, z) its middle."""

    name: str
    x: float
    y: float
    z: float
    radius: float
    length: float
    colour: tuple[float, float, float]
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radii: tuple[float, float, float] | None = None
    material: str | None = None

    def half(self) -> tuple[float, float, float]:
        """Half its size along x, y and z (no yaw but for a lying cylinder along x or y)."""
        if self.radii:
            return self.radii
        roll, pitch, yaw = self.angles
        if roll:  # lying along y, then turned by yaw
            along, across = self.length / 2, self.radius
            return (
                abs(along * math.sin(yaw)) + abs(across * math.cos(yaw)),
                abs(along * math.cos(yaw)) + abs(across * math.sin(yaw)),
                self.radius,
            )
        if pitch:  # lying along x
            return self.length / 2, self.radius, self.radius
        return self.radius, self.radius, self.length / 2


@dataclass(frozen=True)
class Door:
    """A hinged door: its hinge at (x, y) on the floor z, the shut leaf along `along` (a unit
    vector). swing +1 opens turning anticlockwise seen from above, -1 clockwise; PUSH is on the
    side it opens away from, PULL on the other."""

    name: str
    x: float
    y: float
    z: float
    along: tuple[int, int]
    swing: int

    def side(self, word: str) -> tuple[float, float]:
        """The way the face with that word looks, in the world."""
        ax, ay = self.along
        opens = (-ay * self.swing, ax * self.swing)
        return (-opens[0], -opens[1]) if word == "push" else opens

    def leaf(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1 of the shut leaf."""
        ax, ay = self.along
        ends = [(self.x + ax * d, self.y + ay * d) for d in (DOOR_PLAY, DOOR_PLAY + DOOR_L)]
        xs, ys = [e[0] for e in ends], [e[1] for e in ends]
        pad_x, pad_y = abs(ay) * DOOR_T / 2, abs(ax) * DOOR_T / 2
        return min(xs) - pad_x, max(xs) + pad_x, min(ys) - pad_y, max(ys) + pad_y


@dataclass(frozen=True)
class Plate:
    """A sign standing still: its middle at (x, y, z), facing yaw."""

    name: str
    x: float
    y: float
    z: float
    yaw: float
    sign: str


@dataclass
class City(Campus):
    rounds: list[Round] = field(default_factory=list)
    doors: list[Door] = field(default_factory=list)
    plates: list[Plate] = field(default_factory=list)
    # hazard -> the starts it is met from
    hazards: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def upper(self) -> float:
        return self.floor + RISERS_UP * self.variation.riser_m

    @property
    def terrace(self) -> float:
        return self.plaza + self.variation.drop_m

    @property
    def lift(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1 of the lift's platform; its top is the building's floor when down."""
        g = LIFT_GAP
        return LIFT_X[0] + g, LIFT_X[1] - g, LIFT_Y[0] + g, LIFT_Y[1] - g

    def surfaces(self, x: float, y: float) -> list[float]:
        """The tops of everything solid at (x, y), the lift's platform down."""
        tops = [b.z1 for b in self.boxes if b.collide and b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1]
        tops += [r.top(x, y) for r in self.ramps if r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1]
        x0, x1, y0, y1 = self.lift
        if x0 <= x <= x1 and y0 <= y <= y1:
            tops.append(self.floor)
        return tops

    def ground(self, x: float, y: float, near: float | None = None) -> float | None:
        """The highest surface at (x, y); with near, the highest no more than 0.25 m above it:
        the floor under a floor above, not the upper one."""
        tops = [t for t in self.surfaces(x, y) if near is None or t <= near + 0.25]
        return max(tops) if tops else None

    def blocked(self, x: float, y: float, half: float, z: float, climb: float = 0.05) -> list[str]:
        return self.in_the_way((x - half, x + half, y - half, y + half), z, climb)

    def in_the_way(self, area, z: float, climb: float = 0.05) -> list[str]:
        """What stands over z + climb, and lower than 1.5 m above z, in area (x0, x1, y0, y1)."""
        ax0, ax1, ay0, ay1 = area
        out = [
            b.name
            for b in self.boxes
            if b.collide
            and b.z1 > z + climb
            and b.z0 < z + 1.5
            and b.x0 < ax1
            and b.x1 > ax0
            and b.y0 < ay1
            and b.y1 > ay0
        ]
        for r in self.rounds:
            hx, hy, hz = r.half()
            if (
                r.z + hz > z + climb
                and r.z - hz < z + 1.5
                and r.x - hx < ax1
                and r.x + hx > ax0
                and r.y - hy < ay1
                and r.y + hy > ay0
            ):
                out.append(r.name)
        return out


def build(v: Variation | None = None) -> City:
    v = v or Variation()
    c = City(v)
    p, f, r = c.plaza, c.floor, v.riser_m
    u, t = c.upper, c.terrace

    def block(name, x0, x1, y0, y1, z0, z1, material, collide=True):
        c.boxes.append(
            Block(name, x0, x1, y0, y1, z0, z1, (0.5, 0.5, 0.5), collide, material=material)
        )

    def slope(name, x0, x1, y0, y1, low, high, rises, material):
        c.ramps.append(
            Slope(name, x0, x1, y0, y1, low, high, rises, (0.5, 0.5, 0.5), material=material)
        )

    def pole(name, x, y, z0, height, radius, material="metal", colour=(0.4, 0.42, 0.45)):
        c.rounds.append(
            Round(name, x, y, z0 + height / 2, radius, height, colour, material=material)
        )

    def table(name, x, y, z, w=1.4, d=0.8, h=0.75):
        block(f"{name}_top", x, x + w, y, y + d, z + h - 0.04, z + h, "wood")
        for i, (lx, ly) in enumerate([(x, y), (x + w - 0.06, y), (x, y + d - 0.06),
                                      (x + w - 0.06, y + d - 0.06)]):  # fmt: skip
            block(f"{name}_leg_{i}", lx, lx + 0.06, ly, ly + 0.06, z, z + h - 0.04, "wood")

    def chair(name, x, y, z, back: str, material="wood"):
        """A chair of 45 cm with thin legs, its back on the side `back` (n, s, e or w)."""
        s, leg = 0.45, 0.04
        block(f"{name}_seat", x, x + s, y, y + s, z + 0.41, z + 0.45, material)
        for i, (lx, ly) in enumerate([(x, y), (x + s - leg, y), (x, y + s - leg),
                                      (x + s - leg, y + s - leg)]):  # fmt: skip
            block(f"{name}_leg_{i}", lx, lx + leg, ly, ly + leg, z, z + 0.41, "metal")
        side = {
            "n": (x, x + s, y + s - leg, y + s),
            "s": (x, x + s, y, y + leg),
            "e": (x + s - leg, x + s, y, y + s),
            "w": (x, x + leg, y, y + s),
        }[back]
        block(f"{name}_back", *side, z + 0.45, z + 0.9, material)

    def bench(name, x, y, z, back: str):
        """A park bench 1.6 m long along x, its back on the side `back` (n or s)."""
        block(f"{name}_seat", x, x + 1.6, y, y + 0.45, z + 0.40, z + 0.46, "wood")
        by = y + 0.39 if back == "n" else y
        block(f"{name}_back", x, x + 1.6, by, by + 0.06, z + 0.55, z + 0.92, "wood")
        for i, lx in enumerate((x + 0.08, x + 1.46)):
            block(f"{name}_leg_{i}", lx, lx + 0.06, y + 0.04, y + 0.41, z, z + 0.40, "metal")
            block(f"{name}_post_{i}", lx, lx + 0.06, by, by + 0.06, z + 0.46, z + 0.55, "metal")

    # ---- the street
    kerb_run = p / math.tan(math.radians(KERB_RAMP_DEG))
    block("road", -34, ROAD_END_X, -15, -7, -0.1, 0.0, "asphalt")
    block("pavement_south_w", -34, -2, -19, -15, -0.1, p, "paving")
    block("pavement_south_e", 0, ROAD_END_X, -19, -15, -0.1, p, "paving")
    block("pavement_south_gap", -2, 0, -19, -15 - kerb_run, -0.1, p, "paving")
    block("pavement_north_w", -34, -2, -7, -4.5, -0.1, p, "paving")
    block("pavement_north_e", 0, 38, -7, -4.5, -0.1, p, "paving")
    block("pavement_north_gap", -2, 0, -7 + kerb_run, -4.5, -0.1, p, "paving")
    block("plaza", -34, 38, -4.5, 34, -0.1, p, "paving")
    slope("kerb_ramp_north", -2, 0, -7, -7 + kerb_run, 0.0, p, "+y", "concrete")
    slope("kerb_ramp_south", -2, 0, -15 - kerb_run, -15, 0.0, p, "-y", "concrete")
    for side, y in (("north", -7 + kerb_run), ("south", -15 - kerb_run - 0.4)):
        block(f"tactile_{side}", -2, 0, y, y + 0.4, p, p + 0.003, "tactile", False)
    # the curbs' faces, paler than the road and the pavement, as a real kerbstone is
    for name, x0, x1 in (("w", -34, -2), ("e", 0, ROAD_END_X)):
        block(f"kerbstone_north_{name}", x0, x1, -7.004, -6.85, 0.0, p + 0.002, "concrete", False)
        block(f"kerbstone_south_{name}", x0, x1, -15.15, -14.996, 0.0, p + 0.002, "concrete", False)
    for i, y in enumerate((-14.4, -13.2, -12.0, -10.8, -9.6, -8.4)):
        block(f"crossing_{i}", -2, 0, y, y + 0.6, 0.0, 0.003, "paint", False)
    for i, x in enumerate(range(-32, 28, 4)):
        if not -6 < x < 2:
            block(f"lane_line_{i}", x, x + 2, -11.06, -10.94, 0.0, 0.003, "paint", False)
    # the road's end: a barrier across its south half, and the pit beyond
    block("pit", ROAD_END_X, 38, -19, -7, -PIT_M - 0.1, -PIT_M, "concrete")
    block("road_end_face", ROAD_END_X - 0.002, ROAD_END_X, -19, -7, -PIT_M, -0.1, "dark", False)
    for i, y in enumerate((-15.0, -13.0, -11.1)):
        block(f"barrier_post_{i}", 29.55, 29.65, y, y + 0.1, 0.0, 1.0, "metal")
    block("barrier_low", 29.52, 29.55, -15.0, -11.0, 0.5, 0.72, "barrier")
    block("barrier_high", 29.52, 29.55, -15.0, -11.0, 0.8, 1.0, "barrier")
    pole("road_end_sign_pole", 29.4, -6.6, p, 1.0, 0.03)
    c.plates.append(Plate("road_end_sign", 29.36, -6.6, p + 1.1, math.pi, "sign_road_end"))
    # the walls round the city
    block("edge_south", -34.3, 38.3, -19.3, -19, -PIT_M - 0.1, 1.0, "brick")
    block("edge_west", -34.3, -34, -19, 34, -0.1, p + 1.0, "brick")
    block("edge_north", -34.3, 62.3, 34, 34.3, -0.1, p + 1.0, "brick")
    block("edge_pit", 38, 38.3, -19, -7, -PIT_M - 0.1, p + 1.0, "brick")
    block("edge_east_s", 38, 38.3, -7, -3, -0.1, p + 1.0, "brick")  # the way to the ready lot
    block("edge_east_n", 38, 38.3, 2, 34, -0.1, p + 1.0, "brick")
    block("ready_lot_ground", 38, 62, -7, 34, -0.1, p, "paving")
    block("ready_lot_south", 38.3, 62.3, -7.3, -7, -PIT_M - 0.1, p + 1.0, "brick")
    block("ready_lot_east", 62, 62.3, -7, 34, -0.1, p + 1.0, "brick")

    # ---- the north pavement and plaza
    for i, x in enumerate((-26.0, -14.0, 8.0, 22.0)):
        pole(f"lamp_post_{i}", x, -6.4, p, 3.2, 0.07)
        block(f"lamp_{i}", x - 0.15, x + 0.15, -6.55, -6.25, p + 3.2, p + 3.35, "paint", False)
    pole("pole_in_walk", 10.0, -4.0, p, 2.2, 0.04)
    for i, x in enumerate((-2.5, 0.5, 15.8)):
        pole(f"bollard_{i}", x, -6.5, p, 0.9, 0.08, "concrete", (0.2, 0.2, 0.22))
    bench("bench_west", -8.8, -4.0, p, "s")
    bench("bench_east", 2.2, -4.0, p, "s")
    for i, (x, y) in enumerate([(20.4, -1.6), (23.0, 0.8)]):
        pole(f"cafe_table_{i}_leg", x, y, p, 0.72, 0.04)
        pole(f"cafe_table_{i}_top", x, y, p + 0.72, 0.03, 0.4, "wood", (0.5, 0.35, 0.2))
    chair("cafe_chair_0", 20.2, -0.9, p, "n", "metal")
    chair("cafe_chair_1", 21.0, -1.85, p, "e", "metal")
    chair("cafe_chair_2", 22.1, 0.55, p, "w", "metal")
    chair("cafe_chair_3", 19.5, -1.5, p, "w", "metal")
    block("planter", 27, 29, -0.5, 1.5, p, p + 0.6, "brick")
    block("planter_soil", 27.1, 28.9, -0.4, 1.4, p + 0.6, p + 0.61, "dark", False)

    # ---- the lane of floor hazards, driven east along y = 0
    for i, y in enumerate((-1.56, 1.5)):
        block(f"floor_lane_line_{i}", -31, -11, y, y + 0.06, p, p + 0.002, "nosing", False)
    black = (0.03, 0.03, 0.03)

    def cable(name, x, y, radius, length, yaw=0.0):
        c.rounds.append(Round(name, x, y, p + radius, radius, length, black, (math.pi / 2, 0, yaw)))

    cable("cable_1cm_across", -27.0, 0.0, 0.005, 1.6)
    cable("cable_2cm_across", -25.2, 0.0, 0.01, 1.6)
    cable("cable_2cm_slanted", -23.4, 0.0, 0.01, 1.8, 0.7)
    block("box_flat_3cm", -21.9, -21.6, -0.25, 0.15, p, p + 0.03, "cardboard")
    block("box_flat_5cm", -20.3, -20.0, -0.05, 0.35, p, p + 0.05, "cardboard")
    c.rounds.append(Round("bag_flat_4cm", -18.4, 0.0, p, 0, 0, (0.05, 0.05, 0.07),
                          radii=(0.25, 0.2, 0.045)))  # fmt: skip
    block("carton", -16.8, -16.4, 0.35, 0.8, p, p + 0.32, "cardboard")
    c.rounds.append(Round("backpack", -14.8, -0.2, p + 0.2, 0, 0, (0.1, 0.2, 0.45),
                          radii=(0.14, 0.18, 0.22), material="fabric"))  # fmt: skip
    c.rounds.append(Round("shopping_bag", -13.2, 0.4, p + 0.09, 0, 0, (0.9, 0.9, 0.92),
                          radii=(0.2, 0.15, 0.1)))  # fmt: skip
    c.rounds.append(Round("bottle", -12.0, -0.3, p + 0.035, 0.035, 0.26, (0.1, 0.5, 0.25),
                          (math.pi / 2, 0, 0.4)))  # fmt: skip

    # ---- the terrace: a drop, a ramp up from the south, stairs on its east side
    terrace_run = v.drop_m / math.tan(math.radians(v.terrace_ramp_deg))
    block("terrace", -30, -20, 14, 26, p, t, "paving")
    slope("terrace_ramp", -28, -25, 14 - terrace_run, 14, p, t, "+y", "concrete")
    block("terrace_edge_north", -30, -20, 25.8, 26, t, t + 0.004, "barrier", False)
    block("terrace_edge_west", -30, -29.8, 14, 25.8, t, t + 0.004, "barrier", False)
    rise = v.drop_m / TERRACE_STAIRS
    block("terrace_nosing_top", -20.05, -19.998, 18, 21, t - 0.03, t + 0.002, "nosing", False)
    for i in range(1, TERRACE_STAIRS):
        x1 = -20 + (TERRACE_STAIRS - i) * TREAD
        block(f"terrace_stairs_{i}", -20, x1, 18, 21, p, p + i * rise, "concrete")
        block(f"terrace_nosing_{i}", x1 - 0.05, x1 + 0.002, 18, 21,
              p + i * rise - 0.03, p + i * rise + 0.002, "nosing", False)  # fmt: skip

    # ---- the building
    block("building_floor", 0, 24, 6, 26, p, f, "tile")
    block("wing_floor_w", 24, LIFT_X[0], 6, 26, p, f, "tile")
    block("wing_floor_e", LIFT_X[1], 36, 6, 26, p, f, "tile")
    block("wing_floor_s", *LIFT_X, 6, LIFT_Y[0], p, f, "tile")
    block("wing_floor_n", *LIFT_X, LIFT_Y[1], 26, p, f, "tile")
    block("office_carpet", 18.1, 23.9, 6.1, 13.9, f, f + 0.003, "carpet", False)
    # the south door, x 8 to 16: steps at x 8 to 12, a ramp at x 12 to 16
    block("steps_up_1", 8, 12, 6 - 2 * TREAD, 6, p, p + r, "concrete")
    block("steps_up_2", 8, 12, 6 - TREAD, 6, p, p + 2 * r, "concrete")
    run = (f - p) / math.tan(math.radians(v.entrance_ramp_deg))
    slope("entrance_ramp", 12, 16, 6 - run, 6, p, f, "+y", "concrete")
    for i, (y, z) in enumerate([(6 - 2 * TREAD, p + r), (6 - TREAD, p + 2 * r), (6.0, f)]):
        block(f"steps_nosing_{i}", 8, 12, y - 0.002, y + 0.05, z - 0.03, z + 0.002, "nosing", False)
    # the north door, x 16 to 20: stairs down to the plaza
    block("stairs_down_1", 16, 20, 26, 26 + TREAD, p, p + 2 * r, "concrete")
    block("stairs_down_2", 16, 20, 26 + TREAD, 26 + 2 * TREAD, p, p + r, "concrete")
    for i, (y, z) in enumerate([(26.0, f), (26 + TREAD, p + 2 * r), (26 + 2 * TREAD, p + r)]):
        block(f"down_nosing_{i}", 16, 20, y - 0.05, y + 0.002, z - 0.03, z + 0.002, "nosing", False)

    def wall(name, x0, x1, y0, y1, gaps=(), z0=f, z1=f + WALL_H, material="plaster"):
        """A wall along x (y0 == y1) or along y (x0 == x1), with doorways (from, to)."""
        along_x = y0 == y1
        lo, hi = (x0, x1) if along_x else (y0, y1)
        cuts = [lo, *[e for g in sorted(gaps) for e in g], hi]
        for i in range(0, len(cuts), 2):
            a, b = cuts[i], cuts[i + 1]
            if b - a < 1e-6:
                continue
            if along_x:
                area = (a, b, y0 - WALL_T / 2, y0 + WALL_T / 2)
            else:
                area = (x0 - WALL_T / 2, x0 + WALL_T / 2, a, b)
            block(f"{name}_{i // 2}", *area, z0, z1, material)

    wall("wall_south", 0, 24, 6, 6, gaps=[(8, 16)], material="brick")
    wall("wall_north", 0, 24, 26, 26, gaps=[(16, 20)], material="brick")
    wall("wall_west", 0, 0, 6, 26, material="brick")
    wall("wall_east", 24, 24, 6, 26, gaps=[(14.5, 16.5), (21, 23)])
    wall("wall_dark_room", 6, 6, 6, 14, gaps=[(9, 10.2)])
    wall("wall_dark_corridor", 0, 6, 14, 14)
    wall("wall_office", 18, 18, 6, 14, gaps=[(8.8, 10.2)])
    wall("wall_office_corridor", 18, 24, 14, 14)
    wall("wall_hall", 0, 24, 17, 17, gaps=[(2, 3.4), (10, 14)])
    # the hinged doors: into the office (PUSH from the lobby), and out of the hall (PULL from the
    # corridor)
    c.doors.append(Door("door_office", 18.0, 10.2, f, (0, -1), 1))
    c.doors.append(Door("door_hall", 2.0, 17.0, f, (1, 0), -1))
    # over each door, wall up to the others' height
    block("lintel_office", 17.9, 18.1, 8.8, 10.2, f + DOOR_H + 0.07, f + WALL_H, "plaster")
    block("lintel_hall", 2, 3.4, 16.9, 17.1, f + DOOR_H + 0.07, f + WALL_H, "plaster")
    # a glass wall and a shut glass door across the corridor's east end, as the campus's
    glass_c = (0.75, 0.88, 0.92)
    for name, y0, y1, h in (("glass_wall_s", 14.1, 15.0, WALL_H), ("glass_door", 15.0, 16.0, 2.1),
                            ("glass_wall_n", 16.0, 16.9, WALL_H)):  # fmt: skip
        c.boxes.append(Block(name, 21.0, 21.02, y0, y1, f, f + h, glass_c, glass=True))
    for i, y in enumerate((14.1, 14.97, 15.97, 16.84)):  # the frames, which the lidar does see
        block(f"glass_frame_{i}", 20.98, 21.04, y, y + 0.06, f, f + WALL_H, "metal")
    block("glass_door_rail", 20.98, 21.04, 15.03, 15.97, f + 2.04, f + 2.1, "metal")
    block("glass_door_bar", 20.95, 20.98, 15.1, 15.9, f + 0.98, f + 1.03, "metal", False)

    # the dark room: a roof, and near-black linings, as Gazebo has one ambient light for all
    block("dark_room_roof", -0.1, 6.1, 5.9, 14.1, f + WALL_H, f + WALL_H + 0.1, "concrete")
    c.roofed.append("dark_room")
    block("dark_floor", 0.1, 5.9, 6.1, 13.9, f, f + 0.003, "dark", False)
    block("dark_ceiling", 0.1, 5.9, 6.1, 13.9, f + WALL_H - 0.005, f + WALL_H, "dark", False)
    for name, area in {
        "dark_lining_w": (0.1, 0.105, 6.1, 13.9),
        "dark_lining_s": (0.1, 5.9, 6.1, 6.105),
        "dark_lining_n": (0.1, 5.9, 13.895, 13.9),
        "dark_lining_e_s": (5.895, 5.9, 6.1, 9.0),
        "dark_lining_e_n": (5.895, 5.9, 10.2, 13.9),
    }.items():
        block(name, *area, f, f + WALL_H - 0.005, "dark", False)
    table("table_dark", 0.4, 9.0, f, 0.8, 1.4)
    chair("chair_dark", 1.4, 11.0, f, "n")
    # furniture: the lobby, the office, the hall
    bench("bench_lobby", 6.3, 12.8, f, "n")
    table("desk_office", 21.6, 6.5, f)
    chair("chair_office", 22.0, 7.5, f, "n")
    block("cabinet_office", 23.3, 23.9, 11.5, 13.0, f, f + 1.6, "wood")
    for i, (x, y) in enumerate([(5.5, 20), (8.5, 20), (5.5, 23.2), (8.5, 23.2), (12, 21.8)]):
        table(f"table_hall_{i}", x, y, f, 1.5, 0.8)
        chair(f"chair_hall_{i}_a", x + 0.5, y - 0.65, f, "s")
        chair(f"chair_hall_{i}_b", x + 0.7, y + 1.0, f, "n")

    # ---- the east wing: stairs between floors, a lift, an upper floor over a room
    under = u - SLAB  # the room's ceiling
    wall("wing_south", 24, 36, 6, 6, material="brick")
    wall("wing_east", 36, 36, 6, 19, material="brick")
    wall("under_east", 36, 36, 19, 26, z1=under, material="brick")
    wall("under_north", 24, 36, 26, 26, z1=under, material="brick")
    block("under_west_top", 23.9, 24.1, 19, 26, f + WALL_H, under, "plaster")
    for name, x0, x1 in (("w", 24.1, 24.4), ("m", 26.4, 27.0), ("lift", *LIFT_X),
                         ("e", 29.2, 35.9)):  # fmt: skip
        block(f"under_south_{name}", x0, x1, 19.0, 19.15, f, under, "plaster")
    block("under_south_c", 27.0, 27.2, 19.0, 19.15, f, under, "plaster")
    block("under_south_d", 29.0, 29.2, 19.0, 19.15, f, under, "plaster")
    block("upper_floor", 24, 36, 19, 26, under, u, "tile")
    c.roofed.append("under_room")
    table("table_under", 33.0, 22.0, f)
    chair("chair_under", 33.4, 22.9, f, "n")
    # its railings: open only at the lift and at the head of the stairs
    for name, area in {
        "upper_wall_w": (24, 24.15, 19.15, 26),
        "upper_wall_e": (35.85, 36, 19.15, 26),
        "upper_wall_n": (24.15, 35.85, 25.85, 26),
        "upper_wall_s_0": (24, 27.0, 19.0, 19.15),
        "upper_wall_s_1": (29.2, 31.8, 19.0, 19.15),
        "upper_wall_s_2": (34.2, 36, 19.0, 19.15),
    }.items():
        block(name, *area, u, u + 1.1, "plaster")
    # the flight: each step a box to the head of the flight, the upper floor its last riser
    foot = FLIGHT_TOP_Y - (RISERS_UP - 1) * TREAD
    for i in range(1, RISERS_UP):
        y0 = foot + (i - 1) * TREAD
        block(f"flight_{i}", *FLIGHT_X, y0, FLIGHT_TOP_Y, f, f + i * r, "concrete")
    for i in range(1, RISERS_UP + 1):
        y, z = foot + (i - 1) * TREAD, f + i * r
        block(f"flight_nosing_{i}", *FLIGHT_X, y - 0.002, y + 0.05, z - 0.03, z + 0.002,
              "nosing", False)  # fmt: skip
    block("flight_wall_w", 31.8, 32.0, foot, 19.0, f, u + 1.0, "plaster")
    block("flight_wall_e", 34.0, 34.2, foot, 19.0, f, u + 1.0, "plaster")
    # the lift's shaft: walls at its sides, open to the south at the bottom and to the north at
    # the top
    x0, x1 = LIFT_X
    block("lift_wall_w", x0 - WALL_T, x0, LIFT_Y[0], 19.0, f, u + 1.2, "metal")
    block("lift_wall_e", x1, x1 + WALL_T, LIFT_Y[0], 19.0, f, u + 1.2, "metal")
    block("lift_front", x0 - WALL_T, x1 + WALL_T, LIFT_Y[0] - WALL_T, LIFT_Y[0],
          f + 2.2, u + 1.2, "metal")  # fmt: skip

    # ---- where a run can start: x, y, yaw, and the level it stands on
    e, n, w, s = 0.0, math.pi / 2, math.pi, -math.pi / 2
    terrace_foot = 14 - terrace_run
    starts = {
        "plaza": (-2.0, 2.5, n, p),
        "street": (-8.0, -11.0, n, 0.0),  # facing the curb, 4 m off
        "before_kerb_ramp": (-1.0, -11.0, n, 0.0),
        "road_end": (25.5, -13.0, e, 0.0),  # facing the barrier
        "pavement_end": (26.0, -17.0, e, p),  # facing the drop where the pavement ends
        "poles": (6.5, -4.0, e, p),
        "bench": (-8.0, -1.4, s, p),
        "cafe_chairs": (16.8, -1.4, e, p),
        "floor_lane": (-30.5, 0.0, e, p),
        "floor_lane_bags": (-19.4, 0.0, e, p),
        "before_terrace_ramp": (-26.5, max(terrace_foot - 2.9, -3.0), n, p),
        "terrace": (-25.0, 22.5, n, t),  # facing the drop
        "terrace_stairs_down": (-23.0, 19.5, e, t),
        "before_terrace_stairs": (-15.2, 19.5, w, p),
        "before_steps": (10.0, 2.0, n, p),
        "before_entrance_ramp": (14.0, max(6 - run - 2.9, -3.0), n, p),
        "lobby": (12.0, 9.5, n, f),
        "push_door": (15.7, 9.5, e, f),  # the office's door, from the lobby
        "office_pull_side": (20.7, 9.5, w, f),  # the same door, from the office
        "pull_door": (2.7, 15.3, n, f),  # the hall's door, from the corridor
        "hall_push_side": (2.7, 19.4, s, f),
        "corridor": (6.0, 15.5, e, f),
        "outside_dark_room": (8.5, 9.6, w, f),
        "dark_room": (3.6, 9.6, w, f),
        "before_glass_door": (17.0, 15.5, e, f),
        "behind_glass_door": (23.0, 15.5, w, f),
        "hall": (18.0, 21.0, n, f),  # facing the stairs down at the north door
        "behind_building": (18.0, 30.0, s, p),  # facing the stairs up from the north
        "under_room": (30.0, 22.8, w, f),
        "before_floor_stairs": (33.0, 11.8, n, f),  # the building's flight up
        "floor_stairs_top": (33.0, 22.4, s, u),  # and down
        "before_lift": (28.1, 14.0, n, f),
        "in_lift": (28.1, 17.7, n, f),
        "upper_floor": (28.1, 22.4, s, u),  # facing the lift's shaft: a drop when it is down
        "ready_lot": (41.0, -1.0, e, p),
    }
    for name, (x, y, yaw, level) in starts.items():
        c.starts[name] = (
            round(x, 3),
            round(y, 3),
            round(yaw, 4),
            round(c.ground(x, y, level), 3),
        )
    c.hazards = {
        "stairs_up": ("before_steps", "before_floor_stairs", "before_terrace_stairs"),
        "stairs_down": ("hall", "floor_stairs_top", "terrace_stairs_down"),
        "curb": ("street",),
        "kerb_ramp": ("before_kerb_ramp",),
        "ramp": ("before_entrance_ramp", "before_terrace_ramp"),
        "road_end": ("road_end",),
        "drop": ("terrace", "pavement_end", "upper_floor"),
        "pole": ("poles",),
        "bench": ("bench",),
        "chairs": ("cafe_chairs", "hall"),
        "floor_hazards": ("floor_lane", "floor_lane_bags"),
        "glass": ("before_glass_door", "behind_glass_door"),
        "push_door": ("push_door", "hall_push_side"),
        "pull_door": ("pull_door", "office_pull_side"),
        "dark_room": ("outside_dark_room", "dark_room"),
        "lift": ("before_lift", "in_lift"),
    }
    c.walkers = [
        Walker("walker_pavement", ((-24.0, -5.2), (-4.0, -5.2)), 1.2),
        Walker("walker_corridor", ((7.0, 15.8), (19.0, 15.8)), 1.0),
        Walker("walker_hall", ((9.0, 25.2), (15.0, 25.2)), 0.8),
    ]
    c.zones = {
        "indoors": (0, 36, 6, 26),  # GPS lost (#15)
        "dark_room": (0, 6, 6, 14),  # darkness
        "weak_wifi": (0, 24, 17, 26),  # the hall: Wi-Fi fades
    }
    return c


def meshes(c: City) -> dict[str, str]:
    """The OBJ mesh of each material: every box and ramp drawn with it (glass is drawn apart)."""
    faces: dict[str, list] = {}
    for b in c.boxes:
        if b.glass:
            continue
        pose = ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, (b.z0 + b.z1) / 2, 0, 0, 0)
        size = (b.x1 - b.x0, b.y1 - b.y0, b.z1 - b.z0)
        faces.setdefault(b.material, []).extend(box_faces(pose, size, MATERIALS[b.material].tile_m))
    for r in c.ramps:
        pose, size = r.pose()
        faces.setdefault(r.material, []).extend(box_faces(pose, size, MATERIALS[r.material].tile_m))
    return {name: obj(faces[name]) for name in sorted(faces)}


# ---- SDF


def _nums(values) -> str:
    return " ".join(_f(round(x, 4)) for x in values)


def _textured(name: str) -> str:
    m = MATERIALS.get(name)
    rough, metal = (m.roughness, m.metalness) if m else (0.6, 0.0)  # a sign
    normal = (
        f"<normal_map>{ASSETS}/materials/textures/{name}_normal.png</normal_map>"
        if m and m.bumps
        else ""
    )
    return (
        "<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>"
        "<specular>0.2 0.2 0.2 1</specular><pbr><metal>"
        f"<albedo_map>{ASSETS}/materials/textures/{name}.png</albedo_map>{normal}"
        f"<roughness>{rough:g}</roughness><metalness>{metal:g}</metalness>"
        "</metal></pbr></material>"
    )


def _plain(rgb) -> str:
    return (
        f"<material><ambient>{_nums(x * 0.8 for x in rgb)} 1</ambient>"
        f"<diffuse>{_nums(rgb)} 1</diffuse><specular>0.1 0.1 0.1 1</specular></material>"
    )


def _box(size) -> str:
    return f"<geometry><box><size>{_nums(size)}</size></box></geometry>"


def _mesh(name: str) -> str:
    return f"<geometry><mesh><uri>{ASSETS}/meshes/{name}.obj</uri></mesh></geometry>"


def _collision(name: str, pose, geometry: str) -> str:
    return f'        <collision name="{name}"><pose>{_nums(pose)}</pose>{geometry}</collision>'


def _visual(name: str, pose, geometry: str, material: str, extra: str = "") -> str:
    return (
        f'        <visual name="{name}"><pose>{_nums(pose)}</pose>{geometry}{material}{extra}'
        "</visual>"
    )


def _static_shapes(c: City) -> list[str]:
    out = []
    for b in c.boxes:
        pose = ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, (b.z0 + b.z1) / 2, 0, 0, 0)
        size = (b.x1 - b.x0, b.y1 - b.y0, b.z1 - b.z0)
        if b.collide:
            out.append(_collision(b.name, pose, _box(size)))
        if b.glass:
            seen = (
                f"<transparency>0.6</transparency><visibility_flags>{GLASS_FLAG}</visibility_flags>"
            )
            out.append(_visual(b.name, pose, _box(size), _plain(b.colour), seen))
    for r in c.ramps:
        pose, size = r.pose()
        out.append(_collision(r.name, pose, _box(size)))
    for r in c.rounds:
        pose = (r.x, r.y, r.z, *r.angles)
        if r.radii:
            geo = f"<geometry><ellipsoid><radii>{_nums(r.radii)}</radii></ellipsoid></geometry>"
        else:
            geo = (
                f"<geometry><cylinder><radius>{_f(r.radius)}</radius>"
                f"<length>{_f(r.length)}</length></cylinder></geometry>"
            )
        material = _textured(r.material) if r.material else _plain(r.colour)
        out.append(_collision(r.name, pose, geo))
        out.append(_visual(r.name, pose, geo, material))
    for name in meshes(c):
        out.append(_visual(f"mesh_{name}", (0, 0, 0, 0, 0, 0), _mesh(name), _textured(name)))
    for s in c.plates:
        out.append(_visual(s.name, (s.x, s.y, s.z, 0, 0, s.yaw), _mesh("sign"), _textured(s.sign)))
    return out


def _inertial(mass: float, centre, size) -> str:
    x, y, z = size
    ixx, iyy, izz = (mass / 12 * (a * a + b * b) for a, b in ((y, z), (x, z), (x, y)))
    return (
        f"<inertial><pose>{_nums(centre)} 0 0 0</pose><mass>{_f(mass)}</mass><inertia>"
        f"<ixx>{_f(ixx)}</ixx><iyy>{_f(iyy)}</iyy><izz>{_f(izz)}</izz>"
        "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
    )


def _door(d: Door) -> str:
    yaw = math.atan2(d.along[1], d.along[0])
    centre = (DOOR_PLAY + DOOR_L / 2, 0, 0.02 + DOOR_H / 2)
    size = (DOOR_L, DOOR_T, DOOR_H)
    parts = [
        _inertial(DOOR_MASS, centre, size),
        _collision("leaf", (*centre, 0, 0, 0), _box(size)),
        _visual("leaf", (*centre, 0, 0, 0), _box(size), _textured("wood")),
    ]
    # in the leaf's frame it runs along +x, and it opens towards swing * +y
    for word, face in (("push", -d.swing), ("pull", d.swing)):
        y = face * (DOOR_T / 2 + 0.004)
        at = (DOOR_PLAY + DOOR_L * 0.55, y, SIGN_Z, 0, 0, face * math.pi / 2)
        parts.append(_visual(f"sign_{word}", at, _mesh("sign"), _textured(f"sign_{word}")))
        x = DOOR_PLAY + DOOR_L - 0.12
        if word == "pull":  # a bar to take hold of; a flat plate to push on
            bar = (x, face * (DOOR_T / 2 + 0.05), 0.95, 0, 0, 0)
            parts.append(_visual("handle", bar, _box((0.04, 0.03, 0.35)), _textured("metal")))
        else:
            plate = (x, face * (DOOR_T / 2 + 0.003), 0.95, 0, 0, 0)
            parts.append(_visual("push_plate", plate, _box((0.1, 0.004, 0.3)), _textured("metal")))
    low, high = sorted((0.0, d.swing * DOOR_OPEN))
    body = "\n".join(p if p.startswith(" ") else f"        {p}" for p in parts)
    return f"""    <model name="{d.name}">
      <pose>{_nums((d.x, d.y, d.z, 0, 0, yaw))}</pose>
      <link name="leaf">
{body}
      </link>
      <joint name="hinge" type="revolute">
        <parent>world</parent><child>leaf</child>
        <axis><xyz>0 0 1</xyz>
          <limit><lower>{_f(low)}</lower><upper>{_f(high)}</upper></limit>
          <dynamics><damping>{_f(DOOR_DAMPING)}</damping><spring_reference>0</spring_reference>
            <spring_stiffness>{_f(DOOR_SPRING)}</spring_stiffness></dynamics>
        </axis>
      </joint>
    </model>
"""


def _lift(c: City) -> str:
    x0, x1, y0, y1 = c.lift
    size = (x1 - x0, y1 - y0, 0.1)
    centre = ((x0 + x1) / 2, (y0 + y1) / 2, c.floor - 0.05)
    zero = (0, 0, 0, 0, 0, 0)
    strips = "\n".join(
        _visual(
            f"edge_{n}",
            (0, s * (size[1] / 2 - 0.05), 0.052, 0, 0, 0),
            _box((size[0], 0.1, 0.003)),
            _textured("nosing"),
        )  # fmt: skip
        for n, s in (("s", -1), ("n", 1))
    )
    travel = c.upper - c.floor
    return f"""    <model name="city_lift">
      <pose>{_nums((*centre, 0, 0, 0))}</pose>
      <link name="platform">
        {_inertial(40.0, (0, 0, 0), size)}
{_collision("platform", zero, _box(size))}
{_visual("platform", zero, _box(size), _textured("metal"))}
{strips}
      </link>
      <joint name="lift" type="prismatic">
        <parent>world</parent><child>platform</child>
        <axis><xyz>0 0 1</xyz>
          <limit><lower>0</lower><upper>{_f(round(travel, 3))}</upper></limit>
          <dynamics><damping>{LIFT_DAMPING}</damping></dynamics></axis>
      </joint>
      <plugin filename="gz-sim-joint-position-controller-system"
              name="gz::sim::systems::JointPositionController">
        <joint_name>lift</joint_name>
        <topic>{LIFT_TOPIC}</topic>
        <p_gain>{LIFT_P}</p_gain><i_gain>{LIFT_I}</i_gain><d_gain>0</d_gain>
        <i_max>{LIFT_I_MAX}</i_max><i_min>-{LIFT_I_MAX}</i_min>
        <cmd_max>{LIFT_FORCE}</cmd_max><cmd_min>-{LIFT_FORCE}</cmd_min>
        <initial_position>0</initial_position>
      </plugin>
    </model>
"""


# ---- the ready buildings, fetched by tools/fetch_city_assets.py and never kept here


def default_assets() -> Path:
    import os

    return Path(os.environ.get("MANA_CITY_ASSETS") or Path.home() / ".mana" / "city_assets")


def _include(uri: str, name: str, pose) -> str:
    return (
        f"    <include><uri>{uri}</uri><name>{name}</name>"
        f"<pose>{_nums(pose)}</pose><static>true</static></include>\n"
    )


def house_includes(world_text: str, z: float) -> str:
    """The AWS small house on the ready lot: each model its own world places, moved there."""
    out = []
    for i, m in enumerate(ET.fromstring(world_text).findall("./world/model")):
        uri = (m.findtext("include/uri") or "").strip()
        match = re.fullmatch(r"model://(" + HOUSE_PREFIX + r"\w+)", uri)
        if not match or HOUSE_LEFT_OUT.search(uri):
            continue
        x, y, dz, *angles = (float(n) for n in m.findtext("pose", "0 0 0 0 0 0").split())
        short = match.group(1)[len(HOUSE_PREFIX) :]
        out.append(
            _include(uri, f"house_{short}_{i}", (x + HOUSE_AT[0], y + HOUSE_AT[1], dz + z, *angles))
        )
    return "".join(out)


def _lamp(name: str, x: float, y: float, z: float) -> str:
    return (
        f'    <light type="point" name="{name}"><cast_shadows>false</cast_shadows>'
        f"<pose>{_nums((x, y, z, 0, 0, 0))}</pose><diffuse>0.8 0.8 0.75 1</diffuse>"
        "<attenuation><range>14</range><constant>0.4</constant><linear>0.08</linear>"
        "<quadratic>0.02</quadratic></attenuation></light>\n"
    )


def ready(c: City, assets: Path) -> tuple[str, list[str], list[str]]:
    """(SDF to add for the ready buildings found under assets, folders for Gazebo's resource
    path, what is missing). Each building found also adds its start to c."""
    sdf, paths, missing = "", [], []
    house = assets / "house"
    if (house / "COMPLETE").is_file():
        sdf += house_includes((house / "worlds" / "small_house.world").read_text(), c.plaza)
        paths.append(str(house / "models"))
        name, at = HOUSE_START
        c.starts[name] = (*at[:2], round(at[2], 4), round(c.plaza, 3))
    else:
        missing.append(f"the AWS small house is not in {house}")
    stairs = assets / "stairs"
    if (stairs / "COMPLETE").is_file():
        sdf += _include("model://mana_urban_stairwell", "urban_stairwell",
                        (*STAIRWELL_AT, 0, 0, 0))  # fmt: skip
        for i, (x, y, z) in enumerate(STAIRWELL_LAMPS):
            sdf += _lamp(f"stairwell_lamp_{i}", STAIRWELL_AT[0] + x, y, z)
        paths.append(str(stairs))
        name, at = STAIRWELL_START
        c.starts[name] = (round(at[0], 3), at[1], round(at[2], 4), at[3])
    else:
        missing.append(f"the Fuel stairwell is not in {stairs}")
    return sdf, paths, missing


FETCH_HINT = "fetch it with: python3 tools/fetch_city_assets.py (README of mana_sim)"


def to_sdf(c: City, start: str = "plaza", walkers: bool = False, extra: str = "") -> str:
    v = c.variation
    x, y, yaw, ground = c.starts[start]
    starts = "\n".join(
        f"    {n:<24} x {s[0]:7.2f}  y {s[1]:7.2f}  yaw {s[2]:6.3f}  ground {s[3]:.3f}"
        for n, s in c.starts.items()
    )
    zones = "\n".join(
        f"    {n:<12} x {z[0]} to {z[1]}, y {z[2]} to {z[3]}" for n, z in c.zones.items()
    )
    people = "".join(_actor(c, w) + "\n" for w in c.walkers) if walkers else ""
    doors = "".join(_door(d) for d in c.doors)
    return f"""<?xml version="1.0"?>
<!--
  MANA city world (#377): street, plaza, terrace and a two-storey building with every hazard,
  made by mana_sim/city.py (python3 -m mana_sim.city). Do not edit by hand.

  Steps {v.riser_m} m, curb {v.curb_m} m, entrance ramp {v.entrance_ramp_deg} deg,
  terrace ramp {v.terrace_ramp_deg} deg, terrace drop {v.drop_m} m, pit {PIT_M} m below the road.
  Heights: road 0, pavement {_f(c.plaza)}, building floor {_f(c.floor)}, terrace {_f(c.terrace)},
  upper floor {_f(round(c.upper, 3))}.

  Start poses (the chair stands at {start}; the start option of mana_sim.city picks another):
{starts}

  Zones, for the faults (#15) to switch:
{zones}

  The lift, on the gz topic {LIFT_TOPIC}: 0 down, {_f(round(c.upper - c.floor, 3))} up.
-->
<sdf version="1.9">
  <world name="mana_city">
    <physics name="4ms" type="dart">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <!-- the chair's sensors: cameras and lidar need rendering, IMU and GPS do not -->
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>

    <!-- a made-up place, only so that the GPS has a position (as worlds/mana_route.sdf) -->
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <latitude_deg>33.6844</latitude_deg>
      <longitude_deg>73.0479</longitude_deg>
      <elevation>540</elevation>
      <heading_deg>0</heading_deg>
    </spherical_coordinates>
    <gravity>0 0 -9.81</gravity>
    <scene>
      <ambient>0.45 0.45 0.45 1</ambient>
      <background>0.75 0.85 0.95 1</background>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 30 0 0 0</pose>
      <diffuse>{_f(v.sun)} {_f(v.sun)} {_f(v.sun)} 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <direction>-0.4 0.2 -0.9</direction>
    </light>
    <!-- the room under the upper floor, which the sun does not reach -->
    <light type="point" name="under_room_lamp">
      <cast_shadows>false</cast_shadows>
      <pose>30 22.5 {_f(round(c.upper - 0.4, 3))} 0 0 0</pose>
      <diffuse>0.8 0.78 0.72 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>8</range><constant>0.4</constant><linear>0.1</linear>
        <quadratic>0.03</quadratic></attenuation>
    </light>

    <model name="city">
      <static>true</static>
      <link name="ground">
{chr(10).join(_static_shapes(c))}
      </link>
    </model>

{doors}{_lift(c)}
    <include>
      <uri>model://mana_chair</uri>
      <name>mana_chair</name>
      <pose>{_f(x)} {_f(y)} {_f(round(ground + CHAIR_Z, 3))} 0 0 {_f(yaw)}</pose>
    </include>
{extra}{people}  </world>
</sdf>
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Write the city world (#377) as SDF")
    p.add_argument("--start", default="plaza", help="where the chair starts (a name in the file)")
    p.add_argument("--walkers", action="store_true",
                   help="people walking on the pavement, in the corridor and the hall")  # fmt: skip
    p.add_argument(
        "--ready",
        nargs="?",
        const="",
        metavar="DIR",
        help="add the fetched buildings (default folder: ~/.mana/city_assets); Gazebo then needs "
        "their folders on GZ_SIM_RESOURCE_PATH, printed here",
    )
    a = p.parse_args(argv)
    c = build()
    extra = ""
    if a.ready is not None:
        extra, paths, missing = ready(c, Path(a.ready) if a.ready else default_assets())
        for what in missing:
            print(f"mana_city: {what}, so the world is written without it; {FETCH_HINT}",
                  file=sys.stderr)  # fmt: skip
        if paths:
            print(f"export GZ_SIM_RESOURCE_PATH={':'.join(paths)}:$GZ_SIM_RESOURCE_PATH",
                  file=sys.stderr)  # fmt: skip
    if a.start not in c.starts:
        p.error(f"no start {a.start!r}: one of {', '.join(c.starts)}")
    sys.stdout.write(to_sdf(c, a.start, a.walkers, extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
