"""The campus5 world as it stands, for scoring a suite run (mana_sim.campus_world, the generator):
the static collision boxes and the furniture's boxes on each level (contacts), and where the
people are at a simulation time (walkers on their scripted loops, standing and seated people).

    c = Campus()
    c.people(t, level)            -> {name: (x, y)}
    c.gap_things(pose, level)     -> (gap m, name): the chair's footprint to the nearest box
    c.gap_people(pose, t, level)  -> (gap m, name): to the nearest person (radius 0.25 m)

Gaps are from the chair's footprint on its wheels (0.79 m ahead of the base origin, the lidar on
the footrest; 0.49 m behind, the low rear camera; 0.371 m each side), in the plane: a box counts
on the level if it reaches between 0.03 m and 1.55 m (the chair's height) above the floor. The
furniture's boxes are the generator's (bounding boxes of the models), so a gap of 0 to one of
them is not always a touch of the model itself: it is reported as such, never left out.
"""

import math
import re

import numpy as np

from mana_sim import campus_world as cw

FRONT, REAR, HALF = 0.79, 0.49, 0.371
# a standing or talking person of the world's (campus_world.idle): their name and place
IDLE = (
    r'<actor name="([^"]+)">.*?<trajectory id="0" type="(talk|stand)">\s*'
    r"<waypoint><time>0</time><pose>([-\d.]+) ([-\d.]+) ([-\d.]+)"
)
PERSON_R = 0.25
PEOPLE_KINDS = ("male_sit", "male_phone", "female_visitor")  # standing and seated people


def footprint_pts(x, y, yaw, step=0.05):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for fx in np.arange(-REAR, FRONT + 1e-6, step):
        pts += [(fx, HALF), (fx, -HALF)]
    for fy in np.arange(-HALF, HALF + 1e-6, step):
        pts += [(FRONT, fy), (-REAR, fy)]
    a = np.array(pts)
    return np.stack([x + c * a[:, 0] - s * a[:, 1], y + s * a[:, 0] + c * a[:, 1]], 1)


def inside_footprint(px, py, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    fx, fy = c * (px - x) + s * (py - y), -s * (px - x) + c * (py - y)
    return math.hypot(max(-REAR - fx, 0.0, fx - FRONT), max(-HALF - fy, 0.0, fy - HALF))


class Campus:
    def __init__(self):
        s = cw.build()
        self.site = s
        self.levels = [cw.level_z(k) for k in range(cw.LEVELS + 1)]
        self.boxes = []  # (level or None, cx, cy, half x, half y, yaw, z0, z1, name)
        for name, cols in s.cols.items():
            for col in cols:
                (cx, cy, cz), (sx, sy, sz) = col.c, col.s
                yaw = col.rpy[2] if len(col.rpy) > 2 else 0.0
                if abs(col.rpy[0]) > 0.05 or abs(col.rpy[1]) > 0.05:
                    continue  # ramps and tilted plates: ground, not a thing to touch
                self.boxes.append(
                    (None, cx, cy, sx / 2, sy / 2, yaw, cz - sz / 2, cz + sz / 2, name)
                )
        for k, kind, x, y, z, yaw in s.furniture:
            kd = cw.KINDS.get(kind)
            if kd is None or kind in PEOPLE_KINDS:
                continue
            x0, x1, y0, y1, h = (v * kd.scale for v in kd.box)
            c, sn = math.cos(yaw), math.sin(yaw)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            self.boxes.append(
                (
                    k,
                    x + c * mx - sn * my,
                    y + sn * mx + c * my,
                    (x1 - x0) / 2,
                    (y1 - y0) / 2,
                    yaw,
                    z,
                    z + h,
                    kind,
                )
            )
        self.walkers = list(s.walkers)
        self.still = []  # (level, name, x, y)
        for k, kind, x, y, _z, _yaw in s.furniture:
            if kind in PEOPLE_KINDS:
                self.still.append((k, f"seated_{len(self.still)}", x, y))
        for part in s.parts:
            for m in re.finditer(
                IDLE,
                part,
                re.S,
            ):
                name, _clip, x, y, z = m.groups()
                self.still.append((self.level_of(float(z) - 0.9), name, float(x), float(y)))
        self.glass = [
            (g[1], g[2], g[3], g[4], g[5], g[6]) for g in s.glass if g[7]
        ]  # x0 x1 y0 y1 z0 z1

    def level_of(self, z):
        k = 0
        for i, lz in enumerate(self.levels):
            if z >= lz - 0.6:
                k = i
        if z < self.levels[0] - 0.6:
            return 0
        return k

    def people(self, t, level):
        out = {w.name: w.where(t) for w in self.walkers if w.level == level}
        out.update({n: (x, y) for k, n, x, y in self.still if k == level})
        return out

    def gap_people(self, pose, t, level):
        x, y, yaw = pose
        best = (math.inf, "")
        for n, (px, py) in self.people(t, level).items():
            if abs(px - x) > 4 or abs(py - y) > 4:
                continue
            g = inside_footprint(px, py, x, y, yaw) - PERSON_R
            if g < best[0]:
                best = (g, n)
        return best

    def gap_things(self, pose, floor_z):
        """The nearest box reaching into the chair's height band on this floor."""
        x, y, yaw = pose
        pts = footprint_pts(x, y, yaw)
        best = (math.inf, "")
        lo, hi = floor_z + 0.03, floor_z + 1.55
        for b in self.boxes:
            k, cx, cy, hx, hy, byaw, z0, z1, name = b
            if (
                z1 < lo
                or z0 > hi
                or abs(cx - x) > hx + 2.0 + abs(hy)
                or abs(cy - y) > hy + 2.0 + abs(hx)
            ):
                continue
            c, s = math.cos(byaw), math.sin(byaw)
            dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            g = np.hypot(np.maximum(np.abs(lx) - hx, 0.0), np.maximum(np.abs(ly) - hy, 0.0))
            # a box inside the footprint (the chair over a low box) counts as touching
            inside = (
                abs(c * (x - cx) + s * (y - cy)) <= hx and abs(-s * (x - cx) + c * (y - cy)) <= hy
            )
            gm = 0.0 if inside else float(g.min())
            if gm < best[0]:
                best = (gm, name)
        for x0, x1, y0, y1, z0, z1 in self.glass:
            if z1 < lo or z0 > hi:
                continue
            g = np.hypot(np.maximum(np.maximum(x0 - pts[:, 0], pts[:, 0] - x1), 0.0),
                         np.maximum(np.maximum(y0 - pts[:, 1], pts[:, 1] - y1), 0.0))  # fmt: skip
            if float(g.min()) < best[0]:
                best = (float(g.min()), "glass")
        return best
