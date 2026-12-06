"""The campus5 corridors leave a wheelchair a lane its people keep out of (mana_sim.campus_world).

The animated people neither collide nor step aside. With the corridor walker's lanes at y 16 and
17 of the 3 m corridor (15 to 18), a walker went through the SAHARA chair wherever it stood in the
corridor, waiting or stopped by MANA (Gazebo, 5 Dec): no lane was left."""

import re

from mana_sim import campus_world as cw

CHAIR_M = 0.742 + 2 * 0.1  # the chair's width and a hand each side
PERSON_R = 0.25
WALL_M = 0.075  # half a partition


def taken(k: int) -> list[tuple[float, float]]:
    """The bands of y the corridor's people on level k cover between x 3 and 46.5."""
    s = cw.build()
    out = []
    for w in s.walkers:
        if w.level == k and w.name.startswith("corridor"):
            for (x0, y0, _), (x1, y1, _) in zip(w.points, w.points[1:] + w.points[:1], strict=True):
                if abs(y1 - y0) < 1e-6 and max(x0, x1) - min(x0, x1) > 10:  # a leg along it
                    out.append((y0 - PERSON_R, y0 + PERSON_R))
    z = cw.level_z(k)
    for part in s.parts:
        if "<actor" not in part:
            continue
        for m in re.finditer(r"<pose>([-\d.]+) ([-\d.]+) ([-\d.]+)", part):
            x, y, zz = (float(v) for v in m.groups())
            if 3.0 <= x <= 46.5 and cw.CORR[0] < y < cw.CORR[1] and abs(zz - z - 0.9) < 1.0:
                out.append((y - PERSON_R, y + PERSON_R))
    return out


def widest_lane(bands: list[tuple[float, float]]) -> float:
    edges = sorted(bands) + [(cw.CORR[1] - WALL_M, cw.CORR[1])]
    best, y = 0.0, cw.CORR[0] + WALL_M
    for a, b in edges:
        best, y = max(best, a - y), max(y, b)
    return best


def test_every_corridor_leaves_a_wheelchair_lane():
    for k in range(cw.LEVELS):
        assert widest_lane(taken(k)) >= CHAIR_M, k
