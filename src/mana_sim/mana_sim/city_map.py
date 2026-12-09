"""An occupancy map of the city for Nav2 (#382), from the generator's own geometry, no Gazebo.

The map is what the chair's one-plane lidar could map, on the ground a wheelchair can roll over:

- **free**: ground reached from a start without climbing more than CLIMB_M between neighbouring
  cells, so the ramps connect the street, the plaza, the terrace and the building's floor, and
  steps and curbs do not connect anything;
- **occupied**: whatever stands higher than LIDAR_M above that ground (walls, furniture, poles,
  the barrier), and any step between neighbouring cells over CLIMB_M that wheels cannot take (the
  curb's line, each riser, the brink of the pit, the terrace and the floor's edges), one cell
  wide on either side;
- **unknown**: everything else (the stairs, the upper floor, the pit's bottom, under furniture).

On purpose the map does **not** hold what that lidar cannot see through: glass (the lidar looks
through it, as the campus's), things lying on the floor, or the doors
(they move; the lidar meets them live). Nav2 plans over or beside those, and MANA's own stops
stay the only protection, as on the real chair (#78: the glass door on the campus).

    python3 -m mana_sim.city_map --out /tmp/city          # writes city.pgm and city.yaml
    python3 -m mana_sim.city_map --out /tmp/city --seed 7 # a varied city's map

The map's frame is the world's own (the yaml origin is in world coordinates): with
`world.launch.py chair:=sahara` the chair's odometry is Gazebo's ground truth and `map` is `odom`,
so no localisation is needed between them.
"""

import argparse
import math
import os
from collections import deque
from dataclasses import dataclass

import numpy as np

from mana_sim import city

RESOLUTION_M = 0.1  # a cell's side
CLIMB_M = 0.06  # between neighbouring cells, more than this does not connect (a 31 degree slope)
LIDAR_M = 0.28  # the lidar's plane above the ground it stands on (sahara_mounts: 0.30, less play)
OVERHEAD_M = 1.5  # what begins higher than this above the ground is overhead, not in the way
GROUND_MAX_M = 1.5  # a top higher than this is never ground (the upper floor, roofs)
PAD_M = 0.2  # round the outermost geometry

FREE, OCCUPIED, UNKNOWN = 254, 0, 205  # the map_server trinary PGM values


@dataclass
class CityMap:
    """The grid: cells[ix, iy], ix along +x, iy along +y, world (x0, y0) at cell (0, 0)."""

    x0: float
    y0: float
    resolution: float
    cells: np.ndarray  # uint8: FREE, OCCUPIED or UNKNOWN
    ground: np.ndarray  # float: the ground's height, NaN where there is none

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.x0) / self.resolution), int((y - self.y0) / self.resolution)

    def value(self, x: float, y: float) -> int:
        ix, iy = self.cell(x, y)
        if 0 <= ix < self.cells.shape[0] and 0 <= iy < self.cells.shape[1]:
            return int(self.cells[ix, iy])
        return UNKNOWN

    def ground_at(self, x: float, y: float) -> float:
        ix, iy = self.cell(x, y)
        if 0 <= ix < self.ground.shape[0] and 0 <= iy < self.ground.shape[1]:
            return float(self.ground[ix, iy])
        return float("nan")


def _window(m, x0: float, x1: float, y0: float, y1: float, res: float, shape):
    """The grid slice a box covers (cells whose centre is inside it)."""
    ix0 = max(0, int(math.ceil((x0 - m[0]) / res - 0.5)))
    ix1 = min(shape[0], int(math.floor((x1 - m[0]) / res - 0.5)) + 1)
    iy0 = max(0, int(math.ceil((y0 - m[1]) / res - 0.5)))
    iy1 = min(shape[1], int(math.floor((y1 - m[1]) / res - 0.5)) + 1)
    return slice(ix0, ix1), slice(iy0, iy1)


def grid(c: city.City | None = None, start: str = "plaza", resolution: float = RESOLUTION_M):
    """The city's occupancy grid, reached from the named start."""
    c = c or city.build()
    xs = [b for b in c.boxes if b.collide] + list(c.ramps)
    x0 = min(b.x0 for b in xs) - PAD_M
    x1 = max(b.x1 for b in xs) + PAD_M
    y0 = min(b.y0 for b in xs) - PAD_M
    y1 = max(b.y1 for b in xs) + PAD_M
    nx, ny = int(round((x1 - x0) / resolution)), int(round((y1 - y0) / resolution))
    origin = (x0, y0)
    ground = np.full((nx, ny), -np.inf)

    # the ground: the highest top no higher than GROUND_MAX_M, and the ramps' slopes
    for b in c.boxes:
        if b.collide and not b.glass and b.z1 <= GROUND_MAX_M:
            sx, sy = _window(origin, b.x0, b.x1, b.y0, b.y1, resolution, (nx, ny))
            np.maximum(ground[sx, sy], b.z1, out=ground[sx, sy])
    for r in c.ramps:
        sx, sy = _window(origin, r.x0, r.x1, r.y0, r.y1, resolution, (nx, ny))
        if sx.stop <= sx.start or sy.stop <= sy.start:
            continue
        cx = x0 + (np.arange(sx.start, sx.stop) + 0.5) * resolution
        cy = y0 + (np.arange(sy.start, sy.stop) + 0.5) * resolution
        axis, lo, hi = (cx[:, None], r.x0, r.x1) if "x" in r.rises else (cy[None, :], r.y0, r.y1)
        f = (axis - lo) / (hi - lo)
        if r.rises[0] == "-":
            f = 1.0 - f
        shape = (sx.stop - sx.start, sy.stop - sy.start)
        top = r.z_low + f * (r.z_high - r.z_low) + np.zeros(shape)
        np.maximum(ground[sx, sy], top, out=ground[sx, sy])
    ground[ground == -np.inf] = np.nan

    # in the way: whatever stands above the lidar's plane and begins below overhead
    occupied = np.zeros((nx, ny), dtype=bool)
    for b in c.boxes:
        if not b.collide or b.glass:
            continue
        sx, sy = _window(origin, b.x0, b.x1, b.y0, b.y1, resolution, (nx, ny))
        g = ground[sx, sy]
        occupied[sx, sy] |= (b.z1 > g + LIDAR_M) & (b.z0 < g + OVERHEAD_M)
    for r in c.rounds:
        hx, hy, hz = r.half()
        sx, sy = _window(origin, r.x - hx, r.x + hx, r.y - hy, r.y + hy, resolution, (nx, ny))
        g = ground[sx, sy]
        occupied[sx, sy] |= (r.z + hz > g + LIDAR_M) & (r.z - hz < g + OVERHEAD_M)

    # a step wheels cannot take: more than CLIMB_M between neighbours (the curb's line, a riser,
    # the brink of a drop), occupied on both sides
    for axis in (0, 1):
        d = np.abs(np.diff(ground, axis=axis))
        step = np.zeros_like(occupied)
        if axis == 0:
            step[:-1, :] = d > CLIMB_M
            step[1:, :] |= d > CLIMB_M
        else:
            step[:, :-1] = d > CLIMB_M
            step[:, 1:] |= d > CLIMB_M
        occupied |= step & ~np.isnan(ground)

    # reachable on wheels: a flood from the start, climbing at most CLIMB_M between neighbours
    reached = np.zeros((nx, ny), dtype=bool)
    sx, sy, _yaw, level = c.starts[start]
    seed = (int((sx - x0) / resolution), int((sy - y0) / resolution))
    todo = deque([seed])
    reached[seed] = True
    while todo:
        ix, iy = todo.popleft()
        g = ground[ix, iy]
        for jx, jy in ((ix - 1, iy), (ix + 1, iy), (ix, iy - 1), (ix, iy + 1)):
            if 0 <= jx < nx and 0 <= jy < ny and not reached[jx, jy] and not occupied[jx, jy]:
                h = ground[jx, jy]
                if not np.isnan(h) and abs(h - g) <= CLIMB_M:
                    reached[jx, jy] = True
                    todo.append((jx, jy))

    cells = np.full((nx, ny), UNKNOWN, dtype=np.uint8)
    cells[reached] = FREE
    cells[occupied] = OCCUPIED
    return CityMap(x0, y0, resolution, cells, ground)


def write(m: CityMap, prefix: str) -> tuple[str, str]:
    """The map as map_server reads it: <prefix>.pgm and <prefix>.yaml."""
    nx, ny = m.cells.shape
    pgm, yaml_path = f"{prefix}.pgm", f"{prefix}.yaml"
    rows = m.cells.T[::-1, :]  # PGM rows from the top: the highest y first
    with open(pgm, "wb") as f:
        f.write(f"P5\n{nx} {ny}\n255\n".encode())
        f.write(rows.tobytes())
    name = os.path.basename(pgm)
    with open(yaml_path, "w") as f:
        f.write(
            f"image: {name}\n"
            "mode: trinary\n"
            f"resolution: {m.resolution}\n"
            f"origin: [{m.x0}, {m.y0}, 0.0]\n"
            "negate: 0\n"
            "occupied_thresh: 0.65\n"
            "free_thresh: 0.196\n"
        )
    return pgm, yaml_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="path prefix for the .pgm and .yaml")
    ap.add_argument("--seed", type=int, default=None, help="a varied city (city.Variation)")
    ap.add_argument("--start", default="plaza", help="the start the flood is reached from")
    args = ap.parse_args(argv)
    v = city.Variation.from_seed(args.seed) if args.seed is not None else None
    m = grid(city.build(v), start=args.start)
    pgm, yml = write(m, args.out)
    n = m.cells.size
    free = int((m.cells == FREE).sum())
    occ = int((m.cells == OCCUPIED).sum())
    print(f"{pgm}: {m.cells.shape[0]} x {m.cells.shape[1]} cells at {m.resolution} m")
    print(f"free {free} ({100 * free / n:.0f}%), occupied {occ}, unknown {n - free - occ}, {yml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
