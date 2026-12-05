"""campus2: the campus5 building (mana_sim.campus_world) with two floors and the roof, for trying
multi-floor navigation on something that loads and runs faster. Same street, lift, stairwell,
rooms and names (room_101 to room_210, lift_1, lift_2, lift_roof); floor 2 keeps its cable across
the corridor with the way round through rooms 202 and 203. No walking people unless asked for.

    python3 -m mana_sim.campus_small --out /tmp/campus2 [--models ~/sim/campus5_models] [--people]
    GZ_SIM_RESOURCE_PATH=/tmp/campus2 gz sim -r /tmp/campus2/campus2.sdf

Beside the world it writes maps/ (level0..2 and destinations.yaml, as campus5's) with campus5's
floor_graph.yaml, which names its levels by role (storeys, upper, roof) and so fits both.
"""

from __future__ import annotations

import argparse
import shutil
from contextlib import contextmanager
from pathlib import Path

from mana_sim import campus_world as cw


def graph_file() -> Path:
    """campus5's floor_graph.yaml, from the source tree or from the installed package."""
    here = Path(__file__).parents[1] / "config" / "campus5" / "floor_graph.yaml"
    if here.exists():
        return here
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("mana_sim")) / "config" / "campus5" / "floor_graph.yaml"


@contextmanager
def floors(n: int, world: str):
    """campus_world with n floors under the roof, for the calls inside."""
    old = cw.LEVELS, cw.WORLD
    cw.LEVELS, cw.WORLD = n, world
    try:
        yield
    finally:
        cw.LEVELS, cw.WORLD = old


def build(n: int = 2, people: bool = False) -> cw.Site:
    with floors(n, f"campus{n}"):
        s = cw.build()
    if not people:
        s.walkers.clear()
        s.parts[:] = [p for p in s.parts if "<actor" not in p]
    return s


def write(out: Path, models: Path | None = None, n: int = 2, people: bool = False) -> cw.Site:
    s = build(n, people)
    with floors(n, f"campus{n}"):
        mesh_dir = out / "campus5_meshes"
        try:
            tex = cw.textures(mesh_dir / "textures", models)
        except ImportError:
            tex = set()
        mesh_dir.mkdir(parents=True, exist_ok=True)
        (mesh_dir / "campus5.mtl").write_text(cw.mtl(tex), newline=cw.LF)
        for g in s.meshes.groups:
            (mesh_dir / f"{g}.obj").write_text(s.meshes.obj(g), newline=cw.LF)
        (out / f"campus{n}.sdf").write_text(cw.to_sdf(s, models), newline=cw.LF)
        cw.write_maps(s, out / "maps")
        cw.write_destinations(s, out / "maps" / "destinations.yaml")
    shutil.copy(graph_file(), out / "maps" / "floor_graph.yaml")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write the two-floor test building.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path, help="folder from mana_sim.campus_fetch")
    ap.add_argument("--floors", type=int, default=2)
    ap.add_argument("--people", action="store_true", help="keep the walking and standing people")
    a = ap.parse_args(argv)
    write(a.out, a.models, a.floors, a.people)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
