"""The textures and meshes of the city world (#377): drawn and built here, so nothing is taken
from anyone. Pure Python (no Pillow, no ROS).

    python3 -m mana_sim.city_art src/mana_sim/models/mana_city     # write them again

A box in SDF stretches one texture over each face, however big, so the city's static boxes and
ramps are drawn as meshes (one OBJ file a material) whose texture repeats every few metres. Their
collisions stay plain boxes (mana_sim/city.py).
"""

import math
import random
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

SIZE = 128  # pixels a side of a repeating texture


@dataclass(frozen=True)
class Material:
    tile_m: float  # the metres one copy of the texture covers
    roughness: float = 0.9
    metalness: float = 0.0
    bumps: bool = False  # a normal map too


MATERIALS = {
    "asphalt": Material(2.0, 0.95, bumps=True),
    "paving": Material(1.2, 0.85, bumps=True),
    "concrete": Material(1.5, 0.9),
    "tile": Material(1.2, 0.35, bumps=True),
    "carpet": Material(1.0, 1.0),
    "plaster": Material(2.0, 0.9),
    "brick": Material(1.0, 0.9, bumps=True),
    "wood": Material(0.8, 0.6),
    "metal": Material(1.0, 0.4, 0.8),
    "cardboard": Material(0.5, 0.95),
    "fabric": Material(0.4, 1.0),
    "tactile": Material(0.4, 0.8, bumps=True),
    "barrier": Material(0.4, 0.6),
    "paint": Material(1.0, 0.7),  # road markings and stair nosings, white
    "nosing": Material(1.0, 0.7),  # yellow
    "dark": Material(1.0, 1.0),  # the lining of the dark room
}

# signs: the words and their colours (background, letters), 2 to 1
SIGNS = {
    "sign_push": ("PUSH", (255, 255, 255), (10, 60, 150)),
    "sign_pull": ("PULL", (255, 255, 255), (150, 20, 20)),
    "sign_road_end": ("ROAD END", (250, 200, 0), (15, 15, 15)),
}
SIGN_W, SIGN_H = 256, 128

# a 5 by 7 letter for each one the signs use
FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "N": ("10001", "11001", "10101", "10101", "10011", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    " ": ("00000",) * 7,
}


def png(width: int, height: int, rows: list[bytes]) -> bytes:
    """An 8 bit RGB PNG of the rows (3 * width bytes each)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    body = zlib.compress(b"".join(b"\x00" + r for r in rows), 9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", body) + chunk(b"IEND", b"")


def pixels(data: bytes) -> tuple[int, int, bytes]:
    """(width, height, the filtered rows) of a PNG that png() wrote: what a test compares, as
    two builds of zlib may pack the same pixels differently."""
    width, height = struct.unpack(">II", data[16:24])
    at, packed = 8, b""
    while at < len(data):
        (n,), kind = struct.unpack(">I", data[at : at + 4]), data[at + 4 : at + 8]
        if kind == b"IDAT":
            packed += data[at + 8 : at + 8 + n]
        at += 12 + n
    return width, height, zlib.decompress(packed)


def _noise(seed: str, cells: int) -> list[list[float]]:
    """Smooth noise of 0 to 1 that repeats at the edges: `cells` random values a side, blended."""
    r = random.Random(f"{seed}-{cells}")
    grid = [[r.random() for _ in range(cells)] for _ in range(cells)]
    out = []
    for y in range(SIZE):
        fy = y * cells / SIZE
        j, ty = int(fy), fy - int(fy)
        row = []
        for x in range(SIZE):
            fx = x * cells / SIZE
            i, tx = int(fx), fx - int(fx)
            a, b = grid[j % cells][i % cells], grid[j % cells][(i + 1) % cells]
            c, d = grid[(j + 1) % cells][i % cells], grid[(j + 1) % cells][(i + 1) % cells]
            row.append((a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty)
        out.append(row)
    return out


def surface(name: str):
    """(colour, height) of each pixel of a material: colour as (r, g, b), height of 0 to 1."""
    coarse, fine = _noise(name, 8), _noise(name, 64)

    def mottle(x, y, base, amount, grain):
        d = (coarse[y][x] - 0.5) * amount + (fine[y][x] - 0.5) * grain
        return tuple(c + d for c in base)

    def at(x: int, y: int):
        if name == "asphalt":
            return mottle(x, y, (70, 70, 74), 14, 55), fine[y][x] * 0.4
        if name == "paving":  # two by two slabs, a joint between them
            joint = x % 64 < 2 or y % 64 < 2
            shade = 8 if (x // 64 + y // 64) % 2 else -4
            if joint:
                return (95, 92, 86), 0.0
            return mottle(x, y, (168 + shade, 160 + shade, 146 + shade), 22, 26), 1.0
        if name == "concrete":
            return mottle(x, y, (150, 150, 152), 34, 24), 0.5
        if name == "tile":
            if x % 64 < 2 or y % 64 < 2:
                return (150, 145, 135), 0.0
            return mottle(x, y, (205, 196, 178), 18, 10), 1.0
        if name == "carpet":
            return mottle(x, y, (96, 106, 128), 16, 50), 0.5
        if name == "plaster":
            return mottle(x, y, (222, 220, 212), 10, 9), 0.5
        if name == "brick":  # eight courses, each brick a quarter wide, every other course moved
            course = y // 16
            along = (x + 16 * (course % 2)) % 32
            if y % 16 < 2 or along < 2:
                return (188, 182, 170), 0.0
            tone = ((course * 7 + ((x + 16 * (course % 2)) // 32) * 3) % 5 - 2) * 6
            return mottle(x, y, (150 + tone, 78 + tone / 2, 60), 20, 30), 1.0
        if name == "wood":
            grain = math.sin((x + 9 * coarse[y][x]) * math.tau * 9 / SIZE)
            plank = -14 if y % 43 < 2 else 0
            d = grain * 11 + plank
            return mottle(x, y, (140 + d, 96 + d * 0.8, 55 + d * 0.5), 20, 14), 0.5
        if name == "metal":
            return mottle(x, y, (150, 156, 165), 8, 14 if y % 2 else 4), 0.5
        if name == "cardboard":
            tape = 52 <= x < 76
            base = (196, 168, 120) if tape else (166, 128, 84)
            return mottle(x, y, base, 16, 20), 0.5
        if name == "fabric":
            weave = 8 if (x // 2 + y // 2) % 2 else -8
            return mottle(x, y, (40 + weave, 62 + weave, 108 + weave), 12, 20), 0.5
        if name == "tactile":  # raised dots, four a side
            dot = math.hypot(x % 32 - 15.5, y % 32 - 15.5) < 9
            return mottle(x, y, (235, 190, 20) if dot else (200, 158, 12), 10, 10), float(dot)
        if name == "barrier":  # red and white slanted stripes
            red = ((x + y) // 32) % 2 == 0
            return mottle(x, y, (200, 28, 25) if red else (235, 235, 232), 8, 8), 0.5
        if name == "paint":
            return mottle(x, y, (232, 232, 226), 10, 14), 0.5
        if name == "nosing":
            return mottle(x, y, (240, 196, 24), 10, 18), 0.5
        if name == "dark":
            return mottle(x, y, (12, 12, 14), 3, 5), 0.5
        raise KeyError(name)

    return [[at(x, y) for x in range(SIZE)] for y in range(SIZE)]


def _byte(v: float) -> int:
    # steps of 4: packs far better, and the eye does not see it
    return min(255, max(0, int(v) // 4 * 4))


def textures(name: str) -> dict[str, bytes]:
    """The PNG files of a material: its colour, and its normal map if it has bumps."""
    s = surface(name)
    rows = [bytes(_byte(c) for colour, _ in row for c in colour) for row in s]
    out = {f"{name}.png": png(SIZE, SIZE, rows)}
    if MATERIALS[name].bumps:
        normals = []
        for y in range(SIZE):
            row = bytearray()
            for x in range(SIZE):
                dx = s[y][(x + 1) % SIZE][1] - s[y][x - 1][1]
                dy = s[(y + 1) % SIZE][x][1] - s[y - 1][x][1]
                # OpenGL's convention: green up, the image's rows go down
                n = (-dx * 0.8, dy * 0.8, 1.0)
                length = math.sqrt(sum(v * v for v in n))
                row += bytes(_byte(128 + 127 * v / length) for v in n)
            normals.append(bytes(row))
        out[f"{name}_normal.png"] = png(SIZE, SIZE, normals)
    return out


def sign(name: str) -> bytes:
    """A sign: its words in 5 by 7 letters, as large as fits, inside a border."""
    words, back, ink = SIGNS[name]
    columns = len(words) * 6 - 1
    scale = min((SIGN_W - 32) // columns, (SIGN_H - 32) // 7)
    x0, y0 = (SIGN_W - columns * scale) // 2, (SIGN_H - 7 * scale) // 2
    rows = []
    for y in range(SIGN_H):
        row = bytearray()
        for x in range(SIGN_W):
            colour = back
            if min(x, y, SIGN_W - 1 - x, SIGN_H - 1 - y) < 6:
                colour = ink
            i, j = (x - x0) // scale, (y - y0) // scale
            if (
                0 <= i < columns
                and 0 <= j < 7
                and i % 6 < 5
                and FONT[words[i // 6]][j][i % 6] == "1"
            ):
                colour = ink
            row += bytes(colour)
        rows.append(bytes(row))
    return png(SIGN_W, SIGN_H, rows)


def _f(v: float) -> str:
    return f"{round(v, 4) + 0.0:g}"


def obj(faces: list[tuple[tuple, tuple, tuple]]) -> str:
    """An OBJ mesh of four-cornered faces, each (corners, texture places, normal), the corners
    anticlockwise seen from outside."""
    v, vt, vn, f = [], [], [], []
    for corners, uvs, normal in faces:
        n = len(v)
        v += [f"v {_f(x)} {_f(y)} {_f(z)}" for x, y, z in corners]
        vt += [f"vt {_f(a)} {_f(b)}" for a, b in uvs]
        vn.append("vn " + " ".join(_f(c) for c in normal))
        k = len(vn)
        f.append("f " + " ".join(f"{n + i}/{n + i}/{k}" for i in (1, 2, 3, 4)))
    head = "# made by mana_sim/city_art.py: do not edit by hand"
    return "\n".join([head, *v, *vt, *vn, *f]) + "\n"


def quad(width: float, height: float) -> str:
    """An upright plate facing +x, its whole texture on it, read the right way from there."""
    w, h = width / 2, height / 2
    corners = ((0, -w, -h), (0, w, -h), (0, w, h), (0, -w, h))
    return obj([(corners, ((0, 0), (1, 0), (1, 1), (0, 1)), (1, 0, 0))])


def turned(roll: float, pitch: float, yaw: float, v) -> tuple[float, float, float]:
    """v turned as SDF turns a pose: roll, then pitch, then yaw (R = Rz Ry Rx)."""
    x, y, z = v
    y, z = y * math.cos(roll) - z * math.sin(roll), y * math.sin(roll) + z * math.cos(roll)
    x, z = x * math.cos(pitch) + z * math.sin(pitch), -x * math.sin(pitch) + z * math.cos(pitch)
    x, y = x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw)
    return x, y, z


# the faces of a box as (normal axis, its sign, the two axes along the face): anticlockwise from
# outside. The bottom is left out: nothing sees it
_FACES = (
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),  # top: along x, then y
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
)


def box_faces(pose, size, tile_m: float) -> list:
    """The faces of a box at pose (x y z roll pitch yaw), the texture repeating every tile_m
    metres and placed from the world's origin, so that boxes beside each other join up."""
    centre, angles = pose[:3], pose[3:]
    out = []
    for normal, u, v in _FACES:
        corners, uvs = [], []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            local = [(normal[i] + a * u[i] + b * v[i]) * size[i] / 2 for i in range(3)]
            world = tuple(c + d for c, d in zip(centre, turned(*angles, local), strict=True))
            corners.append(world)
            along_u = sum(world[i] * u[i] for i in range(3))
            along_v = sum(world[i] * v[i] for i in range(3))
            uvs.append((along_u / tile_m, along_v / tile_m))
        # the texture's places moved near 0, whole copies at a time
        du, dv = math.floor(min(p[0] for p in uvs)), math.floor(min(p[1] for p in uvs))
        uvs = [(a - du, b - dv) for a, b in uvs]
        out.append((tuple(corners), tuple(uvs), turned(*angles, normal)))
    return out


def files() -> dict[str, bytes]:
    """Every file of models/mana_city: path from that folder -> contents."""
    from mana_sim.city import SIGN_SIZE, build, meshes

    out = {"model.config": MODEL_CONFIG.encode()}
    for name in MATERIALS:
        for file, data in textures(name).items():
            out[f"materials/textures/{file}"] = data
    for name in SIGNS:
        out[f"materials/textures/{name}.png"] = sign(name)
    out["meshes/sign.obj"] = quad(*SIGN_SIZE).encode()
    for name, text in meshes(build()).items():
        out[f"meshes/{name}.obj"] = text.encode()
    return out


MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>mana_city</name>
  <version>1.0</version>
  <description>The textures and meshes of worlds/mana_city.sdf, made by mana_sim/city_art.py.
  Not a model to include: the world refers to its files.</description>
</model>
"""


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python3 -m mana_sim.city_art FOLDER", file=sys.stderr)
        return 2
    folder = Path(args[0])
    made = files()
    for name, data in made.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"{len(made)} files, {sum(map(len, made.values())) / 1024:.0f} KB, in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
