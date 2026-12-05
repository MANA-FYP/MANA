"""A copy of the city world labelled for Gazebo's segmentation and bounding-box cameras (#382).

The committed city bakes every textured box of one material into one mesh (city.meshes), so the
label cameras could not tell a chair from a bench inside it. This writes a **capture world**: the
same city, but the furniture materials (wood, metal, cardboard, fabric) drawn as one textured box
visual per shape, each carrying a label (`gz-sim-label-system`); the poles, bags and bottles
(Rounds) already have visuals of their own and only gain the label. It also adds standing people
(the walking person's mesh of Gazebo Fuel, already cached, frozen mid-stride) and a camera rig at
the chair's camera height with an RGB, a segmentation and a bounding-box camera:

    python3 -m mana_sim.city_labels --out /tmp/labels_city.sdf
    gz sim -s -r --headless-rendering /tmp/labels_city.sdf     # then tools/sim_labels.py

The bounding-box camera draws one box per visual, and a chair here is six boxes (seat, legs,
back), so every **object** gets a label id of its own from its class's range (`instances`): the
capture keeps the parts of one chair together and apart from the next chair. `class_of` turns an
id back into its class. Only this capture world is changed; the committed worlds and the launch
files are not.
"""

import argparse
import math
import re

from mana_sim import city
from mana_sim.campus import HIP_M, WALK_MESH

# each class owns a range of label ids: one id per object, so parts group exactly
RANGES = {
    "person": (10, 29),
    "chair": (30, 59),
    "bench": (60, 69),
    "table": (70, 89),
    "pole": (90, 109),
    "backpack": (110, 111),
    "bottle": (112, 113),
    "box": (114, 119),
    "bag": (120, 125),
}

PATTERNS = [
    (re.compile(r"^(cafe_chair|chair)_"), "chair"),
    (re.compile(r"^bench_"), "bench"),
    (re.compile(r"^(table_|desk_|cafe_table_)"), "table"),
    (re.compile(r"^(lamp_post_|pole_in_walk|bollard_|road_end_sign_pole)"), "pole"),
    (re.compile(r"^backpack$"), "backpack"),
    (re.compile(r"^bottle$"), "bottle"),
    (re.compile(r"^(box_flat_|carton)"), "box"),
    (re.compile(r"^(shopping_bag|bag_flat)"), "bag"),
]

# a part's suffix: the object is the name without it (cafe_chair_0_seat -> cafe_chair_0)
PART = re.compile(r"_(seat|back|leg(_\d+)?|post_\d+|top)$")

# the materials whose boxes leave the baked mesh and become one labelled visual each
UNBAKED = ("wood", "metal", "cardboard", "fabric")

# standing people (the cached walking mesh, frozen): name, x, y, yaw
PEOPLE = [
    ("person_crossing", -1.0, -11.0, 0.3),
    ("person_pavement", 8.0, -5.0, 2.0),
    ("person_cafe", 18.0, -3.5, -1.2),
    ("person_hall", 10.0, 19.5, 0.8),
]

# where the rig stands: name, x, y, yaw (z and pitch are the chair camera's)
VIEWS = [
    ("street_crossing", -6.5, -11.0, 0.0),
    ("pavement_east", 3.0, -5.2, 0.0),
    ("cafe", 13.5, -2.6, 0.0),
    ("bench_west", -3.5, -3.2, math.pi),
    ("lane_near", -10.5, 0.0, math.pi),
    ("lane_boxes", -18.5, 0.0, math.pi),
    ("lobby_bench", 10.0, 12.8, math.pi),
    ("office", 20.0, 9.5, 0.0),
    ("hall", 12.5, 18.3, 2.5),
]
# small moves of each view, so the sample is not nine single frames
NUDGES = [(0.0, 0.0, 0.0), (-0.8, 0.35, 0.22), (0.6, -0.4, -0.2)]
CAMERA_Z = 1.25  # above the ground: the chair camera's mount (config/sahara_mounts.yaml)
CAMERA_PITCH = 0.3

LABEL = (
    '<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
    "<label>{n}</label></plugin>"
)


def class_name(shape: str) -> str | None:
    for pattern, cls in PATTERNS:
        if pattern.match(shape):
            return cls
    return None


def object_of(shape: str) -> str:
    """The object a part belongs to: the name without its part suffix, kept only when it still
    means the same class (lamp_post_0 is one pole, not a part of a "lamp")."""
    stripped = PART.sub("", shape)
    return stripped if stripped != shape and class_name(stripped) == class_name(shape) else shape


def class_of(label_id: int) -> str | None:
    for cls, (lo, hi) in RANGES.items():
        if lo <= label_id <= hi:
            return cls
    return None


def instances(c: city.City) -> dict[str, int]:
    """Object name -> label id, in the city's own order; people get the person range."""
    out: dict[str, int] = {}
    used = {cls: 0 for cls in RANGES}

    def assign(shape: str) -> None:
        cls = class_name(shape)
        if cls is None:
            return
        key = object_of(shape)
        if key in out:
            return
        lo, hi = RANGES[cls]
        if lo + used[cls] > hi:
            raise ValueError(f"no label id left for {cls}: {key}")
        out[key] = lo + used[cls]
        used[cls] += 1

    for b in c.boxes:
        assign(b.name)
    for r in c.rounds:
        assign(r.name)
    for name, *_ in PEOPLE:
        lo, hi = RANGES["person"]
        out[name] = lo + used["person"]
        used["person"] += 1
    return out


def _plugin(ids: dict[str, int], shape: str) -> str:
    n = ids.get(object_of(shape))
    return LABEL.format(n=n) if n is not None else ""


def unbaked_visuals(c: city.City, ids: dict[str, int]) -> list[str]:
    """One textured visual per furniture box, labelled where a class matches."""
    out = []
    for b in c.boxes:
        if getattr(b, "material", None) not in UNBAKED:
            continue
        pose = ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, (b.z0 + b.z1) / 2, 0, 0, 0)
        size = (b.x1 - b.x0, b.y1 - b.y0, b.z1 - b.z0)
        out.append(
            city._visual(
                b.name, pose, city._box(size), city._textured(b.material), _plugin(ids, b.name)
            )
        )
    return out


def person(name: str, n: int, x: float, y: float, ground: float, yaw: float) -> str:
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {round(ground + HIP_M, 3)} 0 0 {yaw}</pose>
      {LABEL.format(n=n)}
      <link name="body">
        <visual name="v"><geometry><mesh><uri>{WALK_MESH}</uri></mesh></geometry></visual>
      </link>
    </model>"""


def rig(width: int = 640, height: int = 480) -> str:
    camera = (
        "<camera>{kind}<horizontal_fov>1.0472</horizontal_fov>"
        f"<image><width>{width}</width><height>{height}</height></image>"
        "<clip><near>0.1</near><far>30</far></clip></camera>"
    )
    sensors = "\n".join(
        f'        <sensor name="{name}" type="{kind}"><topic>rig/{topic}</topic>'
        f"<update_rate>2</update_rate>{camera.format(kind=inner)}</sensor>"
        for name, kind, topic, inner in [
            ("rgb", "camera", "image", ""),
            (
                "seg",
                "segmentation_camera",
                "seg",
                "<segmentation_type>semantic</segmentation_type>",
            ),
            ("boxes", "boundingbox_camera", "boxes", "<box_type>2d</box_type>"),
        ]
    )
    return f"""    <model name="label_rig">
      <static>true</static>
      <pose>0 0 {CAMERA_Z} 0 {CAMERA_PITCH} 0</pose>
      <link name="head">
{sensors}
      </link>
    </model>"""


def with_labels(text: str, c: city.City) -> str:
    """The capture world from the city's own SDF text."""
    ids = instances(c)
    for material in UNBAKED:
        text = re.sub(rf'\n *<visual name="mesh_{material}">.*?</visual>', "", text, count=1)
    for r in c.rounds:
        plugin = _plugin(ids, r.name)
        if plugin:
            text = re.sub(
                rf'(<visual name="{r.name}">.*?)</visual>',
                rf"\1{plugin}</visual>",
                text,
                count=1,
                flags=re.S,
            )
    extra = "\n".join(unbaked_visuals(c, ids))
    text = text.replace("      </link>\n    </model>", f"{extra}\n      </link>\n    </model>", 1)
    people = "\n".join(
        person(name, ids[name], x, y, c.ground(x, y, c.plaza) or c.plaza, yaw)
        for name, x, y, yaw in PEOPLE
    )
    return text.replace("  </world>", f"{people}\n{rig()}\n  </world>")


def views() -> list[tuple[str, float, float, float, float, float]]:
    """Every capture pose: name, x, y, z, pitch, yaw."""
    c = city.build()
    out = []
    for name, x, y, yaw in VIEWS:
        for i, (dx, dy, dyaw) in enumerate(NUDGES):
            ground = c.ground(x + dx, y + dy, c.plaza)
            if ground is None:
                continue
            out.append((f"{name}_{i}", x + dx, y + dy, round(ground + CAMERA_Z, 3),
                        CAMERA_PITCH, yaw + dyaw))  # fmt: skip
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="where to write the capture world")
    ap.add_argument("--seed", type=int, default=None, help="a varied city (city.Variation)")
    args = ap.parse_args(argv)
    v = city.Variation.from_seed(args.seed) if args.seed is not None else None
    c = city.build(v)
    text = with_labels(city.to_sdf(c), c)
    with open(args.out, "w") as f:
        f.write(text)
    ids = instances(c)
    print(f"{args.out}: {len(ids)} labelled objects, {len(PEOPLE)} people, {len(views())} views")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
