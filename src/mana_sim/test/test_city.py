"""The city world (#377), made by mana_sim.city and mana_sim.city_art. No ROS, no Gazebo."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from mana_sim.campus import CHAIR_Z, GLASS_FLAG, TREAD
from mana_sim.city import (
    CHAIR_LENGTH,
    CHAIR_WIDTH,
    DOOR_L,
    DOOR_OPEN,
    LIFT_X,
    LIFT_Y,
    PIT_M,
    RISERS_UP,
    ROAD_END_X,
    build,
    house_includes,
    main,
    to_sdf,
)
from mana_sim.world_variants import without_rendering_sensors

from mana_sim import city_art

SIM = Path(__file__).parents[1]
WORLD = SIM / "worlds" / "mana_city.sdf"
MODELS = SIM / "models" / "mana_city"
CHAIR_HALF = 0.35  # half the chair's width, with a little room
CITY = build()


def test_the_world_file_is_the_default_city():
    assert WORLD.read_text() == to_sdf(build())


def test_the_textures_and_meshes_are_the_generators():
    """Pictures are compared pixel by pixel, as zlib may pack them differently."""
    made = city_art.files()
    kept = {str(p.relative_to(MODELS)).replace("\\", "/") for p in MODELS.rglob("*") if p.is_file()}
    assert kept == set(made)
    for name, data in made.items():
        have = (MODELS / name).read_bytes()
        if name.endswith(".png"):
            assert city_art.pixels(have) == city_art.pixels(data), name
        else:
            assert have == data, name
    assert sum(len(d) for d in made.values()) < 1_000_000  # small enough to keep here


def test_every_file_the_world_asks_for_is_there():
    root = ET.fromstring(to_sdf(CITY))
    asked = [
        e.text.strip()
        for e in root.iter()
        if e.tag in ("uri", "albedo_map", "normal_map") and e.text and "mana_city/" in e.text
    ]
    assert len(asked) > 30
    for uri in asked:
        assert (SIM / "models" / uri.removeprefix("model://")).is_file(), uri


def test_the_world_parses_with_the_chair_on_the_plaza_and_runs_without_a_gpu():
    sdf = to_sdf(CITY)
    world = ET.fromstring(sdf).find("world")
    assert world.get("name") == "mana_city"
    chair = [i for i in world.findall("include") if i.findtext("uri") == "model://mana_chair"]
    pose = [float(v) for v in chair[0].findtext("pose").split()]
    x, y, yaw, ground = CITY.starts["plaza"]
    assert pose == pytest.approx([x, y, ground + CHAIR_Z, 0, 0, yaw], abs=1e-3)
    assert "gz-sim-sensors-system" not in without_rendering_sensors(sdf)
    assert "--" not in sdf.split("<!--")[1].split("-->")[0]  # not allowed in an XML comment
    names = [e.get("name") for e in world.find("model/link")]
    kinds = [(e.tag, e.get("name")) for e in world.find("model/link")]
    assert len(set(kinds)) == len(names)  # Gazebo refuses two of a name
    assert world.find("scene/shadows").text == "true"
    assert list(root_uris(sdf)) == []  # the default world fetches nothing from the web


def root_uris(sdf):
    return (e.text for e in ET.fromstring(sdf).iter("uri") if e.text.strip().startswith("http"))


def footprint(x, y, yaw):
    """x0, x1, y0, y1 the chair covers at a start, tracks and all (yaws are quarter turns)."""
    along_x = abs(math.cos(yaw)) > 0.5
    hx, hy = (CHAIR_LENGTH, CHAIR_WIDTH) if along_x else (CHAIR_WIDTH, CHAIR_LENGTH)
    return x - hx / 2, x + hx / 2, y - hy / 2, y + hy / 2


@pytest.mark.parametrize("name", list(CITY.starts))
def test_every_start_is_clear_and_on_solid_ground(name):
    x, y, yaw, ground = CITY.starts[name]
    area = footprint(x, y, yaw)
    assert CITY.in_the_way(area, ground) == []
    for d in CITY.doors:  # no shut door where the chair would stand
        x0, x1, y0, y1 = d.leaf()
        apart = x0 >= area[1] or x1 <= area[0] or y0 >= area[3] or y1 <= area[2]
        assert apart or abs(d.z - ground) > 1, d.name
    # nothing at all, not a cable, under the wheels (0.15 m fore and aft of axles at 0.32 m)
    along_x = abs(math.cos(yaw)) > 0.5
    hx, hy = (0.47, CHAIR_WIDTH / 2) if along_x else (CHAIR_WIDTH / 2, 0.47)
    assert CITY.in_the_way((x - hx, x + hx, y - hy, y + hy), ground, 0.005) == []
    # the four wheels (0.32 m fore and aft, 0.38 m to the sides) stand level
    ahead, left = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
    for a in (-0.32, 0.32):
        for s in (-0.38, 0.38):
            at = (x + ahead[0] * a + left[0] * s, y + ahead[1] * a + left[1] * s)
            assert CITY.ground(*at, ground) == pytest.approx(ground, abs=0.01)


def walkable_from(c, start, cell=0.5, lift=True, without=()):
    """The (cell, level) a chair can reach from `start`: free of walls and furniture, each move
    no higher than a step or the curb (so never down a drop), the hinged doors pushed or pulled
    open, and the lift ridden. `without`: boxes taken away, by the start of their name."""
    c.boxes = [b for b in c.boxes if not b.name.startswith(tuple(without) or ("\0",))]
    v = c.variation
    climb = max(2 * v.riser_m, v.curb_m) + 0.01
    assert climb < min(v.drop_m, PIT_M)
    x0, x1, y0, y1 = c.lift

    def on_lift(x, y):
        return x0 <= x <= x1 and y0 <= y <= y1

    x, y, _, ground = c.starts[start]
    seen, todo = set(), [(round(x / cell), round(y / cell), round(ground, 3))]
    while todo:
        i, j, z = todo.pop()
        if (i, j, z) in seen:
            continue
        seen.add((i, j, z))
        moves = [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
        if lift and on_lift(i * cell, j * cell):
            for level in (c.floor, c.upper):
                todo.append((i, j, round(level, 3)))
        for a, b in moves:
            x, y = a * cell, b * cell
            if lift and on_lift(x, y) and abs(z - c.upper) < 0.01:
                g = c.upper  # the platform, raised
            else:
                g = c.ground(x, y, z + climb - 0.25)
            if g is None or abs(g - z) > climb or (a, b, round(g, 3)) in seen:
                continue
            if not c.blocked(x, y, CHAIR_HALF, g, climb):
                todo.append((a, b, round(g, 3)))
    return seen


def reached(seen, c, name, cell=0.5):
    x, y, _, ground = c.starts[name]
    near = {(round(x / cell) + a, round(y / cell) + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    return any((i, j) in near and abs(z - ground) < 0.2 for i, j, z in seen)


def test_the_chair_can_reach_every_hazard_from_the_street():
    c = build()
    seen = walkable_from(c, "street")
    assert set(c.hazards) == {
        "stairs_up", "stairs_down", "curb", "kerb_ramp", "ramp", "road_end", "drop", "pole",
        "bench", "chairs", "floor_hazards", "glass", "push_door", "pull_door", "dark_room",
        "lift",
    }  # fmt: skip
    for hazard, starts in c.hazards.items():
        for name in starts:
            assert reached(seen, c, name), (hazard, name)
    for name in c.starts:
        assert reached(seen, c, name), name


@pytest.mark.parametrize("lift, without", [(False, ()), (True, ("flight_",))])
def test_the_upper_floor_is_reached_by_the_stairs_alone_and_by_the_lift_alone(lift, without):
    c = build()
    assert reached(walkable_from(c, "lobby", lift=lift, without=without), c, "upper_floor")


def test_without_stairs_or_lift_the_upper_floor_is_out_of_reach():
    c = build()
    seen = walkable_from(c, "lobby", lift=False, without=("flight_",))
    assert not reached(seen, c, "upper_floor")


def test_every_hazard_is_there_at_its_height():
    c = CITY
    v = c.variation
    p, f, r = c.plaza, c.floor, v.riser_m
    # the curb along the road, and the kerb ramps up it
    assert c.ground(-8, -7.5) == 0.0 and c.ground(-8, -6.5) == pytest.approx(p)
    for ramp in (k for k in c.ramps if k.name.startswith("kerb_ramp")):
        assert (ramp.z_low, ramp.z_high) == (0.0, p)
    assert c.ground(-1, -7 + 0.01) == pytest.approx(0.0, abs=0.01)
    assert c.ground(-1, -15 - 0.01) == pytest.approx(0.0, abs=0.01)
    # the road's end: the pit beyond, off the road and off both pavements
    for y, top in ((-11, 0.0), (-17, p), (-5.5, p)):
        assert c.ground(ROAD_END_X - 0.1, y) == pytest.approx(top)
    for y in (-11, -17):
        assert c.ground(ROAD_END_X + 0.5, y) == pytest.approx(-PIT_M)
    # the terrace: its drop, and its stairs one riser a tread
    assert c.ground(-25, 25.5) - c.ground(-25, 26.5) == pytest.approx(v.drop_m)
    heights = [c.ground(-20 + 6.5 * TREAD - i * TREAD, 19.5) for i in range(1, 8)]
    rises = [b - a for a, b in zip(heights, heights[1:], strict=False)]
    assert rises == pytest.approx([v.drop_m / 6] * 6)
    # the stairs between floors: RISERS_UP risers, each a tread deep
    foot = 19 - (RISERS_UP - 1) * TREAD
    heights = [c.ground(33, foot - TREAD / 2 + i * TREAD, f + i * r) for i in range(RISERS_UP + 1)]
    assert [b - a for a, b in zip(heights, heights[1:], strict=False)] == pytest.approx(
        [r] * RISERS_UP
    )
    assert heights[-1] == pytest.approx(c.upper)
    # a room under the upper floor, and the upper floor's open edge at the lift
    assert c.ground(30, 22, f) == pytest.approx(f) and c.ground(30, 22) == pytest.approx(c.upper)
    assert c.ground(28.1, 19.2) == pytest.approx(c.upper) and c.ground(28.1, 18.8) == pytest.approx(
        f
    )
    assert not c.blocked(28.1, 19.1, CHAIR_HALF, c.upper)
    # the floor lane: low things on the pavement, 1 to 5 cm, and the bags and the carton
    flat = {"cable_1cm_across": 0.01, "cable_2cm_across": 0.02, "cable_2cm_slanted": 0.02}
    rounds = {x.name: x for x in c.rounds}
    for name, height in flat.items():
        x = rounds[name]
        assert x.z + x.half()[2] - p == pytest.approx(height)
    boxes = {b.name: b for b in c.boxes}
    for name, height in (("box_flat_3cm", 0.03), ("box_flat_5cm", 0.05), ("carton", 0.32)):
        assert boxes[name].z1 - p == pytest.approx(height)
    assert {"bag_flat_4cm", "backpack", "shopping_bag", "bottle"} <= set(rounds)
    assert {"pole_in_walk", "lamp_post_0", "bollard_0"} <= set(rounds)
    assert {
        "bench_west_seat",
        "bench_east_back",
        "cafe_chair_0_seat",
        "chair_hall_0_a_seat",
    } <= set(boxes)


@pytest.mark.parametrize("door", CITY.doors, ids=lambda d: d.name)
def test_a_hinged_door_says_push_on_the_side_it_opens_away_from(door):
    ax, ay = door.along
    # where the free end goes as the door opens: swing times anticlockwise
    moved = (-ay * door.swing, ax * door.swing)
    assert door.side("pull") == moved and door.side("push") == (-moved[0], -moved[1])
    model = next(m for m in ET.fromstring(to_sdf(CITY)).iter("model") if m.get("name") == door.name)
    low, high = (float(model.findtext(f"joint/axis/limit/{k}")) for k in ("lower", "upper"))
    assert sorted((low, high)) == pytest.approx(sorted((0.0, door.swing * DOOR_OPEN)))
    yaw = float(model.findtext("pose").split()[5])
    for v in model.iter("visual"):
        if not v.get("name").startswith("sign_"):
            continue
        word = v.get("name").removeprefix("sign_")
        assert v.findtext(".//albedo_map").endswith(f"sign_{word}.png")
        turn = yaw + float(v.findtext("pose").split()[5])  # the way the plate faces
        assert (round(math.cos(turn)), round(math.sin(turn))) == door.side(word)
        x, y = (float(n) for n in v.findtext("pose").split()[:2])
        assert abs(y) > 0.025 and 0 < x < DOOR_L  # proud of the leaf, on its face
    # shut, the leaf fills the doorway but for the play, and nothing stands in it
    x0, x1, y0, y1 = door.leaf()
    assert max(x1 - x0, y1 - y0) == pytest.approx(DOOR_L)
    assert CITY.in_the_way((x0, x1, y0, y1), door.z) == []
    assert CHAIR_WIDTH < DOOR_L


def test_the_signs_say_their_words():
    shown = {name: city_art.pixels(city_art.sign(name))[2] for name in city_art.SIGNS}
    assert len(set(shown.values())) == 3
    for words, _, _ in city_art.SIGNS.values():
        assert set(words) <= set(city_art.FONT)
    plate = city_art.quad(0.5, 0.25)
    assert "vn 1 0 0" in plate and "v 0 -0.25 -0.125" in plate


def test_glass_shuts_the_corridor_and_only_the_camera_sees_it():
    glass = [b for b in CITY.boxes if b.glass]
    assert {b.name for b in glass} == {"glass_wall_s", "glass_door", "glass_wall_n"}
    assert all(b.collide for b in glass)
    assert CITY.blocked(21.01, 15.5, CHAIR_HALF, CITY.floor)
    flags = [v.findtext("visibility_flags") for v in ET.fromstring(to_sdf(CITY)).iter("visual")]
    assert flags.count(str(GLASS_FLAG)) == 3


def test_the_dark_room_is_roofed_and_lined_black():
    boxes = {b.name: b for b in CITY.boxes}
    roof = boxes["dark_room_roof"]
    assert (roof.x0, roof.x1, roof.y0, roof.y1) == pytest.approx((-0.1, 6.1, 5.9, 14.1))
    linings = [b for b in CITY.boxes if b.name.startswith("dark_") and b.material == "dark"]
    assert len(linings) == 7 and not any(b.collide for b in linings)
    zx0, zx1, zy0, zy1 = CITY.zones["dark_room"]
    x, y = CITY.starts["dark_room"][:2]
    assert zx0 < x < zx1 and zy0 < y < zy1


def test_the_lift_rides_clear_from_the_floor_to_the_upper_floor():
    c = CITY
    x0, x1, y0, y1 = c.lift
    assert x1 - x0 > CHAIR_WIDTH and y1 - y0 > CHAIR_LENGTH
    assert 0 < x0 - LIFT_X[0] < 0.05 and 0 < LIFT_Y[1] - y1 < 0.05  # a gap, and a narrow one
    # nothing standing still is in the platform's way, from under it to a metre and a half over
    # its top stop
    for b in c.boxes:
        if b.collide and b.x0 < x1 and b.x1 > x0 and b.y0 < y1 and b.y1 > y0:
            assert b.z1 <= c.floor - 0.1 + 1e-9 or b.z0 >= c.upper + 1.5, b.name
    model = next(m for m in ET.fromstring(to_sdf(c)).iter("model") if m.get("name") == "city_lift")
    assert float(model.findtext("joint/axis/limit/upper")) == pytest.approx(c.upper - c.floor)
    top = float(model.findtext("pose").split()[2]) + 0.05
    assert top == pytest.approx(c.floor)


def test_people_walk_on_open_ground():
    c = CITY
    for w in c.walkers:
        for (x0, y0), (x1, y1) in zip(w.path, w.path[1:], strict=False):
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.25))
            for i in range(n + 1):
                x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
                assert not c.blocked(x, y, 0.3, c.ground(x, y)), (w.name, x, y)


def test_the_command_line(capsys, tmp_path):
    assert main(["--start", "before_lift", "--walkers"]) == 0
    out = capsys.readouterr().out
    assert "<actor" in out and "<actor" not in to_sdf(CITY)
    x, y, _, ground = CITY.starts["before_lift"]
    pose = ET.fromstring(out).find("world/include/pose").text.split()
    assert [float(v) for v in pose[:3]] == pytest.approx([x, y, ground + CHAIR_Z], abs=1e-3)
    with pytest.raises(SystemExit):
        main(["--start", "the moon"])
    capsys.readouterr()
    # --ready with nothing fetched: the plain city, and a line that says what to do
    assert main(["--ready", str(tmp_path)]) == 0
    said = capsys.readouterr()
    assert said.out == to_sdf(build())
    assert "fetch_city_assets.py" in said.err and "AWS small house" in said.err


HOUSE = """<sdf version='1.6'><world name='default'>
  <model name='FloorB_01_001'><static>true</static>
    <include><uri>model://aws_robomaker_residential_FloorB_01</uri></include>
    <pose>1 2 0 0 0 1.5</pose></model>
  <model name='P'><include><uri>model://aws_robomaker_residential_PortraitA_01</uri></include></model>
  <model name='C'><include><uri>model://aws_robomaker_residential_RoomCeiling_01</uri></include>
  </model>
  <model name='D'><include><uri>model://aws_robomaker_residential_Door_01</uri></include></model>
  <model name='E'><include><uri>model://something_else</uri></include></model>
</world></sdf>"""


def test_the_fetched_house_is_placed_on_the_ready_lot(capsys, tmp_path):
    from mana_sim.city import HOUSE_AT

    assert house_includes(HOUSE, 0.12).count("<include>") == 1
    (tmp_path / "house" / "worlds").mkdir(parents=True)
    (tmp_path / "house" / "worlds" / "small_house.world").write_text(HOUSE)
    (tmp_path / "house" / "COMPLETE").write_text("x\n")
    assert main(["--ready", str(tmp_path)]) == 0
    said = capsys.readouterr()
    assert "GZ_SIM_RESOURCE_PATH" in said.err and "stairwell" in said.err
    world = ET.fromstring(said.out).find("world")
    floor = next(i for i in world.findall("include") if i.findtext("name") == "house_FloorB_01_0")
    pose = [float(v) for v in floor.findtext("pose").split()]
    assert pose == pytest.approx([HOUSE_AT[0] + 1, HOUSE_AT[1] + 2, CITY.plaza, 0, 0, 1.5])
    assert floor.findtext("static") == "true"
