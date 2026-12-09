"""The 5-floor campus world (mana_sim.campus_world), its traffic and its model fetcher. No ROS,
no Gazebo, no downloads: the world is built with plain boxes in place of the Fuel models."""

import io
import math
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import pytest
from mana_sim.campus_traffic import Traffic, blocked, on_crossing
from mana_sim.campus_world import (
    CROSSINGS,
    KINDS,
    LEVELS,
    MOVERS,
    RISE,
    RISERS,
    STOREY,
    Walker,
    build,
    level_bounds,
    level_z,
    mover_pose,
    occupancy,
    rooms,
    to_sdf,
)

from mana_sim import campus_fetch, campus_world

CONFIG = Path(__file__).parents[1] / "config" / "campus5"


@pytest.fixture(scope="module")
def site():
    return build()


@pytest.fixture(scope="module")
def world(site):
    return ET.fromstring(to_sdf(site)).find("world")


def test_the_world_parses_with_its_parts(world):
    assert world.get("name") == "campus5"
    names = {m.get("name") for m in world.findall("model")}
    assert {"campus_static", "glass", "elevator", "furniture_level0"} <= names
    assert len(world.findall("actor")) >= 15  # people walking and standing, inside and out
    assert world.find("light[@name='sun']/cast_shadows").text == "false"  # for speed
    shaded = ET.fromstring(to_sdf(build(), shadows=True)).find("world")
    assert shaded.find("light[@name='sun']/cast_shadows").text == "true"
    lights = [light.get("name") for light in world.findall("light")]
    assert len(lights) == len(set(lights))
    models = [m.get("name") for m in world.findall("model")]
    assert len(models) == len(set(models))


def test_every_floor_has_six_to_ten_classrooms_a_lab_and_toilets():
    for k in range(LEVELS):
        kinds = [r.kind for r in rooms(k)]
        assert 6 <= kinds.count("classroom") <= 10
        assert (
            "lab" in kinds and kinds.count("toilets") == 2 and "stairs" in kinds and "lift" in kinds
        )
    assert "lobby" in [r.kind for r in rooms(0)]


def test_doors_include_narrow_ones_and_wide_enough_ones_for_the_robot():
    widths = {r.key: r.door[1] - r.door[0] for r in rooms(1) if r.door}
    assert min(widths.values()) < 0.9  # the store and the toilets
    assert all(widths[k] >= 1.19 for k in "ABCDEFGH")  # classrooms take a 0.85 m wide robot


def test_two_flights_of_equal_risers_make_each_storey():
    assert 2 * RISERS * RISE == pytest.approx(STOREY)
    assert 0.15 <= RISE <= 0.19


def test_the_lift_stops_at_every_level(world):
    lift = world.find("model[@name='elevator']")
    floors = sorted(
        link.get("name") for link in lift.findall("link") if link.get("name").startswith("floor_")
    )
    assert floors == [f"floor_{i}" for i in range(LEVELS + 1)]
    doors = [j.get("name") for j in lift.findall("joint") if j.get("name").startswith("door_")]
    assert len(doors) == LEVELS + 1
    assert lift.find("plugin[@name='gz::sim::systems::Elevator']") is not None
    for link in lift.findall("link"):
        if link.get("name").startswith("floor_"):
            z = float(link.find("pose").text.split()[2])
            assert z == pytest.approx(level_z(int(link.get("name")[6:])) - level_z(0))


def test_destinations_are_free_cells_on_their_level(site):
    grids = {k: occupancy(site, k) for k in range(LEVELS + 1)}
    assert len(site.places) > 80
    for name, p in site.places.items():
        if "hazard" in p["kind"]:
            continue  # beside a stair edge, a closed door, a cable: placed at the hazard
        x0, _x1, _y0, y1 = level_bounds(p["level"])
        g = grids[p["level"]]
        j, i = int((y1 - p["y"]) / 0.05), int((p["x"] - x0) / 0.05)
        assert g[j, i] == 254, name
    for k in range(LEVELS):
        assert f"room_{(k + 1) * 100 + 1}" in site.places
    assert {"bus_stop", "entrance_main", "car_park", "roof", "lift_3"} <= set(site.places)


def test_the_stairs_and_the_road_are_obstacles_and_the_crossings_are_free(site):
    g0, g2 = occupancy(site, 0), occupancy(site, 2)

    def cell(g, k, x, y):
        x0, _x1, _y0, y1 = level_bounds(k)
        return g[int((y1 - y) / 0.05), int((x - x0) / 0.05)]

    assert cell(g2, 2, 3.0, 11.0) == 0  # the down flight on floor 3
    assert cell(g0, 0, 40.0, -10.0) == 0  # the road
    assert cell(g0, 0, CROSSINGS[0], -10.0) == 254  # the zebra crossing
    assert cell(g0, 0, CROSSINGS[0], -6.0) == 254  # its curb cut
    assert cell(g0, 0, 40.0, -6.0) == 0  # the kerb elsewhere


def test_the_committed_maps_and_destinations_are_the_generated_ones(tmp_path, site):
    campus_world.write_maps(site, tmp_path)
    campus_world.write_destinations(site, tmp_path / "destinations.yaml")
    for f in sorted(tmp_path.iterdir()):
        assert pixels((CONFIG / f.name).read_bytes()) == pixels(f.read_bytes()), f.name


def pixels(data: bytes) -> bytes:
    """A PNG's header and uncompressed image data (zlib versions may compress differently);
    other files as they are."""
    if not data.startswith(b"\x89PNG"):
        return data
    out, i, idat = b"", 8, b""
    while i < len(data):
        n = int.from_bytes(data[i : i + 4], "big")
        tag, body = data[i + 4 : i + 8], data[i + 8 : i + 8 + n]
        if tag == b"IHDR":
            out += body
        elif tag == b"IDAT":
            idat += body
        i += 12 + n
    return out + zlib.decompress(idat)


def test_every_model_used_is_fetched(site):
    used = {kind for _k, kind, *_ in site.furniture} | {kind for _n, kind, *_ in site.statics}
    used |= {m.kind for m in MOVERS} | {m.rider for m in MOVERS if m.rider}
    used |= {w.skin for w in site.walkers} | {"actor_walk"}
    used.discard("teacher_desk")  # the desk, larger
    assert used <= set(campus_fetch.MODELS)
    assert set(KINDS) - {"teacher_desk"} <= set(campus_fetch.MODELS)


def test_a_walker_loops_and_turns_on_the_spot():
    w = Walker("w", "kid_walk", [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)], 2.0)
    track = w.track()
    assert track[0][1:3] == (0.0, 0.0) and track[-1][1:3] == (0.0, 0.0)
    assert [t for t, *_ in track] == sorted(t for t, *_ in track)
    assert w.where(2.5) == pytest.approx((5.0, 0.0))
    assert w.where(track[-1][0] + 2.5) == pytest.approx((5.0, 0.0))  # it loops


def test_movers_wrap_and_cars_wait_for_people_on_a_crossing():
    car = MOVERS[0]
    x, y, _ = mover_pose(car, 0.0)
    assert (x, y) == pytest.approx(car.line[0])
    length = math.dist(*car.line)
    assert mover_pose(car, length + 1.0)[0] == pytest.approx(car.line[0][0] - 1.0)
    # westbound car 10 m east of the stop line of the crossing at x 60
    d = car.line[0][0] - (CROSSINGS[1] + 2.0 + 3.0 + 10.0)
    assert blocked(car, d, [(CROSSINGS[1], -10.0)])
    assert not blocked(car, d, [(CROSSINGS[1], 5.0)])  # well back on the plaza
    assert not blocked(car, d, [(CROSSINGS[0], -10.0)])  # the other crossing, far ahead
    assert blocked(car, d, [(mover_pose(car, d)[0] - 6.0, -12.0)])  # in its lane ahead
    assert on_crossing(CROSSINGS[0], -6.5) == CROSSINGS[0]
    cyclist = [m for m in MOVERS if not m.car][0]
    assert not blocked(cyclist, 0.0, [mover_pose(cyclist, 3.0)[:2]])


def test_traffic_moves_in_simulation_time_and_stops_for_a_robot_ahead():
    t = Traffic(walkers=[])
    first = {n: (x, y) for n, x, y, _z, _yaw in t.step(0.0, [])}
    after = {n: (x, y) for n, x, y, _z, _yaw in t.step(0.4, [])}
    assert first["car_westbound"][0] - after["car_westbound"][0] == pytest.approx(
        0.4 * MOVERS[0].speed
    )
    assert "cyclist_rider" in after
    x, y = after["car_westbound"]
    stopped = {n: (a, b) for n, a, b, _z, _yaw in t.step(0.8, [(x - 5.0, y)])}
    assert stopped["car_westbound"] == pytest.approx(after["car_westbound"])


def test_the_fetcher_refuses_unsafe_zips_and_points_sdf_at_its_own_folder(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        campus_fetch.unzip_safely(buf.getvalue(), tmp_path)
    assert not (tmp_path.parent / "evil.txt").exists()
    sdf = "<uri>model://Prius Hybrid/meshes/Hybrid.obj</uri><uri>meshes/x.dae</uri>"
    assert (
        campus_fetch.own_folder_refs(sdf, "prius")
        == "<uri>model://prius/meshes/Hybrid.obj</uri><uri>meshes/x.dae</uri>"
    )
    assert all(len(v) == 2 for v in campus_fetch.MODELS.values())


def _fake_fuel(monkeypatch, fail_zip_times):
    """Fuel stubbed: a CC0 record and a one-file model zip; the zip fails the first n times."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("model.sdf", "<sdf><model name='x'><link name='l'/></model></sdf>")
    calls = {"zip": 0}

    def get(url, timeout=300):
        if url.endswith(".zip"):
            calls["zip"] += 1
            if calls["zip"] <= fail_zip_times:
                raise TimeoutError("The read operation timed out")
            return buf.getvalue()
        return b'{"license_name": "Creative Commons Zero v1.0 Universal", "version": 1}'

    monkeypatch.setattr(campus_fetch, "get", get)


def test_a_failed_download_can_be_retried(tmp_path, monkeypatch):
    _fake_fuel(monkeypatch, fail_zip_times=1)
    assert campus_fetch.main([str(tmp_path), "--only", "prius"]) == 1
    assert not (tmp_path / ".tmp_prius").exists() and not (tmp_path / "prius").exists()
    assert campus_world.missing_models(tmp_path)  # the generator would refuse this folder
    assert campus_fetch.main([str(tmp_path), "--only", "prius"]) == 0
    assert (tmp_path / "prius" / "model.sdf").exists()
    (tmp_path / ".tmp_hatchback" / "meshes").mkdir(parents=True)  # left by a killed run
    assert campus_fetch.main([str(tmp_path), "--only", "hatchback"]) == 0
    assert not (tmp_path / ".tmp_hatchback").exists()
    assert "prius" not in campus_world.missing_models(tmp_path)
    with pytest.raises(SystemExit):  # the generator stops on a partly fetched folder
        campus_world.main(["--out", str(tmp_path / "w"), "--models", str(tmp_path)])


def _body(kind, x, y, yaw):
    """A car's footprint as (x0, x1, y0, y1), for cars driving along x."""
    bx0, bx1, by0, by1, _h = KINDS[kind].box
    if math.cos(yaw) < 0:
        bx0, bx1, by0, by1 = -bx1, -bx0, -by1, -by0
    return x + bx0, x + bx1, y + by0, y + by1


def test_the_cars_never_drive_into_each_other_while_one_waits_for_a_robot():
    for robot in ([(CROSSINGS[0], -10.0)], []):
        t = Traffic()
        cars = [m for m in MOVERS if m.car]
        for i in range(int((120 if robot else 1200) / 0.1)):
            placed = {n: (x, y, yaw) for n, x, y, _z, yaw in t.step(i * 0.1, robot)}
            a, b = (_body(m.kind, *placed[m.name]) for m in cars)
            overlap = (
                min(a[1], b[1]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[2], b[2]) > 0
            )
            assert not overlap, (i * 0.1, a, b)


def test_a_car_waits_for_a_robot_right_at_its_front():
    car = MOVERS[0]
    d = 20.0  # away from both crossings (it starts at x 95, going west)
    x, y, _ = mover_pose(car, d)
    for gap in (0.5, 1.5, 1.9, 2.5, 8.0):
        assert blocked(car, d, [(x - gap, y)]), gap
    assert not blocked(car, d, [(x + 1.0, y)])  # behind it
    assert blocked(car, d, [], [(x - 9.0, y)])  # another car close ahead


def test_every_drop_beside_a_ramp_or_curb_cut_is_an_obstacle(site):
    g0 = occupancy(site, 0)

    def cell(x, y):
        x0, _x1, _y0, y1 = level_bounds(0)
        return g0[int((y1 - y) / 0.05), int((x - x0) / 0.05)]

    for c in CROSSINGS:
        for side in (c - 1.5, c + 1.5):
            assert cell(side, -5.0) == 0 and cell(side, -15.0) == 0  # the curb cuts' sides
        assert cell(c, -5.0) == 254  # the cut itself
    assert cell(27.8, 3.58) == 0  # the entrance ramp's open south side
    assert cell(-13.0, 2.0) == 0 and cell(-13.0, 4.5) == 0  # the car park ramp's sides
    assert cell(-13.0, 3.25) == 254


def test_each_landing_has_a_sill_over_the_lifts_running_clearance(world):
    """Gazebo, 9 Dec: the all-round cameras saw down the shaft through the 2 cm slit between the
    floor's edge and the cabin, and the gate held the chair in the doorway as at an edge. A sill
    the cameras see covers it on every landing; it has no collision (the cabin passes it)."""
    from mana_sim.campus_world import CABIN, LIFT

    lift = world.find("model[@name='elevator']")
    cy = (CABIN[2] + CABIN[3]) / 2
    for i in range(LEVELS + 1):
        link = lift.find(f"link[@name='floor_{i}']")
        sill = link.find("visual[@name='sill_v']")
        assert sill is not None and link.find("collision[@name='sill_c']") is None
        _x, y, z = map(float, sill.find("pose").text.split()[:3])
        sx, sy, sz = map(float, sill.find("geometry/box/size").text.split())
        assert y - sy / 2 <= CABIN[2] - 0.02 - cy + 1e-6  # the slit, from the floor's edge
        assert y + sy / 2 >= CABIN[2] - cy - 1e-6  # to the cabin's
        assert z + sz / 2 == pytest.approx(0.0)  # level with the floor
        assert sx >= CABIN[1] - CABIN[0]  # across the cabin's width at least
        assert LIFT[0] < LIFT[1]
