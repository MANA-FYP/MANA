"""The city's occupancy map for Nav2 (#382), from the generator's geometry, no Gazebo."""

import pytest

from mana_sim import city, city_map

pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def default():
    return city_map.grid(city.build())


def test_levels_connect_by_their_ramps(default):
    """The street, the plaza, the terrace, the building's floor: one free world, by the ramps."""
    for x, y, ground in [
        (-8.0, -11.0, 0.0),  # the street start
        (-2.0, 2.5, 0.12),  # the plaza start
        (-1.0, -6.4, None),  # on the kerb ramp
        (-26.5, 20.0, 1.12),  # the terrace, up its ramp
        (12.0, 9.5, 0.63),  # the lobby, up the entrance ramp
        (3.5, 9.6, 0.63),  # the dark room
        (4.0, 19.0, 0.63),  # the hall
    ]:
        assert default.value(x, y) == city_map.FREE, (x, y)
        if ground is not None:
            assert default.ground_at(x, y) == pytest.approx(ground, abs=0.02), (x, y)


def test_wheel_barriers_are_occupied(default):
    """The curb's line, the brink of the pit and the terrace, the first risers: lethal."""
    for x, y in [
        (-8.0, -7.0),  # the curb between the street and the pavement
        (33.0, -7.0),  # the pavement's brink over the pit at the road's end
        (10.0, 5.4),  # the entrance steps' first riser
        (18.0, 26.0),  # the stairs down at the north door
        (-26.5, 26.0),  # the terrace's drop
        (0.0, 10.0),  # the building's west wall
        (29.6, -13.0),  # a barrier post at the road's end
    ]:
        assert default.value(x, y) == city_map.OCCUPIED, (x, y)


def test_what_the_lidar_cannot_see_is_not_in_the_map(default):
    """Glass, things on the floor, the doors: free, so Nav2 plans through or over them and
    MANA's own stops stay the only protection (as on the campus, #78)."""
    assert default.value(21.0, 15.5) == city_map.FREE  # the shut glass door
    assert default.value(-27.0, 0.0) == city_map.FREE  # the 1 cm cable on the floor lane
    d = next(d for d in city.build().doors if d.name == "door_office")
    x0, x1, y0, y1 = d.leaf()
    assert default.value((x0 + x1) / 2, (y0 + y1) / 2) == city_map.FREE


def test_unreached_ground_is_unknown(default):
    assert default.value(33.0, -10.0) == city_map.UNKNOWN  # the pit's bottom
    assert default.value(33.0, 11.8) == city_map.FREE  # before the building's flight
    # the upper floor itself is above GROUND_MAX_M: never ground; the map keeps the room below
    assert default.ground_at(30.0, 25.0) == pytest.approx(0.63, abs=0.02)


def test_a_varied_city_keeps_the_barriers():
    m = city_map.grid(city.build(city.Variation.from_seed(7)))
    assert m.value(-8.0, -7.0) == city_map.OCCUPIED  # the curb, whatever its height
    assert m.value(-1.0, -6.4) == city_map.FREE  # the kerb ramp still connects
    assert m.value(-8.0, -11.0) == city_map.FREE


def test_written_map_reads_back(tmp_path, default):
    pgm, yml = city_map.write(default, str(tmp_path / "city"))
    header = open(pgm, "rb").read(20).split(b"\n")
    assert header[0] == b"P5"
    nx, ny = (int(v) for v in header[1].split())
    assert (nx, ny) == default.cells.shape
    text = open(yml).read()
    assert "image: city.pgm" in text
    assert f"resolution: {default.resolution}" in text
    assert f"origin: [{default.x0}, {default.y0}, 0.0]" in text
    size = len(open(pgm, "rb").read())
    assert size == len(b"\n".join(header[:3])) + 1 + nx * ny
