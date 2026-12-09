"""Position and path from the phone (#129): steps, compass heading and GPS, on made-up walks
whose answer is known."""

import math
import random
from dataclasses import replace

import pytest

from demo.navigation import Fix, Navigator, Step, StepCounter, Track, compass_heading

G = 9.81
RATE = 30.0  # readings a second, as the phone page sends them


def walk(seconds, cadence=1.8, swing=3.0, noise=0.15, seed=1, t0=0.0):
    """Acceleration of a person walking with the phone in hand: one rise and fall per step, on
    an axis that changes as the hand turns (the counter uses the size only)."""
    rnd = random.Random(seed)
    for i in range(int(seconds * RATE)):
        t = t0 + i / RATE
        m = G + swing / 2 * math.sin(2 * math.pi * cadence * t) + rnd.gauss(0, noise)
        tilt = 0.3 * math.sin(0.2 * t)
        yield t, m * math.sin(tilt), 0.0, m * math.cos(tilt)


def still(seconds, noise=0.15, seed=2, t0=0.0):
    rnd = random.Random(seed)
    for i in range(int(seconds * RATE)):
        yield t0 + i / RATE, rnd.gauss(0, noise), rnd.gauss(0, noise), G + rnd.gauss(0, noise)


def count(readings, counter=None):
    counter = counter or StepCounter()
    return [s for r in readings if (s := counter.add(*r)) is not None]


# ---- steps


def test_a_walk_of_20_s_at_1_8_steps_a_second_counts_36_steps():
    steps = count(walk(20.0))
    assert abs(len(steps) - 36) <= 1  # the first one is lost while gravity is found


@pytest.mark.parametrize("cadence", [1.2, 1.6, 2.2])
def test_slow_and_fast_walks_count_every_step(cadence):
    assert abs(len(count(walk(20.0, cadence=cadence))) - 20 * cadence) <= 1


def test_a_phone_held_still_counts_no_steps():
    assert count(still(30.0)) == []


def test_a_gap_in_the_readings_does_not_make_a_step():
    counter = StepCounter()
    count(still(5.0), counter)
    assert count(still(5.0, t0=20.0), counter) == []  # 15 s with nothing, then still again


def test_steps_count_again_at_once_when_the_phone_page_is_reloaded():
    # a reloaded page's clock starts again at 0; the walk before it went on to 60 s
    counter = StepCounter()
    count(walk(60.0), counter)
    again = count(walk(10.0, seed=3), counter)
    assert abs(len(again) - 18) <= 1


def test_a_reading_that_is_not_a_number_is_skipped_and_steps_go_on():
    """JSON lets NaN and Infinity through. One such reading made the followed gravity NaN, and
    no step was counted again for the session (#492)."""
    counter = StepCounter()
    count(walk(10.0), counter)
    assert counter.add(10.0, float("nan"), 0.0, G) is None
    assert counter.add(10.01, 0.0, float("inf"), G) is None
    assert math.isfinite(counter.gravity)
    again = count(walk(20.0, seed=3, t0=10.0 + 1 / RATE), counter)
    assert abs(len(again) - 36) <= 1


def test_step_length_is_longer_for_a_stronger_swing_and_stays_in_bounds():
    soft = count(walk(10.0, swing=2.4))
    hard = count(walk(10.0, swing=6.0))
    mean = lambda steps: sum(s.length_m for s in steps) / len(steps)  # noqa: E731
    assert 0.3 <= mean(soft) < mean(hard) <= 1.0


def with_turn(readings, dps):
    """The same readings, with the gyroscope's turn rate added."""
    return [(*r, dps) for r in readings]


def test_a_walk_holding_the_phone_steady_counts_its_steps():
    # on our phone a walk with it held in front turned it about 15 deg/s
    assert abs(len(count(with_turn(walk(20.0), 15.0))) - 36) <= 1


def test_a_hand_waving_the_phone_at_a_walkers_pace_counts_no_steps():
    # waving turned it about 210 deg/s; the swing alone looks like a brisk walk
    assert count(with_turn(walk(20.0, swing=6.0), 210.0)) == []


def test_without_a_gyroscope_every_step_counts_as_before():
    assert abs(len(count(with_turn(walk(20.0), None))) - 36) <= 1


def test_a_gentle_walk_is_counted():
    # a swing of 1 m/s^2: the 0.6 threshold of before missed most of these steps
    assert abs(len(count(walk(20.0, swing=1.0, noise=0.05))) - 36) <= 2


def test_a_walk_of_known_length_sets_the_step_length():
    counter = StepCounter()
    steps = count(walk(20.0), counter)
    counter.calibrate(steps, walked_m=25.0)
    again = count(walk(20.0, seed=3), StepCounter(k=counter.k))
    assert sum(s.length_m for s in again) == pytest.approx(25.0, rel=0.05)


# ---- heading


@pytest.mark.parametrize(
    "alpha, beta, gamma, heading",
    [
        (0, 0, 0, 0),  # flat, top edge to the north
        (90, 0, 0, 270),  # flat, turned left: alpha counts anticlockwise
        (270, 0, 0, 90),
        (0, 90, 0, 0),  # upright, the back camera looks north
        (90, 90, 0, 270),
        (180, 80, 0, 180),
        (0, 60, 0, 0),  # tilted down at the floor ahead, as for the camera
    ],
)
def test_the_compass_heading_from_the_phone_orientation(alpha, beta, gamma, heading):
    got = compass_heading(alpha, beta, gamma)
    assert min(abs(got - heading), 360 - abs(got - heading)) < 0.5


# ---- the track


def walk_legs(nav, legs, step_m=0.7, t0=0.0, every=0.55):
    """Walk straight legs of (heading, steps); returns the time at the end."""
    t = t0
    for heading, n in legs:
        nav.on_orientation(None, None, None, compass=heading)
        for _ in range(n):
            t += every
            nav.track.on_step(Step(t, step_m), t)
    return t


def test_a_square_walked_on_steps_ends_where_it_started():
    nav = Navigator()
    walk_legs(nav, [(0, 20), (90, 20), (180, 20), (270, 20)])
    v = nav.view(50.0)
    assert math.hypot(v["x"], v["y"]) < 0.01
    assert v["steps"] == 80 and v["distance_m"] == pytest.approx(56.0, abs=0.1)
    assert v["source"] == "steps" and v["lat"] is None  # no GPS yet, so no latitude
    xs = [p[0] for p in v["path"]]
    assert max(xs) == pytest.approx(14.0, abs=0.1)  # 20 steps of 0.7 m to the east


def test_steps_with_no_heading_yet_are_counted_but_do_not_move():
    track = Track()
    track.on_step(Step(1.0, 0.7), 1.0)
    assert (track.steps, track.x, track.y) == (1, 0.0, 0.0)


def fix_at(track, e, n, t, acc=5.0, origin=(31.5204, 74.3587)):
    """A GPS fix e metres east and n metres north of origin."""
    lat = origin[0] + math.degrees(n / 6_371_000.0)
    lon = origin[1] + math.degrees(e / (6_371_000.0 * math.cos(math.radians(origin[0]))))
    return Fix(t, lat, lon, acc)


def test_the_first_good_fix_ties_the_track_to_the_earth_where_the_person_is():
    nav = Navigator()
    walk_legs(nav, [(90, 10)])  # 7 m east before GPS
    fix = fix_at(nav.track, 0, 0, 10.0)
    assert nav.on_gps(fix)
    lat, lon = nav.track.latlon()
    assert (lat, lon) == pytest.approx((fix.lat, fix.lon), abs=1e-7)
    assert nav.track.x == pytest.approx(7.0)  # the path so far is kept


def test_outdoors_the_track_follows_gps_and_indoors_it_carries_on_from_steps():
    nav = Navigator()
    origin = (31.5204, 74.3587)
    nav.on_gps(Fix(0.0, *origin, 4.0))
    # outdoors: walk north with GPS agreeing
    t = 0.0
    nav.on_orientation(None, None, None, compass=0)
    for i in range(1, 21):
        t = i * 0.55
        nav.track.on_step(Step(t, 0.7), t)
        if i % 2 == 0:
            assert nav.on_gps(fix_at(nav.track, 0.0, 0.7 * i, t, 4.0))
    assert nav.view(t)["source"] == "gps"
    assert nav.track.y == pytest.approx(14.0, abs=0.5)
    # into the building: GPS goes poor, so it is not used, and the steps carry on east
    assert not nav.on_gps(fix_at(nav.track, 30.0, 30.0, t + 0.5, 60.0))
    walk_legs(nav, [(90, 10)], t0=t + 4.0)
    v = nav.view(t + 10.0)
    assert v["source"] == "steps"
    assert (v["x"], v["y"]) == pytest.approx((7.0, 14.0), abs=0.5)
    assert v["distance_m"] == pytest.approx(21.0, abs=1.0)


def test_the_view_says_where_the_start_is_once_gps_has_said_it():
    track = Track()
    track.on_step(Step(0.5, 0.7), 0.5)
    assert track.view(1.0)["origin"] is None  # steps alone: the map has no anchor
    track.on_gps(Fix(1.0, 31.5204, 74.3587, 4.0))
    lat, lon = track.view(1.0)["origin"]
    # the first fix is where the person is now, so the start is that, less the steps walked
    assert (lat, lon) == pytest.approx(track._shift(31.5204, 74.3587, -track.x, -track.y))


def test_one_fix_far_off_is_refused_but_several_that_agree_move_the_track():
    track = Track()
    track.on_gps(fix_at(track, 0, 0, 0.0, 3.0))
    assert not track.on_gps(fix_at(track, 80, 0, 1.0, 3.0))  # 80 m in a second: a jump
    assert track.x == pytest.approx(0.0, abs=0.01)
    assert not track.on_gps(fix_at(track, 80, 0, 2.0, 3.0))
    assert track.on_gps(fix_at(track, 80, 0, 3.0, 3.0))  # the third in a row: it moved
    assert track.x == pytest.approx(80.0, abs=0.01)


def test_a_fix_with_an_accuracy_of_0_is_taken_as_good_to_a_metre():
    """The Geolocation API allows an accuracy of 0 (mock locations send it). It made the
    variance 0: a second fix at the same time divided 0 by 0, and every later one was refused
    as a jump (#491)."""
    track = Track()
    assert track.on_gps(fix_at(track, 0, 0, 10.0, 0.0))
    assert track.var == pytest.approx(1.0)
    assert track.on_gps(fix_at(track, 0, 0, 10.0, 0.0))  # the same time: no division by 0
    assert track.on_gps(fix_at(track, 1, 0, 11.0, 0.0))  # a metre on, a second later
    assert len(track.refused) == 0 and track.x > 0.3


def test_a_fix_that_is_not_a_number_is_not_taken():
    """JSON allows NaN: a NaN accuracy or place made the position NaN for good (review of #498)."""
    for bad in ({"accuracy_m": float("nan")}, {"lat": float("nan")}, {"t": float("inf")}):
        track = Track()
        assert track.on_gps(Fix(0.0, 31.5204, 74.3587, 4.0))
        f = Fix(1.0, 31.52041, 74.3587, 4.0)
        assert not track.on_gps(replace(f, **bad))
        assert track.on_gps(Fix(2.0, 31.52042, 74.3587, 4.0))
        assert math.isfinite(track.x) and math.isfinite(track.y) and math.isfinite(track.var)


def test_a_track_put_right_by_gps_adds_no_distance_but_the_walk_on_does():
    # steps indoors drift 60 m from where the person is; outside, GPS puts the track right
    nav = Navigator()
    nav.on_gps(Fix(0.0, 31.5204, 74.3587, 4.0))
    walk_legs(nav, [(90, 20)], t0=1.0)  # 20 steps east, 14 m
    walked, x = nav.track.distance_m, nav.track.x
    t = 20.0
    for i in range(3):
        nav.on_gps(fix_at(nav.track, x, 60.0, t + i, 3.0))
    assert nav.track.y == pytest.approx(60.0, abs=0.5)  # the track is where GPS says
    assert nav.track.distance_m == pytest.approx(walked, abs=0.75)  # the jump was not walked
    walk_legs(nav, [(90, 10)], t0=t + 4.0)
    assert nav.track.distance_m == pytest.approx(walked + 7.0, abs=1.0)


@pytest.mark.parametrize("accuracy", [5.0, 10.0])
def test_a_device_rolling_with_no_steps_counts_its_travel(accuracy):
    # Waqas's case on #150: a chair rolls north at 1.1 m/s for 2 minutes, one fix a second; its
    # fixes leave the gate and the track follows by the agreeing-fixes jump. That is travel.
    track = Track()
    for i in range(121):
        track.on_gps(fix_at(track, 0.0, 1.1 * i, float(i), accuracy))
    assert track.y > 110.0
    assert track.distance_m == pytest.approx(track.y, abs=1.0)


def test_far_fixes_scattered_in_different_directions_do_not_move_the_track():
    # multipath while standing: three far fixes that do not agree with each other (Waqas, #137)
    track = Track()
    track.on_gps(fix_at(track, 0, 0, 0.0, 5.0))
    for i, (e, n) in enumerate([(80, 0), (0, -90), (-70, 40), (80, 0), (0, -90)]):
        assert not track.on_gps(fix_at(track, e, n, 1.0 + i, 10.0))
    assert math.hypot(track.x, track.y) < 0.01 and track.distance_m == 0.0


def test_after_scattered_fixes_three_that_agree_still_move_it():
    track = Track()
    track.on_gps(fix_at(track, 0, 0, 0.0, 5.0))
    track.on_gps(fix_at(track, 0, -90, 1.0, 10.0))  # one outlier first
    for i, e in enumerate([60, 62, 59]):  # then the person really is 60 m east
        moved = track.on_gps(fix_at(track, e, 1.0, 2.0 + i, 5.0))
    assert moved and track.x == pytest.approx(60.3, abs=0.1)


def test_a_gap_in_the_middle_of_a_swing_starts_over():
    counter = StepCounter()
    count(walk(5.0), counter)
    rising = [(5.0 + i / 30, 0.0, 0.0, G + 2.5) for i in range(4)]  # part of a rise, then a gap
    count(rising, counter)
    assert counter.above
    count([(9.0, 0.0, 0.0, G)], counter)  # 3.9 s later
    assert not counter.above and counter.pending is None


def test_a_still_person_on_gps_does_not_add_distance_from_the_gps_wander():
    track = Track()
    rnd = random.Random(4)
    for i in range(120):  # two minutes standing, the fix wandering by a few metres
        track.on_gps(fix_at(track, rnd.gauss(0, 2.5), rnd.gauss(0, 2.5), float(i), 5.0))
    assert track.distance_m < 10.0
    assert math.hypot(track.x, track.y) < 2.0


def test_the_speed_is_the_distance_over_the_last_seconds():
    nav = Navigator()
    t = walk_legs(nav, [(0, 20)], every=0.5)  # 0.7 m every 0.5 s: 1.4 m/s
    assert nav.track.speed(t) == pytest.approx(1.4, abs=0.15)
    assert nav.track.speed(t + 30.0) == 0.0  # standing since


def test_the_whole_chain_from_acceleration_to_position():
    nav = Navigator()
    nav.on_orientation(90.0, 0.0, 0.0)  # flat, top edge west
    for t, ax, ay, az in walk(10.0):
        nav.on_accel(t, ax, ay, az, now=t)
    v = nav.view(10.0)
    assert abs(v["steps"] - 18) <= 1
    assert v["x"] < -5.0 and abs(v["y"]) < 0.5  # walked west
    assert v["heading"] == 270


def test_shaking_faster_than_anyone_steps_is_not_counted():
    shaking = []
    for i in range(100):  # 10 s of a square wave at 5 Hz, as on a rough floor
        t = i / 10
        shaking.append((t, 0.0, 0.0, G + (6.0 if i % 2 else -6.0)))
    fine = [(i / 30, 0.0, 0.0, G + (3.0 if (i // 3) % 2 else -3.0)) for i in range(300)]
    assert count(shaking) == []
    assert count(fine) == []  # the same at 30 readings a second


# ---- marked places and the way back (#130)


def test_the_way_back_to_a_mark_as_a_clock_face():
    from demo.navigation import way_text

    nav = Navigator()
    nav.track.mark()
    walk_legs(nav, [(0, 20)])  # 14 m north, facing north
    assert way_text(nav.track.way_to()) == "The mark is 14 metres away, at 6 o'clock."
    nav.on_orientation(None, None, None, compass=90)  # turn to face east
    assert way_text(nav.track.way_to()) == "The mark is 14 metres away, at 3 o'clock."
    walk_legs(nav, [(180, 19)])  # back south, near the mark
    assert way_text(nav.track.way_to()) == "You are at the mark."


def test_the_way_back_without_a_compass_or_a_mark():
    from demo.navigation import way_text

    track = Track()
    assert way_text(track.way_to()) == "No mark yet. Say mark this place first."
    track.mark()
    track.x, track.y = 10.0, 10.0  # moved north-east, no compass
    assert way_text(track.way_to()) == "The mark is 14 metres to the south-west."


# ---- the way back along the path walked (#157)


def test_after_an_l_shaped_corridor_the_way_back_follows_it_not_the_straight_line():
    from demo.navigation import route_text

    nav = Navigator()
    nav.track.mark()
    walk_legs(nav, [(0, 20), (90, 15)])  # 14 m north, then 10.5 m east down a corridor
    legs = nav.track.route_back()
    assert [round(d) for d, _ in legs] == [10, 14]
    assert [round(b) for _, b in legs] == [270, 180]  # west, then south
    # facing east: the first leg is behind; then, walking west, south is a turn to the left
    assert route_text(legs, nav.track.heading) == (
        "Back along your path, the mark is 24 metres: 10 metres at 6 o'clock,"
        " then turn to 9 o'clock for 14 metres."
    )


def test_asking_again_on_the_way_gives_the_next_leg_from_there():
    from demo.navigation import route_text, way_text

    nav = Navigator()
    nav.track.mark()
    walk_legs(nav, [(0, 20), (90, 15), (270, 15)])  # back west to the corner, facing west
    legs = nav.track.route_back()
    assert len(legs) == 1 and round(legs[0][1]) == 180  # the corridor east and back is cut
    # one straight leg: the straight line says it, as before
    assert route_text(legs, nav.track.heading) is None
    assert way_text(nav.track.way_to()) == "The mark is 14 metres away, at 9 o'clock."


def test_a_detour_into_a_room_is_left_out_of_the_way_back():
    nav = Navigator()
    nav.track.mark()
    # north 7 m, into a room 5 m east and out again along the same line, north 7 m more
    walk_legs(nav, [(0, 10), (90, 7), (270, 7), (0, 10)])
    legs = nav.track.route_back()
    assert len(legs) == 1
    assert legs[0][0] == pytest.approx(14.0, abs=0.5) and round(legs[0][1]) == 180


@pytest.mark.parametrize("seed", range(20))
def test_a_wobbly_compass_still_gives_two_legs_for_an_l_shaped_walk(seed):
    # each step's heading off by a random 10 degrees (sd), each step 0.7 m give or take 5 cm
    rnd = random.Random(seed)
    nav, t = Navigator(), 0.0
    nav.track.mark()
    for heading, n in ((0, 30), (90, 25)):
        for _ in range(n):
            nav.on_orientation(None, None, None, compass=(heading + rnd.gauss(0, 10)) % 360)
            t += 0.55
            nav.track.on_step(Step(t, rnd.gauss(0.7, 0.05)), t)
    legs = nav.track.route_back()
    assert len(legs) == 2
    assert abs(legs[0][1] - 270) < 10 and abs(legs[1][1] - 180) < 15


def test_the_way_back_after_a_long_walk_does_not_hold_up_the_server():
    # the server waits while the route is built, a stop from the phone too (Waqas, #158): a
    # straight walk with a wobbly compass, about 4950 points between the mark and now
    import time

    rnd = random.Random(1)
    nav, t = Navigator(), 0.0
    nav.on_orientation(None, None, None, compass=0)
    nav.track.mark()
    for _ in range(4950):
        nav.on_orientation(None, None, None, compass=rnd.gauss(0, 8) % 360)
        t += 0.55
        nav.track.on_step(Step(t, 0.7), t)
    started = time.perf_counter()
    legs = nav.track.route_back()
    assert time.perf_counter() - started < 0.5  # 0.04 s here; 1.8 s scanning every pair
    assert len(legs) == 1 and abs(legs[0][1] - 180) < 5


def test_more_turns_are_counted_and_no_compass_gives_compass_directions():
    from demo.navigation import route_text

    track = Track()
    track.mark()
    for x, y in [(0, 5), (0, 10), (5, 10), (10, 10), (10, 15), (10, 20), (15, 20), (20, 20)]:
        track.x, track.y = float(x), float(y)  # a staircase walk north and east, no compass
        track._extend(0.0)
    legs = track.route_back()
    assert len(legs) == 4
    assert route_text(legs, None) == (
        "Back along your path, the mark is 40 metres: 10 metres to the west,"
        " then 10 metres to the south, then 2 more turns."
    )


def test_with_the_path_from_the_mark_no_longer_kept_it_is_the_straight_line():
    from demo.navigation import route_text

    nav = Navigator(track=Track(path_points=10))
    nav.track.mark()
    walk_legs(nav, [(0, 20)])  # 14 m: more than 10 points of 0.5 m
    assert nav.track.route_back() is None
    assert route_text(nav.track.route_back(), nav.track.heading) is None
    assert Track().route_back() is None  # nothing marked
    assert route_text([(0.8, 0.0), (0.7, 90.0)], 0.0) is None  # back at the mark: way_text says so


def test_the_middleware_says_the_way_back_along_the_path():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.track.mark()
    walk_legs(mw.nav, [(0, 20), (90, 15)])
    assert mw.way_back(now=30.0).startswith("Back along your path, the mark is 24 metres")


def test_a_walk_with_gps_is_saved_as_gpx_and_geojson():
    import json
    import xml.etree.ElementTree as ET

    from demo.navigation import to_geojson, to_gpx

    nav = Navigator()
    nav.on_gps(Fix(0.0, 31.5204, 74.3587, 4.0))
    nav.track.mark("door")
    walk_legs(nav, [(0, 10)])
    gpx = to_gpx(nav.track, wall_of=lambda t: 1_700_000_000.0 + t)
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    root = ET.fromstring(gpx.encode())
    pts = root.findall(".//g:trkpt", ns)
    assert len(pts) >= 10 and root.find(".//g:wpt/g:name", ns).text == "door"
    assert float(pts[-1].get("lat")) > 31.5204 + 6.5 / 111_000  # 7 m north
    assert pts[-1].find("g:time", ns).text.startswith("2023-11-14T")
    geo = json.loads(json.dumps(to_geojson(nav.track)))
    line, door = geo["features"]
    assert line["geometry"]["type"] == "LineString" and "crs_note" not in geo
    assert door["geometry"]["coordinates"] == [74.3587, 31.5204]  # longitude first


def test_a_walk_indoors_with_no_fix_has_no_gpx_and_says_its_geojson_is_in_metres():
    from demo.navigation import to_geojson, to_gpx

    nav = Navigator()
    walk_legs(nav, [(90, 10)])
    assert to_gpx(nav.track) is None
    geo = to_geojson(nav.track)
    assert geo["features"][0]["geometry"]["coordinates"][-1] == [7.0, 0.0]
    assert "metres east and north" in geo["crs_note"]


# ---- walk detection, and GPS while standing (our phone, 9 and 10 November)


def feed(nav, readings):
    for t, ax, ay, az in readings:
        nav.on_accel(t, ax, ay, az, now=t)


def test_a_walk_reaches_the_track_whole():
    nav = Navigator()
    feed(nav, walk(20.0))
    assert abs(nav.track.steps - 36) <= 1  # the first steps are held, then all counted


def test_lone_swings_of_a_hand_do_not_reach_the_track():
    # two swings, a pause, two swings...: the counter may take each for a step; no walk
    nav, t = Navigator(), 0.0
    for i in range(6):
        feed(nav, still(3.0, seed=10 + i, t0=t))
        feed(nav, walk(1.1, t0=t + 3.0, seed=20 + i))
        t += 4.1
    feed(nav, still(3.0, seed=30, t0=t))
    assert nav.track.steps == 0


def test_held_steps_let_go_at_a_pause_are_kept_as_dropped():
    """#469: the drop remembered on foot counts every step the counter gave. Held steps let go at
    a pause were lost, so the edge moved back by their length when the person stopped."""
    nav = Navigator()
    steps = iter([Step(1.0, 0.7), Step(1.6, 0.7), Step(2.2, 0.7), Step(5.0, 0.6)])
    nav.counter.add = lambda *a, **k: next(steps, None)
    for t in (1.0, 1.6, 2.2):
        nav.on_accel(t, 0.0, 0.0, G, now=t)
    assert (len(nav.held), nav.dropped_m) == (3, 0.0)
    nav.on_accel(5.0, 0.0, 0.0, G, now=5.0)  # after a pause: the 3 held are let go
    assert [s.length_m for s in nav.held] == [0.6]
    assert nav.dropped_m == pytest.approx(2.1)
    assert nav.track.step_m == 0.0


def standing_fix(e, n, t, speed, acc=4.0):
    f = fix_at(None, e, n, t, acc)
    return Fix(f.t, f.lat, f.lon, f.accuracy_m, speed)


def test_gps_wandering_round_a_person_standing_neither_moves_nor_is_walked():
    # indoors our phone's fixes drifted 10 to 25 m with a speed of 0.03 to 0.3 m/s
    track = Track()
    track.on_gps(standing_fix(0, 0, 0.0, 0.1))
    for i in range(1, 60):
        track.on_gps(standing_fix(25 * math.sin(i / 9), 6 * math.cos(i / 5), float(i), 0.1))
    assert track.distance_m == 0.0
    assert (track.x, track.y) == (0.0, 0.0)


def test_standing_after_steps_alone_gps_still_puts_the_position_right():
    # out of a building on steps alone, then standing: the fixes are where the person is
    track = Track()
    track.on_gps(standing_fix(0, 0, 0.0, 0.1))
    track.on_heading(90.0)
    for i in range(1, 11):
        track.on_step(Step(10.0 + i, 0.7), 10.0 + i)  # 7 m east, no GPS for 10 s
    assert track.source == track.STEPS
    for i in range(3):
        track.on_gps(standing_fix(0, 20, 21.0 + i, 0.1))  # really 20 m north
    assert (track.x, track.y) == pytest.approx((0.0, 20.0), abs=0.01)
    assert track.distance_m == pytest.approx(7.0, abs=0.5)  # the correction is not walked


def test_fixes_coasting_on_with_a_growing_accuracy_are_not_used():
    # sitting indoors our phone's fixes ran off at 2 to 3 m/s, accuracy 5 m growing to 28 m
    track = Track()
    for i in range(5):
        track.on_gps(standing_fix(0, 0, float(i), 0.1, acc=5.0))
    for i in range(1, 11):
        f = standing_fix(1.5 * i, 0, 4.0 + 0.5 * i, 2.0, acc=5.0 + 2.0 * i * 0.5 + 0.5)
        assert not track.on_gps(f)
    assert (track.x, track.y, track.distance_m) == (0.0, 0.0, 0.0)
    # a fix whose accuracy has come back is used again
    assert track.on_gps(standing_fix(0, 0, 20.0, 0.1, acc=5.0))


def test_a_slowly_worsening_accuracy_is_not_coasting():
    # walking into a building: 3 m to 10 m over 30 s
    track = Track()
    used = [
        track.on_gps(fix_at(track, 1.2 * i, 0, float(i), 3.0 + 7.0 * i / 30)) for i in range(31)
    ]
    assert all(used)


def test_gps_with_a_walking_speed_counts_as_it_did_with_no_speed():
    walking, unknown = Track(), Track()
    for i in range(30):
        walking.on_gps(standing_fix(1.2 * i, 0, float(i), 1.2))
        unknown.on_gps(standing_fix(1.2 * i, 0, float(i), None))
    assert walking.distance_m == unknown.distance_m > 25.0  # 34.8 m walked; the filter lags


# ---- a destination picked on the supervisor's map


def said_ways(mw):
    return [d["text"] for d in mw.decisions if d["kind"] == "way"]


def test_the_way_to_a_destination_is_said_when_set_on_the_walk_and_on_arrival():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.on_orientation(None, None, None, compass=0)  # facing north
    text = mw.set_destination(0.0, 30.0, now=1.0)
    assert text == "Destination set. The destination is 30 metres away, at 12 o'clock."
    t = walk_legs(mw.nav, [(0, 10)], t0=1.0)  # 7 m: not yet said again
    mw.tick(t)
    assert len(said_ways(mw)) == 1
    t = walk_legs(mw.nav, [(0, 12)], t0=t)  # 15.4 m walked since it was said
    mw.tick(t)
    assert said_ways(mw)[-1] == "The destination is 15 metres away, at 12 o'clock."
    t = walk_legs(mw.nav, [(0, 18)], t0=t)  # 28 m: 2 m from it
    mw.tick(t)
    assert said_ways(mw)[-1] == "You have arrived at the destination."
    assert "destination" not in mw.nav.track.marks
    mw.tick(t + 1.0)
    assert said_ways(mw)[-1] == "You have arrived at the destination."  # said once


def test_a_destination_picked_where_the_person_is_is_said_once():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.on_orientation(None, None, None, compass=0)
    assert mw.set_destination(1.0, 2.0, now=1.0) == "That place is where you are now."
    mw.tick(2.0)
    assert said_ways(mw) == ["That place is where you are now."]
    assert "destination" not in mw.nav.track.marks


def test_turning_away_from_the_destination_says_the_way_again_but_not_at_once():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.on_orientation(None, None, None, compass=0)
    mw.set_destination(0.0, 30.0, now=1.0)
    mw.nav.on_orientation(None, None, None, compass=90)  # now facing east: it is at 9 o'clock
    mw.tick(8.0)
    assert len(said_ways(mw)) == 1  # under 10 s since it was said
    mw.tick(11.5)
    assert said_ways(mw)[-1] == "The destination is 30 metres away, at 9 o'clock."
    mw.nav.on_orientation(None, None, None, compass=60)  # 1 hour round: not a turn away
    mw.tick(30.0)
    assert len(said_ways(mw)) == 2


def test_a_turn_is_measured_in_degrees_not_rounded_clock_hours():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.on_orientation(None, None, None, compass=0)
    mw.set_destination(0.0, 30.0, now=1.0)  # at 12 o'clock
    # 46 degrees: rounded to clock hours it was 2 hours round (12 to 10), a turn away
    mw.nav.on_orientation(None, None, None, compass=46)
    mw.tick(20.0)
    assert len(said_ways(mw)) == 1
    mw.nav.on_orientation(None, None, None, compass=61)  # 61 degrees is a turn away
    mw.tick(21.0)
    assert len(said_ways(mw)) == 2


def test_asking_for_the_destination_and_clearing_it():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.on_heard("Where is the destination?", now=1.0)
    assert said_ways(mw) == ["No destination yet. The supervisor picks one on the map."]
    mw.set_destination(40.0, 0.0, now=2.0)  # no compass: a compass direction
    mw.on_heard("which way to the destination", now=3.0)
    assert said_ways(mw)[-1] == "The destination is 40 metres to the east."
    assert mw.inputs[-1]["command"] == "Destination"
    mw.clear_destination(now=4.0)
    assert said_ways(mw)[-1] == "Destination cleared." and "destination" not in mw.nav.track.marks
    mw.tick(5.0)
    assert len(said_ways(mw)) == 4  # nothing more once cleared


def test_starting_again_forgets_the_walk_and_counts_from_here():
    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.track.mark()
    walk_legs(mw.nav, [(0, 20)])
    mw.set_destination(0.0, 40.0, now=12.0)
    mw.tick(12.5)
    assert mw.nav.track.steps == 20 and mw.decisions
    mw.start_again(now=13.0)
    v = mw.nav.view(13.0)
    assert (v["steps"], v["distance_m"], v["marks"], v["x"], v["y"]) == (0, 0.0, {}, 0.0, 0.0)
    assert [d["text"] for d in mw.decisions] == ["Starting again from here."]
    assert not mw.heard and not mw.inputs
    mw.tick(14.0)  # the current decision is written again, and no way to the old destination
    assert [d["kind"] for d in mw.decisions][-1] == "decision"
    for t in range(15, 25):  # and "Starting again from here." is said, not dropped (#191)
        mw.tick(float(t))
    assert [h["text"] for h in mw.heard][0] == "Starting again from here."
    walk_legs(mw.nav, [(90, 10)], t0=14.0)
    assert mw.nav.view(30.0)["x"] == pytest.approx(7.0, abs=0.01)  # 7 m east of the new start


def test_a_stop_waiting_to_be_said_is_still_said_after_starting_again():
    from mana_core.messages import Message, Priority

    from demo.middleware import Middleware

    mw = Middleware()
    mw.nav.on_orientation(None, None, None, compass=90)
    mw.queue.push(Message("Stop. Steps down ahead.", Priority.URGENT, True, 10.0), 10.0)
    mw.start_again(now=10.0)
    assert [m.text for m in mw.queue.waiting] == ["Stop. Steps down ahead."]
    assert mw.nav.view(10.0)["heading"] == 90  # and which way the phone faces


def test_held_fixes_do_not_stop_gps_correcting_the_steps():
    """Waqas's case (#180): fixes keep coming at the start, slow, while steps walk 42 m east, then
    30 s standing, then 10 m at 1 m/s. Held fixes used to keep the source GPS, so GPS never put
    the steps right: 42 m off, and the distance jumped from 42 to 86.4 m on moving again."""
    lat0, lon0 = 31.5204, 74.3587
    nav = Navigator()
    track = nav.track
    nav.on_orientation(None, None, None, compass=90)
    track.on_gps(Fix(0.0, lat0, lon0, 4.0, 0.2))
    t, worst = 0.0, 0.0
    for i in range(60):  # 60 steps of 0.7 m east, a fix at the start every 1.2 s
        t += 0.6
        track.on_step(Step(t, 0.7), t)
        if i % 2:
            track.on_gps(Fix(t, lat0, lon0, 4.0, 0.2))
        worst = max(worst, abs(track.x))
    assert worst < 20.0  # GPS keeps putting the steps right (it was 42 m off)
    for _ in range(25):  # 30 s standing
        t += 1.2
        track.on_gps(Fix(t, lat0, lon0, 4.0, 0.1))
    for k in range(10):  # then 10 m east at 1 m/s
        t += 1.0
        east = (k + 1) / (111320 * math.cos(math.radians(lat0)))
        track.on_gps(Fix(t, lat0, lon0 + east, 4.0, 1.0))
    assert track.distance_m == pytest.approx(45.0, abs=2.0)  # was 86.4
