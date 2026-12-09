"""The cliff sensor line and the ultrasonic ring (mana_perception.proximity), and how the core
takes their reports (Source.CLIFF, Source.ULTRASONIC): a cliff sensor and the 3D camera are two
sensors for a step down, and a stop needs none. Pure Python.

Scans are built as Gazebo's gpu_lidar gives them for the SAHARA mounts (config/sahara_mounts.yaml
extras, urdf/sahara_extras.urdf.xacro): the cliff line 0.25 m up, tilted 0.6 rad down, 7 beams
over +-0.75 rad; the ring a fan over +-0.85 rad in three cones."""

import math
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_core.decision import (  # noqa: E402
    ASK_DOWN,
    DROP_REASONS,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    Mode,
    Mount,
    ObstacleReport,
    Source,
)

from mana_perception import proximity as px  # noqa: E402

MOUNTS = yaml.safe_load((ROOT / "src/mana_sim/config/sahara_mounts.yaml").read_text())
FRONT = MOUNTS["extras"]["cliff_front_link"]
CLIFF = px.CliffSettings(height_m=FRONT["xyz"][2], pitch_rad=FRONT["pitch"])
N, HALF = FRONT["beams"], FRONT["half_rad"]
STEP = 2 * HALF / (N - 1)
BEAMS = [-HALF + i * STEP for i in range(N)]


def line(depths: list[float], s: px.CliffSettings = CLIFF) -> list[float]:
    """The cliff line's ranges over floor this much lower under each beam (inf: no echo)."""
    out = []
    for a, d in zip(BEAMS, depths, strict=True):
        dip = math.cos(a) * math.sin(s.pitch_rad)
        out.append(math.inf if math.isinf(d) else (s.height_m + d) / dip)
    return out


def read(depths, range_max=1.5):
    return px.cliff_read(line(depths), -HALF, STEP, range_max, CLIFF)


def flat(**under) -> list[float]:
    """Level floor under every beam but those given (index: depth)."""
    return [under.get(f"b{i}", 0.0) for i in range(N)]


@pytest.mark.parametrize("end", ["cliff_front_link", "cliff_rear_link"])
def test_the_cliff_lines_outer_beams_land_past_the_chairs_sides(end):
    # review of #409: over +-0.5 rad they landed 0.242 m out, inside the front wheels' lines
    # (y +-0.327, sahara_body.xacro) and the chair's sides: a kerb under a wheel read level
    m = MOUNTS["extras"][end]
    side = m["xyz"][2] * math.tan(m["half_rad"]) / math.sin(m["pitch"])
    assert side >= MOUNTS["chair"]["width_m"] / 2
    assert side >= 0.327


def test_a_kerb_under_a_wheel_line_only_is_a_drop():
    # the edge 0.35 m to the side, under the outer beam only
    r = read(flat(**{f"b{N - 1}": 0.15}))
    assert r.ground == px.DROP and r.step_height_m == pytest.approx(0.15, abs=1e-6)


def test_level_floor_is_flat():
    r = read([0.0] * N)
    assert r.ground == px.FLAT and r.beams == N


def test_the_beams_meet_the_floor_on_one_line_ahead():
    # every beam of a line tilted down as a whole meets level floor h / tan(pitch) ahead
    assert px.floor_ahead_m(CLIFF) == pytest.approx(0.25 / math.tan(0.6))
    assert px.floor_ahead_m(CLIFF) == pytest.approx(0.365, abs=0.001)


def test_a_ramp_down_is_not_a_step():
    # a 1:12 ramp starting under the line: 0.03 m lower there
    assert read([0.03] * N).ground == px.FLAT


def test_a_kerb_under_one_beam_is_a_drop_of_its_height():
    # a step down is a drop: the core takes a curb for a step up to climb
    r = read(flat(b4=0.15))
    assert r.ground == px.DROP
    assert r.step_height_m == pytest.approx(0.15, abs=1e-6)
    assert r.distance_m == pytest.approx(px.floor_ahead_m(CLIFF))


def test_a_stair_riser_is_a_drop_of_its_height():
    assert read([0.17] * N).step_height_m == pytest.approx(0.17, abs=1e-6)


def test_no_echo_is_a_drop_of_unknown_depth():
    r = read(flat(b3=math.inf))
    assert r.ground == px.DROP and math.isnan(r.step_height_m)


def test_something_on_the_floor_is_not_a_drop():
    # a shorter range (a box, a step up) is not the floor going down: the cliff says nothing of it
    assert read(flat(b0=-0.1, b1=-0.1)).ground == px.FLAT


def test_a_beam_closer_than_its_range_min_is_not_a_drop():
    """REP 117: -inf is something closer than range_min, right at the line. It was read as no
    echo, a drop of unknown depth, where the same thing as a short range is flat."""
    ranges = line([0.0] * N)  # the cliff line as mounted (sahara_mounts.yaml: beams, half_rad)
    ranges[N // 2] = -math.inf
    r = px.cliff_read(ranges, -HALF, STEP, 1.5, CLIFF)
    assert r.ground == px.FLAT and r.beams == N
    ranges[N - 1] = math.inf  # a beam with no echo still makes it a drop
    assert px.cliff_read(ranges, -HALF, STEP, 1.5, CLIFF).ground == px.DROP


def test_the_deepest_beam_decides():
    assert read(flat(b0=0.15, b3=0.5)).ground == px.DROP


def test_an_empty_scan_is_no_reading():
    assert px.cliff_read([math.nan] * N, -HALF, STEP, 1.5, CLIFF) is None


def test_stacked_layers_are_read_too():
    rows = line([0.0] * N) + line(flat(b3=0.3))
    assert px.cliff_read(rows, -HALF, STEP, 1.5, CLIFF, layers=2).ground == px.DROP


# ---- the ring

CONES = (px.Cone(-0.55, 0.3), px.Cone(0.0, 0.3), px.Cone(0.55, 0.3))
RING = px.RingSettings(CONES, half_width_m=0.4, report_m=2.5, explain_m=0.25)


def test_cone_echoes_keep_each_cones_nearest():
    angles = [-0.85 + i * 0.05 for i in range(35)]
    ranges = [3.0] * 35
    ranges[17] = 1.2  # straight ahead
    ranges[30] = 0.9  # 0.65 rad left
    out = px.cone_echoes(ranges, angles[0], 0.05, 0.05, CONES)
    assert out == pytest.approx([3.0, 1.2, 0.9])


def test_an_echo_closer_than_range_min_is_the_nearest_echo_not_none():
    """REP 117: -inf is something closer than range_min. It was dropped as no echo, so a person
    3 cm behind the chair gave no reading while the same person at 6 cm stopped it (#484)."""
    angles = [-0.85 + i * 0.05 for i in range(35)]
    ranges = [math.inf] * 35
    ranges[17] = -math.inf  # straight ahead of the ring
    out = px.cone_echoes(ranges, angles[0], 0.05, 0.05, CONES)
    assert out == pytest.approx([math.inf, 0.05, math.inf])
    ranges[16] = 0.6  # a further echo in the same cone does not hide it
    assert px.cone_echoes(ranges, angles[0], 0.05, 0.05, CONES)[1] == pytest.approx(0.05)


def test_the_rear_ring_reports_a_person_closer_than_range_min():
    """The rear ring (min_m 0, as proximity_node's default) read -inf as nothing behind (#484)."""
    rear = px.RingSettings((px.Cone(0.0, 0.3),), half_width_m=0.4, report_m=1.0)
    angles = [-0.85 + i * 0.05 for i in range(35)]
    ranges = [math.inf] * 14 + [-math.inf] * 7 + [math.inf] * 14
    echoes = px.cone_echoes(ranges, angles[0], 0.05, 0.05, rear.cones)
    r = px.ring_read(echoes, rear, None)
    assert r.cone == 0 and r.distance_m == pytest.approx(0.05)


def test_the_front_ring_still_leaves_an_echo_under_range_min_to_the_close_approach():
    """Ahead, under min_m, -inf reads as range_min (#486). The close approach decides only for an
    echo the lidar tracked coming in from beyond min_m (#460's Ring); with no history it is
    reported, so the device stops."""
    ring = px.RingSettings(CONES, half_width_m=0.4, min_m=0.35, explain_m=0.25)

    def echoes(r):
        ranges = [math.inf] * 35
        ranges[17] = r  # straight ahead
        return px.cone_echoes(ranges, -0.85, 0.05, 0.05, CONES)

    near = echoes(-math.inf)
    assert px.ring_read(near, ring, []).distance_m == pytest.approx(0.05)

    tracked = px.Ring(ring)
    assert math.isinf(tracked.read(echoes(0.40), 0.0, [(0.42, 0.0)]).distance_m)  # the lidar's
    assert math.isinf(tracked.read(near, 0.1, [], travel_m=0.35).distance_m)


def test_an_echo_ahead_is_reported_without_a_lidar():
    r = px.ring_read([math.inf, 1.2, math.inf], RING, None)
    assert r.distance_m == pytest.approx(1.2) and r.cone == 1


def test_a_glass_door_the_lidar_sees_through_is_reported():
    lidar = [(6.0, 0.0), (6.1, 0.1)]  # the corridor beyond the glass
    r = px.ring_read([math.inf, 1.5, math.inf], RING, lidar)
    assert r.distance_m == pytest.approx(1.5)


def test_a_wall_the_lidar_sees_is_left_to_the_lidar():
    lidar = [(1.52, 0.0), (1.55, 0.1)]
    assert math.isinf(px.ring_read([math.inf, 1.5, math.inf], RING, lidar).distance_m)


def test_a_nearer_lidar_return_explains_a_further_echo():
    lidar = [(0.9, 0.05)]  # something low the ring passes over, nearer
    assert math.isinf(px.ring_read([math.inf, 1.5, math.inf], RING, lidar).distance_m)


def test_a_side_cone_echo_far_out_is_beside_the_path():
    # the side cones' nearest bearing is 0.25 rad: at 2.0 m that is 0.49 m off the middle
    assert math.isinf(px.ring_read([2.0, math.inf, math.inf], RING, None).distance_m)
    assert px.ring_read([1.2, math.inf, math.inf], RING, None).distance_m == pytest.approx(1.2)


def test_echoes_past_report_m_are_not_reported():
    assert math.isinf(px.ring_read([math.inf, 2.6, math.inf], RING, None).distance_m)


NEAR = px.RingSettings(CONES, half_width_m=0.4, min_m=0.35, explain_m=0.25)


def test_a_wall_the_lidar_had_on_the_way_in_is_left_to_the_close_approach():
    # the chair closing on a wall at 0.15 m/s, the ring at 10 Hz: 0.015 m a scan
    ring = px.Ring(NEAR)
    ranges = [0.6 - 0.015 * k for k in range(26)]  # 0.6 m down to 0.225 m
    t = 0.0
    prev = None
    for rr in ranges:
        lidar = [(rr + 0.02, 0.0)] if rr >= NEAR.min_m else []
        travel = abs(prev - rr) if prev is not None else 0.0
        reading = ring.read([math.inf, rr, math.inf], t, lidar, travel)
        assert math.isinf(reading.distance_m), rr
        prev, t = rr, t + 0.1


@pytest.mark.parametrize(("person", "door"), [(0.5, 0.3), (0.4, 0.2), (0.62, 0.34)])
def test_glass_shut_behind_a_person_walking_away_is_reported(person, door):
    # review of #460: the standing chair, a person ahead (the lidar has them, in the path), then
    # a glass door swings shut between; the lidar still sees the person through it
    ring = px.Ring(NEAR)
    assert math.isinf(ring.read([math.inf, person, math.inf], 0.0, [(person, 0.0)]).distance_m)
    for k in range(1, 51):  # 5 s at 10 Hz, the person walking on behind the glass
        seen = [(person + 0.05 * k, 0.0)]
        r = ring.read([math.inf, door, math.inf], 0.1 * k, seen)
        assert r.distance_m == pytest.approx(door), k


def test_a_near_echo_that_jumps_nearer_than_the_chair_went_is_reported():
    # the lidar sees nothing beyond (a closed glass door with a wall right behind is not this)
    ring = px.Ring(NEAR)
    ring.read([math.inf, 0.5, math.inf], 0.0, [(0.5, 0.0)])
    assert ring.read([math.inf, 0.3, math.inf], 0.1, [], 0.01).distance_m == pytest.approx(0.3)


def test_a_glass_wall_met_while_turning_is_reported():
    # facing a concrete wall 0.30 m off (the lidar had it on the way in), then turning on the spot
    # to face glass at the same range: more than the cone's half width since the lidar had it
    ring = px.Ring(NEAR)
    ring.read([math.inf, 0.36, math.inf], 0.0, [(0.38, 0.0)], 0.0, 0.0)
    assert math.isinf(ring.read([math.inf, 0.33, math.inf], 0.1, [], 0.02, 0.1).distance_m)
    r = ring.read([math.inf, 0.33, math.inf], 0.2, [], 0.0, 0.45)
    assert r.distance_m == pytest.approx(0.33)


def test_a_near_echo_is_the_lidars_only_for_track_s_after_the_lidar_had_it():
    # the window counts from the last scan the lidar explained the echo, not from the last scan
    ring = px.Ring(NEAR)
    ring.read([math.inf, 0.36, math.inf], 0.0, [(0.38, 0.0)])
    for k in range(1, 10):
        assert math.isinf(ring.read([math.inf, 0.33, math.inf], 0.1 * k, []).distance_m)
    r = ring.read([math.inf, 0.33, math.inf], 1.2, [])
    assert r.distance_m == pytest.approx(0.33)


def test_a_near_echo_is_reported_when_the_lidar_is_not_there():
    ring = px.Ring(NEAR)
    ring.read([math.inf, 0.4, math.inf], 0.0, [(0.42, 0.0)])
    assert ring.read([math.inf, 0.34, math.inf], 0.1, None).distance_m == pytest.approx(0.34)
    assert px.ring_read([math.inf, 0.34, math.inf], NEAR, None).distance_m == pytest.approx(0.34)


def test_a_low_thing_off_the_path_does_not_hide_glass_in_it():
    # review of #409: a planter at 0.7 m, 0.80 rad (0.50 m to the side, under the ring's band)
    # and a glass pane at 0.9 m in the cone: the lidar reports only what is in the path
    lidar = [(0.7, 0.80)]
    assert px.ring_read([math.inf, math.inf, 0.9], RING, lidar).distance_m == pytest.approx(0.9)


def test_a_wall_beside_the_path_at_the_echos_range_is_the_lidars():
    # a corridor wall 0.3 m from the chair's side: the side cone's echo and the lidar agree
    lidar = [(0.80, 0.85), (0.9, 0.9)]
    assert math.isinf(px.ring_read([math.inf, math.inf, 0.79], RING, lidar).distance_m)


def test_lidar_from_moves_returns_into_the_rings_frame():
    # a lidar 0.1 m ahead of the ring, a return 1 m straight ahead of it: 1.1 m from the ring
    out = px.lidar_from([1.0], 0.0, 0.0, 0.1, 10.0, (0.1, 0.0))
    assert out[0] == pytest.approx((1.1, 0.0))
    assert px.lidar_from([math.inf, 0.05], 0.0, 0.1, 0.1, 10.0, (0.0, 0.0)) == []


# ---- a ramp down told from a drop by how the floor read changed (RampWatch)


def slope_depth(into_m: float, grade: float = 1 / 12, s: px.CliffSettings = CLIFF) -> float:
    """How much lower than level the cliff line reads a slope down that starts into_m behind the
    point its beams meet level floor (negative: ahead of it), the device still level."""
    t = math.tan(s.pitch_rad)
    # the beam z = h - t x meets the slope z = -grade (x - x0), x0 = ahead - into_m
    x0 = px.floor_ahead_m(s) - into_m
    x = (s.height_m + grade * x0) / (t - grade)
    return max(0.0, grade * (x - x0))


def watch_along(depths_at: list[tuple[float, float]], watch=None):
    """Readings at (spot along the way, depth under every beam), in order; the grounds read."""
    w = watch or px.RampWatch()
    return [w.read(read([d] * N), (x, 0.0)).ground for x, d in depths_at]


def test_a_curb_cut_seen_from_level_ground_is_a_ramp_not_a_drop():
    # SAHARA at the zebra's curb cut (Gazebo, 9 Dec): 0.07 m read, past drop_min_m: a stop for a
    # drop that was none. Coming on 2.5 cm a reading, the floor read falls as the slope does
    got = watch_along([(k * 0.025, slope_depth(k * 0.025 - 0.4)) for k in range(56)])
    assert px.DROP not in got and px.RAMP in got
    assert slope_depth(0.95) == pytest.approx(0.075, abs=0.005)


def test_a_kerb_met_from_level_ground_is_a_drop_and_stays_one():
    got = watch_along([(k * 0.025, 0.0 if k < 10 else 0.15) for k in range(20)])
    assert got[:10] == [px.FLAT] * 10 and set(got[10:]) == {px.DROP}


def test_a_small_step_down_met_at_once_is_a_drop():
    # deeper than drop_min_m, shallower than any ramp's limit: it came all at once
    got = watch_along([(k * 0.01, 0.0 if k < 5 else 0.08) for k in range(10)])
    assert set(got[5:]) == {px.DROP}


def test_a_drop_met_at_the_foot_of_a_ramp_is_a_drop():
    # down the ramp's start, then the floor falls away at once: a drop until level again
    ramp = [(k * 0.025, slope_depth(k * 0.025 - 0.4)) for k in range(56)]
    got = watch_along([*ramp, (1.4, 0.30), (1.42, 0.07), (1.44, 0.0)])
    assert px.RAMP in got[:56] and got[56:] == [px.DROP, px.DROP, px.FLAT]


@pytest.mark.parametrize("step", [0.05, 0.06, 0.08, 0.10])
@pytest.mark.parametrize("every", [0.025, 0.1])
@pytest.mark.parametrize("short", [0.0, 0.01])
def test_a_step_down_at_a_ramps_crest_is_a_drop(step, every, short):
    """Issue #463 (the 3D camera's case, checked on the cliff line): up a ramp the chair is
    pitched nose up, so the level floor past the crest reads as a fall of tan(pitch) a metre, a
    5-10 cm step there falls at once on top of it. Read 1 cm short (the read's noise), readings
    2.5 cm or 10 cm apart: a drop from the step on, never the ramp."""
    crest, fall = 0.5, math.tan(math.radians(10))
    at = [k * every for k in range(int(1.0 / every) + 1)]
    depth = [0.0 if x < crest else step - short + fall * (x - crest) for x in at]
    got = watch_along(list(zip(at, depth, strict=True)))
    after = [(g, d) for g, d, x in zip(got, depth, at, strict=True) if x >= crest]
    # under the line's drop_min_m (6 cm) the crest itself reads level, as without RampWatch
    assert all(g == px.DROP for g, d in after if d >= CLIFF.drop_min_m), got
    assert px.RAMP not in got, got


def test_readings_too_far_apart_tell_no_ramp():
    # 0.15 m between readings (past gap_m): even a gentle fall is not taken for a ramp
    got = watch_along([(k * 0.15, 0.0 if k < 2 else 0.01 * (k - 1)) for k in range(6)])
    assert px.RAMP not in got


def test_a_fall_deeper_than_any_ramp_seen_from_level_is_a_drop_however_slowly_it_came():
    got = watch_along([(k * 0.05, 0.005 * k) for k in range(40)])
    assert got[-1] == px.DROP and px.RAMP in got


def test_with_no_level_reading_before_it_a_fall_is_a_drop():
    # put at the curb cut by a start (or the odometry jumped): nothing says it grew as a ramp
    assert watch_along([(0.0, 0.07), (0.025, 0.072)]) == [px.DROP, px.DROP]
    w = px.RampWatch()
    watch_along([(0.0, 0.0), (0.02, 0.05)], w)
    assert watch_along([(2.0, 0.07)], w) == [px.DROP]


def test_without_the_odometry_a_reading_is_passed_on_as_it_is():
    w = px.RampWatch()
    assert w.read(read([0.0] * N), None).ground == px.FLAT
    assert w.read(read([0.05] * N), None).ground == px.FLAT
    assert w.read(read([0.07] * N), None).ground == px.DROP


def test_no_echo_is_never_a_ramp():
    w = px.RampWatch()
    w.read(read([0.0] * N), (0.0, 0.0))
    w.read(read([0.05] * N), (0.01, 0.0))
    assert w.read(read([math.inf] * N), (0.02, 0.0)).ground == px.DROP


def test_a_cliff_ramp_slows_the_chair_and_does_not_stop_it():
    c = core()
    c.on_ground(GroundReport(NOW, 0.9, Source.CLIFF, Ground.RAMP, 0.365, 0.07, 0.365))
    d = c.tick(NOW)
    assert not (d.stop and d.reason in DROP_REASONS)


# ---- the core: CLIFF and ULTRASONIC as sources

NOW = 100.0
SAHARA = Mount(front_wheels_m=0.74, front_tracks_m=0.74, depth_camera_m=0.45, cliff_m=0.76)


def core(mount=SAHARA):
    c = DecisionCore(Limits(), mount)
    c.tick(NOW - 0.1)
    return c


def test_the_message_codes_are_the_cores():
    assert (Source.CLIFF, Source.ULTRASONIC) == (7, 8)


def test_a_cliff_drop_alone_stops_the_chair():
    c = core()
    c.on_ground(GroundReport(NOW, 0.9, Source.CLIFF, Ground.DROP, 0.365, math.nan, 0.365))
    d = c.tick(NOW)
    assert d.stop and d.reason in DROP_REASONS


def test_a_cliff_reads_from_its_own_place():
    # 0.365 m from the cliff sensor, which is 0.02 m ahead of the footrest: 0.385 m from the front
    c = core()
    c.on_ground(GroundReport(NOW, 0.9, Source.CLIFF, Ground.DROP, 0.365, math.nan, 0.365))
    assert c.ground[Source.CLIFF].distance_m == pytest.approx(0.385)


def test_a_cliff_drop_at_a_kerb_the_3d_camera_reads_as_a_curb_stops_as_a_drop():
    # the 3D camera reads a single step down as a curb; the cliff line says how deep the floor
    # falls away: a stop for a drop, and no "turn round to climb it" for a curb two sensors saw
    c = DecisionCore(Limits(climb_reverse=True), SAHARA)
    c.tick(NOW - 0.1)
    c.on_ground(GroundReport(NOW, 0.9, Source.DEPTH_CAMERA, Ground.CURB, 0.6, 0.15, 3.0))
    c.on_ground(GroundReport(NOW, 0.9, Source.CLIFF, Ground.DROP, 0.365, 0.15, 0.365))
    d = c.tick(NOW)
    assert d.stop and d.reason in DROP_REASONS


def stairs_top(at: float, depth_m: float, cliff: bool) -> list:
    out = [
        GroundReport(at, 0.9, Source.CLASSIFIER, Ground.STAIRS_DOWN),
        GroundReport(at, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, depth_m, 0.17, 3.0),
    ]
    if cliff:  # its beams past the top edge: the first riser down
        out.append(GroundReport(at, 0.9, Source.CLIFF, Ground.DROP, 0.365, 0.17, 0.365))
    return out


def test_after_the_yes_the_cliff_lines_first_riser_is_the_flight():
    # the top of a flight: asked, yes, then at the edge the cliff line sees one riser down; with
    # the 3D camera's stairs down that is the flight the yes was for, not a drop to stop at
    c = core()
    for r in stairs_top(NOW, 1.5, cliff=False):
        c.on_ground(r)
    assert c.tick(NOW).reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    for i in range(1, 6):
        at = NOW + 0.1 * i
        for r in stairs_top(at, 0.9, cliff=i >= 3):
            c.on_ground(r)
        d = c.tick(at)
        assert not d.stop, (i, d.reason)
    assert d.mode == Mode.TRACKS


def test_an_ultrasonic_echo_ahead_stops_as_any_obstacle():
    mount = Mount(front_wheels_m=0.74, front_tracks_m=0.74, ultrasonic_m=0.78)
    c = core(mount)
    c.on_obstacle(ObstacleReport(NOW, 0.8, Source.ULTRASONIC, 0.6))
    assert c.tick(NOW).stop
    c = core(mount)
    c.on_obstacle(ObstacleReport(NOW, 0.8, Source.ULTRASONIC, math.inf))
    assert not c.tick(NOW).stop


def test_standing_the_noise_allowance_does_not_add_up():
    """Review of #415: standing, each reading 9 mm deeper than the last was a ramp's for ever.
    Measured against the last reading where the spot moved, the fall is a drop."""
    got = watch_along([(0.0, 0.0), (0.01, 0.05), *[(0.01, 0.05 + 0.009 * k) for k in range(1, 6)]])
    assert got[0] == px.FLAT and px.DROP in got[2:]


# ---- review of #415 (r1, B1): the noise is allowed once, from the last level reading


def _fall(step: float, grade: float, start: float = 0.3, to: float = 0.10):
    """Readings every `step` m of the spot: level, then a fall of `grade` m a metre to `to` m."""
    out, x = [], 0.0
    while (d := 0.0 if x < start else grade * (x - start)) <= to + 1e-9:
        out.append((round(x, 6), d))
        x += step
    return out


@pytest.mark.parametrize("step", [0.1, 0.05, 0.025, 0.015, 0.01, 0.005, 0.002])
@pytest.mark.parametrize("grade", [0.2, 0.5, 1.0, 3.0])
def test_a_fall_steeper_than_1_in_8_is_never_a_ramp_however_close_the_readings(step, grade):
    """r1's sweep: step by step each reading had its own 1 cm, so the grade read as a ramp was
    0.125 + 0.01 / spacing: 0.52 at 2.5 cm (Nav2's speed), 1.12 at 1 cm, anything at 2-5 mm."""
    assert px.RAMP not in watch_along(_fall(step, grade))


@pytest.mark.parametrize("step", [0.025, 0.01, 0.005, 0.002])
def test_a_1_in_12_cut_is_still_a_ramp_at_any_reading_spacing(step):
    got = watch_along(_fall(step, 1 / 12, to=0.075))
    assert px.DROP not in got and px.RAMP in got


@pytest.mark.parametrize("speed", [0.2, 0.04])
def test_a_chamfered_10cm_kerb_is_a_drop_at_a_crawl_too(speed):
    """A kerb chamfered at 45 degrees down to 10 cm, the chair at 0.2 and 0.04 m/s (the line reads
    at 20 Hz): the cliff line says DROP, never RAMP (it is the near zone the 3D camera misses)."""
    got = watch_along(_fall(speed / 20.0, 1.0))
    assert px.RAMP not in got and px.DROP in got


def test_standing_creep_from_level_is_not_a_ramp():
    """r1: at one spot the floor read creeping 9 mm a reading was FLAT, then RAMP at 0.063."""
    got = watch_along([(0.0, 0.0)] + [(0.0, 0.009 * k) for k in range(1, 9)])
    assert px.RAMP not in got


def test_standing_on_a_ramp_the_read_creeping_on_is_a_drop():
    """Pins STEP_M: 0.85 m down a 1:12 ramp the chair stands and the read creeps 9 mm a reading.
    The whole fall is still within 1:8 of the level start, so only the reading it is measured
    against, kept until the spot moves STEP_M, makes it a drop."""
    ramp = [(k * 0.025, max(0.0, (k * 0.025 - 0.1) / 12)) for k in range(39)]  # to 7.1 cm
    x, d = ramp[-1]
    got = watch_along([*ramp, *[(x, d + 0.009 * k) for k in range(1, 4)]])  # to 9.8 cm
    assert px.RAMP in got[:39] and got[-1] == px.DROP


def _spaced(spacings: list[float], grade: float = 1 / 12, start: float = 0.3, to: float = 0.075):
    """Level, then a fall of `grade` to `to` m: readings with the spot moving by `spacings` in
    turn (the depth from the spot)."""
    out, x, k = [], 0.0, 0
    while (d := 0.0 if x < start else grade * (x - start)) <= to + 1e-9:
        out.append((round(x, 6), d))
        x += spacings[k % len(spacings)]
        k += 1
    return out


@pytest.mark.parametrize("spacings", [(0.04, 0.06), (0.045, 0.06), (0.03, 0.075), (0.049, 0.052)])
def test_a_1_in_12_cut_is_a_ramp_at_uneven_reading_spacings(spacings):
    """Review of #522 (F1): scans at 20 Hz take the spot from 50 Hz odometry, so at 1 m/s the
    readings are 4 and 6 cm apart in turn. Measured from the 5 cm reference the gap was its lag
    plus the spacing, over gap_m after the 4 cm step: a drop, and a stop on the cut."""
    got = watch_along(_spaced(list(spacings)))
    assert px.DROP not in got and px.RAMP in got


@pytest.mark.parametrize("step", [0.025, 0.04])
def test_a_1_in_12_cut_is_a_ramp_with_any_one_reading_missed(step):
    """Review of #522 (F1): 2.5 and 4 cm a reading (0.5 and 0.8 m/s), one scan missed anywhere on
    the cut: 5 or 8 cm between two readings, within gap_m, is no drop. From the 5 cm reference
    the gap was its lag plus that: over gap_m at 4 cm, and at 2.5 cm in one place."""
    pts = [(round(x + 0.01, 6), d) for x, d in _fall(step, 1 / 12, to=0.075)]
    for k in range(1, len(pts) - 1):
        got = watch_along(pts[:k] + pts[k + 1 :])
        assert px.DROP not in got, k


def test_a_fall_read_after_a_long_gap_is_a_drop():
    """Pins gap_m (r1): level, then 7 cm read 0.5 m on (a jump of the odometry, readings missed)."""
    assert watch_along([(0.0, 0.0), (0.5, 0.07)]) == [px.FLAT, px.DROP]


# ---- review of #415, round 2 (r1): what the anchor alone let through, all within max_m


def _then_lip(spacing: float, gentle: float, run: float, lip: float, hold: float = 0.0):
    """Level 0.3 m, a gentle fall for `run` m, the read held there for `hold` m, then a `lip`
    grade (45 degrees: 1.0) to 0.10 m: (spot, depth) every `spacing` m."""
    out, x, d = [], 0.0, 0.0
    while d <= 0.10 + 1e-9:
        if x < 0.3:
            d = 0.0
        elif x < 0.3 + run:
            d = gentle * (x - 0.3)
        elif x < 0.3 + run + hold:
            d = gentle * run
        else:
            d = gentle * run + lip * (x - 0.3 - run - hold)
        out.append((round(x, 6), d))
        x += spacing
    return out


def _deepest_ramp(pts):
    got = watch_along(pts)
    ramps = [d for (_x, d), g in zip(pts, got, strict=True) if g == px.RAMP]
    return max(ramps, default=0.0), got


@pytest.mark.parametrize("gentle, run", [(1 / 12, 0.6), (1 / 12, 0.9), (1 / 20, 1.2)])
def test_a_45_degree_lip_after_a_gentle_fall_is_a_drop_soon(gentle, run):
    """R2a: the gentle part left slack under the whole fall's 1:8 and the lip used it: RAMP down to
    8-9.5 cm. With the step measured over 5 cm, the lip is a drop within 2.5 cm of it, with no
    noise in the read; with 3 mm of noise it can be one reading later (review of #522)."""
    pts = _then_lip(0.01, gentle, run, 1.0)
    deepest, got = _deepest_ramp(pts)
    assert deepest <= gentle * run + 0.025 and px.DROP in got


@pytest.mark.parametrize("hold", [0.5, 1.0])
@pytest.mark.parametrize("lip", [1.0, 1 / 3])
def test_a_floor_read_held_below_level_does_not_make_a_lip_a_ramp(hold, lip):
    """R2b: level, 1:10 to 5 cm, the read held there 0.5-1 m (not level, the anchor stale), then
    a lip: it read RAMP to 9-10 cm. Not past 7.5 cm now, and a drop."""
    pts = _then_lip(0.01, 0.1, 0.5, lip, hold)
    deepest, got = _deepest_ramp(pts)
    assert deepest <= 0.075 and px.DROP in got


def test_a_small_step_read_short_then_a_slow_fall_is_a_drop():
    """R2c (pins #463's FLAT-branch check, unpinned once the whole-fall check came): level to
    0.475 m, a 5 cm step read 0.5 cm short (0.045, FLAT) held 0.5 m, then 1:12 on to 7.4 cm."""
    pts = [(k * 0.025, 0.0) for k in range(20)]
    pts += [(0.5 + k * 0.025, 0.045) for k in range(20)]
    pts += [(1.0 + k * 0.025, 0.045 + k * 0.025 / 12) for k in range(1, 15)]
    got = watch_along(pts)
    assert px.RAMP not in got and got[-1] == px.DROP


def test_a_lip_after_a_long_read_below_level_is_a_drop():
    """Pins run_m (R2b): 1 m of floor read 5 cm below level and no level reading, then a 1:4 lip.
    The anchor is 1.5 m back, so its 1:8 no longer binds, and 1:4 passes the 5 cm step check:
    only the run with no level reading makes it a drop."""
    got = watch_along(_then_lip(0.01, 0.1, 0.5, 0.25, hold=1.0))
    assert px.RAMP not in got[150:] and px.DROP in got
