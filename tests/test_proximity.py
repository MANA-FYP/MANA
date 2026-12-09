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
