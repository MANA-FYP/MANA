"""The cliff sensor line and the ultrasonic ring (mana_perception.proximity), and how the core
takes their reports (Source.CLIFF, Source.ULTRASONIC): a cliff sensor and the 3D camera are two
sensors for a step down, and a stop needs none. Pure Python.

Scans are built as Gazebo's gpu_lidar gives them for the SAHARA mounts in
urdf/sahara_extras.urdf.xacro: the cliff line 0.25 m up, tilted 0.6 rad down, 5 beams over
+-0.5 rad; the ring a fan over +-0.85 rad in three cones."""

import math
import sys
from pathlib import Path

import pytest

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

CLIFF = px.CliffSettings(height_m=0.25, pitch_rad=0.6)
BEAMS = [-0.5, -0.25, 0.0, 0.25, 0.5]


def line(depths: list[float], s: px.CliffSettings = CLIFF) -> list[float]:
    """The cliff line's ranges over floor this much lower under each beam (inf: no echo)."""
    out = []
    for a, d in zip(BEAMS, depths, strict=True):
        dip = math.cos(a) * math.sin(s.pitch_rad)
        out.append(math.inf if math.isinf(d) else (s.height_m + d) / dip)
    return out


def read(depths, range_max=1.5):
    return px.cliff_read(line(depths), -0.5, 0.25, range_max, CLIFF)


def test_level_floor_is_flat():
    r = read([0.0] * 5)
    assert r.ground == px.FLAT and r.beams == 5


def test_the_beams_meet_the_floor_on_one_line_ahead():
    # every beam of a line tilted down as a whole meets level floor h / tan(pitch) ahead
    assert px.floor_ahead_m(CLIFF) == pytest.approx(0.25 / math.tan(0.6))
    assert px.floor_ahead_m(CLIFF) == pytest.approx(0.365, abs=0.001)


def test_a_ramp_down_is_not_a_step():
    # a 1:12 ramp starting under the line: 0.03 m lower there
    assert read([0.03] * 5).ground == px.FLAT


def test_a_kerb_under_one_beam_is_a_drop_of_its_height():
    # a step down is a drop: the core takes a curb for a step up to climb
    r = read([0.0, 0.0, 0.0, 0.0, 0.15])
    assert r.ground == px.DROP
    assert r.step_height_m == pytest.approx(0.15, abs=1e-6)
    assert r.distance_m == pytest.approx(px.floor_ahead_m(CLIFF))


def test_a_stair_riser_is_a_drop_of_its_height():
    assert read([0.17] * 5).step_height_m == pytest.approx(0.17, abs=1e-6)


def test_no_echo_is_a_drop_of_unknown_depth():
    r = read([0.0, 0.0, math.inf, 0.0, 0.0])
    assert r.ground == px.DROP and math.isnan(r.step_height_m)


def test_something_on_the_floor_is_not_a_drop():
    # a shorter range (a box, a step up) is not the floor going down: the cliff says nothing of it
    assert read([-0.1, -0.1, 0.0, 0.0, 0.0]).ground == px.FLAT


def test_a_beam_closer_than_its_range_min_is_not_a_drop():
    """REP 117: -inf is something closer than range_min, right at the line. It was read as no
    echo, a drop of unknown depth, where the same thing as a short range is flat."""
    ranges = line([0.0] * 5)
    ranges[2] = -math.inf
    r = px.cliff_read(ranges, -0.5, 0.25, 1.5, CLIFF)
    assert r.ground == px.FLAT and r.beams == 5
    ranges[4] = math.inf  # a beam with no echo still makes it a drop
    assert px.cliff_read(ranges, -0.5, 0.25, 1.5, CLIFF).ground == px.DROP


def test_the_deepest_beam_decides():
    assert read([0.15, 0.0, 0.5, 0.0, 0.0]).ground == px.DROP


def test_an_empty_scan_is_no_reading():
    assert px.cliff_read([math.nan] * 5, -0.5, 0.25, 1.5, CLIFF) is None


def test_stacked_layers_are_read_too():
    rows = line([0.0] * 5) + line([0.0, 0.0, 0.3, 0.0, 0.0])
    assert px.cliff_read(rows, -0.5, 0.25, 1.5, CLIFF, layers=2).ground == px.DROP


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
    """Ahead, under min_m, the close approach decides; -inf read as range_min stays under it."""
    ring = px.RingSettings(CONES, half_width_m=0.4, min_m=0.35, explain_m=0.25)
    angles = [-0.85 + i * 0.05 for i in range(35)]
    ranges = [math.inf] * 35
    ranges[17] = -math.inf
    echoes = px.cone_echoes(ranges, angles[0], 0.05, 0.05, CONES)
    assert math.isinf(px.ring_read(echoes, ring, []).distance_m)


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


def test_echoes_in_the_lidars_blind_range_are_left_to_the_close_approach():
    ring = px.RingSettings(CONES, half_width_m=0.4, min_m=0.35, explain_m=0.25)
    assert math.isinf(px.ring_read([math.inf, 0.3, math.inf], ring, []).distance_m)
    assert px.ring_read([math.inf, 0.4, math.inf], ring, []).distance_m == pytest.approx(0.4)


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
