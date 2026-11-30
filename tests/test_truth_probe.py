"""The truth probe's geometry (mana_sim.truth_geometry): true distances, matching, false reports."""

import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

import calibrate  # noqa: E402

from mana_sim import campus as cp  # noqa: E402
from mana_sim import truth_geometry as tg  # noqa: E402

NORTH = math.pi / 2
SOUTH_FACING = (0.0, -1.0)


def edge_y(y, x0=0.0, x1=4.0, kind="STAIRS_UP"):
    return tg.Hazard("e", kind, (x0, y), (x1, y), SOUTH_FACING)


# ---- the distance along the heading


def test_ray_hits_segment_ahead_and_misses_behind_or_beside():
    assert tg.ray_segment(2, 0, 0, 1, (0, 5), (4, 5)) == pytest.approx(5.0)
    assert tg.ray_segment(2, 0, 0, -1, (0, 5), (4, 5)) is None  # behind
    assert tg.ray_segment(6, 0, 0, 1, (0, 5), (4, 5)) is None  # beside its end
    assert tg.ray_segment(2, 0, 1, 0, (0, 5), (4, 5)) is None  # parallel


def test_distance_is_along_the_heading_not_straight_to_the_edge():
    h = edge_y(5.0, x1=8.0)
    assert tg.distance_to_hazard(2, 0, NORTH, h) == pytest.approx(5.0)
    # 30 degrees off square: the way along the heading is longer than the 5 m straight line
    assert tg.distance_to_hazard(2, 0, NORTH - math.radians(30), h) == pytest.approx(
        5.0 / math.cos(math.radians(30))
    )


def test_an_edge_seen_from_its_far_side_or_edge_on_is_not_ahead():
    h = edge_y(5.0)
    assert tg.distance_to_hazard(2, 10, -NORTH, h) is None  # standing beyond it, facing back
    assert tg.distance_to_hazard(2, 0, NORTH - math.radians(70), h) is None  # too oblique
    assert tg.distance_to_hazard(2, -20, NORTH, h) is None  # beyond the range


def test_front_is_ahead_of_the_centre():
    assert tg.front_xy(1.0, 2.0, NORTH, 0.47) == pytest.approx((1.0, 2.47))


# ---- matching a report


def test_report_matches_the_nearest_hazard_of_a_compatible_kind():
    hs = [edge_y(5.0, kind="STAIRS_UP"), edge_y(8.0, kind="STAIRS_UP"), edge_y(6.0, kind="CURB")]
    h, d = tg.match_ground(hs, 2, 0, NORTH, "STAIRS_UP", 7.4)
    assert d == pytest.approx(
        5.0
    )  # the first edge ahead, not the one nearest 7.4; the curb is not a flight
    h, d = tg.match_ground(hs, 2, 0, NORTH, "CURB", 5.5)
    assert d == pytest.approx(6.0)


def test_an_over_read_of_the_first_step_stays_matched_to_it_and_counts_wrong():
    # twelve risers 0.33 m apart: the first is 1.0 m ahead, and any over-read lands near a later one
    c = cp.build()
    hz = tg.campus_hazards(c)
    x, y = 29.5, cp.UPPER_STAIRS_Y - 1.0
    for reported in (1.5, 2.0, 3.0):  # over-reads by 0.5, 1.0 and 2.0 m
        d = tg.match_ground(hz, x, y, NORTH, "STAIRS_UP", reported)[1]
        assert d == pytest.approx(1.0)
        assert abs(reported - d) > 0.25  # calibrate.RIGHT_M: wrong, not nearly right


def test_a_drop_report_may_name_the_top_of_stairs_down():
    stairs = edge_y(4.0, kind="STAIRS_DOWN")
    assert tg.match_ground([stairs], 2, 0, NORTH, "DROP", 4.2)[1] == pytest.approx(4.0)
    assert tg.match_ground([stairs], 2, 0, NORTH, "STAIRS_UP", 4.0) is None


def test_false_report_when_nothing_of_its_kind_is_within_the_gate():
    hs = [edge_y(5.0)]
    assert tg.match_ground(hs, 2, 0, NORTH, "STAIRS_UP", 5.0 + tg.GATE_M + 0.1) is None
    assert tg.match_ground(hs, 2, 0, NORTH, "STAIRS_UP", 5.0 + tg.GATE_M - 0.1) is not None
    assert tg.match_ground(hs, 2, 0, -NORTH, "STAIRS_UP", 5.0) is None  # facing away: none ahead
    assert tg.match_ground(hs, 2, 0, NORTH, "STAIRS_UP", 9.0, gate_m=5.0) is not None  # the gate


def test_a_big_over_read_is_a_large_error_not_a_false_report():
    """The old 2 m gate dropped the worst over-reads as false and left them out of the margins."""
    hs = [edge_y(5.0)]
    got = tg.match_ground(hs, 2, 0, NORTH, "STAIRS_UP", 5.0 + 4.5)  # over-read by 4.5 m
    assert got is not None and got[1] == pytest.approx(5.0)
    assert 5.0 + 4.5 - got[1] > tg.LARGE_ERROR_M


def test_the_tally_counts_matched_large_and_false_reports_per_sensor_and_kind():
    t = tg.Tally()
    t.add("LIDAR", "DROP", 3.1, 3.0)  # matched
    t.add("LIDAR", "DROP", 6.0, 3.0)  # matched, a 3 m error
    t.add("LIDAR", "DROP", 3.0, None)  # false
    t.add("CAMERA", "DROP", 1.0, 1.1)
    assert t.n[("LIDAR", "DROP")] == [2, 1, 1] and t.n[("CAMERA", "DROP")] == [1, 0, 0]
    text = "\n".join(t.lines())
    assert "LIDAR" in text and "false" in text


# ---- the truth is measured from the sensor, as the reports are


def test_the_sensor_offsets_are_the_cores_own():
    cfg = (ROOT / "src" / "mana_sim" / "config" / "core.yaml").read_text()
    got = {k: float(re.search(rf"^\s*{k}: ([\d.]+)", cfg, re.M).group(1)) for k in
           ("camera_m", "depth_camera_m", "lidar_m")}  # fmt: skip
    assert tg.SENSOR_M["CAMERA"] == tg.SENSOR_M["CLASSIFIER"] == tg.SENSOR_M["DETECTOR"]
    assert tg.SENSOR_M["CAMERA"] == got["camera_m"]
    assert tg.SENSOR_M["DEPTH_CAMERA"] == got["depth_camera_m"]
    assert tg.SENSOR_M["LIDAR"] == got["lidar_m"]


def test_true_distance_is_from_each_sensors_origin_not_from_the_chairs_front():
    """A chair at (2, 0) facing north, an edge at y = 5. The core turns a report's distance (from
    its sensor) into one from the front by subtracting Mount.ahead_of_sensor, so the truth must be
    from the sensor too: the front (wheels 0.47 m, tracks 1.1 m) built in a +0.12 m / +0.75 m
    bias on the unsafe side (the true distance came out too short against what was reported)."""
    hs = [edge_y(5.0)]
    for sensor, ahead in (("CAMERA", 0.35), ("DEPTH_CAMERA", 0.35), ("LIDAR", 0.4)):
        sx, sy = tg.sensor_xy(2.0, 0.0, NORTH, sensor)
        assert (sx, sy) == pytest.approx((2.0, ahead))
        h, d = tg.match_ground(hs, sx, sy, NORTH, "STAIRS_UP", 4.6)
        assert d == pytest.approx(5.0 - ahead), sensor
    assert tg.match_ground(hs, *tg.sensor_xy(2.0, 0.0, NORTH, "LIDAR"), NORTH, "STAIRS_UP", 4.6)[
        1
    ] != pytest.approx(5.0 - 0.47)  # not from the wheels' front
    assert tg.sensor_xy(2.0, 0.0, NORTH, "DETECTOR") == tg.sensor_xy(2.0, 0.0, NORTH, "CAMERA")


# ---- obstacles


def test_obstacle_is_the_first_box_along_the_heading_and_bearing():
    near = tg.Rect("near", 1, 3, 4, 5, 0, 2)
    far = tg.Rect("far", 1, 3, 8, 9, 0, 2)
    h, d = tg.match_obstacle([far, near], 2, 0, NORTH, 0.0, 4.2)
    assert (h.name, d) == ("near", pytest.approx(4.0))
    # a bearing to the left (REP 103: positive) turns the ray west, off the box
    assert tg.match_obstacle([near], 2, 0, NORTH, math.radians(40), 4.0) is None
    # a report of the far box while the near one is first is the near one's, over-read by 4 m: a
    # large error, logged, not dropped as false (the gate is wide: selection bias, see GATE_M)
    h, d = tg.match_obstacle([far, near], 2, 0, NORTH, 0.0, 8.0)
    assert (h.name, d) == ("near", pytest.approx(4.0))
    assert tg.match_obstacle([far, near], 2, 0, NORTH, 0.0, 4.0 + tg.GATE_M + 0.1) is None


def test_a_box_the_ray_starts_inside_is_not_hit():
    assert tg.ray_rect(2, 4.5, 0, 1, tg.Rect("in", 1, 3, 4, 5, 0, 2)) is None


# ---- the worlds


def test_campus_hazards_are_the_campus_geometry():
    c = cp.build()
    hz = {h.name: h for h in tg.campus_hazards(c)}
    # the first riser of the south steps is two treads before the wall at y 6
    assert hz["steps_up"].a[1] == pytest.approx(6 - 2 * cp.TREAD)
    assert hz["stairs_down"].a[1] == pytest.approx(26.0)
    assert hz["upper_stairs_up"].a[1] == pytest.approx(cp.UPPER_STAIRS_Y)
    assert hz["upper_stairs_down"].a[1] == pytest.approx(
        cp.UPPER_STAIRS_Y + (cp.UPPER_RISERS - 1) * cp.TREAD
    )
    assert hz["curb_west"].a[1] == pytest.approx(-6.0) and hz["curb_east"].a[0] == 22.0
    assert {h.kind for h in hz.values()} == set(tg.COMPATIBLE)
    # facing the steps from the 'before_steps' start: 3 m from the chair's centre to the first riser
    x, y, yaw, _ = c.starts["before_steps"]
    d = tg.distance_to_hazard(x, y, yaw, hz["steps_up"])
    assert d == pytest.approx(6 - 2 * cp.TREAD - y)


def test_every_campus_start_hazard_is_found_from_its_start():
    c = cp.build()
    hz = tg.campus_hazards(c)
    for start, kind in (("street", "CURB"), ("terrace", "DROP"), ("hall", "STAIRS_DOWN"),
                        ("upper_floor", "STAIRS_DOWN"), ("before_upper_stairs", "STAIRS_UP"),
                        ("before_entrance_ramp", "RAMP")):  # fmt: skip
        x, y, yaw, _ = c.starts[start]
        got = tg.match_ground(hz, x, y, yaw, kind, 1.0, gate_m=tg.MAX_RANGE_M)
        assert got is not None, start


def test_slope_is_in_the_table_only_when_the_campus_has_it():
    c = cp.build()
    names = {h.name for h in tg.campus_hazards(c)}
    assert ("slope_foot" in names) == (hasattr(cp, "SLOPE_Y"))
    assert ("slope_crest" in names) == (hasattr(cp, "SLOPE_Y"))


def test_glass_is_an_obstacle_for_the_camera_and_the_3d_camera_not_for_the_lidar():
    # Gazebo's depth camera ignores its visibility_mask and reads the glass (sim README, Glass)
    c = cp.build()
    x, y, yaw, z = c.starts["before_glass_door"]
    for sensor, name in (
        ("CAMERA", "glass_door"),
        ("LIDAR", "wall_"),
        ("DEPTH_CAMERA", "glass_door"),
    ):
        rects = tg.obstacle_rects(c, z, sensor)
        got = tg.match_obstacle(rects, x, y, yaw, 0.0, 4.0, gate_m=tg.MAX_RANGE_M)
        assert got is not None and got[0].name.startswith(name), sensor
    # the glass door is 4 m from the start (x 17 to 21.0)
    rects = tg.obstacle_rects(c, z, "CAMERA")
    assert tg.match_obstacle(rects, x, y, yaw, 0.0, 4.0)[1] == pytest.approx(4.0)


def test_route_hazards_match_the_sdf():
    sdf = (ROOT / "src" / "mana_sim" / "worlds" / "mana_route.sdf").read_text()

    def box(name):  # (centre x, length) of a collision box
        m = re.search(
            rf'<collision name="{name}"><pose>([-\d.]+) [-\d.]+ [-\d.]+ [^<]*</pose>\s*'
            r"<geometry><box><size>([-\d.]+) ",
            sdf,
        )
        return float(m.group(1)), float(m.group(2))

    edges = {n: x for n, _, x in tg.ROUTE_EDGES}
    cx, ln = box("ramp_up")
    assert edges["ramp_up"] == pytest.approx(cx - 2.0, abs=0.01)  # its 4 m run, centre 10.006
    cx, ln = box("step_up_1")
    assert edges["stairs_up"] == pytest.approx(cx - ln / 2)
    cx, ln = box("step_up_3")
    assert edges["stairs_down"] == pytest.approx(cx + ln / 2)
    cx, ln = box("curb")
    assert edges["curb"] == pytest.approx(cx - ln / 2)
    assert edges["drop"] == 38.0


def test_route_hazards_seen_from_its_start():
    hs = tg.route_hazards()
    assert tg.match_ground(hs, 1.47, 0, 0.0, "RAMP", 6.5)[1] == pytest.approx(8.0 - 1.47)
    assert tg.match_ground(hs, 30.0, 0, 0.0, "DROP", 8.0)[1] == pytest.approx(8.0)


def test_todo_is_listed_for_every_world():
    assert set(tg.TODO) == {"campus", "route", "indoor"}
    assert tg.world_hazards("indoor") == []


def test_obstacle_reports_have_truth_only_on_the_campus():
    assert tg.has_obstacle_truth("campus")
    assert not tg.has_obstacle_truth("route") and not tg.has_obstacle_truth("indoor")


# ---- the log is what tools/calibrate.py reads


def test_calibrate_reads_the_probe_csv_and_counts_a_false_report_as_wrong(tmp_path):
    f = tmp_path / "truth_0.csv"
    f.write_text(
        "run,t,sensor,kind,reported_m,true_m,trust\n"
        "0,1.0,DEPTH_CAMERA,STAIRS_UP,3.100,3.000,0.9\n"
        "0,2.0,LIDAR,OBSTACLE,2.000,,0.8\n"
    )
    rows = calibrate.csv_rows(f)
    assert [r.right for r in rows] == [True, False]
    assert rows[0].error_m == pytest.approx(0.1) and math.isnan(rows[1].error_m)
    assert (rows[0].run, rows[0].trust) == (0, 0.9)


# ---- reports at 0, the steps of a flight, what the lidar's plane meets


def test_a_report_at_zero_is_on_the_hazard_not_a_false_report():
    h = [edge_y(10.0)]
    # the sensor is 1.5 m past the riser (y 11.5), on the flight: the edge is behind it
    got = tg.match_ground(h, 2.0, 11.5, NORTH, "STAIRS_UP", 0.0)
    assert got is not None and got[1] == 0.0
    # the edge 0.4 m ahead is in the blind zone: its true distance is kept
    assert tg.match_ground(h, 2.0, 9.6, NORTH, "STAIRS_UP", 0.0)[1] == pytest.approx(0.4)
    # an edge 2 m ahead is not at 0, and one 6 m behind is not under the chair
    assert tg.match_ground(h, 2.0, 8.0, NORTH, "STAIRS_UP", 0.0) is None
    assert tg.match_ground(h, 2.0, 16.0, NORTH, "STAIRS_UP", 0.0) is None
    # no hazard of its kind at all (a curb on a flight) is a false report, as before
    assert tg.match_ground(h, 2.0, 11.5, NORTH, "CURB", 0.0) is None


def test_a_report_a_little_over_zero_is_matched_by_distance_as_before():
    assert tg.match_ground([edge_y(10.0)], 2.0, 9.0, NORTH, "STAIRS_UP", 1.0)[1] == pytest.approx(1)
    assert tg.match_ground([edge_y(10.0)], 2.0, 11.0, NORTH, "STAIRS_UP", 0.3) is None  # behind


def test_every_step_of_the_upper_flight_is_an_edge():
    c = cp.build()
    hz = tg.campus_hazards(c)
    y0 = cp.UPPER_STAIRS_Y + 4 * cp.TREAD  # the fifth riser, seen from the south
    x, y = 29.5, y0 - 0.4
    got = tg.match_ground(hz, x, y, NORTH, "STAIRS_UP", 0.07)
    assert got is not None and got[1] == pytest.approx(0.07)  # the fourth riser, 0.07 ahead
    # going down, the next step's edge is just ahead, not only the top of the flight
    got = tg.match_ground(hz, x, y0 + 0.4, -NORTH, "STAIRS_DOWN", 0.07)
    assert got is not None and got[1] == pytest.approx(0.07)


def test_the_lidar_meets_the_flight_where_a_step_reaches_its_scan_plane():
    c = cp.build()
    x, y, yaw, _ = c.starts["before_upper_stairs"]
    ground = c.plaza  # the chair stands on the plaza
    fx, fy = tg.sensor_xy(x, y, yaw, "LIDAR")
    got = tg.match_obstacle(tg.obstacle_rects(c, ground, "LIDAR"), fx, fy, yaw, 0.0, 3.59)
    # from the logged drive: reported 3.59 m, the fourth riser (y 8.99) from y 5.4
    assert got is not None and got[0].name.startswith("upper_stairs_")
    assert got[1] == pytest.approx(3.59, abs=0.05)
    # the 3D camera reads the steps as ground, not as an obstacle
    rects = tg.obstacle_rects(c, ground, "DEPTH_CAMERA")
    assert not any(r.name.startswith("upper_stairs_") and "wall" not in r.name for r in rects)


def test_truth_replay_recomputes_true_m_from_the_logged_pose(tmp_path):
    import json
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    import truth_replay as tr

    c = cp.build()
    z = c.plaza + tg.SETTLED_M
    y0 = cp.UPPER_STAIRS_Y - 3.0  # chair heading north up the flight, at y0 + t
    trace = {"samples": [[t, 29.5, y0 + t, z, math.pi / 2, 0, 0] for t in (0.0, 1.0, 2.0)]}
    (tmp_path / "leg.json").write_text(json.dumps(trace))
    head = "run,t,sensor,kind,reported_m,true_m,trust\n"
    # at t=1 the sensor is `ahead` m before the first riser; reports 0.5 m and 1.0 m too far
    _, fy = tg.sensor_xy(29.5, y0 + 1.0, math.pi / 2, "DEPTH_CAMERA")
    ahead = cp.UPPER_STAIRS_Y - fy
    rows = [f"0,1.0,DEPTH_CAMERA,STAIRS_UP,{ahead + e:.3f},,0.9" for e in (0.5, 1.0)]
    (tmp_path / "truth_leg.csv").write_text(head + "\n".join(rows) + "\n")
    out = tmp_path / "out"
    tr.main([str(tmp_path), str(out)])
    got = [r.split(",")[5] for r in (out / "truth_leg.csv").read_text().splitlines()[1:]]
    assert [float(g) for g in got] == [pytest.approx(ahead, abs=1e-3)] * 2
