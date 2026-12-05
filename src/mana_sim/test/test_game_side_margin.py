"""Game take a_r2 (campus plaza, Gazebo, 5 Dec), replayed: after its stop the SAHARA chair went
round a person standing on its old line and passed them at 0.60 m/s with 0.29 m between its side
and them, under "Way clear, go ahead." The game's gate has the lidar but no all-round cameras.
A person-sized thing the lidar has within person_beside_m (0.5 m) of a side now slows the chair,
with or without the cameras; a wall keeps beside_m (0.3 m)."""

import math

import numpy as np
import pytest
import rclpy
from mana_sim.robot_gate_node import RobotGate
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan

from mana_msgs.msg import ObstacleReport
from mana_sim import surround as sr

GAME_FP = sr.Footprint(0.70, 0.79, 0.375)  # robot_gate_sahara.yaml: front, rear, half width
LIDAR = sr.Mount(0.70, 0.0, 0.30)  # on the front bracket
PERSON_R = 0.25
# the person's place from the chair's base frame (x ahead, y left), a_r2 17.6 to 23.5 s
A_R2 = [(1.43, 0.92), (1.35, 0.92), (1.10, 0.92), (0.82, 0.93), (0.43, 0.93), (0.29, 0.92)]
A_R2 += [(0.16, 0.93), (-0.04, 0.92), (-0.16, 0.92)]
ANGLE_MIN, STEP, BEAMS = -2.35, 0.01, 471  # 270 degrees


def ranges_of(cx, cy, r=PERSON_R, wall_y=None):
    """A lidar's ranges (from LIDAR) to a round thing at (cx, cy) in the base frame, and to a wall
    along y = wall_y; inf elsewhere."""
    out = []
    px, py = cx - LIDAR.x, cy - LIDAR.y
    for i in range(BEAMS):
        a = ANGLE_MIN + i * STEP
        dx, dy = math.cos(a), math.sin(a)
        best = math.inf
        b = px * dx + py * dy
        disc = b * b - (px * px + py * py - r * r)
        if disc >= 0.0 and b - math.sqrt(disc) > 0.0:
            best = b - math.sqrt(disc)
        if wall_y is not None and dy * wall_y > 0.0:
            best = min(best, wall_y / dy)
        out.append(best)
    return out


def lidar_points(rng):
    return sr.scan_points(rng, ANGLE_MIN, STEP, LIDAR, 0.1, 10.0)


def narrow(rng):
    pts = lidar_points(rng)
    ranges = np.hypot(pts[:, 0] - LIDAR.x, pts[:, 1] - LIDAR.y)
    return sr.beside_narrow(sr.Tracker().clusters(pts[:, :2], ranges), GAME_FP)


def test_a_r2_the_person_beside_slows_the_chair_all_the_way_past():
    for cx, cy in A_R2:
        found = narrow(ranges_of(cx, cy))
        assert found.label in (sr.CLOSE_BESIDE, sr.NARROW_PASSAGE), (cx, cy)
        assert found.distance_m <= sr.DEFAULTS.passage_ahead_m


def test_a_person_045_m_from_the_side_slows_a_wall_as_near_does_not():
    """0.45 m from the side: the all-round view's rule (beside_m 0.3) let it by at full speed; a
    person-sized thing slows the chair, a wall that near does not."""
    y = GAME_FP.half_m + 0.45 + PERSON_R
    rng = ranges_of(0.3, y)
    assert sr.report(sr.solid(lidar_points(rng), GAME_FP), GAME_FP) == sr.NOTHING
    assert narrow(rng).label == sr.CLOSE_BESIDE
    wall = ranges_of(50.0, 50.0, wall_y=GAME_FP.half_m + 0.45)  # nothing round, only the wall
    assert narrow(wall) == sr.NOTHING


@pytest.fixture
def game_gate():
    rclpy.init()
    n = RobotGate(
        parameter_overrides=[
            Parameter("device_width_m", value=0.75),
            Parameter("front_m", value=0.70),
            Parameter("rear_m", value=0.79),
            Parameter("lidar_pose", value=[0.70, 0.0, 0.30, 0.0]),
        ]
    )
    sent = []
    n.obstacle.publish = sent.append
    yield n, sent
    n.destroy_node()
    rclpy.shutdown()


def test_a_r2_the_game_gate_without_cameras_tells_the_core_of_the_person_beside(game_gate):
    node, sent = game_gate
    for cx, cy in A_R2:
        sent.clear()
        scan = LaserScan(angle_min=ANGLE_MIN, angle_increment=STEP, range_min=0.1, range_max=10.0)
        scan.ranges = [r if math.isfinite(r) else 20.0 for r in ranges_of(cx, cy)]
        scan.header.stamp = node.get_clock().now().to_msg()
        node.on_scan(scan)
        labels = [m.label for m in sent if m.source == ObstacleReport.LIDAR]
        assert labels and labels[-1] in (sr.CLOSE_BESIDE, sr.NARROW_PASSAGE), (cx, cy, labels)
