"""sahara_depth_node: the rear 3D camera's second set of settings, for Stair mode."""

import math
from pathlib import Path

import pytest
import rclpy
from mana_sim.sahara_depth_node import SaharaDepthNode
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState

from mana_msgs.msg import GroundReport, MotionReport, ObstacleReport
from mana_sim import sahara

CONFIG = sahara.load(str(Path(__file__).resolve().parents[1] / "config" / "sahara_mounts.yaml"))
PARAMS = {
    **sahara.depth_settings(CONFIG, "rear_depth_link"),
    **sahara.rear_stair_settings(CONFIG),
}


@pytest.fixture
def node():
    rclpy.init()
    node = SaharaDepthNode(parameter_overrides=[Parameter(k, value=v) for k, v in PARAMS.items()])
    yield node
    node.destroy_node()
    rclpy.shutdown()


def arms(node, share):
    angle = share * sahara.REAR_ARM_STAIR_RAD
    node.on_joints(JointState(name=["rear_arm_left_joint"], position=[angle]))


def test_stair_mode_has_its_own_settings_and_drive_mode_s_are_depth_node_s(node):
    drive = (node.height_m, node.pitch_rad, node.settings, node.structure)
    assert drive[:2] == (1.55, 0.6)
    arms(node, 1.0)
    assert (node.height_m, node.pitch_rad) == pytest.approx((0.551, 1.4), abs=0.002)
    assert node.settings.min_range_m < 0 and node.structure.min_height_m == 0.25
    arms(node, 0.5)  # on the way: the settings wait for the arms to arrive
    assert node.height_m < 1.0
    arms(node, 0.0)
    assert (node.height_m, node.pitch_rad, node.settings, node.structure) == drive


def test_in_stair_mode_the_slope_is_the_ground_s_not_the_leaning_body_s(node):
    lean = CONFIG["chair"]["stair_lean_rad"]
    for share, pitch, slope in ((1.0, lean, 0.0), (0.0, 0.1, 0.1)):
        arms(node, share)
        node.on_motion(MotionReport(pitch_rad=pitch, trust=1.0))
        assert node.chair_pitch[0] == pytest.approx(slope, abs=1e-6)


def ground(kind, distance, step=0.2, seen=1.4):
    return GroundReport(
        ground=kind, distance_m=distance, step_height_m=step, seen_to_m=seen, trust=0.9
    )


def test_in_stair_mode_distances_are_told_from_where_the_camera_is_in_drive_mode(node):
    arms(node, 1.0)
    shift = PARAMS["stair_shift_m"]
    for raw, told in ((0.3, 0.3 + shift), (-0.05, shift - 0.05), (0.0, 0.0)):  # 0: blind zone
        m = ground(GroundReport.CURB, raw)
        node.correct_ground(m)
        assert m.distance_m == pytest.approx(told, abs=1e-5), raw
        assert m.seen_to_m == pytest.approx(1.4 + shift, abs=1e-5)
    m = ObstacleReport(distance_m=0.1)
    node.correct_obstacle(m)
    assert m.distance_m == pytest.approx(0.1 + shift, abs=1e-5)


def test_the_landing_under_the_camera_is_sent_as_unknown_and_a_real_drop_as_a_drop(node):
    arms(node, 1.0)
    node.slope = -0.55  # backing up a flight
    m = ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.UNKNOWN and m.trust == 0.0 and math.isnan(m.distance_m)
    m = ground(GroundReport.DROP, 0.0, step=1.4, seen=2.5)
    node.correct_ground(m)
    assert m.ground == GroundReport.DROP and m.distance_m == 0.0
    arms(node, 0.0)  # Drive mode: nothing is changed
    m = ground(GroundReport.DROP, 0.0, step=0.5, seen=2.5)
    node.correct_ground(m)
    assert (m.ground, m.distance_m, m.seen_to_m) == (GroundReport.DROP, 0.0, 2.5)
