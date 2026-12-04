"""core_node and the reports from behind: not used by default; with rear_sensors, read while the
host is asked to reverse."""

import time

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.core_node import CoreNode
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter

from mana_msgs.msg import DriveRequest, GroundReport, ObstacleReport


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def drive(rear_sensors: bool, speed: float) -> DriveRequest:
    """The core's request after 1.5 s of flat ground ahead and an obstacle behind."""
    core = CoreNode(parameter_overrides=[Parameter("rear_sensors", value=rear_sensors)])
    probe = rclpy.create_node("probe")
    drives = []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    obstacle = probe.create_publisher(ObstacleReport, "obstacle", 10)
    asked = probe.create_publisher(Twist, "cmd_vel", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        now = probe.get_clock().now().to_msg()
        for behind in (False, True):
            m = GroundReport(trust=0.9, source=GroundReport.DEPTH_CAMERA, behind=behind)
            m.header.stamp = now
            ground.publish(m)
        m = ObstacleReport(trust=0.9, source=ObstacleReport.DEPTH_CAMERA, distance_m=0.3)
        m.behind, m.header.stamp = True, now
        obstacle.publish(m)
        asked.publish(Twist(linear=Vector3(x=speed)))
        executor.spin_once(timeout_sec=0.02)
    for node in (core, probe):
        executor.remove_node(node)
        node.destroy_node()
    return drives[-1]


def test_without_rear_sensors_reports_from_behind_are_not_used(ros):
    assert not drive(False, -0.2).stop


def test_with_rear_sensors_what_is_behind_stops_it_only_while_reversing(ros):
    assert not drive(True, 0.2).stop
    request = drive(True, -0.2)
    assert request.stop and request.reason == "Obstacle ahead, stopping"
