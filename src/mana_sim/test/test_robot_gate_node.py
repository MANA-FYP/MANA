"""The gate node with an all-round view (robot_gate_node.py): how it joins its cameras, its lidar
and the gate. ROS 2 (rclpy), no Gazebo: messages are handed to its callbacks and its publishers
replaced by lists (komail0's review of #371)."""

import math
import struct

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_sim.robot_gate_node import RobotGate
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, LaserScan

from mana_msgs.msg import DriveRequest, ObstacleReport


class Sink:
    """Stands in for a publisher."""

    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(m)


@pytest.fixture
def node():
    rclpy.init()
    n = RobotGate(
        parameter_overrides=[
            Parameter("surround_cameras", Parameter.Type.STRING_ARRAY, ["left", "right"]),
            Parameter("surround_left_pose", value=[0.0, 0.38, 0.8, 1.5708, 0.75]),
            Parameter("surround_right_pose", value=[0.0, -0.38, 0.8, -1.5708, 0.75]),
            Parameter("device_width_m", value=0.74),
        ]
    )
    n.obstacle, n.out, n.note = Sink(), Sink(), Sink()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def depth_image(value=2.0, height=12, width=16, pad=0, encoding="32FC1"):
    m = Image(height=height, width=width, encoding=encoding, is_bigendian=0)
    m.step = width * 4 + pad
    row = struct.pack(f"<{width}f", *([value] * width)) + b"\0" * pad
    m.data = row * height
    return m


def drive(n, forward=0.5, turn=0.0):
    n.on_driver(Twist(linear=Vector3(x=forward), angular=Vector3(z=turn)))
    n.on_request(DriveRequest(mode=0, stop=False, speed_limit=1.0))


def surround_reports(n):
    return [m for m in n.obstacle.sent if m.source == ObstacleReport.SURROUND]


def test_the_lidar_alone_is_not_the_all_round_view(node):
    # the cameras never publish: no clear report goes to the core, and the robot is held
    scan = LaserScan(angle_min=-1.0, angle_increment=0.1, range_min=0.1, range_max=10.0)
    scan.ranges = [5.0] * 21
    node.on_scan(scan)
    node.report()
    assert surround_reports(node) == []
    drive(node)
    node.tick()
    assert (node.out.sent[-1].linear.x, node.out.sent[-1].angular.z) == (0.0, 0.0)
    assert node.note.sent[-1].data.startswith("held: all-round view: left not fresh")


def test_a_camera_with_no_readings_does_not_count(node):
    node.on_depth("left", depth_image())
    node.on_depth("right", depth_image(value=math.nan))
    node.report()
    assert surround_reports(node) == []
    assert "right has no readings" in node.view_why


def test_with_every_camera_fresh_the_core_hears_and_the_driver_passes(node):
    for name in ("left", "right"):
        node.on_depth(name, depth_image())
    node.report()
    (r,) = surround_reports(node)
    assert r.distance_m == math.inf  # nothing near
    drive(node, 0.5, 0.2)
    node.tick()
    assert (node.out.sent[-1].linear.x, node.out.sent[-1].angular.z) == pytest.approx((0.5, 0.2))
    assert node.note.sent[-1].data == ""


def test_a_view_gone_stale_holds_the_robot_and_says_so(node):
    for name in ("left", "right"):
        node.on_depth(name, depth_image())
    node.report()
    at, xy = node.solid
    node.solid = (at - 1.0, xy)  # a second old: the cameras froze
    drive(node)
    node.tick()
    assert (node.out.sent[-1].linear.x, node.out.sent[-1].angular.z) == (0.0, 0.0)
    assert node.note.sent[-1].data.startswith("held")


def test_a_padded_or_unknown_image_does_not_end_the_node(node):
    node.on_depth("left", depth_image(pad=8))  # rows padded: reshaped by hand, this raised
    assert node.clouds["left"][2]
    node.on_depth("right", depth_image(encoding="rgb8"))  # not a depth image: left out
    broken = depth_image()
    broken.data = broken.data[:10]  # shorter than its rows
    node.on_depth("right", broken)
    assert "right" not in node.clouds
