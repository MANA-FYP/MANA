"""go_to_node through ROS: what it sends Nav2's costmaps from a report of MANA's 3D camera
(mana_cloud marks the thing; mana_clear only clears the corridor before it)."""

import time

import pytest
import rclpy
from mana_sim.go_to_node import GoToNode
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc

from mana_msgs.msg import ObstacleReport


@pytest.fixture
def node():
    rclpy.init(args=["--ros-args", "-p", "web_port:=0"])  # no page
    go, probe = GoToNode(), rclpy.create_node("probe")
    got = {"/mana_cloud": [], "/mana_clear": []}
    for topic, seen in got.items():
        probe.create_subscription(PointCloud2, topic, seen.append, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(go)
    executor.add_node(probe)

    def spin(seconds=1.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.05)

    spin()  # the probe's subscriptions matched
    yield go, got, spin
    for n in (go, probe):
        n.destroy_node()
    rclpy.shutdown()


def points(msgs):
    return [tuple(float(v) for v in p) for m in msgs for p in pc.read_points(m, ("x", "y"))]


def depth(distance_m, label="obstacle", source=ObstacleReport.DEPTH_CAMERA):
    m = ObstacleReport(source=source, distance_m=distance_m, trust=0.9)
    m.label = label
    return m


def test_a_box_is_marked_and_the_corridor_before_it_cleared(node):
    go, got, spin = node
    go.on_obstacle(depth(1.5))
    spin()
    marks, cleared = points(got["/mana_cloud"]), points(got["/mana_clear"])
    assert marks and all(abs(x - 1.95) < 1e-3 for x, _y in marks)  # 0.45 m camera + 1.5 m
    assert cleared and max(x for x, _y in cleared) == pytest.approx(1.75)  # 0.2 m short of it


def test_a_person_is_not_marked_but_the_way_before_them_is_cleared(node):
    go, got, spin = node
    go.on_obstacle(depth(1.2, "person"))
    spin()
    assert not got["/mana_cloud"] and points(got["/mana_clear"])


def test_glass_the_detector_names_is_not_cleared_by_the_camera_reading_past_it(node):
    """Review of #415: the camera reads the wall 2.8 m out through a glass door 1.5 m out."""
    go, got, spin = node
    go.on_obstacle(depth(1.5, "glass", ObstacleReport.DETECTOR))
    go.on_obstacle(depth(2.8, "wall"))
    go.on_obstacle(depth(float("inf")))  # nor by its "nothing ahead" fan
    spin()
    assert points(got["/mana_cloud"]) and not got["/mana_clear"]
    assert any(abs(x - 1.95) < 1e-3 for x, _y in points(got["/mana_cloud"]))  # the glass


def test_a_suitcase_the_detector_names_ends_the_cameras_band_short_of_it(node):
    go, got, spin = node
    go.on_obstacle(depth(1.0, "suitcase", ObstacleReport.DETECTOR))
    go.on_obstacle(depth(2.5, "counter"))
    spin()
    assert max(x for x, _y in points(got["/mana_clear"])) <= 0.45 + 1.0 - 0.2 + 1e-3


def test_amcl_is_given_its_base_frames_place_ahead_of_the_chairs():
    """AMCL's base frame is the point the chair turns about (multifloor.launch.py turn_centre_x,
    0.22 m ahead of base_footprint): the chair's place told it is moved there along its heading."""
    import math

    from geometry_msgs.msg import PoseWithCovarianceStamped

    rclpy.init(args=["--ros-args", "-p", "web_port:=0", "-p", "amcl_base_x_m:=0.22"])
    go, probe = GoToNode(), rclpy.create_node("probe")
    got = []
    probe.create_subscription(PoseWithCovarianceStamped, "initialpose", got.append, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(go)
    executor.add_node(probe)
    end = time.monotonic() + 1.0
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    go.relocalise(10.0, 16.1, math.pi / 2)
    go.place()
    end = time.monotonic() + 1.0
    while not got and time.monotonic() < end:
        executor.spin_once(timeout_sec=0.05)
    p = got[-1].pose.pose.position
    assert abs(p.x - 10.0) < 1e-6 and abs(p.y - (16.1 + 0.22)) < 1e-6
    for n in (go, probe):
        n.destroy_node()
    rclpy.shutdown()


def _odom_at(go, x: float) -> None:
    from nav_msgs.msg import Odometry

    m = Odometry()
    m.pose.pose.position.x, m.pose.pose.orientation.w = x, 1.0
    go.on_odom(m)


def test_glass_holds_the_clearing_off_whatever_the_detector_names_after_it(node):
    """Review of #415: the glass flag went with the detector's latest mark only, so a suitcase
    named after the glass let the camera, which reads through glass, clear the glass's mark."""
    go, got, spin = node
    _odom_at(go, 0.0)
    go.on_obstacle(depth(1.5, "glass", ObstacleReport.DETECTOR))
    go.on_obstacle(depth(2.5, "suitcase", ObstacleReport.DETECTOR))
    go.on_obstacle(depth(2.8, "wall"))
    spin()
    assert not got["/mana_clear"]


def test_the_detectors_thing_is_kept_where_it_is_as_the_chair_goes_on(node):
    """Review of #415: its place was kept in the chair's frame of when it was named; 1 m on, the
    band went 1 m past it. Kept in the odometry's frame, the band ends short of it still."""
    go, got, spin = node
    _odom_at(go, 0.0)
    go.on_obstacle(depth(1.5, "suitcase", ObstacleReport.DETECTOR))  # at x 1.95
    _odom_at(go, 1.0)  # the chair 1 m on: the suitcase 0.95 m ahead of base_link
    go.on_obstacle(depth(2.6, "wall"))
    spin()
    assert all(x <= 0.95 - 0.2 + 1e-3 for x, _y in points(got["/mana_clear"]))
