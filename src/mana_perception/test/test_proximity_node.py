"""End to end: the cliff line's and the ring's scans reach the core's topics as GroundReport.CLIFF
and ObstacleReport.ULTRASONIC (mana_perception proximity_node), and nothing is sent outside the
host's active phase."""

import math
import time

import pytest
import rclpy
from mana_perception.proximity_node import ProximityNode
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from mana_msgs.msg import GroundReport, ObstacleReport

HEIGHT, PITCH = 0.25, 0.6  # the node's defaults, as sahara_mounts.yaml mounts the cliff line


@pytest.fixture
def ros():
    rclpy.init(args=["--ros-args", "-r", "__ns:=/proximity_node_test"])
    yield
    rclpy.shutdown()


def cliff_scan(depth: float) -> LaserScan:
    """A scan of its own (five beams over +-0.5 rad: the node takes the angles from the scan,
    whatever the mounts' line has), the floor this much lower than level under all of them."""
    m = LaserScan(angle_min=-0.5, angle_max=0.5, angle_increment=0.25, range_min=0.05)
    m.range_max = 1.5
    m.ranges = [(HEIGHT + depth) / (math.cos(-0.5 + 0.25 * i) * math.sin(PITCH)) for i in range(5)]
    m.header.frame_id = "cliff_front_link"
    return m


def ring_scan(ahead: float) -> LaserScan:
    """A fan over +-0.85 rad, an echo straight ahead, nothing else within reach."""
    m = LaserScan(angle_min=-0.85, angle_max=0.85, angle_increment=0.05, range_min=0.05)
    m.range_max = 3.0
    m.ranges = [ahead if abs(-0.85 + 0.05 * i) < 0.1 else math.inf for i in range(35)]
    m.header.frame_id = "ring_front_link"
    return m


def run(scans: dict, phase: str | None = None, gate: str = "", seconds: float = 2.0):
    params = [rclpy.parameter.Parameter("gate", value=gate)] if gate else []
    node, probe = ProximityNode(parameter_overrides=params), rclpy.create_node("probe")
    grounds, obstacles = [], []
    probe.create_subscription(GroundReport, "ground", grounds.append, 10)
    probe.create_subscription(ObstacleReport, "obstacle", obstacles.append, 10)
    pubs = {topic: probe.create_publisher(LaserScan, topic, 10) for topic in scans}
    phase_pub = probe.create_publisher(String, gate, 10) if gate else None
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    end = time.monotonic() + seconds
    while time.monotonic() < end and not (grounds or obstacles):
        if phase_pub is not None:
            phase_pub.publish(String(data=phase))
        for topic, m in scans.items():
            m.header.stamp = probe.get_clock().now().to_msg()
            pubs[topic].publish(m)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()
    return grounds, obstacles


def test_a_kerb_under_the_cliff_line_is_a_drop_from_the_cliff_sensor(ros):
    grounds, _ = run({"cliff/front/scan": cliff_scan(0.15)})
    r = grounds[0]
    assert r.source == GroundReport.CLIFF and r.ground == GroundReport.DROP
    assert r.step_height_m == pytest.approx(0.15, abs=0.01)
    assert r.distance_m == pytest.approx(HEIGHT / math.tan(PITCH), abs=0.01)
    assert not r.behind and r.trust == pytest.approx(0.9)


def test_the_rear_cliff_line_reports_behind(ros):
    grounds, _ = run({"cliff/rear/scan": cliff_scan(0.6)})
    assert grounds[0].ground == GroundReport.DROP and grounds[0].behind


def test_an_echo_ahead_with_no_lidar_is_an_ultrasonic_obstacle(ros):
    _, obstacles = run({"ring/front/scan": ring_scan(1.2)})
    r = obstacles[0]
    assert r.source == ObstacleReport.ULTRASONIC
    assert r.distance_m == pytest.approx(1.2) and not r.behind


def test_nothing_is_sent_outside_the_active_phase(ros):
    grounds, obstacles = run(
        {"cliff/front/scan": cliff_scan(0.6)}, phase="climb", gate="flight", seconds=1.0
    )
    assert grounds == [] and obstacles == []
    grounds, _ = run({"cliff/front/scan": cliff_scan(0.6)}, phase="drive", gate="flight")
    assert grounds and grounds[0].ground == GroundReport.DROP


def test_with_the_odometry_a_curb_cuts_slope_is_a_ramp_and_a_kerb_a_drop(ros):
    """With the odometry (the node's odom): the cliff beams' spot is followed, and a fall in
    the floor read that grew as the chair came on, as a ramp's does, is RAMP; one met all at
    once is DROP."""
    from nav_msgs.msg import Odometry

    params = [
        rclpy.parameter.Parameter("cliff_front_x_m", value=0.76),
    ]
    node = ProximityNode(parameter_overrides=params)
    sent = []
    node.ground.publish = sent.append

    def at(x: float, depth: float) -> int:
        m = Odometry()
        m.pose.pose.position.x, m.pose.pose.orientation.w = x, 1.0
        node.on_odom(m)
        node.on_cliff(cliff_scan(depth), False)
        return sent[-1].ground

    # on 0.025 m a reading, the floor read falling 1:12 from level: a ramp, never a drop
    got = [at(0.025 * k, max(0.0, (0.025 * k - 0.5) / 12)) for k in range(60)]
    assert GroundReport.DROP not in got and GroundReport.RAMP in got
    # back on level floor, then a kerb's 0.15 m all at once: a drop
    assert at(3.0, 0.0) == GroundReport.FLAT and at(3.025, 0.15) == GroundReport.DROP
    node.destroy_node()


def test_the_odometry_on_the_nodes_odom_topic_reaches_the_ramp_watch(ros):
    """The merge with main's ring odometry (#415): two on_odom methods, the later one main's,
    left RampWatch without the beams' spot and every ramp a drop. The odometry is published on
    the node's own odom topic here (as the launch remaps it), not handed to a method."""
    from nav_msgs.msg import Odometry

    params = [rclpy.parameter.Parameter("cliff_front_x_m", value=0.76)]
    node = ProximityNode(parameter_overrides=params)
    probe = rclpy.create_node("probe")
    odom = probe.create_publisher(Odometry, "odom", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    sent = []
    node.ground.publish = sent.append

    def at(x: float, depth: float) -> int:
        m = Odometry()
        m.pose.pose.position.x, m.pose.pose.orientation.w = x, 1.0
        odom.publish(m)
        end = time.monotonic() + 1.0
        while time.monotonic() < end and (node.pose is None or abs(node.pose[0] - x) > 1e-9):
            executor.spin_once(timeout_sec=0.02)
        node.on_cliff(cliff_scan(depth), False)
        return sent[-1].ground

    assert node.spot(False) is None  # nothing yet
    got = [at(0.025 * k, max(0.0, (0.025 * k - 0.5) / 12)) for k in range(60)]
    assert node.spot(False) is not None
    assert GroundReport.DROP not in got and GroundReport.RAMP in got
    for n in (node, probe):
        n.destroy_node()
