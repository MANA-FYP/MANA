"""core_node and the reports from behind: not used by default; with rear_sensors, read while the
host is asked to reverse."""

import time

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.core_node import CoreNode
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Empty

from mana_msgs.msg import DriveRequest, GroundReport, ObstacleReport, UserCommand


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
    assert request.stop and request.reason == "Obstacle behind, stopping"


class Bench:
    """core_node's callbacks called directly, and what it publishes kept: no timers, no spinning."""

    def __init__(self, **parameters):
        parameters = [Parameter(k, value=v) for k, v in parameters.items()]
        self.node = CoreNode(parameter_overrides=parameters)
        self.requests, self.said, self.warnings = [], [], []
        self.node.drive.publish = self.requests.append
        self.node.message.publish = self.said.append

    def ground(
        self, kind=GroundReport.FLAT, distance_m=float("nan"), behind=False, source=None, seen=0.0
    ):
        m = GroundReport(trust=0.9, ground=kind, distance_m=distance_m, behind=behind)
        m.seen_to_m = seen
        m.source = GroundReport.DEPTH_CAMERA if source is None else source
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.node.on_ground(m)

    def ask(self, speed):
        self.node.on_way_asked(Twist(linear=Vector3(x=speed)))


def test_a_change_of_way_is_decided_at_once_and_the_request_says_which_way(ros):
    bench = Bench(rear_sensors=True)
    bench.ground(GroundReport.DROP, 0.3)
    bench.ground(behind=True)
    bench.node.tick()
    assert bench.requests[-1].stop and not bench.requests[-1].behind
    bench.ask(-0.2)
    assert len(bench.requests) == 2 and bench.requests[-1].behind and not bench.requests[-1].stop
    bench.ask(-0.2)  # the same way: no extra request
    assert len(bench.requests) == 2
    bench.ask(0.2)
    assert len(bench.requests) == 3 and not bench.requests[-1].behind and bench.requests[-1].stop
    bench.node.destroy_node()


def test_the_reason_and_what_is_said_name_the_way_behind(ros):
    bench = Bench(rear_sensors=True)
    m = ObstacleReport(trust=0.9, source=ObstacleReport.DEPTH_CAMERA, distance_m=0.3, behind=True)
    m.header.stamp = bench.node.get_clock().now().to_msg()
    bench.node.on_obstacle(m)
    bench.ground(behind=True)
    bench.ask(-0.2)
    assert bench.requests[-1].reason == "Obstacle behind, stopping"
    assert [s.text for s in bench.said] == ["Obstacle behind, stopping"]
    bench.node.destroy_node()


def test_without_rear_sensors_what_is_said_is_as_before(ros):
    bench = Bench()
    bench.ground(GroundReport.DROP, 0.3)
    bench.node.tick()
    assert bench.requests[-1].reason == "Drop ahead, stopping" and not bench.requests[-1].behind
    assert [s.text for s in bench.said] == ["Drop ahead, stopping"]
    bench.node.destroy_node()


def test_the_question_at_stairs_down_behind_still_reaches_the_monitor(ros):
    bench = Bench(rear_sensors=True)
    bench.ask(-0.2)
    for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):
        bench.ground(GroundReport.STAIRS_DOWN, 0.8, behind=True, source=source)
    bench.node.tick()
    assert bench.requests[-1].reason == "Stairs down behind. Say yes to go down on tracks"
    assert bench.node.monitor.asking
    bench.node.destroy_node()


def test_a_3d_camera_that_goes_quiet_behind_is_named(ros):
    # level ground measured 3 m on, and the host's speed to count the way from: the core slows
    # within it (D20), and that slow-down is what is named
    bench = Bench(rear_sensors=True, depth_required=True, top_mps=1.0)
    bench.ground(behind=True, seen=3.0)
    bench.ask(-0.2)
    time.sleep(0.6)  # past max_age_s
    bench.ground(behind=True, source=GroundReport.CAMERA)
    bench.node.tick()
    assert bench.requests[-1].reason == "Nothing watching behind, slowing down"
    assert not bench.requests[-1].stop
    bench.node.destroy_node()


@pytest.mark.parametrize("asked", [False, True])
def test_a_warning_when_nothing_has_said_which_way(ros, asked):
    bench = Bench(rear_sensors=True)
    logger = bench.node.get_logger()
    logger.warning = lambda text, **_: bench.warnings.append(text)
    if asked:
        bench.ask(0.2)
    bench.node.check_way_asked()
    assert bool(bench.warnings) is not asked
    assert asked or "cmd_vel" in bench.warnings[0]
    bench.node.destroy_node()


def test_climb_reverse_needs_the_sensors_behind(ros):
    with pytest.raises(ValueError, match="rear_sensors"):
        CoreNode(parameter_overrides=[Parameter("climb_reverse", value=True)])


def test_a_reset_is_only_taken_where_allowed(ros):
    """mana/reset (a simulation's new start) is not even listened to by default: a device never
    starts afresh like this."""
    topics = lambda b: [s.topic_name for s in b.node.subscriptions]  # noqa: E731
    bench = Bench(rear_sensors=True)
    assert "/mana/reset" not in topics(bench)
    bench.node.destroy_node()
    bench = Bench(rear_sensors=True, allow_reset=True)
    assert "/mana/reset" in topics(bench)
    bench.node.destroy_node()


@pytest.mark.parametrize("reset", [False, True])
def test_a_reset_leaves_nothing_of_the_last_start(ros, reset):
    """Gazebo, 9 Dec (g7): after the stairs down, a new start on level floor was held with "Drop
    ahead, stopping" for good: the game reset the gate, not the core. Here the yes at stairs
    down, the edge and the tracks are kept without a reset; after one, level ground on wheels."""
    bench = Bench(rear_sensors=True, allow_reset=True)
    for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):
        bench.ground(GroundReport.STAIRS_DOWN, 0.8, source=source)
    bench.node.tick()
    bench.node.on_command(UserCommand(command=UserCommand.YES, source=UserCommand.TOUCH, trust=1.0))
    bench.ground(GroundReport.DROP, 0.3)
    bench.node.tick()
    assert (
        bench.node.core.down_ok and bench.requests[-1].reason == "Going down the stairs on tracks"
    )
    old = bench.node.core
    if reset:
        bench.node.on_reset(Empty())
    bench.ground()
    bench.ground(behind=True)
    bench.node.tick()
    last = bench.requests[-1]
    if reset:
        assert bench.node.core is not old and not bench.node.core.down_ok
        assert last.reason == "Level ground" and not last.stop, last
    else:
        assert bench.node.core.down_ok and last.reason != "Level ground", last
    bench.node.destroy_node()


def test_after_a_reset_a_drop_ahead_still_stops_the_device(ros):
    """Review of #518 (g7's candidate B): a reset must not leave the core unable to stop. With
    three ground sensors, after a reset it slows until they report again; then a drop
    ahead stops the device as at startup."""
    bench = Bench(rear_sensors=True, allow_reset=True, ground_sensors=3)
    for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA, GroundReport.CLIFF):
        bench.ground(source=source, seen=3.0)
    bench.ground(behind=True)
    bench.node.tick()
    assert not bench.requests[-1].stop
    bench.node.on_reset(Empty())
    bench.node.tick()
    assert bench.requests[-1].speed_limit < 1.0  # nothing reported since: not full speed
    for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA, GroundReport.CLIFF):
        bench.ground(source=source, seen=3.0)
    bench.ground(behind=True)
    bench.node.tick()
    assert not bench.requests[-1].stop, bench.requests[-1]
    bench.ground(GroundReport.DROP, 0.3, source=GroundReport.DEPTH_CAMERA, seen=0.3)
    bench.node.tick()
    assert bench.requests[-1].stop and bench.requests[-1].reason == "Drop ahead, stopping"
    bench.node.destroy_node()
