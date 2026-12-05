"""sahara_node: the core's request, as SAHARA's mode."""

from pathlib import Path

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import Mode
from mana_sim.sahara_node import SaharaNode
from rclpy.parameter import Parameter

from mana_msgs.msg import DriveRequest, GroundReport
from mana_sim import sahara

MOUNTS = str(Path(__file__).resolve().parents[1] / "config" / "sahara_mounts.yaml")


@pytest.fixture
def node():
    rclpy.init()
    node = SaharaNode(parameter_overrides=[Parameter("mounts", value=MOUNTS)])
    yield node
    node.destroy_node()
    rclpy.shutdown()


@pytest.mark.parametrize(
    "stop, behind, sent",
    [
        (False, True, ["stair"]),
        (True, True, []),  # the core says stop
        (False, False, []),  # decided looking forward: not for the way the chair is pushed
    ],
)
def test_a_chair_pushed_back_goes_to_stair_mode_only_on_a_request_for_that(
    node, stop, behind, sent
):
    modes, clock = [], [0.0]
    node.mode_pub.publish = lambda m: modes.append(m.data)
    node.now = lambda: clock[0]
    for i in range(40):
        clock[0] = 1.0 + i / 20
        node.on_request(DriveRequest(mode=DriveRequest.TRACKS, stop=stop, behind=behind))
        node.on_command(Twist(linear=Vector3(x=-0.15)))
        node.tick()
    assert modes == sent


def test_the_way_down_after_a_yes_still_reaches_the_mode_map_going_forward(node):
    """The core's tracks after the yes to stairs down are decided for forward: they are not to be
    taken for a step ahead, which SAHARA does not climb."""
    for reason, passed in (
        (sahara.DOWN_REASON, Mode.TRACKS),
        ("Stairs ahead, changing to tracks", None),
    ):
        node.on_request(DriveRequest(mode=DriveRequest.TRACKS, behind=False, reason=reason))
        assert node.request[0] == passed, reason
    decision = Path(__file__).resolve().parents[2] / "mana_core" / "mana_core" / "decision.py"
    assert f'"{sahara.DOWN_REASON}"' in decision.read_text()


@pytest.fixture
def host(request):
    rclpy.init()
    node = SaharaNode(
        parameter_overrides=[
            Parameter("mounts", value=MOUNTS),
            Parameter("drive", value=True),
            Parameter("follow_driver", value=request.param),
        ]
    )
    sent = []
    node.out.publish = lambda m: sent.append(("cmd", round(m.linear.x, 3), round(m.angular.z, 3)))
    node.mode_pub.publish = lambda m: sent.append(("mode", m.data))
    if not request.param:
        node.wish.publish = lambda m: sent.append(("wish", m.linear.x))
    yield node, sent
    node.destroy_node()
    rclpy.shutdown()


@pytest.mark.parametrize("host", [False], indirect=True)
def test_with_no_driver_it_reverses_at_mana_s_limit_and_changes_mode_at_the_step(host):
    node, sent = host
    clock = [0.0]
    node.now = lambda: clock[0]
    reason = "Stairs behind, changing to tracks"
    tracks = DriveRequest(mode=DriveRequest.TRACKS, speed_limit=0.3, behind=True, reason=reason)
    for i in range(40):
        clock[0] = 1.0 + i / 20
        node.on_request(tracks)
        node.tick()  # odom never says it moves: it is against the step
    assert sent[0] == ("wish", -1.0) and ("cmd", -0.15, 0.0) in sent
    at = sent.index(("mode", "stair"))
    # the arms move: the chair is held still
    assert {s for s in sent[at:] if s[0] == "cmd"} == {("cmd", 0.0, 0.0)}


@pytest.mark.parametrize("host", [True], indirect=True)
def test_with_a_driver_it_follows_the_driver_under_mana_s_request(host):
    node, sent = host
    clock = [1.0]
    node.now = lambda: clock[0]
    node.on_driver(Twist(linear=Vector3(x=0.5), angular=Vector3(z=0.2)))
    node.on_request(DriveRequest(speed_limit=0.3))
    node.tick()
    node.on_request(DriveRequest(stop=True))
    node.tick()
    assert sent == [("cmd", 0.3, 0.2), ("cmd", 0.0, 0.2)]


def test_without_drive_it_publishes_no_command(node):
    assert not hasattr(node, "out") and not hasattr(node, "wish")


def test_after_the_yes_the_node_puts_stair_mode_in_going_forward(node):
    """The core's reason reaches ModeMap: after the yes to stairs down the chair goes forward on
    the tracks, never on its wheels (the #388 review)."""
    modes, clock = [], [0.0]
    node.mode_pub.publish = lambda m: modes.append(m.data)
    node.now = lambda: clock[0]
    for i in range(10):
        clock[0] = 1.0 + i / 20
        node.on_request(
            DriveRequest(mode=DriveRequest.TRACKS, stop=False, reason=sahara.DOWN_REASON)
        )
        node.on_command(Twist(linear=Vector3(x=0.1)))
        node.tick()
    assert modes == ["stair"]


def test_with_mode_map_false_the_host_takes_the_mode_that_was_sent():
    """Behind sahara_gate (which takes the flight and sends sahara/mode) the host must follow the
    mode actually sent: from its own mode map it held the chair for good once the gate put Stair
    mode in (#394 review)."""
    from std_msgs.msg import String

    rclpy.init()
    node = SaharaNode(
        parameter_overrides=[Parameter("mounts", value=MOUNTS), Parameter("mode_map", value=False)]
    )
    try:
        modes, clock = [], [0.0]
        node.mode_pub.publish = lambda m: modes.append(m.data)
        node.now = lambda: clock[0]
        node.on_mode(String(data="stair"))
        assert node.chair() == "stair"
        for i in range(40):
            clock[0] = 1.0 + i / 20
            node.on_request(DriveRequest(mode=DriveRequest.TRACKS, stop=False, behind=True))
            node.on_command(Twist(linear=Vector3(x=-0.15)))
            node.tick()
        assert modes == []  # the mode map sends nothing
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize(
    "stair_settings, share, passed",
    [
        (False, 0.0, True),  # Drive mode: the reader's own settings are right
        (False, 1.0, False),  # a plain depth_node would read the leaning camera as in Drive mode
        (True, 1.0, True),  # sahara_depth_node reads Stair mode with its own
        (True, 0.5, False),  # the arms on the way between the modes: nothing holds
    ],
)
def test_the_rear_3d_camera_in_stair_mode_passes_only_when_its_reader_has_stair_settings(
    stair_settings, share, passed
):
    rclpy.init()
    node = SaharaNode(
        parameter_overrides=[
            Parameter("mounts", value=MOUNTS),
            Parameter("rear_stair_settings", value=stair_settings),
        ]
    )
    try:
        node.share = share
        seen = []
        node.ground.publish = seen.append
        node.on_rear_ground(
            GroundReport(source=GroundReport.DEPTH_CAMERA, ground=GroundReport.DROP)
        )
        assert [m.behind for m in seen] == ([True] if passed else [])
    finally:
        node.destroy_node()
        rclpy.shutdown()
