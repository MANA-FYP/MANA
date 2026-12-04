"""sahara_node: the core's request, as SAHARA's mode."""

from pathlib import Path

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_sim.sahara_node import SaharaNode
from rclpy.parameter import Parameter

from mana_msgs.msg import DriveRequest
from mana_sim import sahara

MOUNTS = str(Path(__file__).resolve().parents[1] / "config" / "sahara_mounts.yaml")


@pytest.fixture
def node():
    rclpy.init()
    node = SaharaNode(parameter_overrides=[Parameter("mounts", value=MOUNTS)])
    yield node
    node.destroy_node()
    rclpy.shutdown()


@pytest.mark.parametrize("stop, sent", [(True, []), (False, ["stair"])])
def test_a_chair_pushed_back_goes_to_stair_mode_only_if_the_core_asks_for_no_stop(node, stop, sent):
    modes, clock = [], [0.0]
    node.mode_pub.publish = lambda m: modes.append(m.data)
    node.now = lambda: clock[0]
    for i in range(40):
        clock[0] = 1.0 + i / 20
        node.on_request(DriveRequest(mode=DriveRequest.TRACKS, stop=stop))
        node.on_command(Twist(linear=Vector3(x=-0.15)))
        node.tick()
    assert modes == sent


def test_with_modes_false_another_node_sends_the_mode():
    """sahara_gate (launch/sahara_campus.launch.py) takes the flight itself and sends the mode."""
    rclpy.init()
    node = SaharaNode(
        parameter_overrides=[Parameter("mounts", value=MOUNTS), Parameter("modes", value=False)]
    )
    try:
        modes, clock = [], [0.0]
        node.mode_pub.publish = lambda m: modes.append(m.data)
        node.now = lambda: clock[0]
        for i in range(40):
            clock[0] = 1.0 + i / 20
            node.on_request(DriveRequest(mode=DriveRequest.TRACKS, stop=False))
            node.on_command(Twist(linear=Vector3(x=-0.15)))
            node.tick()
        assert modes == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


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
