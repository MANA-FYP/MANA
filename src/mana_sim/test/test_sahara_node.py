"""sahara_node: the core's request, as SAHARA's mode."""

from pathlib import Path

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import Mode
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
