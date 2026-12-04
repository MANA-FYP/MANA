"""sahara_gate_node: the gate holds the wheels at a stairs-down edge until stair mode is in."""

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_sim.sahara_gate_node import SaharaGate

from mana_msgs.msg import DriveRequest
from mana_sim import sahara


@pytest.fixture
def gate():
    rclpy.init()
    node = SaharaGate()
    yield node
    node.destroy_node()
    rclpy.shutdown()


def sent(gate, reason: str, arm: float, status: str, pushes: int = 5) -> list[float]:
    """The chair's forward commands for the driver pushing forward, the core asking TRACKS."""
    out, clock = [], [10.0]
    gate.out.publish = lambda m: out.append(round(m.linear.x, 3))
    gate.now = lambda: clock[0]
    gate.surround = False
    gate.status, gate.arm = status, arm
    for i in range(pushes):
        clock[0] = 10.0 + i / 10
        gate.on_driver(Twist(linear=Vector3(x=0.3)))
        gate.on_request(
            DriveRequest(mode=DriveRequest.TRACKS, stop=False, speed_limit=1.0, reason=reason)
        )
        gate.tick()
    return out


def test_after_the_yes_the_chair_stands_until_stair_mode_is_in(gate):
    """The #388 review: on the wheels at the top of a flight, after the yes, the chair must not
    move along until the tracks are all down."""
    assert set(sent(gate, sahara.DOWN_REASON, 0.0, "DRIVE")) == {0.0}
    assert set(sent(gate, sahara.DOWN_REASON, 0.5, "MOVING")) == {0.0}


def test_any_tracks_but_a_climb_up_holds_the_wheels(gate):
    """The flight passes the driver's command in its drive phase for a TRACKS that is neither a
    climb up nor the yes: on the wheels the chair still must not move along."""
    assert set(sent(gate, "On tracks until the ground is level", 0.0, "DRIVE")) == {0.0}


def test_once_stair_mode_is_in_the_chair_goes_down():
    rclpy.init()
    gate = SaharaGate()
    try:
        moves = sent(gate, sahara.DOWN_REASON, 1.0, "STAIR", pushes=40)
        assert max(moves) > 0.0
    finally:
        gate.destroy_node()
        rclpy.shutdown()
