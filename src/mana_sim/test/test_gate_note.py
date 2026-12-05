"""The gate node says why it holds a fresh driver command (gate_note): the game's d_r5 recording
(Gazebo, campus5, 5 Dec) had the chair stand 100 s at room 305's door, its go-to asking it on,
MANA showing GO "Level ground" and the gate's note empty. ROS 2 (rclpy), no Gazebo; the SAHARA
chair's gate (no all-round view)."""

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_sim.robot_gate_node import RobotGate
from rclpy.parameter import Parameter

from mana_msgs.msg import DriveRequest


class Sink:
    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(m)


@pytest.fixture
def node():
    rclpy.init()
    n = RobotGate(parameter_overrides=[Parameter("device_width_m", value=0.75)])
    n.obstacle, n.out, n.note = Sink(), Sink(), Sink()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def go_to(n, forward=0.5, turn=-0.3):
    """The go-to's command at the door (game.pursue: on, turning a little right)."""
    n.on_driver(Twist(linear=Vector3(x=forward), angular=Vector3(z=turn)))


def test_a_held_command_says_why(node):
    go_to(node)
    node.on_request(DriveRequest(mode=0, stop=False, speed_limit=1.0))
    node.request_at -= 2.0  # MANA's last decision is 2 s old
    node.tick()
    assert (node.out.sent[-1].linear.x, node.out.sent[-1].angular.z) == (0.0, 0.0)
    assert node.note.sent[-1].data == "held: no fresh decision from MANA"


def test_a_command_let_through_or_a_stop_adds_no_note(node):
    go_to(node)
    node.on_request(DriveRequest(mode=0, stop=False, speed_limit=1.0))
    node.tick()
    assert node.out.sent[-1].linear.x == pytest.approx(0.5) and node.note.sent[-1].data == ""
    go_to(node, turn=0.0)
    node.on_request(DriveRequest(mode=0, stop=True, speed_limit=0.0))
    node.tick()  # the decision's own reason says why it stops
    assert node.out.sent[-1].linear.x == 0.0 and node.note.sent[-1].data == ""


def test_forward_only_in_another_mode_says_why(node):
    go_to(node, turn=0.0)
    node.on_request(DriveRequest(mode=1, stop=False, speed_limit=0.3))
    node.tick()
    assert node.out.sent[-1].linear.x == 0.0
    assert node.note.sent[-1].data == "held: not in wheels mode"
