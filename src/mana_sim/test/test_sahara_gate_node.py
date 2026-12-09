"""The SAHARA gate node's own tick (sahara_gate_node.py): the flight's plan held with the all-round
view, in the node's real order. ROS 2 (rclpy), no Gazebo: the views are set as the node keeps
them and its publishers replaced by lists (review of #521)."""

import numpy as np
import pytest
import rclpy
from mana_sim.sahara_gate_node import SaharaGate
from rclpy.parameter import Parameter

from mana_sim import sahara_flight as fl
from mana_sim import surround as sr


class Sink:
    """Stands in for a publisher."""

    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(m)


@pytest.fixture
def gate():
    rclpy.init()
    g = SaharaGate(
        parameter_overrides=[
            Parameter("surround_cameras", Parameter.Type.STRING_ARRAY, ["left", "right"]),
        ]
    )
    for name in ("out", "note", "asked_pub", "mode_pub", "flight_pub", "edge_pub", "obstacle"):
        setattr(g, name, Sink())
    g.driver, g.driver_at = (0.3, 0.0), g.now()  # the driver asks to go on
    yield g
    g.destroy_node()
    rclpy.shutdown()


def wall_at(x: float) -> np.ndarray:
    """A wall across the chair at x in its own frame (the all-round view's solid points)."""
    return np.array([(x, y) for y in np.linspace(-0.6, 0.6, 40)])


def see(g, solid, fresh=True):
    at = g.now() if fresh else g.now() - 10.0
    g.solid = (at, solid, False)  # kept in the chair's frame
    g.drops = (at, np.zeros((0, 2)), False)


def test_on_the_tick_from_turn_to_back_a_wall_behind_holds_the_back(gate):
    """The first BACK tick asks for back_mps in the travel frame turned round: a wall 4 cm behind
    the chair is ahead in that frame. Checked with the view the way the plan goes now (review of
    #521: it was checked the other way, and went through for a tick)."""
    gate.flight.phase, gate.flight.target, gate.yaw = fl.TURN, 0.0, 0.0  # the turn is done
    see(gate, wall_at(-(gate.fp.rear_m + 0.04)))
    gate.tick()
    assert gate.flight.phase == fl.BACK and gate.reversed
    out = gate.out.sent[-1]
    assert out.linear.x == 0.0 and gate.note.sent[-1].data == sr.HELD_FORWARD


def test_a_turn_held_at_a_wall_stays_held_while_the_view_is_stale(gate):
    """Turning round to the right with a wall just behind the left rear corner: held on a fresh
    view, and still held on the stale ticks between (Gazebo, campus5, 9 Dec, g9)."""
    gate.flight.phase, gate.flight.target, gate.flight.side = fl.FACE, 0.0, -1.0
    gate.yaw = 1.59
    wall = wall_at(-(gate.fp.rear_m + 0.07))
    turns = []
    for k in range(8):
        see(gate, wall, fresh=k % 2 == 0)
        gate.tick()
        turns.append(gate.out.sent[-1].angular.z)
    assert gate.move_held[1] == -1.0
    assert all(t == 0.0 for t in turns[1:])  # after the first hold, never through
    assert gate.held
