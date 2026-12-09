"""SAHARA's way down a flight after the user's yes (mana_sim.sahara host, mana_sim.sahara_flight):
lining up with the flight on the landing, then the descent.

From g4's scenario stairs_down (Gazebo, campus5, floor 2 down flight B, 9 Dec): the driver came
through the stairwell door and turned left on the landing towards the flight; part way through
the turn (chair at x 2.093, y 14.562, yaw -1.218) the front 3D camera had the flight in its path,
stairs down 1.85 m ahead, and the core asked. The host then held every move on the wheels, the
turn too, so the driver could not line the chair up; the yes came four times, and the way down
never began (the driver was still turning, not going on). The flight's top edge was 2.16 m from
the chair's middle (its corner at x 2.16, y 12.4)."""

import math

import numpy as np
import pytest
from mana_core.decision import ASK_DOWN, Mode

from mana_sim import sahara
from mana_sim import sahara_flight as fl
from mana_sim import sahara_view as sv

ASKED_XY, ASKED_YAW, ASKED_M = (2.093, 14.562), -1.218, 1.85  # logged
CAMERA_X = 0.45  # config/sahara_mounts.yaml depth_link


def request(mode=Mode.WHEELS, stop=False, limit=1.0, behind=False, reason=""):
    return (int(mode), stop, limit, behind, reason)


ASK = request(stop=True, reason=ASK_DOWN)
YES = request(Mode.TRACKS, limit=0.3, reason=sahara.DOWN_REASON)


def host_drive(host, r, asked, edge_m, now=10.0):
    return host.drive(r, now, now, sahara.DRIVE, 0.0, asked, now, 0.0, 0.0, False, edge_m)


def logged_edges(now=10.0):
    return [(now, *sahara.edge_point(ASKED_XY, ASKED_YAW, CAMERA_X, ASKED_M))]


def test_the_logged_question_leaves_the_turn_free_far_from_the_edge():
    far = sahara.edge_m(logged_edges(), ASKED_XY, 10.0)
    assert 2.1 < far < 2.4  # 2.30 m along the way it faced; the edge's corner was 2.16 m off
    for r in (ASK, YES):
        host = sahara.SaharaHost()
        assert host_drive(host, r, (0.0, 0.6), math.nan) == (0.0, 0.0)  # before: all held
        host = sahara.SaharaHost()
        assert host_drive(host, r, (0.0, 0.6), far) == (0.0, 0.6)  # it may line up
        assert host_drive(host, r, (0.3, 0.6), far) == (0.0, 0.6)  # not go on, on wheels


def test_near_the_edge_the_turn_is_still_held():
    """#394 review: a skid-steered turn sweeps a corner over an edge it is near. With the edge
    read 0.5 m ahead of the camera (0.95 m from the middle), and once the chair has turned away
    from it (the camera no longer sees it, the middle has not moved), the turn is held."""
    edges = [(10.0, *sahara.edge_point((0.0, 0.0), 0.0, CAMERA_X, 0.5))]
    near = sahara.edge_m(edges, (0.0, 0.0), 12.0)
    assert near < sahara.TURN_CLEAR_M
    host = sahara.SaharaHost()
    assert host_drive(host, ASK, (0.0, 0.6), near) == (0.0, 0.0)
    # just past the clearance, the turn goes; nothing read for EDGE_KEEP_S: held again
    assert host_drive(sahara.SaharaHost(), ASK, (0.0, 0.6), sahara.TURN_CLEAR_M) == (0.0, 0.6)
    assert math.isnan(sahara.edge_m(edges, (0.0, 0.0), 10.0 + sahara.EDGE_KEEP_S + 1.0))


def test_a_wheel_cannot_reach_the_edge_on_a_turn_let_through():
    """The clearance covers a wheel's corner (0.408 m on, 0.371 m out from the middle) and the
    0.4 m a skid-steered turn drifted on a landing (stairs.sdf, 5 Dec)."""
    wheel = math.hypot(0.408, 0.371)
    assert sahara.TURN_CLEAR_M >= wheel + 0.4 + 0.2
    assert sahara.TURN_CLEAR_M > math.hypot(0.80, 0.371)  # the body's front corner, no drift


def sensed(t, turn, down_ahead, fwd=0.3):
    return fl.Sensed(
        now=t,
        driver=(fwd, turn),
        request=(fl.TRACKS, False, fl.DOWN_REASON),
        status="DRIVE",
        pitch=0.0,
        yaw=ASKED_YAW,
        xy=ASKED_XY,
        speed=0.0,
        down_ahead=down_ahead,
    )


def test_after_the_yes_the_way_down_waits_until_the_chair_faces_the_flight():
    f = fl.Flight()
    # the yes while the driver still turns towards the flight, and the camera does not have it in
    # the path: the chair stays on its wheels and the driver's turn goes to the host
    p = f.step(sensed(0.0, 0.6, False, fwd=0.0))
    assert (p.phase, p.mode, p.turn) == (fl.DRIVE, "drive", 0.6)
    p = f.step(sensed(0.1, 0.3, True))  # the flight in view, still turning while going on
    assert p.phase == fl.DRIVE
    p = f.step(sensed(0.2, 0.0, False))  # straight on, but at no flight
    assert p.phase == fl.DRIVE
    p = f.step(sensed(0.3, 0.02, True))  # facing it, straight at it
    assert (p.phase, p.mode, p.turn) == (fl.DEPLOY_DOWN, "stair", 0.0)


def test_an_edge_read_at_an_angle_is_measured_on_its_line_not_the_point_read():
    """Waqas's review of #413 (repro_edge_oblique.py): the chair 55 degrees off square to the edge
    line, 0.69 m from its middle; the 3D camera's reading straight ahead puts one point of the
    edge 1.20 m off, and the turn went through. The all-round view sees the line's nearest
    point: the turn is held."""
    phi, d_perp = math.radians(55.0), 0.69
    along = d_perp / math.cos(phi)  # where the heading meets the line: 1.20 m from the middle
    cam = sahara.edge_m([(10.0, *sahara.edge_point((0.0, 0.0), 0.0, CAMERA_X, along - CAMERA_X))],
                        (0.0, 0.0), 10.0)  # fmt: skip
    assert cam >= sahara.TURN_CLEAR_M  # the point alone lets the turn through
    # the line y = d_perp... seen all round: its points from the chair's side to ahead
    line = np.array([(x, d_perp) for x in np.linspace(-1.0, 1.0, 21)])
    # rotate into the chair's frame: the heading phi off the line's normal
    c, s_ = math.cos(phi), math.sin(phi)
    pts = np.stack([line[:, 0] * s_ + line[:, 1] * c, -line[:, 0] * c + line[:, 1] * s_], axis=1)
    view = sv.nearest_m(pts)
    assert view == pytest.approx(d_perp, abs=0.01)
    edge = sahara.edge_clear_m(cam, view)
    assert edge < sahara.TURN_CLEAR_M
    assert host_drive(sahara.SaharaHost(), ASK, (0.0, 0.6), edge) == (0.0, 0.0)


def test_the_logged_question_s_turn_with_the_all_round_view():
    """The logged case: the edge's corner 2.16 m off, beyond the all-round view's reach (inf):
    the turn goes. With the view not known, held, as before."""
    cam = sahara.edge_m(logged_edges(), ASKED_XY, 10.0)
    assert host_drive(sahara.SaharaHost(), ASK, (0.0, 0.6), sahara.edge_clear_m(cam, math.inf)) == (
        0.0,
        0.6,
    )
    assert math.isnan(sahara.edge_clear_m(cam, math.nan))
    assert math.isnan(sahara.edge_clear_m(math.nan, 2.0))
    assert sv.nearest_m(np.zeros((0, 2))) == math.inf
