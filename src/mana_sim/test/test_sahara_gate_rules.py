"""The SAHARA gate's own rules (mana_sim.sahara_gate_node), as the pure functions it calls: the way
of its all-round (SURROUND) report, the object detector's reports, and the Stair-mode rear sensors
(STAIR_REAR). Review of #392."""

import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from mana_core.decision import Ground, GroundReport, MotionReport, ObstacleReport, Source
from mana_core.two_way import TwoWayCore

from mana_sim import sahara_flight as fl
from mana_sim import sahara_view as sv
from mana_sim import surround as sr

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
from test_two_way import AHEAD, BEHIND  # noqa: E402

FP = sr.Footprint(0.80, 0.50, 0.371)  # config/sahara_mana.yaml front_m, rear_m: the chair's frame
ST = sr.Settings(top_m=1.6)


def person(x: float) -> np.ndarray:
    """Ground-frame points (chair's frame) of a person standing at x on the chair's middle line."""
    return np.array([(x, y, z) for y in (-0.1, 0.0, 0.1) for z in np.linspace(0.3, 1.4, 6)])


NOBODY = np.zeros((0, 3))
REAR_03 = person(-(FP.rear_m + 0.3))  # 0.3 m behind the chair's end


def as_before(pts, fp, asked_x, behind):
    """The gate at 3a90554 while the chair reversed: the points turned round, sent as ahead."""
    return False, sv.flip(pts), sr.Footprint(fp.rear_m, fp.front_m, fp.half_m)


def reversing(way, seen, depth_m, seconds=4.0):
    """A two-way core with the all-round latch (sahara_mana.yaml surround: true), looking behind
    as core_node does when the chair is asked back, fed at 10 Hz the way core_node.take() feeds it:
    level ground both ways, the rear 3D camera's obstacle and the gate's SURROUND report, its way
    and points from way (the gate's rule). seen(t), depth_m(t): the points, the camera's report.
    Returns {t: (stop, reason)}."""
    core = TwoWayCore(None, replace(AHEAD, surround=True), replace(BEHIND, surround=True))
    core.look(True)
    behind, out = True, {}
    for k in range(1, round(seconds * 10) + 1):
        t = round(0.1 * k, 1)
        level = GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0)
        for back in (False, True):
            core.on_ground(level, back)
        core.on_motion(MotionReport(t, 0.9))
        core.on_obstacle(ObstacleReport(t, 0.9, Source.DEPTH_CAMERA, depth_m(t)), True)
        behind, pts, fp = way(seen(t), FP, -0.2, behind)
        found = sr.report(sr.solid(pts, fp, ST), fp, ST)
        core.on_obstacle(
            ObstacleReport(t, 0.9, Source.SURROUND, found.distance_m, found.label), behind
        )
        d = core.tick(t)
        out[t] = (d.stop, d.reason)
    return out


def test_a_stop_taken_while_reversing_is_let_go_once_the_way_behind_is_clear():
    """Review of #392, finding 1: a person 0.3 m behind for 0.5 s, then gone. The report the gate
    sends behind lets the stop go; sent as ahead (3a90554) the stop held for good."""

    def seen(t):
        return REAR_03 if t <= 0.5 else NOBODY

    def depth(t):
        return 0.3 if t <= 0.5 else math.inf

    run = reversing(sv.surround_way, seen, depth)
    assert run[0.3][0]
    assert not run[2.1][0] and not run[4.0][0]
    old = reversing(as_before, seen, depth)
    assert old[0.3][0] and old[2.1][0] and old[4.0][0]


def test_reversing_what_only_the_all_round_view_sees_behind_stops_the_chair():
    run = reversing(sv.surround_way, lambda t: REAR_03, lambda t: math.inf, 1.0)
    assert run[1.0][0]
    assert not reversing(as_before, lambda t: REAR_03, lambda t: math.inf, 1.0)[1.0][0]


def test_the_surround_report_is_for_the_way_the_core_looks():
    """The core looks the way the chair is asked to go (two_way.way on /sahara/asked), and keeps
    that way while it stands: so does the report, turned round behind."""
    behind, pts, fp = sv.surround_way(REAR_03, FP, -0.2, False)  # backing up on wheels in drive
    assert behind and fp == sr.Footprint(0.50, 0.80, 0.371)
    assert sr.report(sr.solid(pts, fp, ST), fp, ST).distance_m == pytest.approx(0.3)
    assert sv.surround_way(REAR_03, FP, 0.0, True)[0]  # standing: still behind
    behind, pts, fp = sv.surround_way(REAR_03, FP, 0.2, True)  # forwards again
    assert not behind and fp == FP and pts is REAR_03


def test_detector_reports_pass_going_forwards_when_a_fresh_3d_report_bears_them_out():
    seen = {"depth": (10.0, 2.0, ""), "surround": (9.0, 0.5, "")}
    assert sv.detector_passes(False, 10.3, "person", 2.4, seen)
    assert not sv.detector_passes(True, 10.3, "person", 2.4, seen)  # reversed: dropped
    assert not sv.detector_passes(False, 10.6, "person", 2.4, seen)  # the 3D report is old
    assert not sv.detector_passes(False, 10.3, "person", 0.5, {"surround": seen["surround"]})
    assert sv.detector_passes(False, 10.3, "glass", 1.0, {})
    assert not sv.detector_passes(True, 10.3, "glass", 1.0, {})
    # leaning back in stair mode (the descent's top, Gazebo 9 Dec: "glass" 1.3 m off): dropped
    assert not sv.detector_passes(False, 10.3, "glass", 1.3, {}, arm=1.0)
    assert sv.detector_passes(False, 10.3, "glass", 1.3, {}, arm=0.0)


def test_the_stair_rear_sensors_count_only_backing_up_a_flight_or_atop_it():
    on = fl.stair_rear_on
    assert on(fl.CLIMB, True, True, 1.0)
    assert on(fl.TOP, False, True, 0.96)
    assert not on(fl.CLIMB, False, True, 1.0)  # at the foot, not yet on the flight
    assert not on(fl.TOP, False, True, 0.9)  # the arms still moving
    assert not on(fl.TOP, False, False, 1.0)  # going forwards
    for phase in (fl.DRIVE, fl.BACK, fl.DEPLOY_UP, fl.FACE, fl.DESCEND, fl.MANUAL):
        assert not on(phase, True, True, 1.0)


def test_the_nearer_of_the_two_stair_rear_sensors_fresh_reports_is_sent():
    def r(d):
        return SimpleNamespace(distance_m=d, label="")

    seen = {"camera": (10.0, r(0.9)), "lidar": (10.1, r(0.4))}
    assert sv.stair_rear_pick(seen, 10.2, 0.5).distance_m == 0.4
    seen["lidar"] = (9.0, r(0.4))  # the lidar's is old: the camera's
    assert sv.stair_rear_pick(seen, 10.2, 0.5).distance_m == 0.9
    assert sv.stair_rear_pick(seen, 12.0, 0.5) is None


def test_a_nearer_narrow_passage_does_not_hide_an_obstacle_in_the_path_behind():
    """#465: the nearer of the two reports was sent whatever its label, so the lidar's narrow
    passage at 0.30 m (a rail beside the chair, slowed for only) took the place of the camera's
    obstacle in the path at 0.35 m, and the core did not stop for it."""
    from mana_core.decision import CLOSE_BESIDE, NARROW_PASSAGE, PASSING

    def r(d, label):
        return SimpleNamespace(distance_m=d, label=label)

    camera, lidar = r(0.35, ""), r(0.30, NARROW_PASSAGE)
    seen = {"camera": (10.0, camera), "lidar": (10.0, lidar)}
    pick = sv.stair_rear_pick(seen, 10.05, 0.5)
    assert pick is camera and pick.label not in PASSING
    seen["lidar"] = (10.0, r(0.30, CLOSE_BESIDE))
    assert sv.stair_rear_pick(seen, 10.05, 0.5) is camera
    seen["camera"] = (9.0, camera)  # the camera's is old: the passing one is all there is
    assert sv.stair_rear_pick(seen, 10.05, 0.5).label == CLOSE_BESIDE
    # two passing reports: the nearer, as before
    seen["camera"] = (10.0, r(0.2, NARROW_PASSAGE))
    assert sv.stair_rear_pick(seen, 10.05, 0.5).distance_m == 0.2


def test_a_backward_ask_between_two_reports_still_turns_the_report_round():
    """Re-review of #392, finding 7: core_node takes the way on each /sahara/asked (the gate's
    tick, 20 Hz), the report comes at 10 Hz. Asked back for one tick and then 0, the core looks
    behind; so does the report, the gate keeping the way at each tick (sv.way) as core_node does."""
    behind = False
    for asked_x in (-0.2, 0.0):  # two ticks of the gate
        behind = sv.way(asked_x, behind)
    assert sv.surround_way(REAR_03, FP, 0.0, behind)[0]
    assert not sv.surround_way(REAR_03, FP, 0.0, False)[0]  # the way kept at reports only


# campus5's stairwell at the mid landing (campus_world STAIR, STAIR_SPINE, the flights' top edge)
WEST_X, TOP_EDGE_Y = 0.3, 9.88
WALL = np.array([(WEST_X - 0.01, y) for y in np.arange(6.3, 12.4, 0.02)])
FLIGHT_A_TOP = np.array([(x, y) for x in np.arange(0.32, 2.06, 0.04) for y in (9.9, 9.95, 10.0)])
TOP_POSE = (1.10, 8.84, 1.59)  # g9, 9 Dec: the chair on flight A's top, before the turn round
CONTACT = sv.contact(0.0, False)
# the point the chair turns about on its wheels, as the gate is given it
TURN_CENTRE = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "config" / "sahara_mounts.yaml").read_text()
)["chair"]["turn_centre_m"]


def chair(points: np.ndarray, pose) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)


def views(pose, fresh=True, pivot=TURN_CENTRE, extra=None):
    wall = WALL if extra is None else np.concatenate([WALL, extra])
    return [
        (chair(wall, pose) if fresh else None, FP, replace(ST, pivot_m=pivot)),
        (chair(FLIGHT_A_TOP, pose) if fresh else None, CONTACT, replace(ST, pivot_m=pivot)),
    ]


def turned(pose, w, dt, pivot=TURN_CENTRE):
    """The chair turned w * dt about its pivot (the base origin moves round it)."""
    x, y, yaw = pose
    px, py = x + pivot * math.cos(yaw), y + pivot * math.sin(yaw)
    yaw += w * dt
    return px - pivot * math.cos(yaw), py - pivot * math.sin(yaw), yaw


def moved(pose, fwd, w, dt, pivot=TURN_CENTRE):
    """The chair turned w * dt about its pivot, then on fwd * dt."""
    x, y, yaw = turned(pose, w, dt, pivot)
    return x + fwd * dt * math.cos(yaw), y + fwd * dt * math.sin(yaw), yaw


def nearest_wall(pose, extra=None) -> float:
    wall = WALL if extra is None else np.concatenate([WALL, extra])
    return float(sr.gap(chair(wall, pose), FP).min())


def run_turn(pose, way, sticky, pivot_model, stale_every=2, ticks=400, extra=None):
    """The gate holding a turn round (0.4 rad/s, 20 Hz) with the all-round view fresh one tick in
    stale_every: the nearest the chair's footprint (about its real pivot) comes to the wall.
    sticky: the gate's own hold (sahara_view.gate_hold); else surround.hold alone, as before."""
    held, nearest = (0.0, 0.0), math.inf
    for k in range(ticks):
        v = views(pose, fresh=k % stale_every == 0, pivot=pivot_model, extra=extra)
        turn = 0.4 * way
        if sticky:
            _, turn, _, held = sv.gate_hold(0.0, turn, v, True, held, 1.0)
        elif v[0][0] is not None:
            _, turn, _ = sr.hold(v[0][0], FP, 0.0, turn, v[0][2])
        pose = turned(pose, turn, 0.05)
        nearest = min(nearest, nearest_wall(pose, extra))
    return nearest, pose


def run_face(pose, extra=None, stale_every=2, seconds=40.0):
    """The flight turning round at the top (FACE), the gate holding its plan each tick (20 Hz)
    with the all-round view fresh one tick in stale_every: (nearest to a wall, the last phase)."""
    f, dt, held, gate_held = fl.Flight(), 0.05, (0.0, 0.0), False
    s = fl.Sensed(now=0.0, driver=(0.3, 0.0), request=(fl.WHEELS, False, ""), status="DRIVE",
                  pitch=0.0, yaw=pose[2], xy=pose[:2], speed=0.0)  # fmt: skip
    f._go(fl.FACE, replace(s, clears=sv.turn_clears(views(pose, extra=extra))))
    nearest = nearest_wall(pose, extra)
    for k in range(int(seconds / dt)):
        v = views(pose, fresh=k % stale_every == 0, extra=extra)
        s = replace(s, now=k * dt, yaw=pose[2], xy=pose[:2], held=gate_held)
        plan = f.step(s)
        if plan.phase != fl.FACE:
            break
        fwd, turn, why, held = sv.gate_hold(plan.forward, plan.turn, v, True, held, 1.0)
        gate_held = why.startswith("turn held")
        pose = moved(pose, fwd, turn, dt)
        nearest = min(nearest, nearest_wall(pose, extra))
    return nearest, f.phase


def test_a_turn_held_at_a_wall_stays_held_while_the_view_is_stale():
    """g9, 9 Dec: at flight A's top the gate held the turn round on one tick and let it through
    on the next, with no fresh view; the chair crept round to 5 cm off the stairwell's wall and
    stood there. Held that way, it stays held until a fresh view clears it, with room to spare;
    and the turn is checked about the point the wheels turn about (turn_centre_m)."""
    before, _ = run_turn(TOP_POSE, -1.0, sticky=False, pivot_model=0.0)
    assert before < ST.margin_m  # the gate as it was: into the margin
    after, _ = run_turn(TOP_POSE, -1.0, sticky=True, pivot_model=TURN_CENTRE)
    assert after >= ST.margin_m - 1e-6
    stale = views(TOP_POSE, fresh=False)
    assert not sv.still_held(0.0, -0.4, views(TOP_POSE), turning=True)  # nothing held
    assert sv.still_held(-1.0, -0.4, stale, turning=True)  # stale: kept
    assert not sv.still_held(-1.0, 0.4, stale, turning=True)  # the other way: free
    assert sv.still_held(-1.0, -0.08, stale, turning=False)  # a forward speed the same way


def test_at_flight_as_top_the_turn_round_goes_the_way_that_clears():
    """8 cm west of flight A's middle the right turn sweeps a corner to the wall and the left
    one clears it (and the top edge); at the middle both clear; between walls 1.6 m apart
    neither does, and the chair holds."""
    assert sv.turn_clears(views(TOP_POSE)) == (True, False)
    assert sv.turn_clears(views((1.18, 8.84, 1.59))) == (True, True)
    east = np.array([(1.9, y) for y in np.arange(6.3, 9.88, 0.02)])
    assert sv.turn_clears(views(TOP_POSE, extra=east)) == (False, False)
    assert sv.turn_clears(views(TOP_POSE, fresh=False)) == (False, False)  # not known
    for way in (1.0, -1.0):
        nearest, _ = run_turn(TOP_POSE, way, sticky=True, pivot_model=TURN_CENTRE, extra=east)
        assert nearest >= ST.margin_m - 1e-6
    # left, as chosen, the chair turns round, never held, and keeps the margin
    nearest, pose = run_turn(TOP_POSE, 1.0, sticky=True, pivot_model=TURN_CENTRE, ticks=157)
    assert abs(fl._wrap(pose[2] - (TOP_POSE[2] + math.pi))) < 0.05
    assert nearest >= ST.margin_m


def test_the_flight_turns_round_the_way_that_clears():
    f = fl.Flight()
    s = fl.Sensed(now=0.0, driver=(0.3, 0.0), request=(fl.WHEELS, False, ""), status="DRIVE",
                  pitch=0.0, yaw=1.59, xy=(1.10, 8.84), speed=0.0)  # fmt: skip
    f._go(fl.FACE, replace(s, clears=(False, True)))
    assert f.side == -1.0
    f._go(fl.FACE, replace(s, clears=(True, False), edge_side=1.0))
    assert f.side == 1.0
    f.side = 1.0
    f._go(fl.FACE, replace(s, clears=(True, True), edge_side=1.0))
    assert f.side == -1.0  # both clear: the edge's side decides, as before


def test_held_both_ways_round_the_back_off_does_not_go_into_the_wall():
    """Review of #521: held both ways round between two walls, the flight backs away; a forward
    speed held at the wall went through every stale tick, to a gap of 0. Held that way, it stays
    held while the view is stale. With one wall, the flight turns round the way that clears."""
    east = np.array([(1.9, y) for y in np.arange(6.3, 9.88, 0.02)])
    nearest, _ = run_face(TOP_POSE, extra=east)
    assert nearest >= ST.margin_m - 1e-6
    nearest, phase = run_face(TOP_POSE)
    assert nearest >= ST.margin_m and phase == fl.DRIVE  # turned round


def test_a_forward_speed_held_stays_held_on_a_stale_view_and_the_frame_counts():
    behind_wall = np.array([(-(FP.rear_m + 0.04), y) for y in np.linspace(-0.6, 0.6, 30)])
    fresh = [(behind_wall, FP, ST), (None, CONTACT, ST)]
    # backing (forward in the reversed travel frame, way -1): the wall is ahead there
    flipped = [(sv.flip(behind_wall), sr.Footprint(FP.rear_m, FP.front_m, FP.half_m), ST),
               (np.zeros((0, 2)), CONTACT, ST)]  # fmt: skip
    fwd, _, why, held = sv.gate_hold(0.08, 0.0, flipped, True, (0.0, 0.0), -1.0)
    assert fwd == 0.0 and why == sr.HELD_FORWARD and held == (-1.0, 0.0)
    stale = [(None, FP, ST), (None, CONTACT, ST)]
    fwd, _, _, held = sv.gate_hold(0.08, 0.0, stale, True, held, -1.0)
    assert fwd == 0.0 and held == (-1.0, 0.0)  # still backing: held
    fwd, _, _, _ = sv.gate_hold(0.08, 0.0, stale, True, held, 1.0)
    assert fwd == 0.08  # forward in the chair's frame, away from the wall: free
    fwd, _, _, _ = sv.gate_hold(0.08, 0.0, fresh, True, (0.0, 0.0), 1.0)
    assert fwd == 0.08  # the same wall, checked in the frame going away from it


FOOT_B_POSE = (2.78, 7.86, 1.571)  # where the turn round at flight B's foot began (Gazebo, 10 Dec)
# the half landing's east and south walls (floor_graph.yaml's stairwell box: x 0.3 to 3.925, y 6.3)
LANDING_EAST_SOUTH = np.concatenate(
    [
        np.array([(3.925, y) for y in np.arange(6.3, 9.88, 0.02)]),
        np.array([(x, 6.3) for x in np.arange(0.3, 3.925, 0.02)]),
    ]
)


def test_at_flight_bs_foot_the_turn_round_takes_the_way_with_room_to_spare():
    """Both ways clear at flight B's foot, so the gate kept the way of its last turn (left after
    the turn at flight A's top); that one drifted to the stairwell's east wall and was held there
    for minutes. With 0.3 m spare only the right clears, the way the climbs that got up took."""
    v = views(FOOT_B_POSE, extra=LANDING_EAST_SOUTH)
    assert sv.turn_clears(v) == (True, True)
    assert sv.turn_way(v) == (False, True)
    # where only one way clears, or neither, or nothing is known, turn_way is turn_clears
    assert sv.turn_way(views(TOP_POSE)) == sv.turn_clears(views(TOP_POSE)) == (True, False)
    assert sv.turn_way(views(TOP_POSE, fresh=False)) == (False, False)
