"""The SAHARA chair's all-round view as MANA reads it (mana_sim.sahara_view)."""

import math

import numpy as np

from mana_sim import sahara_view as sv
from mana_sim import surround as sr

FP = sr.Footprint(0.80, 0.50, 0.371)
ST = sr.Settings(top_m=1.6)
STEPS = sr.Settings(top_m=1.6, min_height_m=0.28, climb_per_m=0.7)


def riser(x, z0, z1, n=8):
    """Points on a riser's face across the path, at x, from z0 to z1."""
    return np.array([(x, y, z) for y in np.linspace(-0.3, 0.3, n) for z in np.linspace(z0, z1, 4)])


def flight(first_x=1.56, rise=0.175, run=0.28, n=8):
    return np.concatenate([riser(first_x + i * run, i * rise, (i + 1) * rise) for i in range(n)])


def test_the_first_riser_read_as_a_step_is_not_in_the_path():
    """Gazebo, stairs.sdf, 5 Dec: the first riser (0.175 m) at 0.76 m from the front was "something
    in the path" to the all-round view and the core stopped the chair there, although the 3D
    camera read stairs up 1.05 m ahead of it (0.50 m ahead of the base): no tracks were asked
    for."""
    pts = flight()
    assert len(sr.solid(pts, FP, ST))  # the view on its own: the riser is an obstacle
    step_x = sv.step_ahead(2, 1.05, 0.175, 0.50)
    assert step_x == 1.55
    assert len(sv.solid(pts, FP, ST, STEPS, step_x)) == 0


def test_what_stands_on_the_steps_or_before_them_still_counts():
    pts = flight()
    person = np.array([(2.2, y, z) for y in (-0.1, 0.0, 0.1) for z in np.linspace(0.5, 1.5, 6)])
    box = riser(1.1, 0.0, 0.3)  # a box on the floor before the first step
    step_x = sv.step_ahead(2, 1.05, 0.175, 0.50)
    xy = sv.solid(np.concatenate([pts, person, box]), FP, ST, STEPS, step_x)
    assert np.any(np.isclose(xy[:, 0], 2.2)) and np.any(np.isclose(xy[:, 0], 1.1))


def test_only_a_step_up_low_enough_for_the_tracks_counts():
    assert sv.step_ahead(3, 1.0, 0.17, 0.5) is None  # stairs down
    assert sv.step_ahead(5, 1.0, 0.5, 0.5) is None  # a drop
    assert sv.step_ahead(4, 1.0, 0.15, 0.5) == 1.5  # a curb
    assert sv.step_ahead(2, 1.0, 0.40, 0.5) is None  # higher than a riser: a wall
    assert sv.step_ahead(2, math.inf, 0.17, 0.5) is None
    assert sv.step_ahead(2, 1.0, math.nan, 0.5) is None


def test_posture_puts_the_leaning_chassis_on_the_ground():
    # in stair mode on level ground the chassis leans back 0.80 rad and its origin is 0.206 m
    # below the ground: the front camera (0.50 ahead, 0.95 up) is then 0.81 m up, the rear one
    # (0.36 behind, 1.40 up) 0.51 m
    cams = np.array([[0.50, 0.0, 0.95], [-0.36, 0.0, 1.40]])
    g = sv.posture(cams, -0.80, -0.206)
    assert np.allclose(g[:, 2], [0.81, 0.51], atol=0.02)
    assert np.allclose(sv.posture(cams, 0.0, 0.0), cams)


def test_flip_turns_round_and_keeps_height():
    p = np.array([[1.0, 0.5, 0.2]])
    assert np.allclose(sv.flip(p), [[-1.0, -0.5, 0.2]])
    assert np.allclose(p, [[1.0, 0.5, 0.2]])  # the input is not changed


def test_an_edge_beside_the_wheels_holds_a_turn():
    """Gazebo, stairs.sdf, 5 Dec: turning round on the 1.4 m wide landing the chair drifted 0.4 m
    sideways on its skid-steered wheels and fell off it; the gate held turns only for things
    that stand up. The landing's edge 0.05 m beside the wheels' corner holds the turn now."""
    fp = sv.contact(0.0, False)
    # the floor beyond the landing's side edge, 1.4 m below, from y = 0.42 m out
    beyond = np.array([(x, y, -1.4) for x in np.linspace(-0.6, 0.6, 13) for y in (0.42, 0.6, 0.8)])
    floor = np.array([(x, y, 0.0) for x in np.linspace(-1, 1, 11) for y in np.linspace(-1, 0.4, 8)])
    low = sv.drops(np.concatenate([beyond, floor]), fp)
    assert len(low) == len(beyond)
    st = sr.Settings()
    assert sr.hold(low, fp, 0.0, 0.4, st)[1] == 0.0  # the turn is held
    assert sr.hold(sr.solid(np.concatenate([beyond, floor]), FP, ST), fp, 0.0, 0.4, st)[1] == 0.4
    # a ramp down at 1:12 is not an edge
    ramp = np.array([(x, 0.0, -x / 12.0) for x in np.linspace(0.5, 1.5, 11)])
    assert len(sv.drops(ramp, fp)) == 0


def test_the_ground_footprint_follows_the_posture_and_the_way():
    assert sv.contact(0.0, False).front_m == 0.408 and sv.contact(0.0, True).front_m == 0.399
    tracks_up = sv.contact(1.0, True)  # climbing backwards: the tracks' end 0.92 m ahead
    assert tracks_up.front_m == 0.92 and tracks_up.rear_m == 0.24 and tracks_up.half_m == 0.2


def test_the_flights_rise_counts_from_its_first_riser_not_the_chairs_front():
    """Gazebo, stairs.sdf, 5 Dec: at the riser, the tracks coming down, the footprint reaches 1.34 m
    back (the backrest leaning back) and the steps past it, 0.7 m up, were "something in the path"
    to the all-round view: the core stopped the chair twice while its tracks came down."""
    fp = sr.Footprint(1.34, 0.80, 0.371)  # going backwards, half into stair mode
    steps = flight(first_x=0.44)  # the first riser at the rear wheels
    xy = sv.solid(steps, fp, ST, STEPS, 0.44)
    assert len(xy) == 0
    old_floor_from_front = sr.solid(steps, fp, STEPS)  # what the view did
    assert len(old_floor_from_front) > 0


def test_the_detector_only_names_what_the_3d_sensors_find_except_glass():
    """Gazebo, campus5, 5 Dec: the detector took the corridor's plain floor for a bed 0.7 m ahead
    and the chair stopped 8 times in 25 s with nothing in its lane."""
    assert not sv.detector_confirmed("obstacle", 0.7, [])  # the "bed": nothing 3D there
    assert not sv.detector_confirmed("obstacle", 0.7, [(0.0, "close beside")])  # a wall beside
    assert sv.detector_confirmed("person", 2.4, [(2.0, "obstacle")])  # the 3D camera's person
    assert not sv.detector_confirmed("person", 2.4, [(4.0, "")])  # something else, further on
    assert sv.detector_confirmed("glass", 1.2, [])  # the 3D sensors see through glass


def test_walkers_are_checked_against_the_move_the_driver_asks_for():
    """Gazebo, campus5, 5 Dec: standing, waiting, the chair was stopped over and over for people
    walking by on the corridor's other side (the check took the standing command)."""
    assert sv.walker_check((0.0, 0.0)) is None
    assert sv.walker_check((0.4, 0.0)) == (0.4, 0.0)
    assert sv.walker_check((0.0, 0.3)) == (0.0, 0.3)


def test_a_turn_on_the_spot_into_a_walkers_way_is_held():
    """Gazebo, campus5, floor 2 corridor, 5 Dec (v12): stopped, the chair turned its front corner
    into the walkers' lane and a person walking along it met the corner (contact at 134.4 s)."""
    fp = sr.Footprint(0.80, 0.50, 0.371)
    walker = sr.Track(31.4, 16.25, 0.25, 0.0, vx=-1.0, vy=0.0, seen=30)
    pose = (30.25, 16.95, -2.4)
    assert sv.turn_meets_walker([walker], pose, fp, 0.3, sr.Settings())
    assert not sv.turn_meets_walker([walker], pose, fp, 0.0, sr.Settings())
    far = sr.Track(31.4, 15.5, 0.25, 0.0, vx=-1.0, vy=0.0, seen=30)  # the lane further off
    assert not sv.turn_meets_walker([far], pose, fp, 0.3, sr.Settings())
    # one 3 m off, coming: not within the second a turn takes (b14n: turns held with nobody near)
    later = sr.Track(33.5, 16.25, 0.25, 0.0, vx=-1.0, vy=0.0, seen=30)
    assert not sv.turn_meets_walker([later], pose, fp, 0.3, sr.Settings())


def test_the_room_to_an_edge_ahead_and_behind_along_the_chair():
    fp = sr.Footprint(0.41, 0.40, 0.37)
    edges = np.array([[0.7, 0.1], [0.9, 0.0], [-1.2, 0.2], [0.5, 1.0]])  # the last beside it
    ahead, behind = sv.room(edges, fp)
    assert abs(ahead - 0.29) < 1e-9 and abs(behind - 0.8) < 1e-9
    assert sv.room(np.zeros((0, 2)), fp) == (sv.DROP_REACH_M, sv.DROP_REACH_M)


def test_a_stair_mode_rear_distance_reaches_the_core_as_the_gap_from_its_end():
    """The backrest's lidar, about 1.18 m behind base_link in Stair mode, the body to 1.34 m: a
    wall 1.0 m from the lidar is about 0.84 m from the body, which is what STAIR_REAR carries."""
    d = sv.stair_rear_gap(1.0, (-0.42, 1.23), 0.80, -0.206, 1.34)
    behind = -float(sv.posture(np.array([[-0.42, 0.0, 1.23]]), -0.80, -0.206)[0, 0])
    assert abs(d - (1.0 - (1.34 - behind))) < 1e-9
    assert 1.1 < behind < 1.25
    assert sv.stair_rear_gap(0.05, (-0.42, 1.23), 0.80, -0.206, 1.34) == 0.0  # touching


# SAHARA's all-round cameras (sahara_mana.yaml: x, y, z, yaw, pitch; 160 x 120, 1.75 rad), with
# the chair's ground 0.15 m below the base origin
CAMS = [
    (0.0, 0.35, 0.85, 1.5708, 0.75),
    (0.0, -0.35, 0.85, -1.5708, 0.75),
    (0.40, 0.34, 0.85, 0.7854, 0.75),
    (0.40, -0.34, 0.85, -0.7854, 0.75),
    (-0.42, 0.33, 1.0, 2.3562, 0.75),
    (-0.42, -0.33, 1.0, -2.3562, 0.75),
    (0.765, 0.0, 0.30, 0.0, 0.9),
    (-0.40, 0.0, 0.95, 3.1416, 0.9),
]
H0 = 0.15


def hit(o, d, hole=None, stairs=None):
    """How far along each ray (o + s d) the ground is hit. Level floor at z 0 except a hole
    (x0, x1, y0, y1, depth: open box, walls straight down) or a flight down from x0
    (rise, run)."""
    s = np.where(d[:, 2] < 0.0, -o[2] / np.minimum(d[:, 2], -1e-9), np.inf)
    f = o + s[:, None] * d
    if hole is not None:
        x0, x1, y0, y1, depth = hole
        inside = (f[:, 0] > x0) & (f[:, 0] < x1) & (f[:, 1] > y0) & (f[:, 1] < y1)
        with np.errstate(divide="ignore"):
            out = np.minimum.reduce([
                (-depth - o[2]) / d[:, 2],
                np.where(d[:, 0] > 0, (x1 - o[0]) / d[:, 0], (x0 - o[0]) / d[:, 0]),
                np.where(d[:, 1] > 0, (y1 - o[1]) / d[:, 1], (y0 - o[1]) / d[:, 1]),
            ])  # fmt: skip
        s = np.where(inside, out, s)
    if stairs is not None:
        x0, rise, run = stairs
        past = f[:, 0] > x0
        down = np.full(len(d), np.inf)
        for k in range(10, 0, -1):  # the tread k steps down: the nearest one the ray reaches
            sk = (-k * rise - o[2]) / np.minimum(d[:, 2], -1e-9)
            xk = o[0] + sk * d[:, 0]
            down = np.where((xk >= x0 + (k - 1) * run) & (xk <= x0 + k * run), sk, down)
        s = np.where(past, down, s)
    return s


def view(**scene):
    """Every all-round camera's points of the scene in the ground frame, as the gate reads them
    (surround.points, every 2nd pixel), and each point's camera."""
    pts, origins = [], []
    for pose in CAMS:
        m = sr.Mount(*pose)
        f = 80.0 / math.tan(1.75 / 2.0)
        v, u = np.mgrid[0:120, 0:160]
        cam = np.stack([np.ones(u.size), -(u.ravel() - 79.5) / f, -(v.ravel() - 59.5) / f], 1)
        o = np.array([m.x, m.y, m.z + H0])
        depth = hit(o, cam @ sr._rotation(m).T, **scene).reshape(120, 160)
        p = sr.points(np.where(np.isfinite(depth), depth, 0.0), f, f, 79.5, 59.5, m)
        pts.append(p + [0.0, 0.0, H0])
        origins.append(np.tile(o, (len(p), 1)))
    return np.concatenate(pts), np.concatenate(origins)


FPC = sv.contact(0.0, False)


def approach(hole_from, width, depth=3.0, across=2.0, start=1.0, end=0.42, step=0.02):
    """The chair driving straight at a hole across the way (hole_from: where it begins along the
    way, from the start), the gate's kept floor carried along by odometry: at each stop on the
    way, (where the hole begins ahead of the chair's middle, drops without the rule, with it)."""
    out, floor, then = [], np.zeros((0, 2)), None
    for x in np.arange(0.0, start - end + 1e-9, step):
        pose, ahead = (float(x), 0.0, 0.0), hole_from - x
        pts, origins = view(hole=(ahead, ahead + width, -across, across, depth))
        floor, then = sv.kept_floor(floor, then, pose, pts), pose
        out.append((round(ahead, 2), len(sv.drops(pts, FPC)), len(edges(pts, origins, floor))))
    return out


def edges(pts, origins, floor=None) -> np.ndarray:
    return sv.drops(pts[~sv.slit(pts, origins, floor)], FPC)


def test_a_lifts_running_clearance_is_no_drop():
    """g7, 9 Dec: the lift's 2 cm running clearance across the door, seen down the shaft, was a
    drop to the all-round view, and the gate held the chair in the lift's door (the clearance
    0.5 to 0.7 m ahead of its middle). Driving up to it, it is a drop without the rule and never
    one with it, 1.0 to 0.42 m ahead; 3 cm too."""
    for width in (0.02, 0.03):
        seen = approach(1.0, width)
        assert sum(1 for _, before, _ in seen if before) >= 10, seen
        assert all(after == 0 for _, _, after in seen), (width, seen)


def test_just_before_the_slit_the_floor_seen_on_the_way_is_kept():
    """0.72 to 0.74 m ahead of the middle no camera sees the floor before the slit (the front
    low camera is over it): without the floor kept from the way there it is a drop again."""
    pts, origins = view(hole=(0.73, 0.75, -2.0, 2.0, 3.0))
    assert len(edges(pts, origins))
    assert approach(1.0, 0.02, end=0.73)[-1][2] == 0


def test_a_10cm_gap_a_kerb_a_stair_edge_and_a_slot_along_the_way_still_drop():
    for width in (0.06, 0.1):  # driving up to it, the floor kept
        seen = approach(1.0, width)
        assert all(after for _, before, after in seen if before), (width, seen)
    scenes = {
        "a kerb": {"hole": (0.6, 9.0, -9.0, 9.0, 0.2)},
        "a stair edge": {"stairs": (0.9, 0.175, 0.28)},
        "a 3 cm slot along the way": {"hole": (0.5, 1.6, -0.015, 0.015, 0.2)},
    }
    for name, scene in scenes.items():  # every point of them stays a drop
        pts, origins = view(**scene)
        floor = sv.kept_floor(np.zeros((0, 2)), None, None, pts)
        assert len(edges(pts, origins, floor)) == len(sv.drops(pts, FPC)) > 0, name


def test_level_floor_alone_has_no_slit():
    pts, origins = view()
    assert not sv.slit(pts, origins).any()
    assert not sv.slit(np.zeros((0, 3)), np.zeros((0, 3))).any()


def test_the_kept_floor_moves_with_the_chair():
    floor = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, -0.3]])
    kept = sv.kept_floor(np.zeros((0, 2)), None, None, floor)
    assert len(kept) == 2  # level floor only, one point per cell
    moved = sv.kept_floor(kept, (0.0, 0.0, 0.0), (0.5, 0.0, math.pi / 2), np.zeros((0, 3)))
    assert np.allclose(np.sort(moved, axis=0), [[-0.005, -0.495], [0.505, 0.005]], atol=0.011)


def floor_ahead(rise_per_m, x0=sv.WHEELS_M, x1=2.0, n=12):
    """Level floor seen by a chassis pitched nose down at a slope's foot: rising from x0."""
    return np.array(
        [
            (x, y, rise_per_m * (x - x0))
            for x in np.arange(x0, x1, 0.05)
            for y in np.linspace(-0.6, 0.6, n)
        ]
    )


def test_level_floor_at_a_curb_cuts_foot_is_not_in_the_path():
    """Gazebo, 9 Dec: at the foot of the zebra's 1:12 curb cut the chassis, still pitched nose
    down, saw the road ahead rise from its front wheels, and the all-round view reported
    something in the path at 0 m: the chair stood there for good."""
    pts = floor_ahead(1 / 12)
    assert len(sr.solid(pts, FP, ST))  # as it was
    assert len(sv.solid(pts, FP, ST, STEPS, None)) == 0


def test_litter_beside_the_front_corner_still_stands_up_at_a_curb_cuts_foot():
    # 4 cm litter (Gazebo, mws2, 5 Dec) just past the front corner: on the road at the cut's foot
    # it reads 0.04 m over the road's own rise there; on level floor 0.04 m
    def litter(rise):
        return np.array([(0.85, y, 0.04 + rise) for y in (-0.33, -0.3, -0.27)])

    xy = sv.solid(np.concatenate([floor_ahead(1 / 12), litter(0.45 / 12)]), FP, ST, STEPS, None)
    assert np.any(np.isclose(xy[:, 0], 0.85))
    xy = sv.solid(np.concatenate([floor_ahead(0.0), litter(0.0)]), FP, ST, STEPS, None)
    assert np.any(np.isclose(xy[:, 0], 0.85))


def test_a_thing_as_wide_as_the_path_and_higher_than_a_slope_still_stands_up():
    plank = np.array([(x, y, 0.1) for x in (0.7, 0.75) for y in np.linspace(-0.45, 0.45, 12)])
    xy = sv.solid(np.concatenate([floor_ahead(0.0), plank]), FP, ST, STEPS, None)
    assert np.any(np.isclose(xy[:, 0], 0.7))


def test_in_stair_mode_the_front_is_not_levelled():
    stair = sr.Footprint(1.34, 0.40, 0.371)  # reversed in stair mode: the backrest's top first
    pts = floor_ahead(1 / 12)
    assert len(sv.level_front(pts, stair, ST)) == len(pts)
    assert np.array_equal(sv.level_front(pts, stair, ST), pts)


def test_a_ramp_up_that_begins_at_the_wheels_is_not_in_the_path():
    """Gazebo, 9 Dec: at the entrance ramp's foot (1:12 up, from the front wheels) the all-round
    view had "something in the path" 0.2 m past the front: the floor there was already 0.03 m
    up at the front, where solid() lets it begin to rise."""
    pts = floor_ahead(1 / 12, x1=2.5)
    assert len(sr.solid(pts, FP, ST))  # as it was
    assert len(sv.solid(pts, FP, ST, STEPS, None)) == 0
    box = np.array([(1.2, y, z) for y in np.linspace(-0.3, 0.3, 6) for z in (0.25, 0.3)])
    xy = sv.solid(np.concatenate([pts, box]), FP, ST, STEPS, None)
    assert np.any(np.isclose(xy[:, 0], 1.2))  # a box on the ramp still stands up


def board_on_level_floor(height, x0=0.80, x1=0.90):
    """Level floor, and a board across the path from x0 to x1 that hides the floor under it."""
    floor = floor_ahead(0.0, x1=2.5)
    floor = floor[(floor[:, 0] < x0) | (floor[:, 0] >= x1)]
    board = np.array(
        [(x, y, height) for x in np.arange(x0, x1, 0.02) for y in np.linspace(-0.5, 0.5, 10)]
    )
    return np.concatenate([floor, board])


def test_a_low_board_across_the_path_on_level_floor_still_stands_up():
    """Review of #415: the levelling took a board as wide as the path for floor."""
    for h in (0.05, 0.06, 0.07, 0.08):
        for x1 in (0.9, 1.0, 1.2, 1.4, 1.6):
            pts = board_on_level_floor(h, 0.80, x1)
            main = sr.solid(pts, FP, ST)
            xy = sv.solid(pts, FP, ST, STEPS, None)
            assert len(xy) == len(main) > 0, (h, x1)


def test_a_board_and_a_box_behind_it_both_stand_up():
    box = np.array(
        [(x, y, z) for x in (1.05, 1.1, 1.15) for y in (-0.1, 0.0, 0.1) for z in (0.04, 0.08)]
    )
    pts = np.concatenate([board_on_level_floor(0.05, 0.80, 1.00), box])
    xy = sv.solid(pts, FP, ST, STEPS, None)
    assert np.any(np.isclose(xy[:, 0], 0.80, atol=0.03)) and np.any(np.isclose(xy[:, 0], 1.1))
    assert len(xy) == len(sr.solid(pts, FP, ST))


def test_no_rise_is_carried_past_the_bins_read():
    pts = floor_ahead(1 / 12, x1=3.0)
    far = pts[pts[:, 0] > FP.front_m + sv.RAMP_PAST_M + 0.05]
    out = sv.level_front(pts, FP, ST)
    assert np.array_equal(out[pts[:, 0] > FP.front_m + sv.RAMP_PAST_M + 0.05], far)


def test_a_curb_cut_up_a_little_past_the_wheels_with_depth_noise_is_floor():
    """Gazebo, 9 Dec (the far kerb of the zebra): the 1:12 cut up began 0.07 m past the front
    wheels, read with about 1 cm of noise; "something in the path" at 0 m held the chair."""
    rng = np.random.default_rng(1)
    pts = np.array(
        [
            (x, y, max(0.0, (x - 0.47) / 12) + rng.normal(0.0, 0.01))
            for x in np.arange(0.5, 2.5, 0.05)
            for y in np.linspace(-0.6, 0.6, 12)
        ]
    )
    assert len(sr.solid(pts, FP, ST))  # as it was
    assert len(sv.solid(pts, FP, ST, STEPS, None)) == 0


def test_level_floor_seen_from_a_slopes_foot_with_the_rise_past_the_wheels_is_floor():
    for start in (0.2, 0.4, 0.6, 0.8):
        pts = floor_ahead(1 / 12, x0=start, x1=2.5)
        pts = np.concatenate([pts, floor_ahead(0.0, x0=0.0, x1=start)])
        assert len(sv.solid(pts, FP, ST, STEPS, None)) == 0, start


def test_a_curb_read_ahead_does_not_keep_the_rising_floor_before_it_in_the_path():
    """Gazebo, 9 Dec: at the curb cut's foot the 3D camera read a curb 1.4 m on (the cut's sides)
    and the floor rising before it still stood up: the step's path skipped the levelling."""
    pts = np.concatenate([floor_ahead(1 / 18, x0=0.15, x1=2.5), floor_ahead(0.0, x0=-0.5, x1=0.15)])
    step_x = sv.step_ahead(4, 0.95, 0.12, 0.45)  # a curb read 0.95 m past the 3D camera
    assert step_x == 1.4
    assert len(sv.solid(pts, FP, ST, STEPS, step_x)) == 0
    assert len(sv.solid(flight(), FP, ST, STEPS, sv.step_ahead(2, 1.05, 0.175, 0.50))) == 0


def test_a_point_that_is_not_a_number_is_no_slit_and_raises_nothing():
    pts, origins = view()
    for bad in ((np.nan, 0.0, -0.3), (0.5, np.nan, -0.3), (np.inf, 0.0, -0.3), (0.5, 0.0, np.nan)):
        p = np.vstack([pts, bad])
        o = np.vstack([origins, origins[:1]])
        assert not sv.slit(p, o)[-1], bad
