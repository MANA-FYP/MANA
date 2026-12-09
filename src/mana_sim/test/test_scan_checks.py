"""The lidar checks go_to uses (mana_sim.scan_checks), on scans cast in the campus stairwell and
at the lift's door. No ROS."""

import math

import numpy as np
import pytest
from mana_sim.scan_checks import (
    box_fix,
    door_ahead,
    sees_past,
    to_base,
    wall_angle,
    wall_beside,
    way_clear,
)

from mana_sim import scan_checks

BOX = [0.3, 3.925, 6.3, 14.925]  # the stairwell (campus_world.STAIR)


def walls(box, door=(1.45, 2.55), extra=()):
    """The stairwell's walls as segments: the north wall with its door open to the corridor
    (the corridor's far wall seen through it), and anything else in the room."""
    x0, x1, y0, y1 = box
    return [
        ((x0, y0), (x1, y0)),
        ((x0, y0), (x0, y1)),
        ((x1, y0), (x1, y1)),
        ((x0, y1), (door[0], y1)),
        ((door[1], y1), (x1, y1)),
        ((door[0] - 1.0, y1 + 3.1), (door[1] + 1.0, y1 + 3.1)),
        *extra,
    ]


def cast(segments, x, y, yaw, rays=360, fov=2 * math.pi, range_max=12.0, noise=0.0, seed=1):
    """A LaserScan from a lidar at (x, y, yaw): ranges, angle_min, angle_step."""
    rng = np.random.default_rng(seed)
    angle_min, step = -fov / 2, fov / rays
    ranges = []
    for i in range(rays):
        a = yaw + angle_min + i * step
        dx, dy = math.cos(a), math.sin(a)
        best = math.inf
        for (ax, ay), (bx, by) in segments:
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = ((ax - x) * ey - (ay - y) * ex) / den
            u = ((ax - x) * dy - (ay - y) * dx) / den
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        ranges.append(best + rng.normal(0, noise) if best < range_max else math.inf)
    return ranges, angle_min, step


def scan(segments, x, y, yaw, mount=(0.0, 0.0, 0.0), **kw):
    lx = x + math.cos(yaw) * mount[0] - math.sin(yaw) * mount[1]
    ly = y + math.sin(yaw) * mount[0] + math.cos(yaw) * mount[1]
    ranges, a0, step = cast(segments, lx, ly, yaw + mount[2], **kw)
    return to_base(ranges, a0, step, kw.get("range_max", 12.0), mount)


RISERS = [((0.3, 12.4 - 0.28 * 2), (2.06, 12.4 - 0.28 * 2))]  # the up flight at the lidar's height
SPINE = [((2.06, 9.88), (2.06, 12.4)), ((2.16, 9.88), (2.16, 12.4)), ((2.06, 9.88), (2.16, 9.88))]


@pytest.mark.parametrize(
    "true",
    [
        (1.9, 13.9, -math.pi / 2),  # just inside the door, as Nav2 leaves the chair
        (1.18, 13.66, math.pi / 2),  # before the up flight, rear to it
        (3.04, 13.3, -math.pi / 2),  # at the top of the down flight
        (1.18, 8.1, math.pi / 2),  # the half landing
        (3.04, 8.1, 0.0),
        (2.2, 7.6, 2.4),
    ],
)
def test_the_chair_is_found_from_the_stairwells_walls(true):
    room = walls(BOX, extra=RISERS + SPINE)
    x, y, yaw = true
    _a, pts = scan(room, x, y, yaw, mount=(0.3, 0.0, 0.0), noise=0.01)
    for dx, dy, dyaw in ((0.3, -0.25, 0.2), (-0.4, 0.3, -0.25), (0.0, 0.0, 0.0)):
        fix = box_fix(pts, (x + dx, y + dy, yaw + dyaw), BOX)
        assert fix is not None
        assert abs(fix[0] - x) < 0.04 and abs(fix[1] - y) < 0.04
        assert abs(math.atan2(math.sin(fix[2] - yaw), math.cos(fix[2] - yaw))) < 0.02


SAHARA_LIDAR = dict(mount=(0.775, 0.0, 0.0), rays=480, fov=math.radians(240))  # ahead of it
RISER_2 = [((0.3, 12.4 - 0.28), (2.06, 12.4 - 0.28))]  # 0.22 m up, over the first step


@pytest.mark.parametrize(
    "true, sees_along",
    [
        ((2.0, 13.9, -math.pi / 2), False),  # in through the door (Gazebo, t14: no fix at all)
        ((1.18, 13.4, -math.pi / 2), False),  # nose to the up flight
        ((1.18, 8.3, math.pi / 2), False),  # the half landing, nose to the flight come up
        ((1.18, 8.3, -math.pi / 2), True),  # and to its end wall
        ((2.3, 8.3, 0.0), True),
    ],
)
def test_a_lidar_that_looks_ahead_places_the_chair_by_the_walls_it_sees(true, sees_along):
    """Where no end wall is in sight the place along the stairwell is not said (None): the
    side walls still place the chair across and give its heading."""
    room = walls(BOX, extra=RISER_2 + SPINE)
    x, y, yaw = true
    for seed in range(4):
        _a, pts = scan(room, x, y, yaw, noise=0.01, seed=seed, **SAHARA_LIDAR)
        fix = box_fix(pts, (x + 0.1, y - 0.1, yaw + 0.05), BOX)
        assert fix is not None and abs(fix[0] - x) < 0.04
        assert abs(math.atan2(math.sin(fix[2] - yaw), math.cos(fix[2] - yaw))) < 0.02
        assert (fix[1] is not None) == sees_along
        assert fix[1] is None or abs(fix[1] - y) < 0.04


def test_no_fix_from_too_little():
    _a, pts = scan(walls(BOX), 2.0, 13.0, 0.3, range_max=0.5)  # nothing within range
    assert box_fix(pts, (2.0, 13.0, 0.3), BOX) is None
    # a lidar that sees one wall only: a line fixes one coordinate, the other is not said
    _a, pts = scan([((0.3, 6.3), (3.925, 6.3))], 2.0, 8.0, -math.pi / 2, fov=1.0)
    fix = box_fix(pts, (2.0, 8.0, -math.pi / 2), BOX)
    assert fix[0] is None and abs(fix[1] - 8.0) < 0.04


# the lift, seen from its stop in the corridor (floor_graph.yaml): the door's panel 1.775 m
# ahead, 1.4 m wide, the cabin's back wall 4.39 m ahead, its sides 0.94 m either side
def lift(door_open: float, person=None):
    """Segments in the chair's frame at the stop (x ahead): the corridor's wall with the
    doorway, the door's panel slid open by door_open metres, the cabin."""
    seg = [
        ((1.9, -5.0), (1.9, -0.7)),
        ((1.9, 0.7), (1.9, 5.0)),
        ((2.05, -0.94), (4.39, -0.94)),
        ((2.05, 0.94), (4.39, 0.94)),
        ((4.39, -0.94), (4.39, 0.94)),
    ]
    if door_open < 1.4:
        seg.append(((1.775, -0.7 - door_open), (1.775, 0.7 - door_open)))
    if person is not None:
        px, py = person
        seg += [((px, py - 0.2), (px, py + 0.2)), ((px - 0.1, py - 0.2), (px - 0.1, py + 0.2))]
    return seg


def test_the_doorway_is_clear_only_with_the_door_open_and_nobody_in_it():
    depth, half, front = 4.39 - 0.5, 0.6, 0.74
    look = lambda seg: way_clear(*scan(seg, 0.0, 0.0, 0.0, mount=(0.3, 0, 0)), depth, half, front)  # noqa: E731
    assert look(lift(0.0)) is False  # shut
    assert look(lift(0.7)) is False  # half open
    assert look(lift(1.4)) is True  # open, the cabin empty
    assert look(lift(1.4, person=(2.6, 0.1))) is False  # somebody in the cabin's doorway
    assert look(lift(1.4, person=(4.2, -0.3))) is True  # at the back wall: behind `depth`
    assert look(lift(1.4, person=(1.2, 0.0))) is False  # somebody between the chair and the door
    assert look(lift(1.4, person=(1.2, 1.3))) is True  # beside the lane: not in the way


def test_an_open_door_is_one_the_lidar_sees_past_whoever_stands_in_it():
    """The lift's door 1.775 m ahead: shut, nothing is seen past its plane; open, the cabin is,
    also beside somebody standing in the doorway (who is in the way all the same)."""
    kw = dict(mount=(0.775, 0.0, 0.0), rays=480, fov=math.radians(240))
    in_doorway = (1.9, 0.0)
    cases = (
        (0.0, None, False, False),  # shut
        (1.4, None, True, True),
        (1.4, in_doorway, True, False),
        (0.0, (1.5, 0.0), False, False),  # somebody before a shut door
        (0.7, None, True, False),  # half open
    )
    for open_m, who, past, clear in cases:
        bearings, pts = scan(lift(open_m, person=who), 0.0, 0.0, 0.0, **kw)
        assert sees_past(pts, 1.775 + 0.4, 1.0) is past
        assert way_clear(bearings, pts, 3.9, 0.46, 0.8) is clear


def test_a_lidar_that_does_not_look_ahead_says_nothing():
    bearings, pts = scan(lift(1.4), 0.0, 0.0, 0.0, mount=(0.0, 0.0, math.pi), fov=math.pi / 2)
    assert way_clear(bearings, pts, 3.9, 0.6) is None


def test_the_chairs_own_front_is_not_an_obstacle():
    """A lidar behind the footrest sees it: points nearer than the front end do not count."""
    own = [((0.5, -0.3), (0.5, 0.3))]
    bearings, pts = scan(lift(1.4) + own, 0.0, 0.0, 0.0)
    assert way_clear(bearings, pts, 3.9, 0.6, front_m=0.74) is True
    assert way_clear(bearings, pts, 3.9, 0.6, front_m=0.0) is False


def test_a_straight_wall_beside_the_chair_gives_its_direction_and_distance():
    """The entrance ramp's side wall, 0.9 m to the left, the chair 0.05 rad off its line."""
    a = 0.05
    wall = [((0.5, 0.9 + 0.5 * math.tan(a)), (4.5, 0.9 + 4.5 * math.tan(a)))]
    _b, pts = scan(wall, 0.0, 0.0, 0.0)
    turn, off = wall_beside(pts, True, 0.74, 4.0)
    assert turn == pytest.approx(a, abs=0.01) and off == pytest.approx(0.9, abs=0.02)
    assert wall_beside(pts, False, 0.74, 4.0) is None  # nothing on the right


def test_no_one_straight_wall_beside_is_none():
    """A planter 0.6 m off, then a wall 1.2 m off: two lines, not one."""
    step = [((1.0, 0.6), (2.5, 0.6)), ((2.5, 1.2), (4.0, 1.2))]
    _b, pts = scan(step, 0.0, 0.0, 0.0)
    assert wall_beside(pts, True, 0.74, 4.0) is None


def test_the_lane_may_be_a_line_beside_the_chairs_own():
    """A post 0.45 m to the right, 1.8 m ahead: in the chair's own 0.46 m lane, not in one on
    the line 0.21 m to its left (the lift's stop line, Gazebo, 9 Dec)."""
    post = [((1.8, -0.45), (1.9, -0.45))]
    bearings, pts = scan(post, 0.0, 0.0, 0.0)
    assert way_clear(bearings, pts, 3.9, 0.46, 0.74) is False
    assert way_clear(bearings, pts, 3.9, 0.46, 0.74, left_m=0.21) is True
    assert way_clear(bearings, pts, 3.9, 0.46, 0.74, left_m=-0.21) is False


@pytest.mark.parametrize("off", [-0.2, -0.09, 0.0, 0.05, 0.16])
def test_the_chairs_turn_away_from_square_to_the_lifts_wall(off):
    """Before the lift the chair stood 0.09 rad off square (the localisation lags a turn on the
    spot) and its look through the doorway met the door's jamb for good (Gazebo, 5 Dec, run
    t10). The wall the lift's door is in gives the heading: shut door and wall, 5 cm apart."""
    bearings, pts = scan(
        lift(0.0),
        0.05,
        0.07,
        off,
        mount=(0.775, 0, 0),
        fov=math.radians(240),
        rays=480,
        noise=0.005,
    )
    got = wall_angle(pts, 0.8, 3.0, 1.5)
    assert got is not None and abs(got - off) < 0.02


def test_no_heading_from_no_wall_ahead():
    assert wall_angle(np.zeros((0, 2)), 0.8, 3.0, 1.5) is None
    # the door open, seen through to the cabin: the wall each side of it still gives the heading
    bearings, pts = scan(
        lift(1.4), 0.0, 0.0, 0.1, mount=(0.775, 0, 0), fov=math.radians(240), rays=480
    )
    got = wall_angle(pts, 0.8, 3.0, 1.5)
    assert got is None or abs(got - 0.1) < 0.03
    # a wall beside the chair, along its own line, is not a wall ahead
    side = [((0.0, 1.0), (6.0, 1.0))]
    bearings, pts = scan(side, 0.0, 0.0, 0.0, mount=(0.775, 0, 0), fov=math.radians(240), rays=480)
    assert wall_angle(pts, 0.8, 3.0, 1.5) is None


# a door in a corridor's wall, seen from the corridor's middle (the chair's frame, x ahead): the
# wall 0.14 m thick 1.43 m ahead, the opening from -0.6 to 0.6 across, the room behind with a
# door leaf open at one jamb and a desk; the corridor's own length either side
def door(width=1.2, shift=0.0):
    a, b = shift - width / 2, shift + width / 2
    return [
        ((1.43, -9.0), (1.43, a)),
        ((1.43, b), (1.43, 9.0)),
        ((1.43, a), (1.57, a)),
        ((1.43, b), (1.57, b)),
        ((1.57, a), (2.77, a - 0.03)),  # the leaf, swung into the room
        ((1.57, -4.0), (1.57, a)),
        ((1.57, b), (1.57, 4.0)),
        ((4.0, -1.0), (4.0, 1.0)),  # a desk in the room
        ((9.0, -4.0), (9.0, 4.0)),
    ]


@pytest.mark.parametrize("width", [0.85, 1.0, 1.2, 1.4])
@pytest.mark.parametrize("side,turned", [(0.0, 0.0), (0.37, -0.07), (-0.25, 0.12), (0.1, 0.2)])
def test_the_doorway_ahead_is_found_in_its_wall(width, side, turned):
    """Gazebo, 5 Dec (run t10): the chair stood 0.37 m beside the stairwell door's axis (the
    localisation was that far out) and MANA held it before the door's post. The opening in the
    wall ahead gives the chair its place across the door and its heading."""
    _b, pts = scan(
        door(width),
        0.0,
        side,
        turned,
        mount=(0.775, 0, 0),
        fov=math.radians(240),
        rays=480,
        noise=0.004,
    )
    got = door_ahead(pts, 0.8, 2.4)
    assert got is not None
    turn, centre, w = got
    assert abs(turn - turned) < 0.03
    assert abs(centre + side) < 0.05  # along the wall from the chair, which is `side` left of it
    assert abs(w - width) < 0.12


def test_no_doorway_in_a_blank_wall_or_a_shut_door():
    blank = [((1.43, -9.0), (1.43, 9.0))]
    _b, pts = scan(blank, 0.0, 0.0, 0.05, mount=(0.775, 0, 0), fov=math.radians(240), rays=480)
    assert door_ahead(pts, 0.8, 2.4) is None
    _b, pts = scan(lift(0.0), 0.0, 0.0, 0.0, mount=(0.775, 0, 0), fov=math.radians(240), rays=480)
    assert door_ahead(pts, 0.8, 2.4) is None  # the lift's door shut, set back 0.125 m in its wall


# ---- what go_to_node marks in Nav2's costmap from MANA's reports (mana_marks)

HALF = 0.38  # the SAHARA chair's half width


def test_a_box_straight_ahead_is_marked_where_the_3d_camera_puts_it():
    marks = scan_checks.mana_marks(True, "obstacle", 1.2, 0.0, 0.45, HALF)
    assert marks and all(abs(x - 1.65) < 1e-9 for x, _y in marks)
    assert max(y for _x, y in marks) - min(y for _x, y in marks) == pytest.approx(0.3)


def test_a_thing_at_the_corridors_edge_close_in_is_marked_whatever_its_bearing():
    """Review of #415: a 0.25 m box 0.85 m on at the corridor's edge reads 0.41 rad off; the
    0.4 rad gate dropped it. The 3D camera's things are taken by their offset from the line."""
    assert scan_checks.mana_marks(True, "obstacle", 0.85, 0.41, 0.45, HALF)
    assert scan_checks.mana_marks(True, "obstacle", 0.8, 0.5, 0.45, HALF)
    assert scan_checks.mana_marks(True, "obstacle", 1.5, 0.6, 0.45, HALF) is None  # 1.1 m aside


def test_the_3d_cameras_wall_is_marked_unless_the_lidar_has_it():
    """Its "wall" is any bin blocked the whole corridor across: a box as wide as the chair
    under the lidar's plane too (review of #415)."""
    assert scan_checks.mana_marks(True, "wall", 1.2, 0.0, 0.45, HALF, np.array([[5.0, 0.0]]))
    lidar = np.array([[1.66, 0.02], [np.nan, np.nan]])
    assert scan_checks.mana_marks(True, "wall", 1.2, 0.0, 0.45, HALF, lidar) is None


def test_the_detector_marks_what_is_ahead_but_not_its_walls_or_people():
    assert scan_checks.mana_marks(False, "wallet", 2.0, 0.1, 0.45, HALF)
    assert scan_checks.mana_marks(False, "wall", 2.0, 0.1, 0.45, HALF) is None
    assert scan_checks.mana_marks(False, "suitcase", 2.0, 0.6, 0.45, HALF) is None
    assert scan_checks.mana_marks(False, "person", 2.0, 0.0, 0.45, HALF) is None
    assert scan_checks.mana_marks(True, "obstacle", math.inf, 0.0, 0.45, HALF) is None


# ---- what go_to_node clears in Nav2's costmap from the 3D camera's reading (clear_band)

CELL = 0.05  # the costmaps' resolution (nav2_multifloor.yaml)


def cell(x, y):
    return math.floor(x / CELL), math.floor(y / CELL)


def cleared(points):
    """The cells Nav2's rays cross, from base_link to each point (sampled finely; the end cell
    left out, as the costmap's own raytrace may)."""
    out = set()
    for x, y in points:
        n = int(math.hypot(x, y) / 0.005)
        out |= {cell(x * k / n, y * k / n) for k in range(n)}
        out.discard(cell(x, y))
    return out


def test_the_3d_cameras_corridor_is_cleared_up_to_short_of_its_nearest_thing():
    band = scan_checks.clear_band(1.5, 0.45, HALF)
    marks = scan_checks.mana_marks(True, "obstacle", 1.5, 0.0, 0.45, HALF)
    far = max(x for x, _y in band)
    assert far == pytest.approx(1.75)  # 0.2 m short of the box
    assert not cleared(band) & {cell(x, y) for x, y in marks}
    # as wide as the corridor the reader checks, no wider
    assert max(abs(y) for _x, y in band) == pytest.approx(HALF + 0.05)  # the reader's own


def test_every_cell_of_a_walkers_old_line_across_the_corridor_is_cleared():
    """The lobby (Gazebo, 9 Dec): a walker crossed 1 m ahead of the camera and its marks stayed;
    the camera now reads the counter 2.5 m ahead. Review of #415: 5 rays left most of the line
    (one lethal cell is inflated to 1.2 m); the rays now lie a cell apart."""
    gone = cleared(scan_checks.clear_band(2.5, 0.45, HALF))
    for x in (0.85, 1.45, 2.5):  # near the chair, the walker's, just before the counter
        line = {cell(x, float(y)) for y in np.arange(-HALF, HALF + 0.01, CELL)}
        assert line <= gone, x


def test_nothing_is_cleared_past_the_detectors_thing_and_nothing_for_glass():
    """Review of #415: the camera reads through glass (and a thing the detector names may be
    out of its view): the band ends short of the detector's last thing, and glass stops it."""
    glass_x = 0.45 + 1.5
    band = scan_checks.clear_band(2.8, 0.45, HALF, held_x=glass_x)
    assert band and max(x for x, _y in band) == pytest.approx(glass_x - 0.2)
    assert scan_checks.clear_band(2.8, 0.45, HALF, held_x=glass_x, glass=True) == []


def test_nothing_is_cleared_when_the_thing_is_against_the_camera():
    assert scan_checks.clear_band(0.4, 0.45, HALF) == []  # within its nearest reading + 0.2 m
    assert scan_checks.clear_band(math.inf, 0.45, HALF) == []
