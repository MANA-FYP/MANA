"""The all-round view of a robot (surround.py): points from its side 3D cameras and lidar, what the
core is told, what the gate holds back, and walkers followed by the lidar. No ROS, no Gazebo.

The cases are the megabot's misses in Gazebo (4 Dec): people passed with 2 cm to spare while it
went round them, a person met at a front corner while it turned, and a person who walked into
its path 0.1 m ahead of the moving robot."""

import math

import numpy as np
import pytest

from mana_sim import surround as sr

FP = sr.Footprint(front_m=0.35, rear_m=0.53, half_m=0.37)
ST = sr.DEFAULTS


def person(x, y, r=0.2, n=40):
    """The ground-plane points of a person's outline (a circle) at (x, y)."""
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)


# ---- points


def test_a_camera_looking_straight_down_sees_the_floor_at_ground_level():
    mount = sr.Mount(0.0, 0.5, 1.0, 0.0, math.pi / 2)
    pts = sr.points(np.ones((60, 80)), 50.0, 50.0, 39.5, 29.5, mount)
    assert np.allclose(pts[:, 2], 0.0, atol=1e-9)
    assert sr.solid(pts, FP).shape == (0, 2)  # the floor is not an obstacle


def test_a_camera_turned_left_puts_what_it_sees_on_the_left():
    mount = sr.Mount(0.0, 0.4, 0.5, math.pi / 2, 0.0)
    depth = np.full((3, 3), np.nan)
    depth[1, 1] = 1.0  # the middle pixel, straight out of the camera
    pts = sr.points(depth, 10.0, 10.0, 1.0, 1.0, mount, stride=1)
    assert pts == pytest.approx(np.array([[0.0, 1.4, 0.5]]))


def test_a_level_lidar_scan_becomes_points_at_its_height():
    pts = sr.scan_points([1.0, math.inf, 2.0], -0.1, 0.1, sr.Mount(0.26, 0.0, 0.72), 0.1, 4.0)
    assert len(pts) == 2 and np.allclose(pts[:, 2], 0.72)
    assert pts[1] == pytest.approx([0.26 + 2.0 * math.cos(0.1), 2.0 * math.sin(0.1), 0.72])


def test_the_robot_itself_and_a_ramp_ahead_are_not_solid_but_a_box_is():
    own = np.array([[0.2, 0.3, 0.4], [-0.4, -0.3, 0.2]])  # wheels and body, inside the footprint
    ramp = np.array([[0.35 + d, 0.0, 0.08 * d] for d in np.linspace(0.1, 1.5, 15)])
    box = np.array([[0.9, 0.0, 0.3]] * 3)
    xy = sr.solid(np.concatenate([own, ramp, box]), FP)
    assert xy == pytest.approx(np.array([[0.9, 0.0]] * 3))


# ---- what the core is told


def test_something_in_the_path_is_told_from_the_front():
    r = sr.report(person(1.2, 0.3), FP)
    assert r.label == "" and r.distance_m == pytest.approx(1.2 - 0.2 - 0.35, abs=0.02)


def test_a_person_alongside_is_close_beside_and_one_further_out_is_nothing():
    # the warehouse: people passed 2 cm from the robot's side were out of the front camera's view
    r = sr.report(person(-0.1, 0.37 + 0.02 + 0.2), FP)
    assert (r.distance_m, r.label) == (0.0, sr.CLOSE_BESIDE) and r.bearing_rad > 0
    assert sr.report(person(-0.1, -(0.37 + 0.5 + 0.2)), FP) == sr.NOTHING


def test_something_just_outside_the_path_ahead_is_a_narrow_passage():
    r = sr.report(person(0.9, 0.37 + 0.2 + 0.2), FP)
    assert r.label == sr.NARROW_PASSAGE and 0.3 < r.distance_m < 0.5


def test_nothing_near_is_told_as_a_clear_path():
    assert sr.report(np.zeros((0, 2)), FP) == sr.NOTHING


# ---- what the gate holds back


def test_a_turn_that_swings_a_front_corner_into_a_person_is_held_and_the_forward_speed_kept():
    # the warehouse: p3 met at a front corner as the robot turned; turning right swings the front
    # left corner forward
    near = person(0.35 + 0.05 + 0.2, 0.37 - 0.1)
    fwd, turn, why = sr.hold(near, FP, 0.0, -0.3)
    assert (fwd, turn, why) == (0.0, 0.0, sr.HELD_TURN)
    beside = person(0.25, -(0.37 + 0.06 + 0.2))  # by the right side's front, 6 cm off
    fwd, turn, why = sr.hold(beside, FP, 0.36, -0.3)
    assert (fwd, turn, why) == (0.36, 0.0, sr.HELD_TURN)


def test_driving_into_something_is_held_and_turning_away_is_not():
    wall = np.array([[0.35 + 0.15, y] for y in np.linspace(-1.0, 1.0, 41)])
    assert sr.hold(wall, FP, 0.5, 0.0) == (0.0, 0.0, sr.HELD_FORWARD)
    assert sr.hold(wall, FP, -0.2, 0.0) == (-0.2, 0.0, "")  # reversing away


def test_a_clear_way_and_a_parallel_pass_are_left_alone():
    assert sr.hold(np.zeros((0, 2)), FP, 0.5, 0.2) == (0.5, 0.2, "")
    wall = np.array([[x, 0.37 + 0.08] for x in np.linspace(-1.0, 2.0, 61)])  # 8 cm off the side
    assert sr.hold(wall, FP, 0.5, 0.0) == (0.5, 0.0, "")  # driving along it brings it no nearer


# ---- walkers


def walk(tracker, start, v, steps=9, dt=0.1, t0=0.0):  # 0.8 s: TrackSettings.counted_s
    for k in range(steps):
        t = t0 + k * dt
        tracker.update(t, person(start[0] + v[0] * t, start[1] + v[1] * t, n=12))
    return t


def test_a_walker_is_followed_with_their_speed_and_a_wall_is_not_a_walker():
    tr = sr.Tracker()
    walk(tr, (2.0, 2.0), (0.0, -0.5))
    (w,) = tr.moving()
    assert (w.vx, w.vy) == pytest.approx((0.0, -0.5), abs=0.02)
    wall = np.array([[3.0, y] for y in np.linspace(-2.0, 2.0, 80)])
    assert tr.clusters(wall) == []


def test_a_person_walking_into_the_path_is_met_before_they_come_in():
    # mws2: p2 walked from 2.2 m left towards the path for 3.4 s while MANA said "Level ground"
    tr = sr.Tracker()
    t = walk(tr, (1.5, 2.2), (0.0, -0.4))
    ahead = sr.meeting(tr.moving(), (0.5 * t, 0.0, 0.0), FP, 0.5, 0.0)
    assert 0.5 < ahead < 2.0  # met within the slow-down distance, before they step in
    standing = sr.meeting(tr.moving(), (1.5, 0.0, 0.0), FP, 0.0, 0.0)
    assert standing == 0.0  # and walking into a standing robot: hold it stopped
    assert sr.meeting(tr.moving(), (0.0, 0.0, 0.0), FP, 0.0, 0.0) == math.inf  # passing ahead


def test_a_walker_going_away_or_passing_well_beside_is_not_met():
    tr = sr.Tracker()
    t = walk(tr, (1.5, 0.8), (0.0, 0.5))  # walking away to the left
    assert sr.meeting(tr.moving(), (0.0, 0.0, 0.0), FP, 0.5, 0.0) == math.inf
    tr = sr.Tracker()
    t = walk(tr, (3.0, 1.5), (-0.5, 0.0))  # coming the other way 1.5 m to the side
    assert sr.meeting(tr.moving(), (0.5 * t, 0.0, 0.0), FP, 0.5, 0.0) == math.inf


def test_a_thin_face_just_in_front_is_in_the_path_not_the_robot():
    # komail0's review of #371: points within 3 cm of the footprint were dropped as the robot
    # itself, so a thin face 2 cm in front read as a clear path and hold() let the robot on
    face = np.array([[0.35 + 0.02, y, z] for y in np.linspace(-0.2, 0.2, 9) for z in (0.3, 0.6)])
    xy = sr.solid(face, FP)
    assert len(xy) == len(face)
    r = sr.report(xy, FP)
    assert r.label == "" and r.distance_m == pytest.approx(0.02)
    assert sr.hold(xy, FP, 0.3, 0.0) == (0.0, 0.0, sr.HELD_FORWARD)


def test_the_robots_own_parts_outside_the_footprint_are_left_out():
    footrest = np.array([[x, y, 0.31] for x in (0.45, 0.55, 0.6) for y in (-0.1, 0.0, 0.1)])
    st = sr.Settings(self_boxes=((0.35, 0.63, -0.18, 0.18, 0.26, 0.35),))
    assert len(sr.solid(footrest, FP)) == len(footrest)  # without the box they are obstacles
    assert len(sr.solid(footrest, FP, st)) == 0


def test_litter_beside_a_front_corner_is_seen_and_not_driven_onto():
    # mws2, 5 Dec: 4 cm litter just outside the front left corner, out of the front camera's view,
    # was below the all-round view's floor threshold; turning, the robot met it
    cells = [(0.36 + 0.03 * i, 0.39 + 0.03 * j) for i in range(3) for j in range(4)]
    litter = np.array([[x, y, 0.04] for x, y in cells])
    xy = sr.solid(litter, FP)
    assert len(xy) == len(litter)
    r = sr.report(xy, FP)
    assert r.label == "" and r.distance_m < 0.05  # 2 cm off the corner: in the path, a stop
    assert sr.hold(xy, FP, 0.36, 0.3)[:2] == (0.0, 0.0)  # neither on nor turning onto it
    assert sr.hold(xy, FP, -0.2, 0.0) == (-0.2, 0.0, "")  # backing away is let through
    floor = np.array([[x, y, 0.0] for x in np.linspace(-1, 2, 7) for y in np.linspace(-1, 1, 5)])
    assert len(sr.solid(floor, FP)) == 0


def test_walkers_are_checked_against_the_move_the_driver_asks_for():
    """The SAHARA chair, campus, 5 Dec: standing, it was stopped over and over for people walking
    by on the corridor's other side (the check took the standing command)."""
    assert sr.walker_check((0.0, 0.0)) is None
    assert sr.walker_check((0.4, 0.0)) == (0.4, 0.0)
    assert sr.walker_check((0.0, 0.3)) == (0.0, 0.3)


def test_a_turn_on_the_spot_into_a_walkers_way_is_held():
    """The SAHARA chair, Gazebo, campus corridor, 5 Dec: stopped, it turned its front corner into
    the walkers' lane and a person walking along it met the corner (25dc160 on b13s-sahara-mana)."""
    fp = sr.Footprint(0.80, 0.50, 0.371)
    walker = sr.Track(31.4, 16.25, 0.25, 0.0, vx=-1.0, vy=0.0, seen=30)
    pose = (30.25, 16.95, -2.4)
    assert sr.turn_meets_walker([walker], pose, fp, 0.3, sr.Settings())
    assert not sr.turn_meets_walker([walker], pose, fp, 0.0, sr.Settings())
    far = sr.Track(31.4, 15.5, 0.25, 0.0, vx=-1.0, vy=0.0, seen=30)  # the lane further off
    assert not sr.turn_meets_walker([far], pose, fp, 0.3, sr.Settings())


def test_hold_counts_the_points_as_seen_and_as_moved_by_odometry():
    """komail0's review of #371 (point 13): a bottle 0.03 m before the front as the camera saw it,
    moved by a wrong odometry step to 0.33 m before it. hold on the moved points alone lets the
    forward move through; hold_either, with the points as seen too, holds it."""
    seen = np.array([[FP.front_m + 0.03, 0.0]])
    moved = np.array([[FP.front_m + 0.33, 0.0]])
    assert sr.hold(moved, FP, 0.3, 0.0)[0] == 0.3
    assert sr.hold_either([moved, seen], FP, 0.3, 0.0)[:2] == (0.0, 0.0)
    assert sr.hold_either([moved, np.zeros((0, 2))], FP, 0.3, 0.0)[0] == 0.3
    assert sr.hold_either([], FP, 0.3, 0.0)[0] == 0.3
