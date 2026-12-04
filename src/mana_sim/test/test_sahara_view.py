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
