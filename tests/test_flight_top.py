"""The top of the campus's 12-riser flight, as the chair's 3D camera reads it (Gazebo, #262).

Level at the top, the chair drives to the edge on tracks after the yes. Its camera is 0.35 m ahead
of its centre, so it is over the flight before the chair tips: the steps nearest are hidden, the
nearest ground in view is four risers down, and the first riser seen is over a metre away. The
reader gave a drop of 0.68 m there, no second sensor called it stairs, and the drop stop held for
good.

The frames are rendered with the simulation's camera (mana_sim.frames.depth_mount, 320 x 240,
1.2 rad across) and the campus's own flight (mana_sim.campus: 12 risers, treads of 0.33 m). `top`
is how far ahead of the camera the top edge is: negative once the camera is over the flight.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for package in ("mana_perception", "mana_core", "mana_sim"):
    sys.path.insert(0, str(ROOT / "src" / package))

from mana_core.decision import (  # noqa: E402
    ASK_DOWN,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    Mode,
    MotionReport,
    Source,
)
from mana_sim.frames import depth_mount  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402
from mana_sim import campus  # noqa: E402

SIM = dp.Camera.from_fov(320, 240, 1.2, *depth_mount())
RISER = campus.Variation().riser_m
TREAD, RISERS = campus.TREAD, campus.UPPER_RISERS


def flight(top, riser=RISER):
    """The campus's flight going down, its top edge `top` ahead of the camera."""
    return syn.stairs(top, -riser, TREAD, RISERS)


def frame(ground):
    return syn.render(ground, cam=SIM, rows=240, cols=320)


def read(ground, pitch=0.0):
    return dp.read_ground(frame(ground), SIM, chair_pitch_rad=pitch)


# ---- the flight seen from its top edge


@pytest.mark.parametrize(
    "top", [-0.45, -0.4, -0.3, -0.25, -0.2, -0.1, 0.0, 0.03, 0.3, 0.6, 1.0, 1.5]
)
def test_the_camera_over_the_top_of_the_flight_reads_stairs_down(top):
    """From 1.5 m before the edge to 0.45 m over it (the chair's centre is 0.35 m behind the
    camera, and it tips a little past that). Over the edge by 0.2 to 0.45 m it read a drop of
    0.68 m, and 0.03 m before it one of 0.51 m."""
    r = read(flight(top))
    assert r.ground == dp.STAIRS_DOWN, r
    if top > 0.5:  # the edge in view
        assert r.distance_m == pytest.approx(top, abs=0.15)
    else:  # in the blind zone
        assert r.distance_m == 0.0


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("top", [-0.4, -0.3, -0.2])
def test_with_depth_noise_and_missing_pixels_the_top_of_the_flight_is_still_stairs(top, seed):
    image = syn.noisy(frame(flight(top)), np.random.default_rng(seed))
    assert dp.read_ground(image, SIM).ground == dp.STAIRS_DOWN


@pytest.mark.parametrize("riser", [0.12, 0.15, 0.2])
def test_a_flight_of_other_risers_is_read_the_same(riser):
    """The campus draws its risers between 0.10 and 0.20 m (Variation.from_seed)."""
    r = read(flight(-0.3, riser))
    assert r.ground == dp.STAIRS_DOWN
    assert r.step_height_m == pytest.approx(riser, abs=0.03)


def test_farther_over_the_flight_than_a_level_chair_can_be_it_is_a_drop_again():
    """The chair's centre is 0.35 m behind the camera: 0.7 m over the top it is no longer level
    on the floor, and nothing says the steps seen are the top of this flight."""
    assert read(flight(-0.7)).ground == dp.DROP


def test_a_pitched_chair_is_read_as_before():
    """Nose down on the flight the reading is the one the core already handles."""
    slope = math.atan(RISER / TREAD)
    image = syn.render(flight(0.0), cam=dp.tilted(SIM, slope), rows=240, cols=320)
    assert dp.read_ground(image, SIM, chair_pitch_rad=slope).ground == dp.STAIRS_DOWN


# ---- what still reads as a drop, curb or ramp


@pytest.mark.parametrize("at", [-0.3, 0.0, 0.3, 1.0, 2.0])
@pytest.mark.parametrize("height", [0.5, 0.75, 1.0])
def test_a_real_drop_or_a_platform_edge_is_still_a_drop(at, height):
    """One edge, level floor below: no regular risers, so nothing to vouch for it."""
    assert read(syn.step(at, -height)).ground == dp.DROP


@pytest.mark.parametrize("height", [0.5, 0.75, 1.0])
def test_a_ledge_over_a_flight_is_not_the_top_of_that_flight(height):
    """A drop, then the flight below it: the risers seen are regular, but the drop is not whole
    risers of a top edge within the camera's reach, so it stays a drop."""
    flight_below = syn.stairs(0.33, -RISER, TREAD, 10)
    ledge = lambda x: np.where(x >= -0.3, -height + flight_below(x + 0.3), 0.0)  # noqa: E731
    assert read(ledge).ground == dp.DROP


@pytest.mark.parametrize("top", [-0.3, 0.3, 1.0])
def test_a_curb_down_and_a_ramp_are_unchanged(top):
    assert read(syn.step(top, -0.12)).ground == dp.CURB
    assert read(syn.ramp(top, -0.08)).ground == dp.RAMP


# ---- the core goes down after the yes


CLS, DEPTH = Source.CLASSIFIER, Source.DEPTH_CAMERA
DT, SPEED_MPS = 0.1, 0.35  # the chair's pace down to the edge and on tracks (Gazebo)


def test_after_the_yes_the_chair_goes_on_over_the_edge_of_the_flight():
    """The Gazebo run, end to end without Gazebo: the camera 1.6 m from the edge, a yes at the
    question, then on at 0.35 m/s until the camera is 0.45 m over the top, the 3D camera read from
    each frame and the classifier seeing the stairs. Before, a drop read at the edge stopped it."""
    c = DecisionCore()
    top, now, said_yes, reasons = 1.6, 100.0, False, []
    while top > -0.45:
        image = frame(flight(top))
        r = dp.read_ground(image, SIM)
        c.on_ground(GroundReport(now, 0.9, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(now, 0.9, DEPTH, r.ground, r.distance_m, r.step_height_m))
        c.on_motion(MotionReport(now, 0.9, pitch_rad=0.0))
        d = c.tick(now)
        reasons.append((round(top, 2), d.reason))
        if d.reason == ASK_DOWN and not said_yes:
            c.on_command(Command.YES, 0.9)
            said_yes = True
        elif said_yes:
            assert not d.stop, reasons[-3:]
            assert d.mode == Mode.TRACKS
            top -= SPEED_MPS * DT
        elif not d.stop:
            top -= SPEED_MPS * DT
        now += DT
    assert said_yes
