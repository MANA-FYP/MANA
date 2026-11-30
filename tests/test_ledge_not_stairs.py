"""A ledge seen before a flight down is a drop, not stairs down.

A visible ledge of 0.34 to 1.0 m followed by regular stairs read STAIRS_DOWN: the reader took
two steps the same way within a metre of the first as a flight, whatever the first one's height.
The chair then asked "Stairs down ahead", and after a yes it would drive over the ledge on tracks.
A flight going down is stairs only if its first step down, the one nearest the chair, is itself a
riser; a taller first step is a drop whatever comes after it.

Frames are rendered with the simulation's camera (mana_sim.frames.depth_mount, 320 x 240,
1.2 rad across), the chair level, 0.5 to 2 m before the ledge.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for package in ("mana_perception", "mana_sim"):
    sys.path.insert(0, str(ROOT / "src" / package))

from mana_sim.frames import depth_mount  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

SIM = dp.Camera.from_fov(320, 240, 1.2, *depth_mount())
RISER, TREAD = 0.17, 0.33


def ledge_then_flight(at, height, risers=8):
    """Level floor, a ledge of `height` at `at`, then the flight: its first riser one tread on."""
    flight = syn.stairs(TREAD, -RISER, TREAD, risers)
    return lambda x: np.where(x >= at, -height + flight(x - at), 0.0)


def read(ground):
    return dp.read_ground(syn.render(ground, cam=SIM, rows=240, cols=320), SIM)


@pytest.mark.parametrize("at", [0.6, 0.75, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("height", [0.34, 0.5, 0.75, 1.0])
def test_a_ledge_before_a_flight_down_is_a_drop(at, height):
    """The ledge in view. Closer than the camera sees (0.51 m) a drop of two or three risers and
    a landing one tread long is, in the depth image, the top of a flight with its first steps
    hidden: only a whole-riser drop does that, and the other sensors stop the chair there."""
    assert read(ledge_then_flight(at, height)).ground == dp.DROP


@pytest.mark.parametrize("at", [0.5, 1.0, 1.5])
def test_a_flight_down_from_its_top_edge_is_still_stairs_down(at):
    r = read(syn.stairs(at, -RISER, TREAD, 8))
    assert r.ground == dp.STAIRS_DOWN
    assert r.step_height_m == pytest.approx(RISER, abs=0.04)


@pytest.mark.parametrize("at", [0.5, 1.0, 2.0])
def test_a_curb_down_and_a_ramp_and_a_real_drop_are_unchanged(at):
    assert read(syn.step(at, -0.12)).ground == dp.CURB
    assert read(syn.ramp(at, -0.08)).ground == dp.RAMP
    assert read(syn.step(at, -0.75)).ground == dp.DROP


def hidden_risers_then_ledge_then_flight(blind_drop, tread, ledge):
    """Two risers' drop in the camera's blind zone, a tread, a taller step down, then the flight."""
    flight = syn.stairs(0.33 + tread + 0.2, -RISER, TREAD, 6)
    return lambda x: np.where(
        x >= 0.2, -blind_drop - np.where(x >= 0.2 + tread, ledge, 0.0) + flight(x), 0.0
    )


@pytest.mark.parametrize("ledge", [0.34, 0.5, 0.75])
def test_a_whole_number_of_risers_at_the_chair_then_a_ledge_stays_a_drop(ledge):
    """The upgrade for the camera over the top of a flight (the drop at 0 is whole risers) must
    not vouch for it when the first step down it can see is taller than a riser."""
    g = hidden_risers_then_ledge_then_flight(2 * RISER, 0.6, ledge)
    assert read(g).ground == dp.DROP
