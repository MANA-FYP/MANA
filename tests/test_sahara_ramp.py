"""The campus5 entrance ramp (mana_sim.campus_world.entrance: 0.30 m over 3.6 m, 1:12, from the
plaza up to the platform) as SAHARA's front 3D camera reads it (config/sahara_mounts.yaml
depth_link: 1.20 m up, 0.6 rad down, 320x240, 1.2 rad wide). The game's "go to lobby" from the
plaza held "Step ahead, stopping" again and again at the ramp's foot (x 29.9, y 4.5): the ramp is
a ramp, from wherever the chair is on it, never a step."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception.synthetic import render  # noqa: E402

from mana_perception import depth as dp  # noqa: E402

CAM = dp.Camera.from_fov(320, 240, 1.2, 1.20, 0.6)
RISE, RUN = 0.30, 3.6
SLOPE = RISE / RUN
STEPS = (dp.CURB, dp.STAIRS_UP, dp.STAIRS_DOWN, dp.DROP)


def read(ground, pitch=0.0):
    cam = dp.tilted(CAM, pitch) if pitch else CAM
    image = render(ground, cam=cam, rows=240, cols=320)
    return dp.read_ground(image, CAM, chair_pitch_rad=pitch)


@pytest.mark.parametrize("start", [2.0, 1.5, 1.0, 0.6, 0.3, 0.0, -0.15])
def test_from_the_plaza_the_ramp_ahead_is_no_step(start):
    """The chair level on the plaza, the ramp's foot start m ahead of the camera (negative:
    behind it, the camera already over the ramp), its top RUN m on."""
    r = read(lambda a: np.clip((a - start) * SLOPE, 0.0, RISE))
    assert r.ground not in STEPS, r


@pytest.mark.parametrize("top", [3.0, 2.0, 1.0, 0.5, 0.2])
def test_on_the_ramp_its_top_ahead_is_no_step(top):
    """The chair on the ramp (nose up), the level platform from top m ahead of the camera."""
    pitch = -math.atan(SLOPE)
    t = math.tan(pitch)
    r = read(lambda a: -np.minimum(a, top) * t, pitch)
    assert r.ground not in STEPS, r
