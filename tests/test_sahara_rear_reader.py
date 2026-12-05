"""SAHARA's rear 3D camera on a level landing in Stair mode (b14n t17, campus flight A, 5 Dec:
"Step behind, stopping" at pitch -0.80 with nothing there). Offline replay: the camera from
config/sahara_mounts.yaml (rear_depth_link: 0.45 m behind, 1.55 m up, 0.6 rad down, looking back,
320x240, 1.2 rad wide), the chassis leaning back 0.80 rad, its origin 0.206 m below the ground
(sahara_view.posture): the camera 0.55 m up and 1.4 rad down; a level landing, a wall 3 m off.

With the height the gate sets for the posture and the chassis' pitch from the SAHARA node's
rear/motion, the reader says nothing of a step (UNKNOWN: it looks almost straight down). Without
the pitch it reads a curb at 0 m: the step b14n saw. And sahara_node drops the rear 3D camera's
reports in Stair mode (sahara.rear_depth_reads), so neither reaches the core when the arms are
read: a report there means the SAHARA node did not have the arm's angle."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

from mana_perception.synthetic import render  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_sim import sahara, sahara_view  # noqa: E402

LEAN = 0.80
STEPS = (dp.CURB, dp.STAIRS_UP, dp.STAIRS_DOWN, dp.DROP)


def landing():
    h = float(sahara_view.posture(np.array([[-0.45, 0.0, 1.55]]), -LEAN, -0.206)[0, 2])
    seen = dp.Camera.from_fov(320, 240, 1.2, h, 0.6 + LEAN)
    image = render(lambda a: np.where(a > 3.0, 2.0, 0.0), cam=seen, rows=240, cols=320)
    return image, h


def test_with_the_posture_s_height_and_pitch_the_landing_is_no_step():
    image, h = landing()
    r = dp.read_ground(image, dp.Camera.from_fov(320, 240, 1.2, h, 0.6), chair_pitch_rad=LEAN)
    assert r.ground not in STEPS, r


def test_without_the_pitch_it_reads_a_step_so_the_node_drops_it_in_stair_mode():
    image, h = landing()
    r = dp.read_ground(image, dp.Camera.from_fov(320, 240, 1.2, h, 0.6), chair_pitch_rad=0.0)
    assert r.ground in STEPS  # what b14n's core was given
    assert not sahara.rear_depth_reads(sahara.climb_share(sahara.REAR_ARM_STAIR_RAD))
