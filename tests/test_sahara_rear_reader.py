"""SAHARA's rear 3D camera on a level landing in Stair mode (b14n t17, campus flight A, 5 Dec:
"Step behind, stopping" at pitch -0.80 with nothing there). Offline replay: the camera from
config/sahara_mounts.yaml (rear_depth_link: 0.45 m behind, 1.55 m up, 0.6 rad down, looking back,
320x240, 1.2 rad wide), the chassis leaning back 0.80 rad, its origin 0.206 m below the ground
(sahara_view.posture): the camera 0.55 m up and 1.4 rad down; a level landing, a wall 3 m off.

The rear reader is sahara_depth_node (#401): in Stair mode it reads with Stair mode's height and
tilt (sahara.rear_stair_settings) and the slope the chair is on, and there the landing is no
step, so sahara_node passes its reports on (rear_stair_settings, sahara.rear_depth_reads). Read
with Drive mode's tilt it is a curb at 0 m (the step b14n saw): a plain reader's reports are not
passed on in Stair mode."""

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

from mana_perception.synthetic import render  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_sim import sahara, sahara_view  # noqa: E402

LEAN = 0.80
STEPS = (dp.CURB, dp.STAIRS_UP, dp.STAIRS_DOWN, dp.DROP)
CONFIG = yaml.safe_load((ROOT / "src" / "mana_sim" / "config" / "sahara_mounts.yaml").read_text())
STAIR = sahara.climb_share(sahara.REAR_ARM_STAIR_RAD)


def landing():
    h = float(sahara_view.posture(np.array([[-0.45, 0.0, 1.55]]), -LEAN, -0.206)[0, 2])
    seen = dp.Camera.from_fov(320, 240, 1.2, h, 0.6 + LEAN)
    return render(lambda a: np.where(a > 3.0, 2.0, 0.0), cam=seen, rows=240, cols=320)


def test_with_stair_mode_s_settings_the_landing_is_no_step_and_is_passed_on():
    s = sahara.rear_stair_settings(CONFIG)
    cam = dp.Camera.from_fov(320, 240, 1.2, s["stair_camera_height_m"], s["stair_camera_pitch_rad"])
    r = dp.read_ground(landing(), cam, chair_pitch_rad=0.0)  # the slope: level
    assert r.ground not in STEPS, r
    assert sahara.rear_depth_reads(STAIR, stair_settings=True)


def test_a_plain_reader_is_not_passed_on_in_stair_mode():
    """With the posture's height and no slope, Drive mode's tilt reads the landing as a step: the
    curb at 0 m b14n saw. Without Stair settings of its own the reader is not passed on."""
    h = float(sahara_view.posture(np.array([[-0.45, 0.0, 1.55]]), -LEAN, -0.206)[0, 2])
    r = dp.read_ground(landing(), dp.Camera.from_fov(320, 240, 1.2, h, 0.6), chair_pitch_rad=0.0)
    assert r.ground in STEPS
    assert not sahara.rear_depth_reads(STAIR)
