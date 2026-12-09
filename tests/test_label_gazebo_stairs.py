"""tools/label_gazebo_stairs.py: stair masks for Gazebo stairwell frames from the true depth."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))

from mana_sim import campus_world as cw  # noqa: E402
from tools import label_gazebo_stairs as lg  # noqa: E402

FLOOR = cw.level_z(1)
MID_A = (cw.STAIR[0] + cw.STAIR_SPINE[0]) / 2  # across flight A


def test_a_point_on_flight_a_first_tread_is_stairs_and_the_floor_before_it_is_not():
    on = lg.on_steps(
        np.array([MID_A, MID_A, MID_A]),
        np.array([cw.LANDING_Y - 0.14, cw.LANDING_Y + 0.5, cw.LANDING_Y - 0.14]),
        np.array([FLOOR + cw.RISE, FLOOR, FLOOR + 1.0]),
    )
    assert on.tolist() == [True, False, False]  # tread; landing floor; air over the tread


def test_the_walls_beside_a_flight_are_not_stairs():
    x = np.array([cw.STAIR[0] + 0.01, cw.STAIR_SPINE[0] - 0.01])
    y = np.full(2, cw.LANDING_Y - 0.14)
    assert not lg.on_steps(x, y, np.full(2, FLOOR + cw.RISE)).any()


def test_the_centre_pixel_lands_along_the_camera_axis():
    depth = np.full((5, 5), 2.0, np.float32)
    px, py, pz = lg.points(depth, 1.0, 2.0, 0.45, 0.0, 1.25, 0.3)
    assert math.isclose(px[2, 2], 1.0 + 2.0 * math.cos(0.3) + lg.MOUNT_X, abs_tol=1e-5)
    assert math.isclose(py[2, 2], 2.0, abs_tol=1e-5)
    assert math.isclose(pz[2, 2], 0.45 + 1.25 - 2.0 * math.sin(0.3), abs_tol=1e-5)


def frame(tmp_path: Path, z: float, name="tf_a") -> Path:
    """A probe frame at flight A's foot looking south down its axis (yaw -pi/2) at a constant 2 m
    depth: the centre row meets the flight's treads only if the camera is placed at the right
    height above the frame's own z."""
    d = tmp_path / "frames"
    d.mkdir(exist_ok=True)
    meta = {"name": name, "x": MID_A, "y": cw.LANDING_Y + 0.8, "z": z, "yaw": -math.pi / 2}
    np.savez(
        d / f"{name}.npz",
        cam_rgb=np.zeros((48, 64, 3), np.uint8),
        cam_depth=np.full((48, 64), 2.0, np.float16),
        meta=json.dumps(meta),
    )
    return d


def test_a_frame_is_written_as_sanpo_with_its_stairs_in_red_15(tmp_path):
    d = frame(tmp_path, FLOOR)
    out = tmp_path / "root"
    assert lg.label(d, out, 1.25, 0.3, ()) == 1
    sm = out / "train" / "gazebo_frames" / "front" / "segmentation_masks"
    m = np.array(Image.open(sm / "tf_a.png"))
    assert set(np.unique(m[..., 0])) <= {0, lg.STAIR_ID}
    assert (out / "train" / "gazebo_frames" / "front" / "video_frames" / "tf_a.png").exists()


def test_skipped_names_are_left_out(tmp_path):
    d = frame(tmp_path, FLOOR, "sw_kerb_1")
    assert lg.label(d, tmp_path / "root", 1.25, 0.3, ("sw_kerb",)) == 0
