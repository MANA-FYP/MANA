"""Tests for low things on the floor in a 3D camera frame (mana_perception.floor_hazard).
Pure numpy.

The frames are rendered by mana_perception.synthetic with the simulated chair's depth camera
(320 x 240, 1.2 rad across, 0.945 m up, tilted 0.6 rad down). Each scene that must stay clear is
read clean and with stereo depth noise as test_structure.py adds it (0.5 % of the depth at 1 m,
growing with the square of the depth, a tenth of the pixels with no reading): more than the
0.0035 per square metre the module assumes, so the noise it measures in the frame must hold it.
"""

import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import depth as dp  # noqa: E402
from mana_perception import floor_hazard as fh  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

CAM = dp.Camera.from_fov(320, 240, 1.2, 0.945, 0.6)
S = fh.Settings(device_width_m=0.8)
W = 3.0


def render(boxes):
    return syn.render_boxes(boxes, CAM, rows=240, cols=320)


def stereo_noise(image, rng, at_1m=0.005, missing=0.1):
    seen = np.where(np.isfinite(image), image, 0.0)
    out = image * (1.0 + rng.normal(0.0, 1.0, image.shape) * at_1m * seen)
    out[rng.random(image.shape) < missing] = np.nan
    return out


FOUND = {  # name: (boxes, near side ahead, side: +1 left, -1 right, 0 across the path)
    "cable 2 cm across the path at 0.9 m": ([(0.9, 0.92, -W, W, 0.0, 0.02)], 0.9, 0),
    "cable 2 cm along the path, left": ([(0.8, 2.4, 0.15, 0.17, 0.0, 0.02)], 0.8, 1),
    "bottle lying across, right": ([(1.5, 1.57, -0.3, -0.05, 0.0, 0.07)], 1.5, -1),
    "paper ball 4 cm": ([(1.2, 1.24, -0.02, 0.02, 0.0, 0.04)], 1.2, 0),
    "can 6.6 cm along, left": ([(1.8, 1.92, 0.1, 0.166, 0.0, 0.066)], 1.8, 1),
}


@pytest.mark.parametrize("name", FOUND)
def test_low_things_above_the_noise_are_found_where_they_are(name):
    boxes, near, side = FOUND[name]
    h = fh.find(render(boxes), CAM, S)
    assert h is not None, name
    assert near - 0.05 <= h.distance_m <= near + 0.06, (name, h)
    if side:
        assert math.copysign(1, h.bearing_rad) == side, (name, h)
    else:
        assert abs(h.bearing_rad) < 0.1, (name, h)


def test_the_height_found_grows_with_distance_as_the_noise_does():
    """A 2 cm cable stands above the noise threshold (3 sigma of 0.0035 per square metre of
    range) out to about 1 m ahead of this camera, not at 2 m: there 3 sigma is about 5 cm."""
    assert fh.find(render([(1.0, 1.02, -W, W, 0.0, 0.02)]), CAM, S) is not None
    assert fh.find(render([(2.0, 2.02, -W, W, 0.0, 0.02)]), CAM, S) is None
    assert fh.find(render([(2.0, 2.05, -W, W, 0.0, 0.05)]), CAM, S) is None
    assert fh.find(render([(2.0, 2.07, -W, W, 0.0, 0.07)]), CAM, S) is not None


def test_a_cable_thinner_than_the_noise_is_not_found_but_a_clean_sensor_would_see_it():
    cable = render([(0.9, 0.91, -W, W, 0.0, 0.01)])
    assert fh.find(cable, CAM, S) is None
    clean = replace(S, noise_per_m2=0.0)
    assert fh.find(cable, CAM, clean) is not None


CLEAR = {
    "flat floor": syn.flat,
    "ramp 1:12": syn.ramp(1.0, 1 / 12),
    "ramp 1:6": syn.ramp(0.9, 1 / 6),
    "curb 12 cm": syn.step(1.2, 0.12),
    "lip 3 cm": syn.step(1.0, 0.03),
    "step down": syn.step(1.0, -0.15),
    "stairs up": syn.stairs(1.2, 0.17),
    "stairs down": syn.stairs(1.2, -0.17),
}


@pytest.mark.parametrize("name", CLEAR)
def test_floors_ramps_and_steps_are_never_something_on_the_floor(name):
    clean = syn.render(CLEAR[name], CAM, rows=240, cols=320)
    rng = np.random.default_rng(5)
    for image in [clean] + [stereo_noise(clean, rng) for _ in range(10)]:
        assert fh.find(image, CAM, S) is None, name
        # as in Gazebo, no sensor noise floor: the noise measured in the frame holds it
        assert fh.find(image, CAM, replace(S, noise_per_m2=0.0)) is None, name


BESIDE = {
    "wall beside the path": [(0.5, 3.0, 0.6, 0.8, 0.0, 2.5)],
    "wall across the path": [(1.5, 1.6, -W, W, 0.0, 2.5)],
    "cable beside the path": [(0.9, 0.92, 0.7, 2.0, 0.0, 0.03)],
    "person's feet": [(1.3, 1.6, -0.2, 0.2, 0.0, 1.7)],
}


@pytest.mark.parametrize("name", BESIDE)
def test_tall_things_and_things_beside_the_path_are_left_to_structure(name):
    """What stands taller than max_height_m is structure.py's obstacle, with its own label."""
    rng = np.random.default_rng(9)
    clean = render(BESIDE[name])
    for image in [clean] + [stereo_noise(clean, rng) for _ in range(5)]:
        assert fh.find(image, CAM, S) is None, name
        assert fh.find(image, CAM, replace(S, noise_per_m2=0.0)) is None, name


def test_a_found_cable_survives_stereo_noise_near():
    rng = np.random.default_rng(11)
    clean = render([(0.9, 1.0, -0.3, 0.3, 0.0, 0.06)])  # a low box, 6 cm, close
    found = [fh.find(stereo_noise(clean, rng), CAM, S) for _ in range(10)]
    assert sum(h is not None for h in found) >= 8


def test_the_device_body_is_not_read():
    body = replace(S, body_m=1.0)
    assert fh.find(render([(0.8, 0.82, -W, W, 0.0, 0.03)]), CAM, body) is None


H = fh.Hazard(1.2, 0.1, 0.02)


def test_a_hazard_is_reported_after_three_of_five_frames():
    p = fh.Persist()
    assert p.see(H) is None
    assert p.see(None) is None
    assert p.see(replace(H, distance_m=1.1)) is None
    assert p.see(replace(H, distance_m=1.0)) is not None
    assert p.see(None) is None  # nothing in this frame: nothing to report


def test_one_noisy_frame_or_hazards_that_jump_about_are_not_reported():
    p = fh.Persist()
    for h in (
        H,
        None,
        None,
        None,
        None,
        replace(H, distance_m=2.0),
        H,
        replace(H, bearing_rad=-0.5),
    ):
        assert p.see(h) is None


GAZEBO = np.load(ROOT / "tests" / "fixtures" / "gazebo_depth.npz")


def test_no_gazebo_frame_of_stairs_curbs_drops_or_climbing_is_something_on_the_floor():
    """The saved Gazebo frames (test_gazebo_depth_frames.py): stairs, a curb and a drop at 1 to
    2.5 m, flat ground, and the chair climbing the stairs pitched 6 to 39 degrees nose up."""
    fx, fy, cx, cy = GAZEBO["k"]
    cam = dp.Camera(fx, fy, cx, cy, 0.945, 0.6)
    i = 0
    while f"f{i}_name" in GAZEBO:
        mm = GAZEBO[f"f{i}_depth_mm"]
        _gap, pitch = GAZEBO[f"f{i}_meta"]
        image = np.where(mm > 0, mm / 1000.0, np.nan)
        for st in (S, replace(S, noise_per_m2=0.0)):
            assert fh.find(image, cam, st, float(pitch)) is None, str(GAZEBO[f"f{i}_name"])
        i += 1
    assert i >= 20


def test_with_a_noise_free_camera_cables_are_found_but_a_floor_lip_the_code_allows_is_not():
    """Gazebo's depth camera has no noise: world.launch.py sets floor_noise_per_m2 to 0, so only
    min_height_m (7 mm, above the 6.4 mm level change ADA 303.2 allows) and the noise measured in
    the frame are left."""
    clean = replace(S, noise_per_m2=0.0)
    for at in (0.9, 1.5, 2.0):
        assert fh.find(render([(at, at + 0.02, -W, W, 0.0, 0.02)]), CAM, clean) is not None, at
        assert fh.find(render([(at, at + 0.03, -W, W, 0.0, 0.006)]), CAM, clean) is None, at
    for at in (0.9, 1.5):
        assert fh.find(render([(at, at + 0.01, -W, W, 0.0, 0.01)]), CAM, clean) is not None, at


def test_the_simulated_chair_tells_the_depth_node_its_camera_has_no_noise():
    launch = (ROOT / "src" / "mana_sim" / "launch" / "world.launch.py").read_text()
    assert re.search(r'"floor_noise_per_m2":\s*0\.0\b', launch)


def test_hits_out_to_the_side_corridors_and_a_cable_across_the_path():
    """hits() looks out past the device's corridor when asked (the side corridors of
    structure.lanes); nearest() keeps to the corridor. spans(): a cable across the whole corridor,
    not a bottle in it, nor two things at its two edges."""
    clean = replace(S, noise_per_m2=0.0)
    side = render([(1.2, 1.27, 0.7, 0.95, 0.0, 0.07)])  # a bottle in the left corridor only
    a, y, _ = fh.hits(side, CAM, clean)
    assert a.size == 0  # the default: only the device's own corridor
    a, y, b = fh.hits(side, CAM, clean, across_m=1.35)
    assert a.size and y.min() > 0.6 and fh.nearest(a, y, b, clean) is None
    assert fh.nearest(a, y, b, clean, across_m=1.35).distance_m == pytest.approx(1.2, abs=0.06)
    cable = render([(1.2, 1.22, -W, W, 0.0, 0.02)])
    a, y, b = fh.hits(cable, CAM, clean, across_m=1.35)
    assert fh.spans(y, clean)
    bottle = render([(1.2, 1.27, -0.12, 0.12, 0.0, 0.07)])
    assert not fh.spans(fh.hits(bottle, CAM, clean, across_m=1.35)[1], clean)
    edges = render([(1.2, 1.27, -0.45, -0.3, 0.0, 0.07), (1.2, 1.27, 0.3, 0.45, 0.0, 0.07)])
    assert not fh.spans(fh.hits(edges, CAM, clean, across_m=1.35)[1], clean)
    # find() is nearest() of the corridor's hits, as before
    h = fh.find(bottle, CAM, clean)
    assert h == fh.nearest(*fh.hits(bottle, CAM, clean), clean)


def test_the_across_label_is_the_one_the_core_says():
    sys.path.insert(0, str(ROOT / "src" / "mana_core"))
    from mana_core import steer

    assert fh.ACROSS == steer.ACROSS


def test_the_hits_as_a_cloud_in_the_frame_the_camera_sits_on():
    """cloud(): a cable 1.2 m ahead of a camera 0.945 m up, mounted 0.35 m ahead of and 0.6 m above
    base_link (the simulated chair): x 1.55 to 1.57 m, up to 2 cm above the floor 0.345 m below
    base_link, across the path."""
    clean = replace(S, noise_per_m2=0.0)
    a, y, b = fh.hits(render([(1.2, 1.22, -W, W, 0.0, 0.02)]), CAM, clean)
    xyz = fh.cloud(a, y, b, CAM.height_m, 0.35, 0.6)
    assert xyz.dtype == np.float32 and xyz.shape == (a.size, 3) and a.size
    assert 1.54 < xyz[:, 0].min() and xyz[:, 0].max() < 1.58
    assert xyz[:, 1].min() < -0.3 and xyz[:, 1].max() > 0.3
    floor = 0.6 - 0.945  # its points are on the cable, from the floor up to its top
    assert floor < xyz[:, 2].min() and xyz[:, 2].max() < floor + 0.021


def test_the_simulated_chair_gives_nav2_the_low_things_on_the_floor():
    """world.launch.py has the depth node publish floor_cloud in base_link, and config/nav2.yaml
    marks it in both costmaps, in a layer of its own that the lidar's rays cannot clear."""
    import yaml

    launch = (ROOT / "src" / "mana_sim" / "launch" / "world.launch.py").read_text()
    assert re.search(r'"cloud_frame":\s*BASE\b', launch)
    nav2 = yaml.safe_load((ROOT / "src" / "mana_sim" / "config" / "nav2.yaml").read_text())
    for name in ("local_costmap", "global_costmap"):
        p = nav2[name][name]["ros__parameters"]
        assert p["plugins"].index("floor_layer") < p["plugins"].index("inflation_layer")
        layer = p["floor_layer"]
        assert layer["plugin"] == "nav2_costmap_2d::ObstacleLayer"
        src = layer[layer["observation_sources"]]
        assert src["topic"] == "/floor_cloud" and src["data_type"] == "PointCloud2"
        assert src["marking"] and not src["clearing"]
        assert src["min_obstacle_height"] < -0.4  # its points lie below base_link
        assert "floor" not in p["obstacle_layer"]["observation_sources"]


def test_no_way_round_is_said_only_when_every_way_round_was_seen_blocked():
    """The game's c1_r2: the SAHARA chair (camera 0.55 m up, 0.45 rad down, 1.2 rad wide, at the
    chair's front; 0.75 m wide, 0.25 m pass margin) stands 1.1 m from a 1.6 m cable on open paving.
    The cable spans the corridor and no move is found, as on 2eb6b3e, which said "no way round";
    but the moves past its ends go into floor the standing camera does not see, so it is only
    "something on the floor". The same cable from wall to wall of a 2.2 m corridor is across."""
    from mana_perception import structure

    cam = dp.Camera.from_fov(320, 240, 1.2, 0.55, 0.45)
    st = structure.Settings(device_width_m=0.75, pass_margin_m=0.25)
    fl = replace(fh.Settings(device_width_m=0.75), noise_per_m2=0.0)
    side_m = structure.side_reach_m(st)

    def see(boxes):
        image = syn.render_boxes(boxes, cam, rows=240, cols=320)
        a, y, b = fh.hits(image, cam, fl, across_m=side_m)
        low = fh.nearest(a, y, b, fl)
        w = structure.lanes(image, cam, st, low=(a, y))
        return fh.spans(y[a <= low.distance_m + 0.3], fl), w

    spanning, w = see([(1.1, 1.13, -0.8, 0.8, 0.0, 0.02)])
    assert spanning and not (w.left_shift_m or w.right_shift_m)  # 2eb6b3e's ACROSS
    assert w.round_unseen and fh.label(spanning, w) == fh.LABEL
    walls = [(0.3, 4.0, 1.1, 1.3, 0.0, 1.5), (0.3, 4.0, -1.3, -1.1, 0.0, 1.5)]
    spanning, w = see([(1.1, 1.13, -1.1, 1.1, 0.0, 0.02), *walls])
    assert spanning and not w.round_unseen and fh.label(spanning, w) == fh.ACROSS


def on_ramp(slope, thing_m=0.0, at=1.4, start=0.0):
    """A floor rising at `slope` from `start` ahead of the camera (from under the chair when 0),
    with a thing thing_m deep lying across the path from `at`, 2 cm along it."""

    def ground(x):
        rise = np.where(x < start, 0.0, (x - start) * slope)
        return rise + np.where((x >= at) & (x < at + 0.02), thing_m, 0.0)

    return ground


@pytest.mark.parametrize("thing_m", [0.05, 0.07])
def test_a_low_thing_on_a_ramp_the_chair_is_on_is_found(thing_m):
    """With the chair on a 1:12 ramp the floor 1.4 m ahead is 11.7 cm above the floor under the
    camera; a 5 or 7 cm thing there is low on its floor, not tall."""
    pitch = -math.atan(1 / 12)  # nose up, REP 103
    image = syn.render(on_ramp(1 / 12, thing_m), dp.tilted(CAM, pitch), rows=240, cols=320)
    for st in (S, replace(S, noise_per_m2=0.0)):
        h = fh.find(image, CAM, st, chair_pitch_rad=pitch)
        assert h is not None, st
        assert h.distance_m == pytest.approx(1.4, abs=0.05)


@pytest.mark.parametrize("slope", [1 / 12, -1 / 12, 1 / 6])
def test_a_ramp_the_chair_is_on_is_not_something_on_the_floor(slope):
    pitch = -math.atan(slope)
    clean = syn.render(on_ramp(slope), dp.tilted(CAM, pitch), rows=240, cols=320)
    rng = np.random.default_rng(3)
    for image in [clean] + [stereo_noise(clean, rng) for _ in range(5)]:
        for st in (S, replace(S, noise_per_m2=0.0)):
            assert fh.find(image, CAM, st, chair_pitch_rad=pitch) is None, (slope, st)


@pytest.mark.parametrize("start", [0.0, 0.6])
@pytest.mark.parametrize("cable_m", [0.015, 0.02])
def test_a_thin_cable_on_a_ramp_is_found_at_its_height_by_a_noise_free_camera(start, cable_m):
    """Gazebo's depth has no noise. On level floor a 1.5 or 2 cm cable 1.4 m ahead is found; on a
    1:12 ramp, under the chair or starting 0.6 m ahead, it must be too, near its own height."""
    pitch = -math.atan(1 / 12) if start == 0.0 else 0.0
    cam = dp.tilted(CAM, pitch) if pitch else CAM
    image = syn.render(on_ramp(1 / 12, cable_m, start=start), cam, rows=240, cols=320)
    h = fh.find(image, CAM, replace(S, noise_per_m2=0.0), chair_pitch_rad=pitch)
    assert h is not None
    assert h.distance_m == pytest.approx(1.4, abs=0.05)
    assert h.height_m == pytest.approx(cable_m, abs=0.004)


@pytest.mark.parametrize("at", [0.6, 0.8, 1.2])
def test_stairs_down_near_are_not_taken_for_a_ramp(at):
    clean = syn.render(syn.stairs(at, -0.17), CAM, rows=240, cols=320)
    for st in (S, replace(S, noise_per_m2=0.0)):
        assert fh.find(clean, CAM, st) is None, st


CABLE = (0.9, 0.92, -W, W, 0.0, 0.02)
ONCE = (2.0, 2.1, 0.3, 0.45, 0.0, 0.07)  # 7 cm at 2 m, left: in one frame only


def test_a_thing_seen_in_one_frame_only_is_not_in_the_held_hits():
    """Review of #369: the cloud for the costmap was every hit of the frame once the nearest had
    been seen in 3 of 5, so a thing seen once went into a costmap that never clears it."""
    keep = fh.PersistHits()
    for k, boxes in enumerate(([CABLE], [CABLE], [CABLE, ONCE])):
        a, y, b = fh.hits(render(boxes), CAM, S, across_m=1.2)
        if k == 2:
            assert ((a > 1.9) & (y > 0.2)).sum() > 0  # the frame has it
        ha, hy, hb = keep.see(a, y, b)
    assert ha.size and np.all(np.abs(ha - 0.9) < 0.1)  # the cable, held
    assert not ((ha > 1.9) & (hy > 0.2)).any()


def test_held_hits_follow_a_thing_the_chair_drives_towards_and_bridge_a_missed_frame():
    """At 1 m/s and 10 frames a second a thing comes 0.1 m nearer each frame; a frame with nothing
    (noise, a missing reading) does not reset it: 3 of the last 5."""
    keep = fh.PersistHits()
    out = []
    for k in range(5):
        near = 1.1 - 0.1 * k
        boxes = [] if k == 1 else [(near, near + 0.02, -W, W, 0.0, 0.03)]
        image = render(boxes) if boxes else syn.render(syn.flat, CAM, rows=240, cols=320)
        out.append(keep.see(*fh.hits(image, CAM, S))[0].size)
    assert out[:3] == [0, 0, 0] and out[3] > 0 and out[4] > 0


def test_held_hits_keep_a_cable_the_chair_closes_on_fast():
    """0.2 m nearer each frame (2 m/s at 10 Hz, or 1 m/s with frames read at 5 Hz): Persist holds
    the nearest from the third frame, and the cable's own points are held with it."""
    keep, nearest = fh.PersistHits(), fh.Persist()
    for k in range(3):
        near = 1.4 - 0.2 * k
        a, y, b = fh.hits(render([(near, near + 0.02, -W, W, 0.0, 0.03)]), CAM, S)
        held = nearest.see(fh.nearest(a, y, b, S))
        ha = keep.see(a, y, b)[0]
    assert held is not None and ha.size
