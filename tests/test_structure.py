"""Tests for what blocks the path in a 3D camera frame (mana_perception.structure). Pure numpy.

The frames are rendered by mana_perception.synthetic.render_boxes: a flat floor with boxes on or
above it (walls, door jambs, a person, a bag, a table top, a sign), or by render() for ground that
is the same across the path (ramps, steps, stairs). The camera is the one planned for the chair
(1.0 m up, tilted 0.6 rad down). Each scene is read clean and with depth noise as stereo cameras
have it: about 0.5 % of the depth at 1 m, growing with the square of the depth, and a tenth of the
pixels with no reading.
"""

import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_perception import depth as dp  # noqa: E402
from mana_perception import structure as st  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

W = 3.0  # half the width of a wall across the path
LESS_TILTED = dp.Camera.from_fov(syn.COLS, syn.ROWS, math.radians(87.0), 1.0, 0.3)


def stereo_noise(image, rng, at_1m=0.005, missing=0.1):
    """Depth noise growing with the square of the depth, as a stereo camera's does."""
    seen = np.where(np.isfinite(image), image, 0.0)
    out = image * (1.0 + rng.normal(0.0, 1.0, image.shape) * at_1m * seen)
    out[rng.random(image.shape) < missing] = np.nan
    return out


def frames(boxes, cam=syn.CAMERA, seeds=10):
    clean = syn.render_boxes(boxes, cam)
    rng = np.random.default_rng(7)
    return [clean] + [stereo_noise(clean, rng) for _ in range(seeds)]


BLOCKED = {  # name: (boxes, camera, label, near face ahead)
    "wall": ([(2.5, 2.6, -W, W, 0.0, 2.5)], syn.CAMERA, "wall", 2.5),
    "person": ([(1.8, 2.1, -0.25, 0.25, 0.0, 1.75)], syn.CAMERA, "obstacle", 1.8),
    "box to the right": ([(1.2, 1.5, -0.35, -0.05, 0.0, 0.3)], syn.CAMERA, "obstacle", 1.2),
    "bag 10 cm": ([(1.5, 1.8, 0.0, 0.3, 0.0, 0.1)], syn.CAMERA, "obstacle", 1.5),
    "box 5 cm near": ([(1.0, 1.3, -0.2, 0.2, 0.0, 0.05)], syn.CAMERA, "obstacle", 1.0),
    "door 0.6 m": (
        [(1.5, 1.6, -W, -0.3, 0.0, 2.5), (1.5, 1.6, 0.3, W, 0.0, 2.5)],
        syn.CAMERA,
        "narrow opening",
        1.5,
    ),
    "table top": ([(1.2, 2.0, -0.6, 0.6, 0.72, 0.75)], syn.CAMERA, "overhang", 1.2),
    "sign at 1.2 m": ([(1.5, 1.6, -0.5, 0.5, 1.2, 1.45)], LESS_TILTED, "overhang", 1.5),
    "bag before a step": (
        [(1.3, 1.45, -0.1, 0.2, 0.0, 0.1), (1.5, 9.0, -W, W, 0.0, 0.15)],
        syn.CAMERA,
        "obstacle",
        1.3,
    ),
}


@pytest.mark.parametrize("name", BLOCKED)
def test_what_blocks_the_path_is_found_and_named(name):
    boxes, cam, label, face = BLOCKED[name]
    for image in frames(boxes, cam):
        found = st.find(image, cam)
        assert found is not None, name
        assert found.label == label, (name, found)
        assert face - 0.1 <= found.distance_m <= face + 0.05, (name, found)


def test_a_narrow_opening_gives_its_width():
    boxes = [(1.5, 1.6, -W, -0.3, 0.0, 2.5), (1.5, 1.6, 0.3, W, 0.0, 2.5)]
    for image in frames(boxes):
        assert st.find(image, syn.CAMERA).opening_m == pytest.approx(0.6, abs=0.05)


def test_the_bearing_points_to_the_side_it_is_on():
    found = st.find(syn.render_boxes([(1.2, 1.5, -0.35, -0.05, 0.0, 0.3)]), syn.CAMERA)
    assert found.bearing_rad < 0  # to the right (REP 103)
    found = st.find(syn.render_boxes([(1.2, 1.5, 0.05, 0.35, 0.0, 0.3)]), syn.CAMERA)
    assert found.bearing_rad > 0


CLEAR = {
    "nothing": [],
    "door 0.9 m, wider than the device": [
        (1.5, 1.6, -W, -0.45, 0.0, 2.5),
        (1.5, 1.6, 0.45, W, 0.0, 2.5),
    ],
    "wall beside the path": [(0.5, 3.0, 0.6, 0.8, 0.0, 2.5)],
    "curb 12 cm": [(1.0, 9.0, -W, W, 0.0, 0.12)],
    "stairs up": [(1.2 + 0.28 * k, 9.0, -W, W, 0.0, 0.17 * (k + 1)) for k in range(6)],
}


@pytest.mark.parametrize("name", CLEAR)
def test_steps_and_the_space_beside_the_path_are_not_obstacles(name):
    """A step across the whole path is the ground reader's (depth.py): a curb or stairs."""
    for image in frames(CLEAR[name]):
        assert st.find(image, syn.CAMERA) is None, name


def test_a_ceiling_above_the_headroom_is_not_an_obstacle():
    for image in frames([(0.0, 9.0, -W, W, 2.4, 2.5)], LESS_TILTED):
        assert st.find(image, LESS_TILTED) is None


GROUND = {
    "ramp 1:12": syn.ramp(1.0, 1 / 12),
    "stairs down": syn.stairs(1.2, -0.17),
    "step down": syn.step(1.0, -0.1),
}


@pytest.mark.parametrize("name", GROUND)
def test_ramps_and_steps_down_are_not_obstacles(name):
    clean = syn.render(GROUND[name])
    rng = np.random.default_rng(3)
    for image in [clean] + [stereo_noise(clean, rng) for _ in range(10)]:
        assert st.find(image, syn.CAMERA) is None, name


def test_the_planned_mount_cannot_see_above_its_own_height():
    """A known limit, in docs/coverage.md: tilted 0.6 rad down from 1.0 m, the top of the image
    is level, so a sign at head height is out of view and needs another sensor."""
    sign = syn.render_boxes([(1.5, 1.6, -0.5, 0.5, 1.6, 1.9)])
    assert st.find(sign, syn.CAMERA) is None


def test_the_lowest_object_reported_grows_with_distance():
    assert st.min_height(1.0) == pytest.approx(0.03)
    assert st.min_height(2.0) == pytest.approx(0.04)
    assert st.min_height(3.0) == pytest.approx(0.09)


def test_boxes_render_as_the_floor_where_there_are_none():
    assert np.allclose(syn.render_boxes([]), syn.render(syn.flat), atol=0.01)


def test_frames_with_no_reading_give_nothing():
    assert st.find(np.full((syn.ROWS, syn.COLS), np.nan), syn.CAMERA) is None


def test_gazebo_frames_show_the_route_clear_and_not_the_chair_itself():
    """The frames saved from the Gazebo runs (tests/fixtures/gazebo_depth.npz): curbs, drops,
    stairs, flat ground and climbing the stairs nose up to 39 degrees. None has anything in the
    path, but the chair's own tracks are in view, 0.75 m ahead of the camera along the chair
    (front_tracks_m less depth_camera_m in mana_sim/config/core.yaml); nose up they swing further
    ahead in the level frame."""
    sys.path.insert(0, str(ROOT / "src" / "mana_sim"))
    from mana_sim.frames import depth_mount

    data = np.load(ROOT / "tests" / "fixtures" / "gazebo_depth.npz")
    cam = dp.Camera(*data["k"], *depth_mount())
    settings = st.Settings(body_m=0.75)
    i = 0
    while f"f{i}_name" in data:
        _gap, pitch = data[f"f{i}_meta"]
        mm = data[f"f{i}_depth_mm"]
        image = np.where(mm > 0, mm / 1000.0, np.nan)
        assert st.find(image, cam, settings, float(pitch)) is None, str(data[f"f{i}_name"])
        if abs(pitch) < 0.01:  # level, the tracks are in view: without the mask, an obstacle
            assert st.find(image, cam) is not None
        i += 1


def test_the_simulated_chair_tells_the_depth_node_where_its_tracks_end():
    core = (ROOT / "src" / "mana_sim" / "config" / "core.yaml").read_text()
    launch = (ROOT / "src" / "mana_sim" / "launch" / "world.launch.py").read_text()

    def value(name, text):
        return float(re.search(rf'"?{name}"?:\s*([0-9.]+)', text).group(1))

    tracks = value("front_tracks_m", core) - value("depth_camera_m", core)
    assert value("body_m", launch) == pytest.approx(tracks)


@pytest.mark.parametrize("width", [0.45, 0.5, 0.6])
@pytest.mark.parametrize("height", [0.1, 0.2])
def test_a_low_box_in_the_middle_of_the_path_is_an_obstacle_not_a_step(width, height):
    """A low box narrower than the path raises most of the corridor's cells but leaves its edges
    flat; it was taken for a step across the path, which the core does not stop for on tracks."""
    boxes = [(1.5, 1.8, -width / 2, width / 2, 0.0, height)]
    for body in (0.0, 0.75):
        for image in frames(boxes, seeds=5):
            found = st.find(image, syn.CAMERA, st.Settings(body_m=body))
            assert found is not None and found.label == "obstacle", (width, height, body)


CHAIR = st.Settings(body_m=0.75, device_width_m=0.8)  # as world.launch.py sets the node


@pytest.mark.parametrize("width", [0.82, 0.85])
def test_a_door_too_narrow_for_the_chair_is_a_narrow_opening(width):
    boxes = [(1.5, 1.6, -W, -width / 2, 0.0, 2.5), (1.5, 1.6, width / 2, W, 0.0, 2.5)]
    for image in frames(boxes, seeds=3):
        found = st.find(image, syn.CAMERA, CHAIR)
        assert found is not None and found.label == "narrow opening", (width, found)


def test_a_door_wide_enough_for_the_chair_is_clear():
    boxes = [(1.5, 1.6, -W, -0.5, 0.0, 2.5), (1.5, 1.6, 0.5, W, 0.0, 2.5)]
    for image in frames(boxes, seeds=3):
        assert st.find(image, syn.CAMERA, CHAIR) is None


def test_the_simulated_chair_tells_the_depth_node_its_width():
    launch = (ROOT / "src" / "mana_sim" / "launch" / "world.launch.py").read_text()
    assert re.search(r'"device_width_m":\s*0\.8\b', launch)


STAIRS_UP = [(1.2 + 0.28 * k, 9.0, -W, W, 0.0, 0.17 * (k + 1)) for k in range(6)]


@pytest.mark.parametrize("yaw", [-8.0, -5.0, -3.0, 3.0, 5.0, 8.0])
def test_stairs_met_at_an_angle_are_not_an_obstacle(yaw):
    """Turned a few degrees off the stairs' axis, each riser crosses the path diagonally, so one
    bin sees only part of it: the chair on tracks stopped halfway up the campus flight (Gazebo)."""
    clean = syn.render_boxes(STAIRS_UP, yaw_rad=math.radians(yaw))
    rng = np.random.default_rng(5)
    for image in [clean] + [stereo_noise(clean, rng) for _ in range(5)]:
        for s in (st.DEFAULTS, CHAIR):
            assert st.find(image, syn.CAMERA, s) is None, (yaw, st.find(image, syn.CAMERA, s))


@pytest.mark.parametrize("roll", [-4.0, -2.0, 2.0, 4.0])
def test_level_floor_seen_by_a_leaning_chair_is_level(roll):
    """At the top of the flight the tracks sat 2 degrees unevenly; the level floor then rose 4 cm
    across the path and was an obstacle. With the chair's roll it is level again."""
    r = math.radians(roll)
    clean = syn.render_boxes([], roll_rad=r)
    rng = np.random.default_rng(6)
    for image in [clean] + [stereo_noise(clean, rng) for _ in range(5)]:
        assert st.find(image, syn.CAMERA, CHAIR, chair_roll_rad=r) is None, roll


@pytest.mark.parametrize("yaw, roll", [(5.0, 0.0), (0.0, 3.0), (-5.0, -3.0)])
def test_a_box_is_still_found_by_a_turned_or_leaning_chair(yaw, roll):
    r = math.radians(roll)
    for box in [(1.5, 1.8, -0.2, 0.2, 0.0, 0.1), (1.3, 1.45, -0.1, 0.2, 0.0, 0.1)]:
        boxes = [box] + ([(1.5, 9.0, -W, W, 0.0, 0.15)] if box[0] < 1.5 else [])
        image = syn.render_boxes(boxes, yaw_rad=math.radians(yaw), roll_rad=r)
        found = st.find(image, syn.CAMERA, chair_roll_rad=r)
        assert found is not None and found.label == "obstacle", (yaw, roll, box, found)


def test_the_way_is_read_in_three_corridors_as_wide_as_the_chair():
    """Which way is open (WayReport): a box ahead at 1.2 m, a wall 1.0 m off to the right, the left
    clear. Each corridor gives the distance to what blocks it, inf when nothing does."""
    boxes = [(1.2, 1.5, -0.3, 0.3, 0.0, 0.5), (1.0, 4.0, -2.0, -0.5, 0.0, 2.0)]
    for image in frames(boxes, seeds=3):
        left, ahead, right = st.way(image, syn.CAMERA, CHAIR)
        assert left == math.inf, left
        assert ahead == pytest.approx(1.2, abs=0.1)
        assert right < 1.6, right
    left, ahead, right = st.way(syn.render_boxes([]), syn.CAMERA, CHAIR)
    assert (left, ahead, right) == (math.inf, math.inf, math.inf)


def test_a_corridor_not_seen_is_not_called_open():
    blank = np.full((syn.ROWS, syn.COLS), np.nan)
    assert all(math.isnan(d) for d in st.way(blank, syn.CAMERA, CHAIR))
    narrow = dp.Camera.from_fov(syn.COLS, syn.ROWS, math.radians(30.0), 1.0, 0.6)
    image = syn.render_boxes([], narrow)
    left, ahead, right = st.way(image, narrow, CHAIR)
    # nor, now, the way ahead out to 2.5 m from the front: nothing blocks it, but it is not seen
    assert math.isnan(left) and math.isnan(right) and not math.isfinite(ahead)


def side_drop(cam=syn.CAMERA, edge_left=0.45, depth_m=1.0):
    """A level floor whose left part, from edge_left to the left, is depth_m lower: a platform or
    stairwell edge running beside the path."""
    v = np.arange(syn.ROWS, dtype=np.float64)[:, None]
    u = np.arange(syn.COLS, dtype=np.float64)[None, :]
    yn, xn = (v - cam.cy) / cam.fy, (u - cam.cx) / cam.fx
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    shape = (syn.ROWS, syn.COLS)
    b, d = np.broadcast_to(-xn, shape), np.broadcast_to(yn * c + s, shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, cam.height_m / d, np.inf)
        t = np.where(t * b > edge_left, (cam.height_m + depth_m) / d, t)
    return np.where(t < 8.0, t, np.inf)


def test_a_drop_beside_the_path_is_never_called_open():
    """Telling the user "Open to your left" towards a platform edge would walk them off it."""
    noisy = [stereo_noise(side_drop(), np.random.default_rng(k)) for k in range(3)]
    for image in [side_drop(), *noisy]:
        left, ahead, right = st.way(image, syn.CAMERA, CHAIR)
        assert math.isfinite(left) and left < 2.5, left
        assert ahead == math.inf and right == math.inf, (ahead, right)


def drop_with(boxes, edge_left=0.45):
    """side_drop() with these boxes standing in it, nearer than the floor they hide."""
    drop = side_drop(edge_left=edge_left)
    image = syn.render_boxes(boxes)
    return np.where(image < syn.render_boxes([]) - 1e-6, np.minimum(image, drop), drop)


@pytest.mark.parametrize("far_m", [2.7, 2.9, 3.1])
def test_a_drop_beside_the_path_is_not_hidden_by_something_standing_beyond_it(far_m):
    """Review of #359: a post or wall standing in the lower floor beyond a platform edge read as
    the left corridor's distance (2.9 m), so the side was kept open and the user was told to move
    towards the drop. The floor drops away nearer than the post: that is the corridor's end."""
    boxes = [(1.8, 2.0, -0.3, 0.3, 0.0, 0.9), (far_m, far_m + 0.3, 0.6, 1.2, -1.0, 1.0)]
    plain = st.way(drop_with(boxes[:1]), syn.CAMERA, CHAIR)
    for k, image in enumerate([drop_with(boxes), *frames_of(drop_with(boxes), 2)]):
        left, ahead, _ = st.way(image, syn.CAMERA, CHAIR)
        assert left < 1.0 and left == pytest.approx(plain[0], abs=0.1), (k, left)
        assert ahead == pytest.approx(1.8, abs=0.1)


def test_the_side_told_is_not_kept_towards_a_drop_with_something_beyond_it():
    """Review of #359, end to end: left is told while it is open; then the left corridor's floor
    drops away with a post standing 2.9 m out in the lower floor. The guide must stop telling left
    (main kept LEFT, "move left a little", towards the drop)."""
    from mana_core.steer import LEFT, SteerGuide

    def front(x):
        return x - CHAIR.body_m if math.isfinite(x) else x

    guide, t = SteerGuide(), 0.0
    for _ in range(3):  # the left corridor open, the right blocked: left is told
        guide.on_frame(math.inf, 1.2, 0.5, t)
        t += 0.1
    assert guide.side == LEFT
    boxes = [(1.8, 2.0, -0.3, 0.3, 0.0, 0.9), (2.9, 3.2, 0.6, 1.2, -1.0, 1.0)]
    w = st.lanes(drop_with(boxes), syn.CAMERA, CHAIR)
    for _ in range(5):
        guide.on_frame(front(w.left_m), front(w.ahead_m), 0.5, t, shifts=(w.left_shift_m, 0.0))
        t += 0.1
    assert guide.side != LEFT


def test_something_standing_before_a_drop_is_still_the_corridor_s_end():
    """A box nearer than the drop hides the floor behind it, as before: its distance stands. The
    floor drops 1 m away from 2.2 m on, across the path; a box stands in the left corridor at
    1.0 m."""
    drop = syn.render(lambda a: np.where(a >= 2.2, -1.0, 0.0))
    image = syn.render_boxes([(1.0, 1.2, 0.5, 1.2, 0.0, 1.0)])
    image = np.where(image < syn.render_boxes([]) - 1e-6, np.minimum(image, drop), drop)
    left, _, _ = st.way(image, syn.CAMERA, CHAIR)
    assert left == pytest.approx(1.0, abs=0.1), left


def frames_of(image, seeds):
    return [stereo_noise(image, np.random.default_rng(k)) for k in range(seeds)]


def test_someone_right_beside_the_chair_is_not_called_open():
    """The chair's own tracks reach body_m ahead only in its own corridor: a person 0.4 to 0.6 m
    ahead and 0.8 to 1.2 m to the right is in the right corridor, so it is not open (review)."""
    boxes = [(1.2, 1.3, -W, W, 0.0, 2.0), (0.4, 0.6, -1.2, -0.8, 0.0, 1.7)]
    for image in frames(boxes, seeds=3):
        left, ahead, right = st.way(image, syn.CAMERA, CHAIR)
        assert right < 1.0, right
        assert ahead == pytest.approx(1.2, abs=0.1)


@pytest.mark.parametrize("from_m", [1.6, 1.8, 2.0])
def test_a_side_whose_far_floor_gives_no_reading_is_not_called_open(from_m):
    """A box ahead at 1.2 m and no depth on the right lane's floor beyond from_m (a lower floor that
    gives no return, dark or wet): the right is not seen out there, so it is not called open (#254
    review: it was, with half of its patches near)."""
    cam = syn.CAMERA
    image = syn.render_boxes([(1.2, 1.5, -0.3, 0.3, 0.0, 0.5)], cam)
    rows, cols = image.shape
    yn = (np.arange(rows)[:, None] - cam.cy) / cam.fy
    xn = (np.arange(cols)[None, :] - cam.cx) / cam.fx
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    ahead, left = image * (c - yn * s), -image * xn
    width = CHAIR.device_width_m + 2.0 * CHAIR.margin_m
    image = np.where((ahead > from_m) & (left < -width / 2.0), np.nan, image)
    left_m, ahead_m, right_m = st.way(image, cam, CHAIR)
    assert ahead_m == pytest.approx(1.2, abs=0.1)
    assert math.isnan(right_m), right_m
    assert left_m == math.inf


def test_a_gap_that_needs_less_than_a_corridor_of_move_is_found_with_its_move():
    """Two chairs 1.5 to 1.8 m ahead, one from 0.65 m right to 0.05 m right of the middle, the
    other from 1.15 m left: the left corridor (0.45 to 1.35 m) is blocked, but a move of 0.4 m to
    the left frees a corridor as wide as the chair (0.9 m), with up to 0.2 m more where there is
    room. To the right only a move of more than a corridor, past the near chair, gets round."""
    boxes = [(1.5, 1.8, -0.65, -0.05, 0.0, 0.9), (1.5, 1.8, 1.15, 1.75, 0.0, 0.9)]
    for image in frames(boxes, seeds=2):
        w = st.lanes(image, syn.CAMERA, CHAIR)
        assert w.left_m < 2.5 and w.ahead_m == pytest.approx(1.5, abs=0.1), w
        assert 0.4 <= w.left_shift_m <= 0.7, w
        assert w.right_shift_m == 0.0 or w.right_shift_m > 1.1, w  # right: past the near chair
    # the old three corridors are unchanged, and a clear way has no move
    w = st.lanes(syn.render_boxes(boxes), syn.CAMERA, CHAIR)
    assert st.way(syn.render_boxes(boxes), syn.CAMERA, CHAIR) == (w.left_m, w.ahead_m, w.right_m)
    assert st.lanes(syn.render_boxes([]), syn.CAMERA, CHAIR).left_shift_m == 0.0


def test_a_gap_too_narrow_has_no_move_and_low_things_block_the_moves_too():
    """Chairs with 0.55 m gaps: no move frees a corridor 0.9 m wide. A cable lying across the
    whole path (low, given as floor_hazard.hits points) blocks every move; one lying only to the
    right leaves a move to the left."""
    narrow = [(1.5, 1.8, x - 0.3, x + 0.3, 0.0, 0.9) for x in (-1.15, 0.0, 1.15)]
    w = st.lanes(syn.render_boxes(narrow), syn.CAMERA, CHAIR)
    assert (w.left_shift_m, w.right_shift_m) == (0.0, 0.0)
    clear = syn.render_boxes([])
    ys = np.linspace(-1.4, 1.4, 141)
    across = (np.full_like(ys, 1.6), ys)  # from the camera: 0.85 m from the chair's front
    w = st.lanes(clear, syn.CAMERA, CHAIR, low=across)
    assert w.ahead_m == pytest.approx(1.6) and (w.left_shift_m, w.right_shift_m) == (0.0, 0.0)
    right = (np.full(60, 1.6), np.linspace(-0.65, 0.05, 60))
    w = st.lanes(clear, syn.CAMERA, CHAIR, low=right)
    assert w.left_shift_m >= 0.5 and (w.right_shift_m == 0.0 or w.right_shift_m > 1.05), w


def test_a_move_round_something_leaves_the_pass_margin_each_side():
    """A person 0.4 m wide in the middle and a box from 1.2 m left: the 1.0 m gap between them takes
    the chair (0.8 m) with 0.05 m each side, so a move left is found into it; asked to pass with
    0.25 m each side (pass_margin_m, the megabot's: it went round a person on the advice and passed
    them with 2 cm to spare, Gazebo, 4 Dec), there is no move left into it, and the move right
    leaves 0.25 m beside the person."""
    from dataclasses import replace

    boxes = [(1.5, 1.8, -0.2, 0.2, 0.0, 1.7), (1.5, 1.8, 1.2, 1.8, 0.0, 1.7)]
    image = syn.render_boxes(boxes)
    w = st.lanes(image, syn.CAMERA, CHAIR)
    assert 0.6 <= w.left_shift_m <= 0.8, w
    wide = st.lanes(image, syn.CAMERA, replace(CHAIR, pass_margin_m=0.25))
    assert wide.left_shift_m == 0.0, wide
    assert wide.right_shift_m - CHAIR.device_width_m / 2.0 - 0.2 >= 0.25 - 1e-9, wide
    assert (wide.left_m, wide.ahead_m, wide.right_m) == (w.left_m, w.ahead_m, w.right_m)


def test_a_doorway_the_device_fits_is_still_moved_into_with_a_pass_margin():
    """A 1.0 m doorway 0.12 m right of the chair's middle: no move leaves 0.25 m each side, so the
    move with the corridor's own margin (0.1 m right) is still told, as without a pass margin. The
    megabot stood at a 1.0 m doorway it was not lined up with for five minutes (Gazebo, 4 Dec)."""
    from dataclasses import replace

    image = syn.render_boxes([(1.5, 1.7, 0.38, 1.5, 0.0, 2.0), (1.5, 1.7, -1.5, -0.62, 0.0, 2.0)])
    w = st.lanes(image, syn.CAMERA, CHAIR)
    wide = st.lanes(image, syn.CAMERA, replace(CHAIR, pass_margin_m=0.25))
    assert w.ahead_m < 2.5 and (w.left_shift_m, w.right_shift_m) == pytest.approx((0.0, 0.1))
    assert (wide.left_shift_m, wide.right_shift_m) == (w.left_shift_m, w.right_shift_m)


def test_going_round_the_way_is_read_along_the_heading_the_device_had():
    """Turned 0.3 rad towards the gap of less than a corridor, the corridors read along the
    device's own heading swing onto the gap's far side; read along the way it was going
    (yaw_rad, RouteHeading) they give the same as before it turned: blocked ahead, a move left."""
    boxes = [(1.5, 1.8, -0.65, -0.05, 0.0, 0.9), (1.5, 1.8, 1.15, 1.75, 0.0, 0.9)]
    straight = st.lanes(syn.render_boxes(boxes), syn.CAMERA, CHAIR)
    turned = syn.render_boxes(boxes, yaw_rad=0.3)
    along = st.lanes(turned, syn.CAMERA, CHAIR, yaw_rad=0.3)
    assert along.ahead_m == pytest.approx(straight.ahead_m, abs=0.15), (along, straight)
    assert along.left_shift_m > 0.0 and along.right_shift_m == 0.0, along
    # and the heading: latched at the first side told, let go once straight again
    r = st.RouteHeading(settle_rad=0.1, max_s=15.0)
    assert r.turned(False, 0.2, 0.0) == 0.0  # no side told: none
    assert r.turned(True, 0.2, 1.0) == 0.0  # the route is the heading now
    assert r.turned(True, 0.5, 2.0) == pytest.approx(0.3)
    assert r.turned(False, 0.4, 3.0) == pytest.approx(0.2)  # the way clear, still turned
    assert r.turned(False, 0.25, 4.0) == 0.0 and r.route is None  # straight again
    assert r.turned(True, 0.2, 5.0) == 0.0 and r.turned(True, 0.6, 21.0) == 0.0  # max_s
    assert st.RouteHeading().turned(True, None, 0.0) == 0.0  # no heading known


def test_held_by_a_stop_the_route_is_kept_and_so_is_the_side():
    """Stopped 1.4 m before a 1.2 m gap, 0.15 m left of the route and turned 0.22 rad towards it,
    as every manual run of steer_gap_tight stood (Gazebo, 2 Dec): read along the route, the move is
    still to the left. The route used to be let go 15 s after the side was told, stopped or not;
    read along the turned heading the gap's far side is ahead, no move to the left is found and one
    to the right is, and the stopped device was told "move right a little" (in every gap run that
    stood that long, 15.3 to 16.2 s after the side). Time held by a stop does not count now; once
    moving again, max_s of going round still lets it go."""
    a, dy = 0.75 + 1.4, 0.15  # from the camera: the front is 0.75 m ahead of it
    boxes = [
        (a, a + 0.6, -0.65 - dy, -0.05 - dy, 0.0, 0.9),
        (a, a + 0.6, 1.15 - dy, 1.75 - dy, 0, 0.9),
    ]
    image = syn.render_boxes(boxes, yaw_rad=0.22)
    r = st.RouteHeading(max_s=15.0)
    assert r.turned(True, 0.0, 0.0) == 0.0  # the side told: the route is the heading then
    assert r.turned(True, 0.22, 4.6) == pytest.approx(0.22)  # turned towards the gap, then stopped
    for i in range(1, 201):  # 20 s held by the stop, a frame each 0.1 s
        turned = r.turned(True, 0.22, 4.6 + 0.1 * i, stopped=True)
    assert turned == pytest.approx(0.22)
    along = st.lanes(image, syn.CAMERA, CHAIR, yaw_rad=turned)
    assert along.left_shift_m > 0.0 and along.right_shift_m == 0.0, along  # still the left
    own = st.lanes(image, syn.CAMERA, CHAIR)  # as it read once the route was let go
    assert own.left_shift_m == 0.0 and own.right_shift_m > 0.0, own
    assert r.turned(True, 0.22, 30.0) == pytest.approx(0.22)  # 10 s of going round, moving again
    assert r.turned(True, 0.22, 36.0) == 0.0 and r.route is None  # past max_s of going round


def test_moves_never_go_past_the_furthest_corridor_looked_at():
    """At most SHIFT_MAX corridors over (1.35 m for the 0.9 m corridor): a step that rounds past it
    looked at a corridor the low things were not looked for in (Gazebo, 2 Dec, a move of 1.4 m by
    a cable across the path)."""
    w = st.lanes(syn.render_boxes([(1.5, 1.8, -0.3, 0.3, 0.0, 0.9)]), syn.CAMERA, CHAIR)
    width = CHAIR.device_width_m + 2 * CHAIR.margin_m
    assert 0.0 < w.left_shift_m <= st.SHIFT_MAX * width + 1e-9
    assert 0.0 < w.right_shift_m <= st.SHIFT_MAX * width + 1e-9


def _nanmedian3(depth):
    """median3 as it was: np.nanmedian of each pixel's 3 x 3 neighbours."""
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    pad = np.pad(z, 1, constant_values=np.nan)
    rows, cols = z.shape
    stack = [pad[i : i + rows, j : j + cols] for i in range(3) for j in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN neighbourhoods
        return np.nanmedian(np.stack(stack), axis=0)


def test_the_cheaper_depth_frame_gives_the_same_answers_to_the_last_bit(monkeypatch):
    """lanes() ran find() for up to 29 corridors a frame and the depth node took about 90 ms a
    frame with something ahead (Gazebo, lab, 2 Dec): find's percentiles, the 3 x 3 median and the
    points worked out once for lanes and find are now cheaper, and give the same answers as
    np.percentile, np.nanmedian and the points worked out again, to the last bit."""
    rng = np.random.default_rng(3)
    for n in [1, 2, 3, 4, 5, 9, 10, 37, 200]:
        a = rng.normal(0.0, 1.0, n)
        a[: n // 3] = a[0]  # ties
        for q in (0.0, 5.0, 100 * st.DEFAULTS.floor_share, 50.0, 95.0, 100.0):
            assert st._pct(a, q) == np.percentile(a, q), (n, q)
    boxes = [(1.5, 1.8, -0.65, -0.05, 0.0, 0.9), (1.5, 1.8, 1.15, 1.75, 0.0, 0.9)]
    images = frames(boxes, seeds=3) + frames([(1.2, 2.0, -0.6, 0.6, 0.72, 0.75)], seeds=1)
    images[1][20:30, 40:60] = np.nan  # a patch with no readings at all
    for image in images:
        assert np.array_equal(st.median3(image), _nanmedian3(image), equal_nan=True)
    cheap = [
        st.lanes(
            image,
            syn.CAMERA,
            CHAIR,
            0.05,
            0.02,
            yaw_rad=yaw,
            pts=st.way_points(image, syn.CAMERA, 0.05, 0.02),
        )
        for image in images
        for yaw in (0.0, 0.2)
    ]
    found = [st.find(image, syn.CAMERA, CHAIR, 0.05, 0.02) for image in images]
    monkeypatch.setattr(st, "_pct", lambda a, q: float(np.percentile(a, q)))
    monkeypatch.setattr(st, "median3", _nanmedian3)
    again = [
        st.lanes(image, syn.CAMERA, CHAIR, 0.05, 0.02, yaw_rad=yaw)
        for image in images
        for yaw in (0.0, 0.2)
    ]
    assert [repr(w) for w in cheap] == [repr(w) for w in again]
    assert any(w.left_shift_m > 0.0 for w in cheap)  # the moves were worked out
    assert [repr(f) for f in found] == [
        repr(st.find(image, syn.CAMERA, CHAIR, 0.05, 0.02)) for image in images
    ]


def drop_and_wall(at_m, wall_m, lower_m=-1.0):
    """The floor lower_m from at_m on, across the path, and a wall from wall_m on (None: none)
    standing on that floor, its face seen down to where the edge hides it."""

    def ground(a):
        h = np.where(a >= at_m, lower_m, 0.0)
        return h if wall_m is None else np.where(a >= wall_m, 3.0, h)

    return syn.render(ground)


@pytest.mark.parametrize(
    "at, wall", [(1.2, None), (1.2, 1.5), (1.2, 2.4), (1.6, 1.9), (1.6, 2.8), (2.2, 2.8)]
)
def test_a_drop_across_the_path_ends_each_corridor_at_its_edge(at, wall):
    """#441: the edge hides the lower floor just past it, so the lower floor, or a wall standing
    on it, is first seen further on. That was the corridors' end (2.43 m for a drop at 1.2 m, the
    wall's distance with one): open past the edge. They end where the level floor before it does."""
    for k, image in enumerate([drop_and_wall(at, wall), *frames_of(drop_and_wall(at, wall), 2)]):
        w = st.lanes(image, syn.CAMERA, CHAIR)
        for d in (w.left_m, w.ahead_m, w.right_m):
            assert at - 0.3 < d <= at, (k, w)


@pytest.mark.parametrize("wall", [1.5, 1.9, 2.5])
def test_a_wall_on_the_floor_past_floor_not_read_is_still_the_wall(wall):
    """The floor up to a wall standing on it, with its last 30 cm not read (dark, glossy): no lower
    ground, so the corridors end at the wall."""
    image = drop_and_wall(wall + 1.0, wall, 0.0)
    v = np.arange(image.shape[0])[:, None]
    yn = (v - syn.CAMERA.cy) / syn.CAMERA.fy
    c, s = math.cos(syn.CAMERA.pitch_rad), math.sin(syn.CAMERA.pitch_rad)
    ahead = image * (c - yn * s)
    height = syn.CAMERA.height_m - image * (yn * c + s)
    image[(ahead >= wall - 0.3) & (ahead < wall) & (np.abs(height) < 0.02)] = np.nan
    w = st.lanes(image, syn.CAMERA, CHAIR)
    for d in (w.left_m, w.ahead_m, w.right_m):
        assert d == pytest.approx(wall, abs=0.05), w
