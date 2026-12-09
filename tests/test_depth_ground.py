"""Tests for the 3D camera ground reader (mana_perception.depth). Pure numpy, no ROS.

The depth frames are rendered by mana_perception.synthetic, which casts a ray for every pixel at a
ground shape: flat ground, ramps, a curb, stairs up and down, drops and a wall. The camera is the
3D camera planned for the chair: 1.0 m up, tilted 0.6 rad down, 87 degrees across, with a blind
zone to about 0.37 m. Frames saved from the Gazebo runs are checked in test_gazebo_depth_frames.py.
"""

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))

from mana_core.decision import HOLE_M, DecisionCore, Ground, GroundReport, Source  # noqa: E402
from mana_perception.synthetic import flat, ramp, render, stairs, step  # noqa: E402

from mana_perception import depth as dp  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

COLS, ROWS, CAM = syn.COLS, syn.ROWS, syn.CAMERA


def read(ground, **kw):
    return dp.read_ground(render(ground, **kw), kw.get("cam", CAM))


def test_codes_match_the_message_file():
    text = (ROOT / "src" / "mana_msgs" / "msg" / "GroundReport.msg").read_text()
    codes = {n: int(v) for n, v in re.findall(r"^uint8 (\w+)=(\d+)", text, re.M)}
    for name in ("DEPTH_CAMERA", "FLAT", "RAMP", "STAIRS_UP", "STAIRS_DOWN", "CURB", "DROP"):
        assert getattr(dp, name) == codes[name]
    assert dp.UNKNOWN == codes["UNKNOWN"]


def test_flat_ground_is_flat_with_no_distance():
    r = read(flat)
    assert r.ground == dp.FLAT
    assert math.isnan(r.distance_m) and math.isnan(r.step_height_m)


def test_a_ramp_up_or_down_is_a_ramp_where_it_starts():
    for slope in (0.08, -0.08):
        r = read(ramp(1.5, slope))
        assert r.ground == dp.RAMP, slope
        assert r.distance_m == pytest.approx(1.5, abs=0.15)


def test_a_steep_slope_is_still_a_ramp_not_flat_ground():
    assert read(ramp(1.2, 0.3)).ground == dp.RAMP


def test_one_low_step_up_is_a_curb_with_its_height():
    r = read(step(1.0, 0.12))
    assert r.ground == dp.CURB
    assert r.distance_m == pytest.approx(1.0, abs=0.1)
    assert r.step_height_m == pytest.approx(0.12, abs=0.03)


def test_stairs_up_are_stairs_up_at_the_first_riser():
    r = read(stairs(1.5, 0.17))
    assert r.ground == dp.STAIRS_UP
    assert r.distance_m == pytest.approx(1.5, abs=0.1)
    assert r.step_height_m == pytest.approx(0.17, abs=0.04)


def test_stairs_down_seen_from_above_are_stairs_down_at_the_edge():
    r = read(stairs(1.0, -0.17))
    assert r.ground == dp.STAIRS_DOWN
    assert r.distance_m == pytest.approx(1.0, abs=0.1)
    assert r.step_height_m == pytest.approx(0.17, abs=0.05)


def test_a_drop_with_the_floor_in_sight_gives_its_edge_and_height():
    r = read(step(0.8, -0.3))
    assert r.ground == dp.DROP
    assert r.distance_m == pytest.approx(0.8, abs=0.1)
    assert r.step_height_m == pytest.approx(0.3, abs=0.05)


def test_a_drop_with_the_floor_out_of_sight_is_a_drop_of_unknown_height():
    r = read(step(1.0, -3.0))  # a ledge: the floor below is beyond the sensor's range
    assert r.ground == dp.DROP
    assert r.distance_m == pytest.approx(1.0, abs=0.1)
    assert math.isnan(r.step_height_m)


def test_a_drop_close_ahead_is_reported_close_enough_for_the_core_to_stop():
    r = read(step(0.6, -0.3))
    assert r.ground == dp.DROP and r.distance_m <= 0.7  # the core stops at 0.5 m


@pytest.mark.parametrize("at", [1.2, 1.5, 2.0])
def test_a_drop_farther_away_hides_floor_behind_its_edge_and_is_still_found(at):
    r = read(step(at, -0.25))
    assert r.ground == dp.DROP
    assert r.distance_m == pytest.approx(at, abs=0.1)


@pytest.mark.parametrize("at", [1.03, 1.5, 2.0])
def test_stairs_and_curbs_are_found_wherever_the_riser_falls_between_bins(at):
    assert read(stairs(at, 0.17)).ground == dp.STAIRS_UP
    r = read(step(at, 0.12))
    assert r.ground == dp.CURB
    assert r.step_height_m == pytest.approx(0.12, abs=0.03)


def test_a_low_step_down_is_a_curb_not_a_drop():
    assert read(step(1.0, -0.12)).ground == dp.CURB


def test_a_wall_is_not_read_as_stairs():
    r = read(step(2.0, 2.5))
    assert r.ground == dp.FLAT


def test_noise_and_missing_pixels_do_not_change_the_reading():
    rng = np.random.default_rng(7)
    for ground, expected in ((flat, dp.FLAT), (stairs(1.5, 0.17), dp.STAIRS_UP)):
        image = syn.noisy(render(ground), rng)  # 1 % depth noise, 10 % of pixels missing
        image[rng.random(image.shape) < 0.02] = 0.0
        assert dp.read_ground(image, CAM).ground == expected


def test_a_two_degree_tilt_error_on_flat_ground_is_not_a_ramp():
    image = render(flat)
    tilted = dp.Camera(CAM.fx, CAM.fy, CAM.cx, CAM.cy, CAM.height_m, CAM.pitch_rad + 0.035)
    assert dp.read_ground(image, tilted).ground == dp.FLAT


def test_a_mounting_height_error_of_a_few_centimetres_does_not_matter():
    for height in (0.97, 1.03):
        cam = dp.Camera(CAM.fx, CAM.fy, CAM.cx, CAM.cy, height, CAM.pitch_rad)
        assert dp.read_ground(render(stairs(1.5, 0.17)), cam).ground == dp.STAIRS_UP
        assert dp.read_ground(render(flat), cam).ground == dp.FLAT


def test_the_blind_zone_ends_where_the_bottom_row_meets_the_ground():
    assert dp.nearest_ground(CAM, ROWS) == pytest.approx(0.37, abs=0.01)
    up = dp.Camera.from_fov(COLS, ROWS, math.radians(87.0), height_m=1.0, pitch_rad=-0.7)
    assert dp.nearest_ground(up, ROWS) == math.inf


@pytest.mark.parametrize("at", [0.1, 0.2, 0.3, 0.4, 0.45])
def test_an_edge_down_in_the_blind_zone_is_reported_no_farther_than_it_is(at):
    for shape, kinds in (
        (stairs(at, -0.17), (dp.STAIRS_DOWN,)),
        (step(at, -0.3), (dp.DROP,)),
        (step(at, -3.0), (dp.DROP,)),  # a ledge: the floor below is out of range
    ):
        # as reached: stairs down read ahead just before (FlightMemory), the worst case for a drop
        r = dp.read_ground(render(shape), CAM, flight_ahead=True)
        assert r.ground in kinds, (at, r)
        assert r.distance_m <= at, (at, r)  # never farther than the real edge


@pytest.mark.parametrize("at", [0.1, 0.3, 0.45])
def test_a_curb_up_in_the_blind_zone_is_a_curb_right_in_front(at):
    r = read(step(at, 0.12))
    assert r.ground == dp.CURB and r.distance_m <= at
    assert r.step_height_m == pytest.approx(0.12, abs=0.03)


def test_the_drop_in_the_blind_zone_gives_its_measured_height():
    r = read(step(0.3, -0.3))
    assert r.step_height_m == pytest.approx(0.3, abs=0.04)


def test_a_wall_right_in_front_is_left_to_the_obstacle_sensors():
    assert read(step(0.3, 2.5)).ground == dp.UNKNOWN


def test_stairs_up_starting_in_the_blind_zone_are_stairs_not_a_wall():
    shallow = dp.Camera.from_fov(COLS, ROWS, math.radians(87.0), height_m=1.0, pitch_rad=0.5)
    r = dp.read_ground(render(stairs(0.1, 0.17), cam=shallow), shallow)
    assert r.ground == dp.STAIRS_UP and r.distance_m == 0.0


def test_a_floor_seen_only_beyond_the_reading_range_is_a_ledge_and_no_depth_is_unknown():
    # the floor 8 m down shows only past max_range_m (3 m): a ledge right in front
    deep = dp.read_ground(render(step(0.2, -8.0), far=20.0), CAM)
    assert deep.ground == dp.DROP and deep.distance_m == 0.0
    # no depth at all, as from a covered lens or a floor beyond the sensor itself: nothing to judge
    assert dp.read_ground(np.full((ROWS, COLS), np.nan), CAM).ground == dp.UNKNOWN


@pytest.mark.parametrize("deep_m", [6.0, 8.0, 20.0])
def test_a_drop_deeper_than_the_camera_reaches_is_still_a_ledge(deep_m):
    """The chair's camera clips at 6 m (model.sdf <far>), and past it every pixel is +inf, REP
    118's "too far". A floor that far down showed no point at all and read UNKNOWN, which the core
    does not stop for, while a 4 m drop read DROP at 0 m."""
    image = render(step(0.3, -deep_m), far=6.0)  # the edge in the blind zone (0.37 m)
    assert not np.isfinite(image).any()
    r = dp.read_ground(image, CAM)
    assert (r.ground, r.distance_m) == (dp.DROP, 0.0)


def test_no_return_above_the_horizon_only_is_not_a_ledge():
    """+inf only on rays that point up (open sky, a camera pitched up): nothing seen below, so
    still nothing to judge."""
    up = dp.Camera(CAM.fx, CAM.fy, CAM.cx, CAM.cy, CAM.height_m, -0.7)
    image = np.full((ROWS, COLS), np.nan)
    rows = (np.arange(ROWS) - up.cy) / up.fy * math.cos(up.pitch_rad) + math.sin(up.pitch_rad)
    image[rows <= 0, :] = np.inf
    assert dp.beyond_range(image, up) == 0
    assert dp.read_ground(image, up).ground == dp.UNKNOWN


def test_no_readings_at_all_is_unknown():
    assert dp.read_ground(np.full((ROWS, COLS), np.nan), CAM).ground == dp.UNKNOWN


def test_depth_images_in_metres_or_millimetres_become_metres():
    metres = np.array([[1.5, np.nan], [2.0, 0.5]], dtype="<f4")
    out = dp.to_metres("32FC1", 2, 2, 8, metres.tobytes())
    assert out[0, 0] == pytest.approx(1.5) and math.isnan(out[0, 1])
    mm = np.array([[1500, 0, 7], [2000, 500, 7]], dtype=">u2")  # padded rows, big-endian
    out = dp.to_metres("16UC1", 2, 2, 6, mm.tobytes(), big_endian=True)
    assert out.shape == (2, 2)
    assert out[1, 0] == pytest.approx(2.0) and math.isnan(out[0, 1])
    assert dp.to_metres("rgb8", 2, 2, 6, b"\0" * 12) is None


def test_the_profile_bins_heights_along_the_path():
    prof = dp.profile(render(step(1.0, 0.12)), CAM)
    have = ~np.isnan(prof.height_m)
    d, h = prof.distance_m[have], prof.height_m[have]
    assert np.all(np.abs(h[d < 0.9]) < 0.02)
    assert np.all(np.abs(h[d > 1.1] - 0.12) < 0.02)
    assert prof.visible_until_m == pytest.approx(3.0)


def test_how_far_the_camera_sees_the_ground_depends_on_its_tilt():
    level = dp.Camera.from_fov(COLS, ROWS, math.radians(87.0), height_m=1.0, pitch_rad=0.0)
    assert dp.visible_until(level, ROWS, 3.0) == 3.0  # the top row looks above the horizon
    steep = dp.Camera.from_fov(COLS, ROWS, math.radians(87.0), height_m=1.0, pitch_rad=1.2)
    assert dp.visible_until(steep, ROWS, 3.0) < 3.0


def test_the_chairs_own_pitch_is_added_to_the_cameras_tilt():
    on_slope = dp.tilted(CAM, 0.2)
    assert on_slope.pitch_rad == pytest.approx(CAM.pitch_rad + 0.2)
    assert on_slope.height_m == pytest.approx(CAM.height_m / math.cos(0.2))  # over the ground below
    assert dp.tilted(CAM, 0.0) == CAM


@pytest.mark.parametrize("chair_pitch", [0.2, -0.2])
def test_a_pitched_chair_on_level_ground_reads_no_hazard_only_with_its_pitch(chair_pitch):
    # nose down where a ramp meets level ground, or nose up: the mounting tilt alone reads a step
    # (nose up, CURB at 0 m) or a slope that is not there (nose down, RAMP at 0.5 m).
    # With the pitch it is RAMP at 0 m: against the plane the chair stands on, the ground ahead
    # does change slope there, and the core only slows down.
    image = render(flat, cam=dp.tilted(CAM, chair_pitch))
    assert dp.read_ground(image, CAM).ground != dp.FLAT
    assert dp.read_ground(image, CAM, chair_pitch_rad=chair_pitch).ground in (dp.FLAT, dp.RAMP)


def test_on_the_way_down_the_stairs_the_steps_below_are_stairs_down():
    slope = math.atan(0.17 / 0.33)  # the simulation's stairs (src/mana_sim, #74)
    image = render(stairs(0.0, -0.17, run=0.33), cam=dp.tilted(CAM, slope))
    assert dp.read_ground(image, CAM, chair_pitch_rad=slope).ground == dp.STAIRS_DOWN


# the simulation's 3D camera (src/mana_sim, #92): 1.2 rad across, 320 x 240, 0.97 m up, 0.6 rad down
SIM_CAM = dp.Camera.from_fov(320, 240, 1.2, 0.97, 0.6)


def with_noise(ground, sigma_m, seed):
    """A frame from the simulation's camera with Gaussian noise of sigma_m on every pixel, as the
    simulation's depth_noise fault adds it (src/mana_sim/mana_sim/faults.py)."""
    image = render(ground, cam=SIM_CAM, rows=240, cols=320)
    rng = np.random.default_rng(seed)
    return np.where(np.isfinite(image), image + rng.normal(0.0, sigma_m, image.shape), image)


@pytest.mark.parametrize("seed", range(5))
def test_depth_noise_of_5_cm_does_not_make_a_flat_floor_a_step(seed):
    # before rows were taken as medians, this read as a CURB in front every time
    assert dp.read_ground(with_noise(flat, 0.05, seed), SIM_CAM).ground == dp.FLAT


@pytest.mark.parametrize("seed", range(3))
def test_depth_noise_of_5_cm_keeps_every_hazard_and_where_it_is(seed):
    cases = [
        (stairs(1.0, 0.17), dp.STAIRS_UP, 1.0),
        (step(1.0, 0.12), dp.CURB, 1.0),
        (stairs(0.9, -0.17), dp.STAIRS_DOWN, 0.9),
        (step(0.8, -1.0), dp.DROP, 0.8),  # read as a CURB before
    ]
    for ground, kind, at in cases:
        r = dp.read_ground(with_noise(ground, 0.05, seed), SIM_CAM)
        assert r.ground == kind
        assert at - 0.15 <= r.distance_m <= at + 0.1
    blind = dp.read_ground(with_noise(step(0.3, -1.0), 0.05, seed), SIM_CAM)
    assert blind.ground == dp.DROP and blind.distance_m == 0.0


def test_a_row_with_too_few_readings_is_left_out():
    image = render(flat, cam=SIM_CAM, rows=240, cols=320)
    image[200:, :] = np.nan
    empty = dp.ground_points(image, SIM_CAM)
    image[200:, 160] = 9.0  # one stray reading in each of the bottom rows: too few to count
    stray = dp.ground_points(image, SIM_CAM)
    assert all(np.array_equal(a, b) for a, b in zip(empty, stray, strict=True))


RAMP_RAD = 0.1244  # the ramps of the simulation's route (mana_route.sdf)


def on_slope(pitch, extra=None):
    """The ground seen from a chair standing on a slope that goes on ahead (nose down positive),
    with something else on it from extra(ahead)."""
    return lambda a: -a * math.tan(pitch) + (extra(a) if extra else 0.0)


@pytest.mark.parametrize("pitch", [-RAMP_RAD, RAMP_RAD], ids=["going-up", "going-down"])
def test_on_the_routes_ramp_the_ramp_itself_is_not_a_step(pitch):
    # with the pitch added, the nearest ground in view is about 7 cm off the level plane, which
    # read as a curb at 0 m before the blind-zone check allowed for the slope
    rng = np.random.default_rng(1)
    for noise in (0.0, 0.01):
        image = render(on_slope(pitch), cam=dp.tilted(SIM_CAM, pitch), rows=240, cols=320)
        if noise:
            image = image * (1.0 + rng.normal(0.0, noise, image.shape))
        r = dp.read_ground(image, SIM_CAM, chair_pitch_rad=pitch)
        assert r.ground in (dp.FLAT, dp.RAMP), r


@pytest.mark.parametrize("pitch", [-RAMP_RAD, RAMP_RAD], ids=["going-up", "going-down"])
def test_a_curb_or_a_drop_on_the_ramp_is_still_found_where_it_is(pitch):
    cam = dp.tilted(SIM_CAM, pitch)
    for extra, kind in ((step(1.0, 0.1), dp.CURB), (step(1.0, -0.3), dp.DROP)):
        image = render(on_slope(pitch, extra), cam=cam, rows=240, cols=320)
        r = dp.read_ground(image, SIM_CAM, chair_pitch_rad=pitch)
        assert r.ground == kind and r.distance_m == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("pitch", [-RAMP_RAD, RAMP_RAD], ids=["going-up", "going-down"])
@pytest.mark.parametrize("height", [0.1, -0.1, 0.2, -0.2], ids=lambda h: f"{h:+.1f}m")
def test_an_edge_in_the_blind_zone_on_the_ramp_is_still_an_edge_at_0_m(pitch, height):
    # 0.3 m ahead is in the blind zone (the nearest ground in view is about 0.53 m ahead). From
    # #100's review: a drop going up, or a raised edge going down, brings the ground in view back
    # towards level, so it is measured from the plane the chair stands on, not from level.
    cam = dp.tilted(SIM_CAM, pitch)
    image = render(on_slope(pitch, step(0.3, height)), cam=cam, rows=240, cols=320)
    r = dp.read_ground(image, SIM_CAM, chair_pitch_rad=pitch)
    assert r.ground in (dp.CURB, dp.DROP) and r.distance_m == 0.0, r


@pytest.mark.parametrize("start", [0.0, 0.2, 0.35])
@pytest.mark.parametrize("slope", [math.tan(RAMP_RAD), -math.tan(RAMP_RAD)], ids=["foot", "crest"])
@pytest.mark.parametrize("height_error", [-0.015, 0.015])
def test_a_ramp_that_starts_in_the_blind_zone_is_a_ramp_not_an_edge(start, slope, height_error):
    # at the foot or the crest of the route's ramp the chair is still level while the nearest
    # ground in view is already 6 to 9 cm up or down the slope: a false curb at 0 m on #100's
    # Gazebo run. The camera is really height_error off the height depth_node is told.
    seen_from = dp.Camera.from_fov(320, 240, 1.2, SIM_CAM.height_m + height_error, 0.6)
    rng = np.random.default_rng(2)
    image = render(ramp(start, slope), cam=seen_from, rows=240, cols=320)
    for frame in (image, syn.noisy(image, rng)):
        r = dp.read_ground(frame, SIM_CAM)
        assert r.ground == dp.RAMP, r
        assert r.distance_m <= max(start, dp.nearest_ground(SIM_CAM, 240)) + 0.1


@pytest.mark.parametrize("height_error", [-0.015, 0.015])
@pytest.mark.parametrize(
    "at, height, slope",
    [(0.3, 0.1, 0.125), (0.2, 0.08, 0.125), (0.3, -0.1, -0.125), (0.3, -0.3, -0.125),
     (0.3, -0.3, 0.125), (0.15, -0.2, 0.125), (0.3, 0.15, -0.125)],
    ids=["curb-then-ramp-up", "low-curb-then-ramp-up", "step-down-then-ramp-down",
         "drop-then-ramp-down", "drop-then-ramp-up", "near-drop-then-ramp-up",
         "curb-then-ramp-down"],
)  # fmt: skip
def test_an_edge_in_the_blind_zone_with_a_ramp_behind_it_is_still_an_edge(
    at, height, slope, height_error
):
    # the slope behind the edge meets the chair's level on the near side, not in the blind zone,
    # or, with the slope the other way, only past the ground in view
    seen_from = dp.Camera.from_fov(320, 240, 1.2, SIM_CAM.height_m + height_error, 0.6)
    edge = lambda a: np.where(a < at, 0.0, height + slope * np.clip(a - at, 0.0, None))  # noqa: E731
    r = dp.read_ground(render(edge, cam=seen_from, rows=240, cols=320), SIM_CAM)
    assert r.ground in (dp.CURB, dp.DROP) and r.distance_m == 0.0, r


def test_a_slope_too_steep_for_a_ramp_from_the_blind_zone_is_still_an_edge():
    r = dp.read_ground(render(ramp(0.3, 0.3), cam=SIM_CAM, rows=240, cols=320), SIM_CAM)
    assert r.ground == dp.CURB and r.distance_m == 0.0


def render_across(ground, cam, rows=120, cols=160, far=6.0):
    """Like synthetic.render, but the ground may change across the path too: ground(ahead, left)
    is the height there. Each pixel's ray is marched on its own, so it is slower; a small image."""
    z = np.arange(0.05, far, 0.005)
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    image = np.full((rows, cols), np.inf)
    for v in range(rows):
        yn = (v - cam.cy) / cam.fy
        ahead = z * (c - yn * s)
        height = cam.height_m - z * (yn * c + s)
        for u in range(cols):
            left = -z * (u - cam.cx) / cam.fx
            hit = np.nonzero(height <= ground(ahead, left))[0]
            if hit.size:
                image[v, u] = z[hit[0]]
    return image


def test_a_drop_whose_edge_runs_at_an_angle_across_the_path_is_still_a_fall():
    # the row median keeps what covers most of a row; an edge 30 degrees across the path still
    # gives a drop (or stairs down, which the core stops for the same way) at or before its centre
    cam = dp.Camera.from_fov(160, 120, 1.2, 0.97, 0.6)
    edge = math.tan(math.radians(30))
    image = render_across(lambda a, y: np.where(a + y * edge >= 1.0, -1.0, 0.0), cam)
    r = dp.read_ground(image, cam)
    assert r.ground in (dp.DROP, dp.STAIRS_DOWN)
    assert r.distance_m <= 1.15


# ---- a kerb ramp's foot under the camera (#382): the ramp watched in does not become a curb


SAHARA_FRONT = dp.Camera.from_fov(320, 240, 1.2, 1.20, 0.6)
KERB = math.tan(0.1047)  # the city's kerb ramp: 6 degrees, 0.12 m rise


def read_foot(memory, ground, t):
    image = render(ground, cam=SAHARA_FRONT, rows=240, cols=320)
    return memory.read(image, SAHARA_FRONT, now_s=t)


def test_a_kerb_ramp_watched_in_is_not_a_curb_when_its_foot_goes_under_the_camera():
    memory = dp.FlightMemory()
    reads = []
    for i, foot in enumerate(np.arange(2.0, -0.55, -0.15)):  # crawling in, half a second a frame
        ground = lambda a, foot=foot: np.clip((a - foot) * KERB, 0.0, 0.12)  # noqa: E731
        r = read_foot(memory, ground, i * 0.5)
        reads.append((round(float(foot), 2), r.ground, r.distance_m))
    assert all(g != dp.CURB for _, g, _ in reads), reads
    assert any(g == dp.RAMP and d == 0.0 for f, g, d in reads if f < 0), reads


def test_a_real_curb_is_still_a_curb_all_the_way_in():
    memory = dp.FlightMemory()
    for i, edge in enumerate(np.arange(2.0, 0.25, -0.15)):
        ground = lambda a, edge=edge: np.where(a < edge, 0.0, 0.12)  # noqa: E731
        r = read_foot(memory, ground, i * 0.5)
        assert r.ground == dp.CURB, (edge, r)


def test_a_slope_too_steep_for_a_ramp_is_still_an_edge_all_the_way_in():
    memory = dp.FlightMemory()
    reads = []
    for i, foot in enumerate(np.arange(1.5, -0.4, -0.15)):  # 19 degrees: no ramp, never remembered
        ground = lambda a, foot=foot: np.clip((a - foot) * 0.35, 0.0, 0.12)  # noqa: E731
        reads.append(read_foot(memory, ground, i * 0.5).ground)
    assert dp.RAMP not in reads, reads
    assert reads[-1] == dp.CURB, reads


def test_a_step_down_right_after_a_ramp_is_still_a_curb():
    # the reviewer's repro: a ramp read near, then the very next frame a step down in the blind
    # zone; the chair never climbs onto a step down, so the memory must not take it for the ramp
    memory = dp.FlightMemory()
    ramp_near = lambda a: np.clip((a - 1.0) * KERB, 0.0, 0.12)  # noqa: E731
    assert read_foot(memory, ramp_near, 0.0).ground == dp.RAMP
    step_down = lambda a: np.full_like(a, -0.15)  # noqa: E731
    r = read_foot(memory, step_down, 0.5)
    assert (r.ground, r.distance_m) == (dp.CURB, 0.0), r
    assert r.step_height_m == pytest.approx(0.15, abs=0.03), r


def test_any_other_reading_closes_the_ramp_memory():
    # a ramp read near, then level floor, then a kerb up in the blind zone: the level frames end
    # the memory long before it fades, so the kerb is a kerb
    memory = dp.FlightMemory()
    ramp_near = lambda a: np.clip((a - 1.0) * KERB, 0.0, 0.12)  # noqa: E731
    assert read_foot(memory, ramp_near, 0.0).ground == dp.RAMP
    for i in range(2):  # one level second: far inside the old six-second window
        assert read_foot(memory, flat, 0.5 + i * 0.5).ground == dp.FLAT
    kerb_under = lambda a: np.where(a > 0.0, 0.12, 0.0)  # noqa: E731
    assert read_foot(memory, kerb_under, 1.5).ground == dp.CURB


def test_the_converted_ramp_keeps_the_edges_height():
    memory = dp.FlightMemory()
    ramp_near = lambda a: np.clip((a - 1.0) * KERB, 0.0, 0.12)  # noqa: E731
    assert read_foot(memory, ramp_near, 0.0).ground == dp.RAMP
    foot_under = lambda a: np.clip((a + 0.2) * KERB, 0.0, 0.12)  # noqa: E731
    r = read_foot(memory, foot_under, 0.5)
    assert (r.ground, r.distance_m) == (dp.RAMP, 0.0), r
    assert math.isfinite(r.step_height_m), r


def test_the_ramp_memory_fades():
    memory = dp.FlightMemory()
    ramp_near = lambda a: np.clip((a - 1.0) * KERB, 0.0, 0.12)  # noqa: E731
    assert read_foot(memory, ramp_near, 0.0).ground == dp.RAMP
    for i in range(14):  # seven level seconds go by
        read_foot(memory, flat, 0.5 + i * 0.5)
    curb_now = lambda a: np.where(a < 0.4, 0.0, 0.12)  # noqa: E731
    assert read_foot(memory, curb_now, 7.5).ground == dp.CURB


# ---- the chair's pitch from the floor plane, for when the IMU is lost (#156)


def pitched(height_m, pitch_deg):
    """The camera as a chair pitched pitch_deg (REP 103: nose down positive) carries it."""
    return dp.Camera(
        CAM.fx, CAM.fy, CAM.cx, CAM.cy, height_m, CAM.pitch_rad + math.radians(pitch_deg)
    )


@pytest.mark.parametrize("height_m, pitch_deg", [(1.0, 0), (0.8, -27), (0.9, -15), (1.05, 10)])
def test_the_floor_plane_gives_the_chairs_pitch(height_m, pitch_deg):
    image = render(flat, cam=pitched(height_m, pitch_deg))
    assert math.degrees(dp.floor_pitch(image, CAM)) == pytest.approx(pitch_deg, abs=0.5)


def test_a_chair_halfway_up_stairs_without_its_imu_does_not_read_a_drop_under_it():
    # Gazebo's imu_lost: 27 degrees nose up, the camera 0.8 m above the top; with the mounting
    # tilt alone that read as a drop at 0 m, and the core held its stop for good (#156)
    image = render(flat, cam=pitched(0.8, -27))
    pitch = dp.floor_pitch(image, CAM)
    assert dp.read_ground(image, CAM, dp.DEFAULTS, pitch).ground not in (dp.DROP, dp.STAIRS_DOWN)


@pytest.mark.parametrize("ground", [stairs(0.3, 0.17), step(0.8, -1.0)])
def test_stairs_or_a_drop_ahead_leave_the_floor_under_the_camera_level(ground):
    assert math.degrees(dp.floor_pitch(render(ground), CAM)) == pytest.approx(0.0, abs=0.5)


def test_over_a_lower_floor_there_is_no_pitch_so_the_drop_is_still_read():
    # the bottom rows on a floor 0.4 m lower: not the camera's height, so not taken for the floor
    image = render(step(-5.0, -0.4))
    assert dp.floor_pitch(image, CAM) is None
    assert dp.read_ground(image, CAM).ground == dp.DROP


def test_no_floor_in_the_bottom_rows_gives_no_pitch():
    assert dp.floor_pitch(np.full((ROWS, COLS), np.inf), CAM) is None


def test_seen_to_is_how_far_ground_was_measured():
    r = dp.read_ground(render(flat), CAM)
    assert r.ground == dp.FLAT and math.isnan(r.distance_m)
    assert 2.5 <= r.seen_to_m <= dp.DEFAULTS.max_range_m  # the whole visible ground
    assert math.isnan(dp.read_ground(np.full((ROWS, COLS), np.nan), CAM).seen_to_m)


@pytest.mark.parametrize("at", [1.2, 1.5, 2.0])
def test_seen_to_stops_at_a_hole_and_not_at_ground_seen_past_it(at):
    r = read(step(at, -0.25))  # the floor below shows again past a hidden stretch of hole_m
    assert r.seen_to_m == pytest.approx(at, abs=0.1)


def test_a_drop_with_no_imu_and_no_climb_before_it_still_reads_drop():
    # #171: nothing is held on level ground, so a real drop is not read with a stale pitch
    hold = dp.PitchHold()
    for t in range(5):
        assert hold.pitch(0.1 * t, 0.01) == 0.01  # level ground found: kept as it is
    pitch = hold.pitch(0.5, None)  # floor not found, IMU lost
    assert pitch == 0.0
    r = dp.read_ground(render(step(0.6, -0.3)), CAM, chair_pitch_rad=pitch)
    assert r.ground == dp.DROP and r.distance_m <= 0.7


def test_the_held_climbing_pitch_expires_and_a_level_pitch_clears_it():
    hold = dp.PitchHold(hold_s=1.0)
    assert hold.pitch(0.0, -0.6) == -0.6
    assert hold.pitch(0.9, None) == -0.6  # held
    assert hold.pitch(1.1, None) == 0.0  # expired
    assert hold.pitch(1.2, None) == 0.0  # and stays gone
    hold.pitch(2.0, -0.6)
    assert hold.pitch(2.1, 0.0) == 0.0  # level ground found: cleared
    assert hold.pitch(2.2, None) == 0.0


@pytest.mark.parametrize("height", [0.6, 0.4])
def test_a_real_drop_on_level_floor_half_a_second_after_a_climb_reads_drop_not_stairs_up(height):
    # the IMU is lost, the climbing pitch (-0.6) was held, the chair levels out and a drop comes
    # up: the held pitch tilts the level floor into a rising ramp, the edge read STAIRS_UP at 0 m
    hold = dp.PitchHold()
    hold.pitch(0.0, -0.6)
    pitch = hold.pitch(0.5, None)
    r = dp.read_ground(render(step(0.6, -height)), CAM, chair_pitch_rad=pitch)
    assert r.ground == dp.DROP, (pitch, r)


# ---- no stairs down read from a camera pitched nose up after a climb, with no pitch known

NOSE_UP = -0.45  # rad, 26 degrees: the chair on the top steps of a flight, Gazebo's imu_lost


def nose_up_over_a_flight(pitch=NOSE_UP):
    """The camera of a chair pitched nose up on a flight of two more risers up to a landing."""
    cam = dp.Camera(CAM.fx, CAM.fy, CAM.cx, CAM.cy, 0.945 / math.cos(pitch), 0.6 + pitch)
    up = lambda a: 0.17 * np.clip(np.floor((a - 0.03) / 0.33) + 1, 0, 2)  # noqa: E731
    return render(up, cam=cam)


def test_a_nose_up_view_read_with_pitch_0_and_nothing_said_of_it_is_stairs_down_as_before():
    # the landing ahead falls away in a line when read as level: the bug (#284)
    image = nose_up_over_a_flight()
    assert dp.read_ground(image, CAM).ground == dp.STAIRS_DOWN


def test_after_a_climb_a_nose_up_view_is_not_stairs_down():
    r = dp.read_ground(nose_up_over_a_flight(), CAM, after_climb=True)
    assert r.ground != dp.STAIRS_DOWN


def test_the_lab_case_read_the_way_depth_node_reads_it_is_not_stairs_down():
    # Gazebo imu_lost run 3: a climbing pitch was found, then no floor plane for longer than the
    # hold; the chair is still nose up on the top steps
    hold = dp.PitchHold()
    hold.pitch(0.0, NOSE_UP)
    pitch = hold.pitch(1.0, None)
    r = dp.read_ground(
        nose_up_over_a_flight(), CAM, chair_pitch_rad=pitch, after_climb=hold.after_climb
    )
    assert pitch == 0.0 and hold.after_climb and r.ground != dp.STAIRS_DOWN


def test_with_its_pitch_known_the_same_view_is_read_as_before():
    image = nose_up_over_a_flight()
    assert dp.read_ground(image, CAM, chair_pitch_rad=NOSE_UP).ground not in (
        dp.STAIRS_DOWN,
        dp.DROP,
    )


@pytest.mark.parametrize("at", [0.8, 1.2, 1.5])
def test_after_a_climb_stairs_down_seen_from_level_ground_are_still_stairs_down(at):
    r = dp.read_ground(render(stairs(at, -0.17)), CAM, after_climb=True)
    assert r.ground == dp.STAIRS_DOWN
    assert r.distance_m == pytest.approx(at, abs=0.1)


@pytest.mark.parametrize("ground", [step(0.8, -0.3), step(0.6, -0.6), step(2.0, -1.0)])
def test_after_a_climb_a_drop_is_still_a_drop(ground):
    assert dp.read_ground(render(ground), CAM, after_climb=True).ground == dp.DROP


def test_the_hold_says_when_it_ran_out_after_a_climb():
    hold = dp.PitchHold()
    assert hold.pitch(0.0, None) == 0.0 and not hold.after_climb  # nothing held: level as before
    assert hold.pitch(0.1, -0.5) == -0.5 and not hold.after_climb
    assert hold.pitch(0.3, None) == -0.5 and not hold.after_climb  # held
    assert hold.pitch(0.9, None) == 0.0 and hold.after_climb  # ran out on a nose-up pitch
    assert hold.pitch(1.5, None) == 0.0 and hold.after_climb  # until a pitch is found
    assert hold.pitch(1.6, 0.0) == 0.0 and not hold.after_climb  # level ground found
    hold.pitch(2.0, 0.5)  # nose down: not a climb
    assert hold.pitch(3.0, None) == 0.0 and not hold.after_climb


# ---- #314 (Waqas): a level chair at the top of a flight down, with the IMU lost. The floor plane
# is not found once the edge is within about 0.6 m (the bottom rows see it), so nothing is known
# of the pitch there. Read the way depth_node reads it (PitchHold, FlightMemory, frame by frame on
# the way in), that must still be stairs down. The flights 0.10/0.40 and 0.17/0.30 are ones that
# read UNKNOWN on bc350d9.

FLIGHTS = [(0.15, 0.28), (0.17, 0.25), (0.20, 0.25), (0.10, 0.40), (0.17, 0.30)]


def as_depth_node(image, cam, hold, memory, now):
    pitch = hold.pitch(now, dp.floor_pitch(image, cam))
    return memory.read(image, cam, chair_pitch_rad=pitch, now_s=now, after_climb=hold.after_climb)


def top_past_the_blind_zone(cam, rise, run, at):
    """With the sim camera 0.3 m before the 0.20/0.25 flight, the camera sees two risers' drop
    and then the third: a first step down taller than a riser is a drop (#310). Its hidden risers
    put the top 0.55 m ahead, past the blind zone (0.53 m), so _flight_from_the_top does not vouch
    for it and it stays a drop at 0 m. No bound there tells it from a ledge with a landing: their
    tops land at 0.52 to 0.56 m too (review of #310). The flight is read stairs down from 1.15 m,
    so the chair has asked before; after the yes this drop stops it at the top, never lets it on."""
    return cam is SIM_CAM and (rise, run) == (0.20, 0.25) and at == 0.3


@pytest.mark.parametrize("rise, run", FLIGHTS)
@pytest.mark.parametrize(
    "cam, rows, cols", [(CAM, ROWS, COLS), (SIM_CAM, 240, 320)], ids=["cam", "sim"]
)
def test_a_level_flight_down_0_2_to_0_5_m_ahead_read_as_depth_node_does_is_stairs_down(
    rise, run, cam, rows, cols
):
    hold, memory, unseen, ahead = dp.PitchHold(), dp.FlightMemory(), 0, False
    for t in range(27):  # from 1.5 m in, 0.05 m a frame at 10 Hz
        at = round(1.5 - 0.05 * t, 2)
        image = render(stairs(at, -rise, run=run), cam=cam, rows=rows, cols=cols)
        r = as_depth_node(image, cam, hold, memory, 0.1 * t)
        ahead |= r.ground == dp.STAIRS_DOWN and at > 0.6  # read ahead: the chair asks first
        if at > 0.5:
            continue
        unseen += dp.floor_pitch(image, cam) is None
        if top_past_the_blind_zone(cam, rise, run, at):
            assert r.ground == dp.DROP and r.distance_m == 0.0, (at, r)
        else:
            assert r.ground == dp.STAIRS_DOWN, (at, r)
    assert ahead and unseen  # the case: no floor plane


@pytest.mark.parametrize("rise, run", FLIGHTS)
def test_a_level_chair_driving_in_with_no_imu_stops_half_a_metre_before_a_flight_down(rise, run):
    # Waqas's drive-in: depth reports as depth_node sends them (UNKNOWN at trust 0), the camera
    # says FLAT, no motion reports; the chair goes 0.035 m a tick unless stopped. #284 stops
    # 0.5 m before the edge; bc350d9 stopped 0.36 to 0.46 m before it on the last two flights.
    core, hold, memory = DecisionCore(), dp.PitchHold(), dp.FlightMemory()
    rng, edge, stopped_at = np.random.default_rng(0), 2.0, None
    for i in range(60):
        now = 100.0 + 0.1 * i
        image = syn.noisy(render(stairs(edge, -rise, run=run)), rng)
        r = as_depth_node(image, CAM, hold, memory, now)
        trust = 0.0 if r.ground == dp.UNKNOWN else 0.9
        core.on_ground(
            GroundReport(now, trust, Source.DEPTH_CAMERA, Ground(r.ground), r.distance_m)
        )
        core.on_ground(GroundReport(now, 0.9, Source.CAMERA, Ground.FLAT))
        if core.tick(now).stop:
            stopped_at = edge if stopped_at is None else stopped_at
        else:
            assert stopped_at is None, "a stop at the edge was let go"
            edge -= 0.035
    assert stopped_at is not None and stopped_at >= 0.49


def test_the_cores_hole_is_the_3d_cameras_hole():
    """The core takes a change read HOLE_M past where the ground seen ends for a drop: the same gap
    the 3D camera's reader counts as a hole (review of #336). The core does not import perception,
    so the two numbers are kept equal here."""
    assert dp.Settings().hole_m == HOLE_M


def unread_floor(image, cam, lo, hi):
    """The frame with the floor rows between lo and hi ahead given no reading (dark, glossy)."""
    out = image.copy()
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    for v in range(image.shape[0]):
        z = image[v, image.shape[1] // 2]
        yn = (v - cam.cy) / cam.fy
        if (
            np.isfinite(z)
            and lo <= z * (c - yn * s) < hi
            and abs(cam.height_m - z * (yn * c + s)) < 0.01
        ):
            out[v, :] = np.nan
    return out


@pytest.mark.parametrize("height", [0.08, 0.15, -0.15])
@pytest.mark.parametrize("at, gap", [(1.0, 0.15), (1.2, 0.2), (1.6, 0.25)])
def test_a_curb_behind_a_patch_of_unread_floor_is_a_curb_from_the_patch_on(height, at, gap):
    """Only a fall was a step across floor the camera could not read; a curb up behind a dark
    patch read FLAT (8 cm) or low (15 cm). Up or down, it is now a curb of its height, from where
    the patch starts."""
    cam = dp.Camera.from_fov(320, 240, 1.2, 0.945, 0.6)
    image = unread_floor(render(step(at, height), cam=cam, rows=240, cols=320), cam, at - gap, at)
    r = dp.read_ground(image, cam)
    assert r.ground == dp.CURB
    assert r.distance_m == pytest.approx(at - gap, abs=0.06)
    assert r.step_height_m == pytest.approx(abs(height), abs=0.01)


def test_a_flight_up_behind_a_patch_of_unread_ground_is_still_stairs_up():
    """A patch with no reading over the first riser and most of its tread: the rise across it is
    the next riser's too, taller than one riser. It is neither a curb nor a wall: stairs up, as
    before the rise across such a patch counted (review of #454)."""
    cam = dp.Camera.from_fov(320, 240, 1.2, 0.945, 0.6)
    image = render(stairs(1.0, 0.17), cam=cam, rows=240, cols=320)
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    for v in range(image.shape[0]):
        z = image[v, image.shape[1] // 2]
        if np.isfinite(z) and 1.0 <= z * (c - (v - cam.cy) / cam.fy * s) < 1.25:
            image[v, :] = np.nan
    assert dp.read_ground(image, cam).ground == dp.STAIRS_UP
