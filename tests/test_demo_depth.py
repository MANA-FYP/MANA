"""Depth from the camera image (#131): the scale set from the floor, the ground read from it, the
nearest thing in the path, and box distances. The depth images are rendered by
mana_perception.synthetic, then spoiled the way a monocular model spoils them: the scale off by up
to 20 percent, a gradual warp and noise. No model is needed: a stand-in returns the rendered image.
"""

import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_perception"))

from mana_perception.depth import CURB, DROP, FLAT, STAIRS_UP  # noqa: E402

from demo import depth as dz  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

COLS, ROWS = 350, 266  # the model's output for a 4:3 frame at size 266
MOUNT = dz.Mount(height_m=1.2, long_fov_deg=66.0)
PITCH = math.radians(30)


def scene(ground, pitch=PITCH, scale=1.0, warp=0.0, noise=0.0, seed=0):
    cam = MOUNT.camera(COLS, ROWS, pitch)
    img = syn.render(ground, cam, ROWS, COLS)
    rng = np.random.default_rng(seed)
    rows = np.linspace(-1, 1, ROWS)[:, None]
    img = img * scale * (1 + warp * rows) * (1 + rng.normal(0, noise, img.shape))
    return np.where(np.isfinite(img), img, 20.0)  # a model always answers: far, not missing


def wall(at):
    return lambda x: np.where(x >= at, 3.0, 0.0)


# ---- the camera's tilt from the phone


@pytest.mark.parametrize(
    "gravity, degrees",
    [((0, 9.81, 0), 0), ((0, 0, 9.81), 90), ((0, 8.5, 4.9), 30), ((0, 9.81, -1.7), -10)],
)
def test_the_camera_tilt_from_gravity(gravity, degrees):
    assert math.degrees(dz.camera_pitch(*gravity)) == pytest.approx(degrees, abs=0.5)


def test_no_tilt_from_a_phone_in_free_fall():
    assert dz.camera_pitch(0.1, 0.2, 0.3) is None


# ---- the scale from the floor


@pytest.mark.parametrize("scale", [0.8, 1.0, 1.2])
def test_the_floor_sets_the_scale(scale):
    cam = MOUNT.camera(COLS, ROWS, PITCH)
    found = dz.floor_scale(scene(syn.flat, scale=scale, noise=0.02), cam)
    assert found * scale == pytest.approx(1.0, abs=0.02)


def test_no_scale_when_the_floor_is_not_in_view():
    up = math.radians(-20)  # looking up: the bottom row meets the floor about 10 m off
    cam = MOUNT.camera(COLS, ROWS, up)
    assert dz.floor_scale(scene(syn.flat, pitch=up), cam) is None
    seen = dz.Reader(MOUNT).read(scene(syn.flat, pitch=up), up)
    assert seen.reading is None and seen.why == "tilt the camera down to the floor"


def test_a_camera_held_nearly_level_still_sees_the_floor():
    # the real phone frames were taken 4 to 20 degrees down (docs/results.md, #131)
    low = math.radians(8)
    cam = MOUNT.camera(COLS, ROWS, low)
    assert dz.floor_scale(scene(syn.flat, pitch=low, scale=1.2), cam) * 1.2 == pytest.approx(
        1.0, abs=0.02
    )


@pytest.mark.parametrize(
    "pitch_deg, row, ahead", [(30, 132.5, 1.2 / math.tan(math.radians(30))), (0, 132.5, None)]
)
def test_the_floor_under_an_image_row(pitch_deg, row, ahead):
    cam = MOUNT.camera(COLS, ROWS, math.radians(pitch_deg))
    got = dz.floor_at(cam, row)  # the middle row looks along the optical axis
    assert got == (None if ahead is None else pytest.approx(ahead, abs=0.01))


def test_no_scale_when_the_bottom_of_the_picture_is_not_a_floor():
    cam = MOUNT.camera(COLS, ROWS, PITCH)
    rng = np.random.default_rng(1)
    clutter = rng.uniform(0.5, 4.0, (ROWS, COLS))  # a cluttered table, not a plane
    assert dz.floor_scale(clutter, cam) is None


# ---- the scale is learned from level floor, then held


def reader_on(pitch=PITCH, **error):
    """A reader that has learned its scale from three frames of level floor with this error."""
    r = dz.Reader(MOUNT)
    for seed in range(3):
        r.read(scene(syn.flat, pitch=pitch, seed=10 + seed, **error), pitch)
    assert r.held is not None
    return r


def test_no_reading_until_the_scale_is_learned_from_level_floor():
    r = dz.Reader(MOUNT)
    for _ in range(2):
        seen = r.read(scene(syn.flat, scale=1.2), PITCH)
        assert seen.reading is None and seen.why == "learning the scale: point at level floor"
    assert r.read(scene(syn.flat, scale=1.2), PITCH).reading is None  # the third one learns it
    assert r.held == pytest.approx(1 / 1.2, abs=0.01)
    assert r.read(scene(syn.flat, scale=1.2), PITCH).reading.ground == FLAT


def test_an_edge_at_the_bottom_of_the_picture_does_not_teach_the_scale():
    r = dz.Reader(MOUNT)
    for _ in range(5):
        r.read(scene(syn.step(0.9, -0.3)), PITCH)  # the bottom rows straddle the edge
    assert r.held is None


def scene_from(height, ground, pitch=PITCH):
    """What a model in metres sees from a camera really at `height`, whatever the mount says."""
    cam = dz.Mount(height_m=height, long_fov_deg=66.0).camera(COLS, ROWS, pitch)
    img = syn.render(ground, cam, ROWS, COLS)
    return np.where(np.isfinite(img), img, 20.0)


def test_a_phone_held_low_teaches_no_scale_and_still_measures_what_is_ahead():
    # sitting on the floor, phone in hand at 0.49 m, a cupboard 0.46 m away (#180): the floor
    # learned as if at the mount's 1.2 m put the cupboard at 1.13 m
    r = dz.Reader(MOUNT)
    for _ in range(5):
        seen = r.read(scene_from(0.49, wall(0.46)), PITCH)
        assert seen.reading is None and seen.why.startswith("phone held 0.5 m above the floor")
    assert r.held is None
    assert seen.ahead_m == pytest.approx(0.46, abs=0.05)


def test_a_camera_mounted_low_is_not_taken_for_a_phone_held_low():
    # a rover's camera at 0.5 m, with --camera-height 0.5: its floor is where the mount says
    low = dz.Mount(height_m=0.5, long_fov_deg=66.0)
    r = dz.Reader(low)
    for _ in range(3):
        r.read(scene_from(0.5, syn.flat), PITCH)
    assert r.held == pytest.approx(1.0, abs=0.02)
    assert r.read(scene_from(0.5, syn.flat), PITCH).reading.ground == FLAT


def test_a_drop_farther_off_still_teaches_it_the_bottom_rows_are_floor():
    r = dz.Reader(MOUNT)
    for _ in range(3):
        r.read(scene(syn.step(2.0, -1.0), scale=1.2), PITCH)
    assert r.held == pytest.approx(1 / 1.2, abs=0.02)


@pytest.mark.parametrize(
    "drop, at, kinds", [(-0.17, 0.37, (CURB,)), (-0.12, 0.37, (CURB,)), (-0.20, 0.55, (CURB, DROP))]
)
def test_standing_at_a_kerb_the_held_scale_does_not_follow_the_lower_floor(drop, at, kinds):
    # Waqas's rows on #142: the floor past a kerb is a plane at the camera's tilt too; followed,
    # the held scale walked down onto it and the kerb read flat after 2 to 5 s
    r = reader_on()
    held = r.held
    kerb = scene(syn.step(at, drop))
    for _ in range(25):
        seen = r.read(kerb, PITCH)
    assert seen.reading.ground in kinds
    assert r.held == pytest.approx(held, abs=1e-9)


def test_the_floor_plane_must_have_the_cameras_own_tilt():
    cam = MOUNT.camera(COLS, ROWS, PITCH)
    assert dz.floor_plane(scene(syn.flat, scale=1.3, noise=0.01), cam)
    wrong = MOUNT.camera(COLS, ROWS, math.radians(45))  # the phone says 45, the picture is 30 down
    assert not dz.floor_plane(scene(syn.flat), wrong)


# Waqas's rows on #138: an edge closer than the bottom of the picture. Scaling each frame to its
# own bottom rows read every one of them as level floor.
BLIND = [(30, -0.17, 0.37), (30, -1.0, 0.37), (30, -0.5, 0.55), (45, -1.0, 0.15)]


@pytest.mark.parametrize("scale", [1.0, 1.2])
@pytest.mark.parametrize("pitch_deg, height, at", BLIND)
def test_an_edge_in_the_blind_zone_is_not_level_floor(pitch_deg, height, at, scale):
    pitch = math.radians(pitch_deg)
    r = reader_on(pitch, scale=scale)
    seen = r.read(scene(syn.step(at, height), pitch=pitch, scale=scale), pitch)
    assert seen.reading.ground in (CURB, DROP) and seen.reading.distance_m == 0.0


def test_with_the_held_scale_a_little_off_an_edge_down_is_still_a_drop_at_0_m():
    # the held scale 10 % off and the reader's own check not firing: the frame's own floor
    # scale, much smaller than the held one, still says the floor is lower
    r = reader_on()
    r.held *= 1.1
    seen = r.read(scene(syn.step(0.37, -1.0)), PITCH)
    assert (seen.reading.ground, seen.reading.distance_m) == (DROP, 0.0)


def test_a_new_scene_is_learned_again_after_walking_on():
    r = reader_on(scale=1.0)
    outdoors = scene(syn.flat, scale=1.4)  # the model reads this scene 40 % farther
    assert r.read(outdoors, PITCH, steps=0).reading.ground == DROP  # stop: it could be an edge
    assert r.read(outdoors, PITCH, steps=2).reading.ground == DROP  # still in the blind zone
    r.read(outdoors, PITCH, steps=4)  # four steps on, no edge was there: learn again
    for steps in (5, 6):
        r.read(outdoors, PITCH, steps=steps)
    assert r.held == pytest.approx(1 / 1.4, abs=0.02)
    assert r.read(outdoors, PITCH, steps=7).reading.ground == FLAT


def test_after_starting_again_a_new_scene_is_learned_again_after_walking_on():
    """Starting again makes a new track, so its steps go back to 0 while the depth reader is kept.
    The reader counted the steps since the frames began to differ from the old walk's count, so
    every level frame read as a drop until the old count was walked again (#490)."""
    r = reader_on(scale=1.0)
    outdoors = scene(syn.flat, scale=1.4)
    assert r.read(outdoors, PITCH, steps=300).reading.ground == DROP  # 300 steps into a walk
    assert r.read(outdoors, PITCH, steps=0).reading.ground == DROP  # started again: 0 steps
    r.read(outdoors, PITCH, steps=4)  # four steps on, no edge was there: learn again
    for steps in (5, 6):
        r.read(outdoors, PITCH, steps=steps)
    assert r.held == pytest.approx(1 / 1.4, abs=0.02)
    assert r.read(outdoors, PITCH, steps=7).reading.ground == FLAT


# ---- the ground, with the model's scale off


ERRORS = [
    {"scale": 0.8},
    {"scale": 1.2},
    {"warp": 0.05},
    {"warp": -0.05},
    {"scale": 1.2, "warp": 0.05, "noise": 0.05},
]


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize("pitch_deg", [20, 30, 45])
@pytest.mark.parametrize(
    "ground, kind, at",
    [
        (syn.flat, FLAT, None),
        (syn.step(1.8, 0.12), CURB, 1.8),
        (syn.stairs(2.0, 0.17), STAIRS_UP, 2.0),
        (syn.stairs(2.0, -0.17), DROP, 2.0),  # the lower steps are hidden: a drop at the edge
        (syn.step(2.0, -1.0), DROP, 2.0),
    ],
)
def test_the_ground_is_read_through_the_models_errors(ground, kind, at, pitch_deg, error):
    pitch = math.radians(pitch_deg)
    seen = reader_on(pitch, **error).read(scene(ground, pitch=pitch, **error), pitch)
    assert seen.reading.ground == kind
    if at is None:
        assert math.isnan(seen.reading.distance_m)
    else:
        assert seen.reading.distance_m == pytest.approx(at, abs=0.25)


def test_without_the_floor_scale_a_tenth_off_breaks_the_reading():
    # why the scale is set from the floor: the ground reader compares with the camera height
    from mana_perception.depth import read_ground

    cam = MOUNT.camera(COLS, ROWS, PITCH)
    assert read_ground(scene(syn.flat, scale=1.1), cam).ground != FLAT
    assert reader_on(scale=1.1).read(scene(syn.flat, scale=1.1), PITCH).reading.ground == FLAT


# ---- what stands in the path


@pytest.mark.parametrize("at", [1.0, 2.0, 3.0])
def test_a_wall_ahead_is_measured(at):
    seen = reader_on(scale=1.15, noise=0.02).read(scene(wall(at), scale=1.15, noise=0.02), PITCH)
    assert seen.ahead_m == pytest.approx(at, abs=0.15)


def test_nothing_stands_in_the_path_of_a_floor_or_a_curb():
    assert reader_on(noise=0.02).read(scene(syn.flat, noise=0.02), PITCH).ahead_m is None
    assert reader_on().read(scene(syn.step(1.8, 0.12)), PITCH).ahead_m is None


def test_the_distance_of_a_box_is_the_depth_in_its_middle():
    level = MOUNT.camera(COLS, ROWS, 0.0)  # level, so the distance ahead is the depth
    depth = np.full((ROWS, COLS), 5.0)
    depth[100:200, 150:200] = 2.0  # the object
    from demo.vision import Detection

    # the frame is 480 x 360; the box is a little wider than the object, as boxes are
    det = Detection(
        "person", 0.9, 150 * 480 / COLS, 90 * 360 / ROWS, 205 * 480 / COLS, 205 * 360 / ROWS
    )
    assert dz.box_distance(dz.Seen(depth, 1.0, None, cam=level), det, 480, 360) == 2.0
    # the model's own metres are not used for a distance: only once scaled to the floor
    assert dz.box_distance(dz.Seen(depth, None, None, cam=level), det, 480, 360) is None


def test_the_distance_of_a_box_is_along_the_floor_not_along_the_tilted_camera():
    seen = reader_on(scale=1.2).read(scene(wall(2.5), scale=1.2), PITCH)
    from demo.vision import Detection

    on_the_wall = Detection("door", 0.9, 200, 20, 280, 160)  # above the middle of a 480 x 360 frame
    assert dz.box_distance(seen, on_the_wall, 480, 360) == pytest.approx(2.5, abs=0.1)


def test_the_depth_picture_is_a_jpeg():
    assert dz.colour(scene(syn.flat))[:2] == b"\xff\xd8"


# ---- through the server, with a stand-in for the model


class RenderedDepth:
    """Stands in for the depth model: level floor for the first frames, then this ground, all
    20 percent too far."""

    def __init__(self, ground, flat_first=3):
        self.flat, self.image = scene(syn.flat, scale=1.2), scene(ground, scale=1.2, noise=0.01)
        self.left = flat_first

    def estimate(self, jpeg):
        self.left -= 1
        return self.flat if self.left >= 0 else self.image


def tilted_30(phone):
    g = 9.81
    return phone.send_json(
        {"type": "motion", "ax": 0.0, "ay": g * math.cos(PITCH), "az": g * math.sin(PITCH)}
    )


def test_a_drop_seen_by_the_camera_reaches_the_decision_core():
    pytest.importorskip("aiohttp")
    from mana_core.decision import Ground, Source
    from test_demo_server import jpeg, run, snapshot_where, with_clients

    async def go(client, phone, dash):
        async def drain(ws):  # the phone reads what it is sent, or the server's sends back up
            async for _ in ws:
                pass

        reader = asyncio.create_task(drain(phone))
        await tilted_30(phone)
        for _ in range(100):  # frames until the scale is learned and the drop has held 3 images
            await phone.send_bytes(b"\x01" + jpeg())
            await asyncio.sleep(0.05)
            if Source.CAMERA in client.app["mw"].core.ground:
                break
        snap = await snapshot_where(
            dash, lambda s: (s.get("depth") or {}).get("ground") == "drop", tries=400
        )
        view = snap["depth"]
        assert view["ground"] == "drop" and view["distance_m"] == pytest.approx(2.0, abs=0.25)
        assert view["pitch_deg"] == 30 and view["scale"] == pytest.approx(1 / 1.2, abs=0.03)
        assert snap["models"]["depth"] is True
        held = client.app["mw"].core.ground[Source.CAMERA]
        assert held.ground == Ground.DROP  # the camera's own report, not a second sensor
        r = await client.get("/depth.jpg")
        assert r.status == 200 and (await r.read())[:2] == b"\xff\xd8"
        reader.cancel()

    run(with_clients(go, depth=RenderedDepth(syn.step(2.0, -1.0)), mount=MOUNT, depth_ground=True))


class TwoPeople:
    """A near person and a far one, in a 480 x 360 frame."""

    def detect(self, jpeg):
        from demo.vision import Detection

        near = Detection("person", 0.9, 200, 20, 300, 340)
        far = Detection("person", 0.9, 20, 150, 50, 230)
        return [far, near], 480, 360


def test_the_core_hears_the_nearest_obstacle_of_a_frame_last():
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        mw = client.app["mw"]
        for _ in range(200):  # frame after frame: beyond the stop distance, 3 in a row are told
            await phone.send_bytes(b"\x01" + jpeg())
            if Source.DETECTOR in mw.core.obstacles:
                break
            await asyncio.sleep(0.1)
        found = [d["distance_m"] for d in mw.detections]
        assert mw.core.obstacles[Source.DETECTOR].distance_m == pytest.approx(min(found), abs=0.01)

    run(with_clients(go, detector=TwoPeople()))


def vision_estimate():
    from demo.vision import Detection, to_obstacles

    return to_obstacles([Detection("person", 0.9, 200, 20, 280, 160)], 480, 360)[0].distance_m


def test_with_depth_the_obstacle_distance_is_measured_not_estimated():
    pytest.importorskip("aiohttp")
    from test_demo_server import jpeg, run, with_clients

    class OnePerson:
        def detect(self, jpeg):
            from demo.vision import Detection

            return [Detection("person", 0.9, 200, 20, 280, 160)], 480, 360

    class PersonAt3m(RenderedDepth):
        def __init__(self):
            super().__init__(wall(3.0))  # a person as wide as a wall, 3 m ahead

    async def go(client, phone, dash):
        mw = client.app["mw"]
        await tilted_30(phone)

        def person():
            return [d["distance_m"] for d in mw.detections if d["label"] == "person"]

        for _ in range(200):  # frames until one is analysed after the depth has arrived
            await phone.send_bytes(b"" + jpeg())
            await asyncio.sleep(0.05)
            if person() and person()[-1] == pytest.approx(3.0, abs=0.15):
                break
        assert person()[-1] == pytest.approx(3.0, abs=0.15)  # the box height says otherwise
        assert vision_estimate() != pytest.approx(3.0, abs=0.5)

    run(with_clients(go, detector=OnePerson(), depth=PersonAt3m(), mount=MOUNT))


def test_with_depth_farther_than_the_box_says_the_nearer_box_estimate_is_kept():
    # under 2 m the depth model read people 1.5 times too far on real SANPO walks (#88)
    pytest.importorskip("aiohttp")
    from test_demo_server import jpeg, run, with_clients

    from demo.vision import Detection, to_obstacles

    close = Detection("person", 0.9, 200, 20, 280, 330)  # tall: about 2 m by its height

    class OnePerson:
        def detect(self, jpeg):
            return [close], 480, 360

    class WallAt6m(RenderedDepth):
        def __init__(self):
            super().__init__(wall(6.0))

    async def go(client, phone, dash):
        mw, depth, kept = client.app["mw"], client.app["depth"], []
        await tilted_30(phone)
        for _ in range(200):  # frames until the depth has arrived, then 20 more
            await phone.send_bytes(b"" + jpeg())
            await asyncio.sleep(0.05)
            if depth["seen"] is not None:
                kept += [d["distance_m"] for d in mw.detections if d["label"] == "person"]
                if len(kept) >= 20:
                    break
        focal = MOUNT.camera(480, 360, 0.0).fx  # the phone camera, as the server takes it
        estimate = to_obstacles([close], 480, 360, focal_px=focal)[0].distance_m
        measured = dz.box_distance(depth["seen"], close, 480, 360)
        assert measured > estimate + 0.1  # the depth says farther (2.14 m against 2.03 m)
        assert kept and max(kept) == pytest.approx(estimate, abs=0.01)

    run(with_clients(go, detector=OnePerson(), depth=WallAt6m(), mount=MOUNT))


def test_the_shape_of_the_depth_reaches_the_core_only_when_asked():
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        async def drain(ws):
            async for _ in ws:
                pass

        reader = asyncio.create_task(drain(phone))
        await tilted_30(phone)
        for _ in range(100):
            await phone.send_bytes(b"" + jpeg())
            await asyncio.sleep(0.05)
            if (client.app["depth"].get("view") or {}).get("ground") == "drop":
                break
        assert client.app["depth"]["view"]["ground"] == "drop"  # read and shown
        assert Source.CAMERA not in client.app["mw"].core.ground  # but not sent
        reader.cancel()

    run(with_clients(go, depth=RenderedDepth(syn.step(2.0, -1.0)), mount=MOUNT))


# ---- a glossy floor: highlights are left out, and a drop must hold for 3 images


def glossy(ground=syn.flat, seed=0):
    """A floor with mirrored ceiling lights: bright blobs where the model says far (20 m), across
    the path and beside it. Returns the depth and the mask of the blobs."""
    img = scene(ground, scale=1.2, noise=0.01, seed=seed)
    mask = np.zeros(img.shape, bool)
    for r0, r1, c0, c1 in [(60, 170, 110, 250), (190, 215, 100, 260), (225, 245, 80, 140)]:
        mask[r0:r1, c0:c1] = True
    return np.where(mask, 20.0, img), mask


def test_highlights_in_a_glossy_floor_are_not_a_drop_once_masked_out():
    plain = reader_on(scale=1.2)
    assert plain.read(glossy()[0], PITCH).reading.ground == DROP  # as it was: a false drop
    masked = reader_on(scale=1.2)
    for seed in range(3):  # and in every frame of a few, not by luck of one
        depth, mask = glossy(seed=seed)
        assert masked.read(depth, PITCH, glare=mask).reading.ground == FLAT


def test_a_real_drop_is_still_a_drop_with_highlights_beside_it():
    depth = scene(syn.step(2.0, -1.0), scale=1.2, noise=0.01)
    mask = np.zeros(depth.shape, bool)
    mask[100:240, 0:70] = mask[100:240, 280:] = True  # lights beside the path
    depth = np.where(mask, 20.0, depth)
    seen = reader_on(scale=1.2).read(depth, PITCH, glare=mask)
    assert seen.reading.ground == DROP and seen.reading.distance_m == pytest.approx(2.0, abs=0.3)


@pytest.mark.parametrize("drop", [-0.5, -1.0])
def test_a_white_step_in_the_path_is_not_filled_in_over_its_edge(drop):
    """A white tile or step across the middle: its depth is its own, not a mirrored light's, so
    its edge is kept and read as a drop at 2 m."""
    step = scene(syn.step(2.0, drop), scale=1.2, noise=0.01)
    flat = scene(syn.flat, scale=1.2)
    mask = np.zeros(step.shape, bool)
    mask[:, 100:250] = step[:, 100:250] > flat[:, 100:250] * 1.05  # the lower surface, in white
    strip = mask[:, 122:227]
    assert 0.2 <= strip.any(axis=1).mean() <= 0.55  # of the central strip's rows
    seen = reader_on(scale=1.2).read(step, PITCH, glare=mask)
    assert seen.reading.ground == DROP and seen.reading.distance_m == pytest.approx(2.0, abs=0.3)
    assert np.array_equal(dz.fill_glare(step, mask), step)


def test_a_floor_that_is_bright_all_over_is_not_filled_in():
    depth = scene(syn.step(2.0, -1.0), scale=1.2, noise=0.01)
    assert np.array_equal(dz.fill_glare(depth, np.ones(depth.shape, bool)), depth)
    seen = reader_on(scale=1.2).read(depth, PITCH, glare=np.ones(depth.shape, bool))
    assert seen.reading.ground == DROP  # a real drop in a blown-out picture still stops


def test_the_glare_mask_finds_bright_white_pixels_only():
    import io

    from PIL import Image

    im = Image.new("RGB", (80, 60), (90, 60, 40))  # a brown floor
    im.paste((255, 255, 250), (30, 20, 40, 30))  # a mirrored light
    im.paste((255, 40, 40), (60, 40, 70, 50))  # something bright but red
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    mask = dz.glare_mask(buf.getvalue(), 60, 80)
    assert mask[25, 35] and not mask[45, 65] and not mask[5, 5]


def test_the_glare_fill_limit_is_pinned():
    """The stated limit of fill_glare: a glare pixel reading over GLARE_FAR_X times the depth
    beside it is filled, even if it is the white far side of a real drop; under it, it is kept.
    A change to GLARE_FAR_X shows up here."""
    assert dz.GLARE_FAR_X == 2.0
    depth = np.ones((2, 40))
    depth[0, 15:20], depth[1, 15:20] = 2.1, 1.9  # over and under twice the depth beside
    mask = np.zeros(depth.shape, bool)
    mask[:, 15:20] = True
    out = dz.fill_glare(depth, mask)
    assert np.allclose(out[0, 15:20], 1.0) and np.allclose(out[1, 15:20], 1.9)


def bright_doorway():
    """A wall 2 m ahead with an open doorway across the path, bright (sunlit) and reading the
    floor beyond it. Returns the depth and the doorway's bright pixels."""
    w, f = scene(wall(2.0), scale=1.2), scene(syn.flat, scale=1.2)
    door = np.zeros(w.shape[1], bool)
    door[95:255] = True
    mask = np.zeros(w.shape, bool)
    mask[:, door] = f[:, door] > w[:, door] * 1.05
    return np.where(door[None, :], f, w), mask


def test_a_bright_open_doorway_is_filled_as_a_wall_so_the_glare_fill_is_opt_in():
    """Review of #276 (komail0): a bright doorway between near frames fits the glare rule and is
    filled to the frames' distance, a wall that is not there. This limit is why the fill is off
    unless --depth-glare is given."""
    depth, mask = bright_doorway()
    assert reader_on(scale=1.2).read(depth, PITCH).ahead_m is None  # the way through is open
    filled = reader_on(scale=1.2).read(depth, PITCH, glare=mask).ahead_m
    assert filled == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("asked", [False, True])
def test_the_server_leaves_glare_in_unless_asked(asked, monkeypatch):
    pytest.importorskip("aiohttp")
    from test_demo_server import jpeg

    from demo import server

    called = []
    monkeypatch.setattr(dz, "glare_mask", lambda *a: called.append(1) or None)
    app = server.build_app(depth=RenderedDepth(syn.flat), mount=MOUNT, depth_glare=asked)
    app["mw"].gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    server.depth_step(app, jpeg())
    assert bool(called) == asked


def test_a_far_drop_is_sent_when_two_of_the_last_three_images_say_it():
    hold = dz.Persist(2, 3)
    assert [hold.ok(DROP, t * 0.08, 4.0) for t in range(3)] == [False, True, True]
    assert hold.ok(FLAT, 0.24)  # anything else is sent at once
    assert hold.ok(DROP, 0.32, 4.0)  # still 2 of the last 3
    assert hold.ok(FLAT, 0.40) and hold.ok(FLAT, 0.48)
    assert not hold.ok(dz.dp.STAIRS_DOWN, 0.56, 4.0)  # one stray image changes nothing
    hold.ok(FLAT, 0.64)
    assert hold.ok(DROP, 5.0, 4.0)  # after a long gap there is nothing to wait for: sent
    assert hold.ok(FLAT, 5.08) and hold.ok(FLAT, 5.16)
    assert not hold.ok(DROP, 5.24, 4.0)  # a stray one between images that come fast: held


def test_at_under_one_image_a_second_a_far_drop_is_never_held():
    """Review of #276 (komail0): with images over 1 s apart the hold started over on each, so a
    drop beyond the core's stop distance was never sent and its early slow-down was lost."""
    hold = dz.Persist(2, 3)
    sent = [hold.ok(DROP, t * 1.5, 4.0, near_m=2.6) for t in range(5)]
    assert sent == [False] + [True] * 4  # the first image of all waits for one more, as before


def test_a_far_drop_that_flickers_is_still_sent_from_its_second_image():
    for between in (FLAT, dz.dp.UNKNOWN, None):
        hold = dz.Persist(2, 3)
        seq = [DROP, between] * 4
        results = [hold.ok(g, i * 0.08, 4.0) for i, g in enumerate(seq)]
        assert results == [False, True] + [True, True] * 3  # every drop image after the first


def test_a_near_drop_or_one_with_no_distance_is_sent_at_once():
    hold = dz.Persist(2, 3)
    assert hold.ok(DROP, 0.0, 1.5, near_m=2.6)
    assert hold.ok(FLAT, 0.08) and hold.ok(FLAT, 0.16) and hold.ok(DROP, 0.24, math.nan)
    assert hold.ok(FLAT, 0.32) and hold.ok(FLAT, 0.40)
    assert not hold.ok(DROP, 0.48, 2.7, near_m=2.6)  # beyond the core's stop distance: held


def test_the_hold_is_80_ms_at_12_and_a_half_frames_per_second():
    hold = dz.Persist(2, 3)
    times = [i / 12.5 for i in range(5)]
    first = next(t for t in times if hold.ok(DROP, t, 4.0))
    assert first == pytest.approx(0.08)


class FlickeringDrop:
    """Stands in for the depth model: level floor for three images, then a real 1 m step down
    `at` m ahead that the model gets on only 1 image in `every` (from image `phase` on), as one
    does when it loses an edge; `pace` m nearer on each image when walking in."""

    def __init__(self, at=1.5, every=2, phase=0, pace=0.0):
        self.flat = scene(syn.flat, scale=1.2)
        self.at, self.every, self.phase, self.pace = at, every, phase, pace
        self.n = 0

    def ahead_m(self, i):
        return self.at - self.pace * i

    def estimate(self, jpeg):
        self.n += 1
        i = self.n - 4  # images since the level ones
        if i < 0 or (i - self.phase) % self.every:
            return self.flat
        return scene(syn.step(self.ahead_m(i), -1.0), scale=1.2, noise=0.01)


def walker_stops(depth, hold=True, images=12):
    """The core's stop after each image of `depth`, through the real depth_step on foot with
    --depth-ground at 12.5 images a second. hold=False: every drop image is sent, as on main."""
    from test_demo_server import jpeg

    from demo import server
    from demo.middleware import Middleware

    t = [0.0]
    mw = Middleware(clock=lambda: t[0])
    app = server.build_app(mw=mw, depth=depth, mount=MOUNT, depth_ground=True)
    if not hold:
        app["depth_hold"] = dz.Persist(1, 1)
    mw.set_on_foot(True)
    mw.gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    stops = []
    for k in range(3 + images):  # level floor first: the scale is learned
        t[0] += 0.08
        server.depth_step(app, jpeg(), t[0])
        if k >= 3:
            stops.append(mw.core.tick(t[0]).stop)
    return stops


@pytest.mark.parametrize("at, every", [(1.5, 2), (2.5, 2), (2.4, 3), (2.4, 4)])
def test_a_real_drop_that_flickers_still_stops_a_walker(at, every):
    """A 1 m drop that the depth gets on only every other image, or 1 in 3 or 4, through the real
    depth_step on foot with --depth-ground. With a hold that restarted on each level image none
    stopped the walker (review of #276); with one that sent at once only a drop within the
    walker's 2.1 m reach, a drop on 1 image in 3 at 2.3 to 2.6 m never stopped them (second
    review). A drop within the core's own stop distance on foot (DecisionCore.drop_stop_m, 2.6 m)
    is now sent at once: standing still, the walker is stopped on every image, as on main."""
    pytest.importorskip("aiohttp")
    stops = walker_stops(FlickeringDrop(at, every))
    assert stops == walker_stops(FlickeringDrop(at, every), hold=False)
    assert all(stops)


@pytest.mark.parametrize("every", [1, 2, 3, 4])
def test_a_flickering_drop_walked_into_stops_the_walker_where_main_does(every):
    """Walking in at 1.0 m/s from 3.6 m (0.08 m an image), the drop on 1 image in `every`, at
    every phase: the first stop comes with the drop as far ahead as without the hold, before the
    walker's 2.1 m reach (second review of #276: 1.84 to 2.08 m against main's 2.32 to 2.56 m)."""
    pytest.importorskip("aiohttp")
    from demo.middleware import WALKER_REACH_M

    for phase in range(every):
        first = []
        for hold in (True, False):
            drop = FlickeringDrop(3.6, every, phase, pace=0.08)
            stops = walker_stops(drop, hold, images=28)
            first.append(drop.ahead_m(stops.index(True)))
        assert first[0] == pytest.approx(first[1]) and first[0] > WALKER_REACH_M, (phase, first)


# ---- stairs: what from the detector's box, where from the floor, which way from the depth


def stairs_box(y2=300):
    from demo.vision import Detection

    return Detection("stairs", 0.6, 150, 120, 330, y2)


def test_stairs_are_where_the_box_meets_the_floor():
    ground, distance = dz.stairs_ground(stairs_box(300), 480, 360, MOUNT, PITCH)
    cam = MOUNT.camera(480, 360, PITCH)
    assert ground == STAIRS_UP and distance == pytest.approx(dz.floor_at(cam, 300))
    assert 1.0 < distance < 2.0
    _, unknown = dz.stairs_ground(stairs_box(300), 480, 360, MOUNT, None)  # no tilt: no distance
    assert math.isnan(unknown)


@pytest.mark.parametrize("rise, kind", [(0.17, STAIRS_UP), (-0.17, dz.dp.STAIRS_DOWN)])
def test_the_depth_says_whether_the_stairs_go_up_or_down(rise, kind):
    seen = reader_on(scale=1.2).read(scene(syn.stairs(1.5, rise), scale=1.2), PITCH)
    from demo.vision import Detection

    box = Detection("stairs", 0.6, 120, 40, 360, 250)
    assert dz.stairs_ground(box, 480, 360, MOUNT, PITCH, seen)[0] == kind


def test_stairs_in_the_lower_picture_with_the_floor_falling_away_are_stairs_down():
    from dataclasses import replace

    from demo.vision import Detection

    # at the top edge: the depth's floor falls away (a drop read), but the box's middle is on the
    # floor, level with us, so its height alone does not say down
    level = reader_on(scale=1.2).read(scene(syn.flat, scale=1.2), PITCH)
    seen = replace(level, reading=dz.dp.Reading(DROP, 0.0))
    low = Detection("stairs", 0.6, 120, 200, 360, 340)  # box in the lower half
    high = Detection("stairs", 0.6, 120, 20, 360, 150)  # box in the upper half
    assert dz.stairs_ground(low, 480, 360, MOUNT, PITCH, seen, held=True)[0] == dz.dp.STAIRS_DOWN
    # one stray drop reading, not held for the images in a row: still stairs up
    assert dz.stairs_ground(low, 480, 360, MOUNT, PITCH, seen)[0] == STAIRS_UP
    assert dz.stairs_ground(high, 480, 360, MOUNT, PITCH, seen)[0] == STAIRS_UP
    assert dz.stairs_ground(low, 480, 360, MOUNT, PITCH, level)[0] == STAIRS_UP  # floor level


def test_stairs_clearly_above_the_floor_stay_up_with_the_floor_falling_away():
    """Review of #276 (komail0): a false depth drop must not turn stairs going up into stairs
    down. Only a box whose middle is not clearly above the floor (0.1 m) is taken as down."""
    from dataclasses import replace

    from demo.vision import Detection

    seen = reader_on(scale=1.2).read(scene(syn.stairs(1.5, 0.17), scale=1.2), PITCH)
    box = Detection("stairs", 0.6, 120, 40, 360, 250)
    assert dz.box_height(seen, box, 480, 360) > 0.1
    seen = replace(seen, reading=dz.dp.Reading(DROP, 0.0))
    assert (
        box.y2 >= 180 and dz.stairs_ground(box, 480, 360, MOUNT, PITCH, seen, True)[0] == STAIRS_UP
    )


@pytest.mark.parametrize("depth_ground, kind", [(False, STAIRS_UP), (True, dz.dp.STAIRS_DOWN)])
def test_the_stairs_down_rule_is_only_on_with_depth_ground(depth_ground, kind):
    """Review of #276 (komail0), reproduced: a 1 m drop 1.8 m ahead held over images and a
    stairs box in the lower half whose middle is level with the floor. Without --depth-ground the
    stairs stay as main has them (up: "Possible step ahead"); with it, stairs down."""
    pytest.importorskip("aiohttp")
    from test_demo_server import jpeg

    from demo import server
    from demo.vision import Detection

    app = server.build_app(
        depth=RenderedDepth(syn.step(1.8, -1.0)), mount=MOUNT, depth_ground=depth_ground
    )
    app["mw"].gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    for i in range(6):  # level floor, then the drop on three images: held
        server.depth_step(app, jpeg(), i * 0.08)
    assert app["depth"]["view"]["ground"] == "drop" and app["depth_hold"].held
    box = Detection("stairs", 0.6, 120, 300, 360, 359)
    seen = app["depth"]["seen"]
    assert abs(dz.box_height(seen, box, 480, 360)) <= 0.1  # its middle is level with the floor
    server.stairs_seen(app, [box], 480, 360, 0.45)
    assert app["live"]["stairs"].ground == kind


def test_a_drop_held_back_still_counts_for_the_edge_kept_on_foot():
    """Review of #276 (komail0), reproduced: on foot with --depth-ground, a 1 m drop read on two
    images at about 2.70 and 2.65 m, then 1.3 m walked with no ground reading, then a level
    image. Main stops the walker ("Drop ahead, stopping"): the two drop reports keep the edge.
    The hold kept back the first image, so the edge was never kept and the walker heard "Level
    ground". A held image still counts for the edge, so the walker is stopped as on main."""
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg

    from demo import server
    from demo.middleware import Middleware
    from demo.navigation import Step

    class Model:
        images = [scene(syn.flat, scale=1.2)] * 3 + [
            scene(syn.step(at, -1.0), scale=1.2, noise=0.01) for at in (2.70, 2.65)
        ]

        def estimate(self, jpeg):
            return self.images.pop(0) if self.images else scene(syn.flat, scale=1.2)

    t = [0.0]
    mw = Middleware(clock=lambda: t[0])
    app = server.build_app(mw=mw, depth=Model(), mount=MOUNT, depth_ground=True)
    mw.set_on_foot(True)
    mw.nav.track.on_heading(90.0)
    mw.gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    for _ in range(5):
        t[0] += 0.08
        server.depth_step(app, jpeg(), t[0])
    assert Source.CAMERA in mw._edges
    t[0] += 1.3
    mw.nav.track.on_step(Step(t[0], 1.3), t[0])
    server.depth_step(app, jpeg(), t[0])  # level ground, with the edge 1.35 m ahead
    d = mw.core.tick(t[0])
    assert d.stop and d.reason == "Drop ahead, stopping"


class StairsDetector:
    """The detector sees stairs whose bottom edge is at row 300 of a 480 x 360 frame."""

    def detect(self, jpeg):
        return [stairs_box(300)], 480, 360


def test_stairs_the_detector_sees_reach_the_core_with_their_distance():
    pytest.importorskip("aiohttp")
    from mana_core.decision import Ground, Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        await tilted_30(phone)
        mw = client.app["mw"]
        for _ in range(100):
            await phone.send_bytes(b"" + jpeg())
            await asyncio.sleep(0.05)
            if Source.DETECTOR in mw.core.ground:
                break
        held = mw.core.ground[Source.DETECTOR]
        expected = dz.floor_at(MOUNT.camera(480, 360, PITCH), 300)
        assert held.ground == Ground.STAIRS_UP
        assert held.distance_m == pytest.approx(expected, abs=0.6)  # less the sensor's offset

    run(with_clients(go, detector=StairsDetector(), mount=MOUNT))


# ---- stairs up are not also an obstacle in the depth (#159)


def test_something_from_where_the_stairs_start_to_1_5_m_past_them_is_the_stairs():
    from mana_core.decision import Ground, GroundReport, Source

    from demo.server import the_stairs

    seen = GroundReport(10.0, 0.6, Source.DETECTOR, Ground.STAIRS_UP, 2.0)
    assert the_stairs(seen, 2.8, 10.5, True)  # the second or third riser
    assert not the_stairs(seen, 2.8, 10.5, False)  # one box, the depth not agreeing
    assert not the_stairs(seen, 1.5, 10.5, True)  # nearer than the stairs: in front of them
    assert not the_stairs(seen, 3.8, 10.5, True)  # well past: at the top, or beyond
    assert not the_stairs(seen, 2.8, 11.5, True)  # the stairs were seen too long ago
    down = GroundReport(10.0, 0.6, Source.DETECTOR, Ground.STAIRS_DOWN, 2.0)
    unplaced = GroundReport(10.0, 0.6, Source.DETECTOR, Ground.STAIRS_UP, math.nan)
    assert not the_stairs(down, 2.8, 10.5, True) and not the_stairs(unplaced, 2.8, 10.5, True)
    assert not the_stairs(None, 2.8, 10.5, True)


def depth_app(depth):
    """A server on this depth with the camera 30 degrees down and the scale learned."""
    from test_demo_server import jpeg

    from demo import server

    app = server.build_app(depth=depth, mount=MOUNT)
    app["mw"].gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    for _ in range(3):  # level floor first: the scale is learned
        server.depth_step(app, jpeg())
    return app


def stairs_frames(app, boxes):
    """The detector's frames, each with or without the stairs box, then one depth frame."""
    from test_demo_server import jpeg

    from demo import server

    for box in boxes:
        server.stairs_seen(app, [stairs_box(300)] if box else [], 480, 360, app["mw"].clock())
    server.depth_step(app, jpeg(), app["mw"].clock())


START = dz.floor_at(MOUNT.camera(480, 360, PITCH), 300)  # where stairs_box(300) meets the floor


@pytest.mark.parametrize("boxes", [[True], [True, False, True], [False, False, False, True]])
def test_a_wrong_stairs_box_does_not_hide_a_real_obstacle(boxes):
    # #360: at STAIRS_CONFIDENCE the detector's stairs were 0.92 precise on held-out ADE20K.
    # A wall 0.5 m past where the wrong box meets the floor, read level by the depth: an obstacle
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source

    app = depth_app(RenderedDepth(wall(START + 0.5)))
    stairs_frames(app, boxes)
    view = app["depth"]["view"]
    assert view["ground"] == "flat" and view["ahead_m"] == pytest.approx(START + 0.5, abs=0.1)
    assert not view["ahead_is_stairs"]
    assert app["mw"].core.obstacles[Source.CAMERA].label == "something"


def test_a_stairs_box_held_over_frames_is_the_stairs_though_the_depth_reads_none():
    # the depth on a real phone does not always read the steps: the box in 3 of 5 frames is enough
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source

    app = depth_app(RenderedDepth(wall(START + 0.5)))
    stairs_frames(app, [True, False, True, True])
    assert app["depth"]["view"]["ahead_is_stairs"]
    assert Source.CAMERA not in app["mw"].core.obstacles


def test_one_stairs_box_the_depth_reads_as_stairs_up_is_not_also_an_obstacle():
    # the reason for the_stairs (#159): real stairs up are not also "something" in the path
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source

    app = depth_app(RenderedStairs())
    stairs_frames(app, [True])
    view = app["depth"]["view"]
    assert view["ground"] == "stairs_up" and view["ahead_m"] is not None
    assert view["ahead_is_stairs"]
    assert Source.CAMERA not in app["mw"].core.obstacles


class RenderedStairs(RenderedDepth):
    """Stairs up whose first edge is where StairsDetector's box meets the floor."""

    def __init__(self):
        super().__init__(syn.stairs(dz.floor_at(MOUNT.camera(480, 360, PITCH), 300), 0.17))


@pytest.mark.parametrize("detector", [True, False])
def test_stairs_the_detector_sees_are_not_sent_as_something_in_the_path(detector):
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        async def drain(ws):  # the phone reads what it is sent, or the server's sends back up
            async for _ in ws:
                pass

        reader = asyncio.create_task(drain(phone))
        mw = client.app["mw"]
        await tilted_30(phone)

        def done():
            view = client.app["depth"].get("view") or {}
            if view.get("ahead_m") is None:
                return False
            return not detector or (Source.DETECTOR in mw.core.ground and view["ahead_is_stairs"])

        for _ in range(200):
            await phone.send_bytes(b"" + jpeg())
            await asyncio.sleep(0.05)
            if done():
                break
        view = client.app["depth"]["view"]
        assert view["ahead_m"] is not None  # the depth does see the risers rise
        assert view["ahead_is_stairs"] is detector
        # with the stairs seen, not an obstacle; without the detector it still is one
        assert (Source.CAMERA in mw.core.obstacles) is not detector
        reader.cancel()

    kw = {"detector": StairsDetector()} if detector else {}
    run(with_clients(go, depth=RenderedStairs(), mount=MOUNT, **kw))


def test_the_stairs_window_uses_the_cameras_distance_not_the_cores_from_the_front():
    # with a mount the core counts from the device's front, here 0.12 m ahead of the camera;
    # the depth's something is from the camera, so the stairs must be too (Waqas, #160)
    pytest.importorskip("aiohttp")
    from mana_core.decision import DecisionCore, Mount, Source

    from demo.middleware import Middleware
    from demo.server import build_app, stairs_seen, the_stairs

    mw = Middleware(core=DecisionCore(mount=Mount(front_wheels_m=0.47, camera_m=0.35)))
    mw.gravity = (0.0, 8.5, 4.9)  # 30 degrees down
    app = build_app(mw, mount=MOUNT)
    stairs_seen(app, [stairs_box(300)], 480, 360, mw.clock())
    from_camera = dz.floor_at(MOUNT.camera(480, 360, PITCH), 300)
    assert app["live"]["stairs"].distance_m == pytest.approx(from_camera, abs=0.05)
    assert mw.core.ground[Source.DETECTOR].distance_m == pytest.approx(from_camera - 0.12, abs=0.05)
    # a riser 1.45 m past where the stairs start, from the camera: inside the window
    assert the_stairs(app["live"]["stairs"], from_camera + 1.45, mw.clock(), True)
    # the core's copy, 0.12 m less, would have put it outside: an obstacle, as before this change
    assert not the_stairs(mw.core.ground[Source.DETECTOR], from_camera + 1.45, mw.clock(), True)


def test_the_models_run_where_mana_device_says_else_on_the_gpu_when_there_is_one(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("MANA_DEVICE", "cpu")
    assert dz.device() == "cpu"  # to leave a shared GPU alone
    monkeypatch.delenv("MANA_DEVICE")
    assert dz.device() == ("cuda" if torch.cuda.is_available() else "cpu")


def test_the_depth_models_input_goes_to_the_models_device_and_its_output_comes_back():
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    import io

    from PIL import Image

    moved = []

    class Inputs(dict):
        def to(self, where):
            moved.append(where)
            return self

    class Model:
        device = "cpu"

        def __call__(self, **inputs):
            return type("Out", (), {"predicted_depth": torch.ones(1, 4, 4)})()

    frame = io.BytesIO()
    Image.new("RGB", (8, 8)).save(frame, "JPEG")
    model = dz.DepthModel(lambda **kw: Inputs(), Model(), 4)
    assert model.estimate(frame.getvalue()).shape == (4, 4)
    assert moved == ["cpu"]


def test_a_gpu_asked_for_where_torch_has_none_falls_back_to_the_cpu(monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("MANA_DEVICE", "cuda")
    assert dz.device() == "cpu"
    assert "no GPU here" in capsys.readouterr().out
    monkeypatch.setenv("MANA_DEVICE", "cuda:1")
    assert dz.device() == "cpu"
    monkeypatch.setenv("MANA_DEVICE", "cpu")
    assert dz.device() == "cpu"


def test_a_report_from_a_frame_taken_too_long_ago_is_dropped_by_the_core():
    """Reports are stamped when their frame was taken, not when the model finished with it, so a
    slow model or link makes them late, and the core drops them (readiness review)."""
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg

    from demo import server

    app = server.build_app(depth=RenderedDepth(wall(0.6)), mount=MOUNT)
    mw = app["mw"]
    mw.gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    for _ in range(3):  # level floor first: the scale is learned
        server.depth_step(app, jpeg())
    now = mw.clock()
    server.depth_step(app, jpeg(), now - 1.0)  # a wall 0.6 m ahead, in a frame taken 1 s ago
    assert mw.core.obstacles[Source.CAMERA].stamp == pytest.approx(now - 1.0)
    assert not mw.core.tick(now).stop  # too old to act on: the core's max_age_s is 0.5 s
    server.depth_step(app, jpeg(), mw.clock())  # the same wall, just taken
    assert mw.core.tick(mw.clock()).stop


# ---- which way is open: the left, the middle and the right of the picture (readiness review)


def bands(*kinds):
    """A depth picture made of three column bands, left to right, each from its own scene."""
    out = scene(syn.flat).copy()
    edges = np.linspace(0, COLS, 4).astype(int)
    for (a, b), kind in zip(zip(edges, edges[1:], strict=False), kinds, strict=True):
        out[:, a:b] = scene(kind)[:, a:b]
    return out


def test_each_side_is_measured_on_its_own():
    cam = MOUNT.camera(COLS, ROWS, PITCH)
    left, middle, right = dz.ahead_by_side(bands(syn.flat, wall(1.0), wall(1.2)), cam)
    assert left is None  # open floor
    assert middle == pytest.approx(1.0, abs=0.15) and right == pytest.approx(1.2, abs=0.15)


def test_a_side_whose_floor_drops_away_is_never_called_open():
    """A platform edge or stairs down beside the path: nothing stands there, but "Open to your
    left" would walk the person off it. The way ahead blocked, only the right is open."""
    from demo.middleware import way_open

    cam = MOUNT.camera(COLS, ROWS, PITCH)
    image = bands(syn.step(0.5, -1.0), wall(1.0), syn.flat)
    left, middle, right = dz.ahead_by_side(image, cam)
    assert left is None  # nothing stands there: before, this side was "open"
    assert not dz.floor_level(image, cam, 1 / 6)
    assert dz.floor_level(image, cam, 5 / 6)
    assert dz.floor_level(bands(syn.flat, syn.flat, syn.flat), cam, 1 / 6)
    assert way_open(math.nan, middle, right) == "Way ahead blocked. Open to your right."


def test_only_the_open_side_is_told_when_the_way_ahead_is_blocked():
    from demo.middleware import way_open

    assert way_open(None, 1.0, 0.9) == "Way ahead blocked. Open to your left."
    assert way_open(0.9, 1.0, 3.0) == "Way ahead blocked. Open to your right."
    assert way_open(None, 1.0, None) == "Way ahead blocked. Open on both sides."
    assert way_open(1.0, 1.0, 2.0) == "Way ahead blocked, and to both sides."
    assert way_open(None, 2.0, 0.5) is None  # the way ahead is not blocked: nothing to say
    assert way_open(None, None, 0.5) is None


def test_the_way_is_said_once_it_holds_for_two_frames_and_not_repeated():
    from demo.middleware import Middleware

    mw = Middleware(on_foot=True)
    mw.on_way(None, 1.0, 0.9, 1.0)  # one frame: not yet
    mw.on_way(None, 1.0, None, 1.2)  # a different answer: not yet
    mw.on_way(None, 1.0, None, 1.4)  # the same twice: said
    mw.on_way(None, 1.0, None, 1.6)  # and not again within 10 s
    said = [d["text"] for d in mw.decisions if d["kind"] == "way"]
    assert said == ["Way ahead blocked. Open on both sides."]


def test_a_person_held_upright_in_view_is_as_far_as_the_phone_camera_says():
    """A 1.7 m person filling a box 1.7 * f / 2 px high is 2 m away, f from the phone camera as the
    depth reader models it (66 degrees along the long side). The detector's own 55-degree default
    read them about 2.5 m away in an upright frame (readiness review)."""
    import math as m

    from demo import server
    from demo.vision import Detection

    mount = dz.Mount(1.2, 66.0)
    w, h = 480, 640  # held upright
    f = mount.camera(w, h, 0.0).fx
    tall = 1.7 * f / 2.0
    det = Detection("person", 0.9, w / 2 - 40, h / 2 - tall / 2, w / 2 + 40, h / 2 + tall / 2)
    app = {"depth": {"t": None}, "mount": mount}
    (ob,) = server.obstacles(app, [det], w, h, now=0.0)
    assert ob.distance_m == pytest.approx(2.0, rel=0.02)
    assert m.isfinite(ob.distance_m)


def _jpeg(pixels):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def test_texture_tells_a_covered_or_black_lens_from_a_picture_of_something():
    pytest.importorskip("PIL")
    rng = np.random.default_rng(0)
    rows, cols = 640, 480
    black = np.zeros((rows, cols, 3))
    # a lens against a sleeve: a soft brightness ramp, no detail
    sleeve = np.tile(np.linspace(40, 90, rows)[:, None, None], (1, cols, 3))
    # a room: tiles, edges and noise
    tiles = np.tile((np.indices((rows, cols)).sum(axis=0) // 40 % 2 * 120)[:, :, None], (1, 1, 3))
    room = tiles + rng.normal(0, 8, (rows, cols, 3)) + 60
    assert dz.texture(_jpeg(black)) < dz.NO_TEXTURE
    assert dz.texture(_jpeg(sleeve)) < dz.NO_TEXTURE
    assert dz.texture(_jpeg(room)) > 2.6


class StairsEverywhere:
    """A stairs segmenter that sees stairs in any frame."""

    def classify(self, jpeg):
        return "stairs", 0.9


async def _send_frames(phone, frames, every=0.05):
    async def drain(ws):
        async for _ in ws:
            pass

    task = asyncio.create_task(drain(phone))
    await tilted_30(phone)
    for frame in frames:
        await phone.send_bytes(b"\x01" + frame)
        await asyncio.sleep(every)
    return task


def test_a_plain_wall_close_up_still_gives_the_core_an_obstacle():
    """A plain painted wall, or a closed door, 0.5 to 1 m from the lens has almost no texture
    (under NO_TEXTURE) in good light. The ground is not read from it, but it must still stop."""
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        assert dz.texture(jpeg(flat=True)) < dz.NO_TEXTURE
        mw = client.app["mw"]
        task = await _send_frames(phone, [jpeg(flat=True)] * 60)
        view = client.app["depth"]["view"]
        assert Source.CAMERA in mw.core.obstacles
        assert mw.core.obstacles[Source.CAMERA].distance_m == pytest.approx(1.2, abs=0.25)
        assert view["ahead_m"] is not None and view["ground"] is None
        assert client.app["depth_reader"].held is None  # nothing learned from these frames
        task.cancel()

    # the stand-in reads 20 percent too far, as the other server tests do
    run(with_clients(go, depth=RenderedDepth(wall(1.0)), mount=MOUNT, depth_ground=True))


def test_a_covered_lens_with_no_texture_gets_no_ground_and_teaches_the_reader_nothing():
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        task = await _send_frames(phone, [jpeg(flat=True)] * 60)
        assert client.app["depth"]["view"]["ground"] is None
        assert Source.CAMERA not in client.app["mw"].core.ground
        assert client.app["depth_reader"].held is None
        task.cancel()

    run(with_clients(go, depth=RenderedDepth(syn.step(2.0, -1.0)), mount=MOUNT, depth_ground=True))


def test_a_blind_frame_sends_no_stairs_from_the_segmenter_a_textured_one_does():
    pytest.importorskip("aiohttp")
    from mana_core.decision import Source
    from test_demo_server import jpeg, run, with_clients

    async def go(client, phone, dash):
        mw = client.app["mw"]
        task = await _send_frames(phone, [jpeg(flat=True)] * 15)
        assert Source.CLASSIFIER not in mw.core.ground
        task.cancel()
        task = await _send_frames(phone, [jpeg()] * 15)
        assert Source.CLASSIFIER in mw.core.ground
        task.cancel()

    run(with_clients(go, classifier=StairsEverywhere()))


def test_a_floor_thing_is_still_an_obstacle_but_not_named():
    """A mop, a cable or a bucket the detector names cannot be checked against any labelled data
    we have (tools/eval_announce.py), so it is told as an obstacle, at the same distance."""
    from types import SimpleNamespace

    from demo import server
    from demo.vision import GENERIC, Detection

    mount = dz.Mount(1.2, 66.0)
    app = {"mw": SimpleNamespace(gravity=(0.0, 8.5, 4.9)), "mount": mount}
    mop = Detection("mop", 0.95, 200.0, 300.0, 280.0, 600.0)
    ob = server.on_the_floor(app, mop, 480, 640, None)
    assert ob.label == GENERIC and 0.5 < ob.distance_m < 5.0
