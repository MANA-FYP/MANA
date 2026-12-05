"""A second cue before the phone's depth stops a walker from afar (demo/two_cue.py, the core's
`confirmed` flag). Depth images are rendered by mana_perception.synthetic and spoiled the way a
monocular model spoils them; a stand-in returns them to the server's own depth_step.

A drop that only the depth says is slowed for ("Uncertain ground ahead, slowing down") from as far
as a confirmed drop would have stopped the walker, and stops them inside 2.5 m. A confirmed drop
stops as it always did.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mana_perception"))

from mana_core.decision import (  # noqa: E402
    BESIDE_SLOW,
    CLOSE_BESIDE,
    NARROW_PASSAGE,
    PASSAGE_SLOW,
    UNSURE,
    DecisionCore,
    Ground,
    GroundReport,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from test_demo_depth import MOUNT, PITCH, reader_on, scene  # noqa: E402

from demo import depth as dz  # noqa: E402
from demo import two_cue as tc  # noqa: E402
from demo.middleware import WALKER_REACH_M, Middleware  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402

CAM = Source.CAMERA
STOP = "Drop ahead, stopping"


# ---- the core: where an unconfirmed drop slows and where it stops


def walker():
    return DecisionCore(mount=Mount(unknown_drop_stops=True, walker_reach_m=WALKER_REACH_M))


def decide(core, distance, confirmed, at=100.0):
    core.on_ground(GroundReport(at, 0.9, CAM, Ground.DROP, distance, confirmed=confirmed))
    core.on_motion(MotionReport(at, 0.9, pitch_rad=0.0, roll_rad=0.0))
    return core.tick(at)


def first_stop(distances, confirmed, make=walker):
    """The farthest distance at which the drop stops the device, a fresh core for each."""
    stops = [d for d in distances if decide(make(), d, confirmed).stop]
    return max(stops) if stops else None


GRID = [round(x * 0.05, 2) for x in range(0, 100)]  # 0 to 4.95 m


def test_a_confirmed_drop_stops_the_walker_at_the_same_distance_as_before():
    assert first_stop(GRID, True) == pytest.approx(2.6)  # 0.5 m edge + 2.1 m of walker's reach
    assert first_stop(GRID, True, DecisionCore) == pytest.approx(0.5)  # the chair, no reach


def test_a_drop_the_depth_alone_says_still_stops_the_walker_inside_2_5_m():
    assert first_stop(GRID, False) == pytest.approx(2.5)  # 2.1 m of reach and 0.4 m of margin
    assert first_stop(GRID, False, DecisionCore) == pytest.approx(0.5)  # the chair: unchanged


def test_the_margin_covers_the_depths_own_error_at_the_stop_distance():
    """The guarantee is on the reported distance, and monocular depth is off by 10-15 per cent:
    0.3 m at 2.5 m. To be set from the conformal margin for depth DROP error (#297) once the lab
    has numbers."""
    assert DecisionCore().limits.unconfirmed_margin_m >= 0.4


@pytest.mark.parametrize("distance", [0.0, 0.4, 1.0, 1.9, 2.2, 2.3, 2.4, 2.5, math.nan])
def test_a_near_drop_the_depth_alone_says_stops_the_walker(distance):
    d = decide(walker(), distance, confirmed=False)
    assert d.stop and d.reason == STOP


def test_farther_out_it_slows_the_walker_and_says_the_ground_is_uncertain():
    for distance in (2.55, 2.6):
        d = decide(walker(), distance, confirmed=False)
        assert not d.stop and d.mode == Mode.WHEELS and d.reason == UNSURE
        assert decide(walker(), distance, confirmed=True).reason in (
            STOP,
            "Drop ahead, slowing down",
        )
    far = decide(walker(), 3.2, confirmed=False)  # as a confirmed one: nothing to say yet
    assert not far.stop and far.reason == decide(walker(), 3.2, confirmed=True).reason


@pytest.mark.parametrize(
    ("label", "slow"), [(CLOSE_BESIDE, BESIDE_SLOW), (NARROW_PASSAGE, PASSAGE_SLOW)]
)
def test_something_beside_outranks_uncertain_ground_and_a_near_drop_still_stops(label, slow):
    """Both rules of _slow_reason at once (main's close-beside slow-down, #306's uncertain ground):
    what is beside the path is said first, as obstacles always were, and neither turns the
    unconfirmed drop's stop inside 2.5 m into a slow-down."""

    def beside(distance):
        core = walker()
        core.on_obstacle(ObstacleReport(100.0, 0.9, Source.LIDAR, 1.0, label))
        return decide(core, distance, confirmed=False)

    d = beside(2.55)
    assert not d.stop and d.reason == slow
    d = beside(2.4)
    assert d.stop and d.reason == STOP


BRAKES = Mount(top_mps=1.2, reaction_s=0.4, decel_mps2=3.0)
MOUNTS = [
    Mount(),
    BRAKES,
    Mount(unknown_drop_stops=True, walker_reach_m=WALKER_REACH_M),
    Mount(unknown_drop_stops=True, walker_reach_m=WALKER_REACH_M, top_mps=1.2, reaction_s=0.4),
]


@pytest.mark.parametrize("mount", MOUNTS)
def test_an_unconfirmed_drop_never_stops_a_walker_inside_their_own_reach(mount):
    """Stopping at 2.0 m with a reach of 2.1 m was 0.1 m past the edge: the unconfirmed stop is
    the reach, the travel at the speed and the margin, and never less."""

    def make():
        return DecisionCore(mount=mount)

    lim, speed = make().limits, make().moving_speed
    sure, confirmed = first_stop(GRID, False, make), first_stop(GRID, True, make)
    assert sure <= confirmed
    if mount.walker_reach_m:
        reach = mount.walker_reach_m + mount.travel_m(speed)
        assert sure >= reach + lim.unconfirmed_margin_m - 0.05  # the grid is 0.05 m
    else:
        assert sure == confirmed  # the chair: unchanged


def test_an_unconfirmed_drop_never_makes_the_way_look_clear():
    for distance in GRID:
        d = decide(walker(), distance, confirmed=False)
        assert d.stop or d.reason == UNSURE or distance > 2.6
        assert d.speed_limit < 1.0 or distance > 2.6


def test_the_direction_does_not_tell_an_unconfirmed_drop_as_a_fact_when_it_is_only_slowed():
    from mana_core.messages import direction

    chair = DecisionCore()
    chair.on_ground(GroundReport(100.0, 0.9, CAM, Ground.DROP, 1.8, confirmed=False))
    chair.on_motion(MotionReport(100.0, 0.9, pitch_rad=0.0, roll_rad=0.0))
    chair.tick(100.0)
    said = direction(chair, 100.0)
    assert said is not None and said.text.startswith("Uncertain ground ahead")
    sure = DecisionCore()
    sure.on_ground(GroundReport(100.0, 0.9, CAM, Ground.DROP, 1.8))
    sure.on_motion(MotionReport(100.0, 0.9, pitch_rad=0.0, roll_rad=0.0))
    sure.tick(100.0)
    assert direction(sure, 100.0).text.startswith("Drop ahead")


@pytest.mark.parametrize(
    ("margin", "distance", "says", "before"),
    [
        (0.4, 2.55, "Uncertain ground ahead", None),  # slowed, not stopped: told
        (0.2, 2.4, "Uncertain ground ahead", None),  # the smaller margin's band
        (0.2, 2.55, "Uncertain ground ahead", None),
        (0.4, 2.4, None, None),  # stopped by the core, as a confirmed one this far is not told
        (0.4, 2.1, None, None),
        (0.4, 2.8, None, None),  # past the walker's own stopping distance: nothing yet
        # the core holds a drop stop (the drop counts up to release_m further, and the stop holds
        # for hold_s): still stopped, so "Slow." is not said after "Stop" (review of #306)
        (0.4, 2.55, None, (2.45, False)),
        (0.4, 2.58, None, (2.45, False)),
        (0.4, 2.55, None, (2.55, True)),
        (0.4, 2.65, None, (2.45, False)),
    ],
)
def test_a_walker_hears_uncertain_ground_in_the_band_where_it_only_slows_them(
    margin, distance, says, before
):
    from mana_core.decision import Limits
    from mana_core.messages import direction

    core = DecisionCore(
        Limits(unconfirmed_margin_m=margin),
        Mount(unknown_drop_stops=True, walker_reach_m=WALKER_REACH_M),
    )
    if before is not None:
        assert decide(core, before[0], confirmed=before[1], at=99.9).stop
    d = decide(core, distance, confirmed=False)
    assert d.stop is (says is None and (before is not None or distance <= 2.5))
    said = direction(core, 100.0)
    assert (said.text.split(",")[0] if said else None) == says, d.reason
    assert said is None or said.text.endswith(". Slow.")


# ---- the cues, on depth maps


def test_a_step_down_breaks_the_floor_plane_and_level_floor_does_not():
    r = reader_on(scale=1.2)
    for seed in range(3):
        flat = r.read(scene(syn.flat, scale=1.2, noise=0.01, seed=seed), PITCH)
        assert not tc.plane_break(flat.depth, flat.cam)
        step = r.read(scene(syn.step(2.0, -1.0), scale=1.2, noise=0.01, seed=seed), PITCH)
        assert tc.plane_break(step.depth, step.cam)


def test_the_near_floor_lower_than_the_persons_breaks_the_plane_at_the_feet():
    r = reader_on(scale=1.2)
    cam = MOUNT.camera(350, 266, PITCH)
    low = scene(syn.step(0.0, -0.6), scale=1.2, noise=0.01)
    assert tc.plane_break(low * r.held, cam)


def test_a_hole_in_the_floor_that_is_not_across_the_path_does_not_break_the_plane():
    r = reader_on(scale=1.2)
    img = scene(syn.flat, scale=1.2, noise=0.01)
    img[60:120, 135:215] = 20.0  # a mirrored light: far, narrow, no surface under it
    seen = r.read(img, PITCH)
    assert seen.reading.ground == dz.dp.DROP
    assert not tc.plane_break(seen.depth, seen.cam)


def test_a_wide_mid_depth_reflection_across_the_path_breaks_the_plane_as_a_drop_would():
    """Documents a limit: a mirror-like patch read 8-12 m far across most of the band, in several
    rows, is the same to the plane cue as a drop, so it confirms and stops the walker (the same as
    before the second cue). The cue costs about 84 ms per drop frame on a laptop."""
    r = reader_on(scale=1.2)
    img = scene(syn.flat, scale=1.2, noise=0.01)
    img[60:120, 70:280] = np.linspace(8.0, 12.0, 60)[:, None]  # 60% of the band, 60 rows
    seen = r.read(img, PITCH)
    assert tc.plane_break(seen.depth, seen.cam)


def test_a_bare_floor_with_no_depth_is_not_a_plane():
    cam = MOUNT.camera(350, 266, PITCH)
    assert tc.fit_floor(np.full((266, 350), np.nan), cam) is None
    assert not tc.plane_break(np.full((266, 350), 20.0), cam)


def test_one_other_cue_confirms_and_none_does_not():
    assert tc.confirm_drop(True, False, False) and tc.confirm_drop(False, True, False)
    assert tc.confirm_drop(False, False, True)
    assert not tc.confirm_drop(False, False, False)
    assert not tc.confirm_drop(True, False, False, need=2)


def test_the_rows_of_an_edge_are_where_the_floor_is_that_far():
    cam = MOUNT.camera(350, 266, PITCH)
    top, bottom = tc.edge_rows(cam, 266, 2.0)
    assert dz.floor_at(cam, top * 266) == pytest.approx(3.5, abs=0.2)
    assert dz.floor_at(cam, bottom * 266) == pytest.approx(2.1, abs=0.2)
    assert tc.edge_rows(cam, 266, math.nan) is None


# ---- through the server's depth_step, on foot


class Frames:
    """Stands in for the depth model: the next depth image each time."""

    def __init__(self, frames):
        self.frames = iter(frames)

    def estimate(self, jpeg):
        return next(self.frames)


class Always:
    """The check as it was before: every drop is confirmed."""

    cues: dict = {}

    def update(self, seen, stairs_down=False):
        return True


def drive(frames, check=True, stairs=None):
    """The walker's decision after each depth image of `frames` (a scale already learned from level
    floor), through demo.server.depth_step."""
    pytest.importorskip("aiohttp")
    pytest.importorskip("PIL")
    from demo import server

    t = [0.0]
    mw = Middleware(on_foot=True, clock=lambda: t[0])
    g = 9.81
    mw.gravity = (0.0, g * math.cos(PITCH), g * math.sin(PITCH))
    app = {
        "mw": mw,
        "depth_model": Frames(frames),
        "depth_reader": reader_on(scale=1.2),
        "depth_hold": dz.Persist(*server.DEPTH_DROP_FRAMES),
        "drop_check": tc.DropCheck(3) if check else Always(),
        "depth_ground": True,
        "depth_glare": False,
        "live": {"stairs": stairs, "stairs_frames": []},
        "depth": {"seq": 0, "jpeg": b"", "seen": None, "t": None, "busy": False},
    }
    out = []
    for _ in range(len(frames)):
        t[0] += 0.08
        server.depth_step(app, b"", t[0])
        mw.core.on_motion(MotionReport(t[0], 0.9, pitch_rad=0.0, roll_rad=0.0))
        out.append(mw.core.tick(t[0]))
    return out


# an edge about 2.55 m off: just past where the walker is stopped for a drop the depth alone says
# (2.5 m with the margin that covers the depth's own error), so the hole is slowed for, not stopped
FAR = (50, 110)


def jitter(seed, rows, cols=(135, 215), depth=20.0, wobble=3):
    """A level floor with a mirrored light: a hole the model reads far, in a different place and
    depth each frame."""
    rng = np.random.default_rng(seed)
    img = scene(syn.flat, scale=1.2, noise=0.03, seed=seed)
    top, bottom = (
        rows[0] + int(rng.integers(-6, 7)),
        rows[1] + int(rng.integers(-wobble, wobble + 1)),
    )
    left = cols[0] + int(rng.integers(-8, 9))
    img[top:bottom, left : left + cols[1] - cols[0]] = depth * (1 + 0.4 * rng.random())
    return img


def test_a_flickering_hole_in_a_glossy_floor_slows_the_walker_and_does_not_stop_them():
    frames = [jitter(s, rows=FAR, wobble=1) for s in range(12)]  # an edge about 2.55 m off, moving
    after = drive(frames)
    before = drive(frames, check=False)
    assert any(d.stop for d in before)  # as it was: stopped for a hole that is not there
    assert not any(d.stop for d in after)
    assert after[-1].reason == UNSURE and after[-1].speed_limit < 1.0


def test_a_flickering_hole_on_and_off_is_never_a_stop():
    frames = [
        jitter(s, rows=FAR, wobble=1) if s % 2 else scene(syn.flat, scale=1.2) for s in range(12)
    ]
    assert not any(d.stop for d in drive(frames))


def test_a_hole_that_comes_near_still_stops_the_walker():
    far, near = (
        [jitter(s, rows=FAR, wobble=1) for s in range(6)],
        [jitter(s, rows=(60, 185)) for s in range(6, 12)],
    )
    out = drive(far + near)
    assert not any(d.stop for d in out[:6])
    assert out[-1].stop and out[-1].reason == STOP  # its edge is now about 1.4 m off


def step_frames(at, n=6, drop=-1.0):
    return [scene(syn.step(at, drop), scale=1.2, noise=0.01, seed=s) for s in range(n)]


def test_a_real_step_down_that_stays_stops_the_walker_as_before():
    out = drive(step_frames(2.0))
    assert out[-1].stop and out[-1].reason == STOP
    assert [d.stop for d in out] == [d.stop for d in drive(step_frames(2.0), check=False)]


def test_a_real_drop_stops_at_the_same_distance_with_the_check_as_without():
    """The walker's stop distance for a real drop is 2.6 m. Drops at each distance, from far to
    near: the first one that stops is the same, frame for frame."""
    for at in (3.2, 2.7, 2.5, 1.5):
        a, b = drive(step_frames(at)), drive(step_frames(at), check=False)
        assert [d.stop for d in a] == [d.stop for d in b], at
        assert a[-1].stop == (at <= 2.6), at


def test_the_stairs_detector_confirms_a_drop_the_depth_alone_could_not():
    frames = [jitter(s, rows=FAR, wobble=1) for s in range(8)]
    assert not any(d.stop for d in drive(frames))
    box = GroundReport(
        0.4, 0.9, Source.DETECTOR, Ground.STAIRS_DOWN, 2.4
    )  # seen in the same second
    out = drive(frames, stairs=box)
    assert out[-1].stop and out[-1].reason == STOP  # a drop 2.4 m off, now sure: as it always was


def deep_drop(at, fill=20.0, seed=0):
    """A drop so deep that nothing below the edge is measured: every row whose floor would lie
    past `at` reads the model's far (20 m) or has no value (NaN)."""
    img = scene(syn.flat, scale=1.2, noise=0.01, seed=seed)
    cam = MOUNT.camera(img.shape[1], img.shape[0], PITCH)
    for row in range(img.shape[0]):
        ahead = dz.floor_at(cam, row)
        if ahead is None or ahead > at:
            img[row] = fill
    return img


@pytest.mark.parametrize("fill", [20.0, math.nan])
def test_a_deep_drop_with_nothing_measured_below_breaks_the_plane(fill):
    seen = reader_on(scale=1.2).read(deep_drop(2.0, fill), PITCH)
    assert tc.plane_break(seen.depth, seen.cam)


@pytest.mark.parametrize("fill", [20.0, math.nan])
def test_a_deep_drop_walked_into_stops_the_walker_where_it_did_before_the_check(fill):
    """Review of #306 (komail0), reproduced: walking in at 1.0 m/s from 3.6 m, 12.5 images a
    second, a 2 m drop with nothing measured below it. The plane cue left out pixels with no
    value or beyond FAR_M, so the drop was never confirmed and the first stop came at 2.48 m
    against 2.56 m without the check. Such a pixel where the floor plane says the floor should
    be measured now counts as below it."""
    frames = [deep_drop(3.6 - 0.08 * i, fill, seed=i) for i in range(20)]
    with_check = [d.stop for d in drive(frames)]
    assert with_check == [d.stop for d in drive(frames, check=False)]
    assert any(with_check)


@pytest.mark.parametrize("asked", [False, True])
def test_the_second_cue_runs_only_with_depth_ground(asked):
    """Review of #306 (komail0): without --depth-ground the verdict is not sent, so the plane fit
    must not run before the drop image's obstacle report goes out."""
    pytest.importorskip("aiohttp")
    from test_demo_server import jpeg

    from demo import server

    app = server.build_app(depth=Frames(step_frames(2.0, n=4)), mount=MOUNT, depth_ground=asked)
    app["mw"].gravity = (0.0, 9.81 * math.cos(PITCH), 9.81 * math.sin(PITCH))
    app["depth_reader"] = reader_on(scale=1.2)
    calls = []
    app["drop_check"] = type("Seen", (), {"cues": {}, "update": lambda s, *a: calls.append(a)})()
    for _ in range(4):
        server.depth_step(app, jpeg())
    assert app["depth"]["view"]["ground"] == "drop"
    assert bool(calls) == asked


def test_uncertain_ground_is_a_reason_the_state_and_the_tree_checker_know():
    """Review of #306 (komail0): mobility.read put it on FLOOR, and tools/verify_tree.py did not
    list it for any branch."""
    from mana_core import mobility
    from tools import verify_tree as vt

    core = walker()
    d = decide(core, 2.55, confirmed=False)  # past the stop, inside the slow-down
    assert d.reason == UNSURE and not d.stop
    assert mobility.read(core) == mobility.State.APPROACH
    assert vt.reason_owners(UNSURE) == {"slow"}
