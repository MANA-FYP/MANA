"""Close approach to static structure (Limits.static_clear_m, decision.CloseApproach): SAHARA may
crawl up to a wall, a lift wall or a door frame that its 3D camera and its lidar both see as a long,
tall, straight face standing still, and keeps the full obstacle_stop_m from everything else.

SAHARA held 0.96 m off a wall at its lowest speed (0.8 m + its travel while stopping): on a 2.5 m
landing it had almost no legal move. The scenes here run closed loop with SAHARA's own mount
(sahara_mounts.yaml, sahara_core.yaml): the lidar 0.06 m ahead of the footrest with its 0.3 m
minimum range, the 3D camera 1.2 m up and tilted down, the readers the nodes run (structure.find
and face_m, converters.nearest_in_path and surface_m) on rendered depth images and ray-cast scans,
the core and the monitor as core_node runs them, and a chair that does what it was sent after its
reaction time, changing speed at its deceleration, with odometry from its real speed."""

import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pytest
from mana_core.decision import (
    BACK_UP,
    BLIND_CLEAR_M,
    CLOSE_BESIDE,
    CLOSE_TO_WALL,
    NARROW_PASSAGE,
    RELEASE_CRAWL_S,
    WALKER,
    CloseApproach,
    Command,
    Decision,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    Priority,
    Source,
    _Seen,
)
from mana_core.monitor import Monitor
from mana_core.two_way import TwoWayCore, TwoWayMonitor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))
from mana_perception import depth as dp  # noqa: E402
from mana_perception import structure as st  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402
from mana_sim import converters as conv  # noqa: E402
from mana_sim import sahara  # noqa: E402

DT = 0.1  # the sensors report and the core decides at 10 Hz
CONFIG = sahara.load(str(ROOT / "src" / "mana_sim" / "config" / "sahara_mounts.yaml"))
CORE_YAML = (ROOT / "src" / "mana_sim" / "config" / "sahara_core.yaml").read_text()


def yaml_values(names) -> dict:
    """The numbers sahara_core.yaml sets among these names."""
    found = {k: re.search(rf"^\s*{k}:\s*([-\d.]+)", CORE_YAML, re.M) for k in names}
    return {k: float(m[1]) for k, m in found.items() if m}


def sahara_mount(**changes) -> Mount:
    """SAHARA's core Mount, as sahara.launch.py gives it: ends and sensors from sahara_mounts.yaml,
    speeds, reaction, deceleration and the lidar's minimum range from sahara_core.yaml."""
    front = {k: v for k, v in sahara.core_mount(CONFIG).items() if not k.startswith("rear.")}
    values = yaml_values(("top_mps", "reaction_s", "decel_mps2", "switch_s", "lidar_min_m"))
    return replace(Mount(**front, **values, ground_sensors=2, depth_required=True), **changes)


def sahara_limits() -> Limits:
    names = ("static_clear_m", "crawl", "static_nearer_m", "static_spread_m", "static_surface_m")
    return Limits(**yaml_values(names))


MOUNT = sahara_mount()
FRONT = MOUNT.front_wheels_m  # the footrest, ahead of base_link
LIDAR_X, LIDAR_Z = MOUNT.lidar_m, CONFIG["sensors"]["lidar_link"]["xyz"][2]
LIDAR_MIN = MOUNT.lidar_min_m
DEPTH = CONFIG["sensors"]["depth_link"]
CAM = dp.Camera.from_fov(320, 240, 1.2, DEPTH["xyz"][2], DEPTH["pitch"])  # sahara_sensors.urdf
SETTINGS = st.Settings(
    **{
        k: v
        for k, v in sahara.depth_settings(CONFIG, "depth_link").items()
        if k in ("body_m", "device_width_m")
    }
)
HALF = CONFIG["chair"]["width_m"] / 2.0 + 0.05  # sahara_node's lidar_half_m


@dataclass
class Thing:
    """Boxes (x0, x1, y0, y1, z0, z1) in the world (x along the way, y left, z up) and, for the
    lidar, circles ((x, y), r) where a body is round at its height. moves(t): how far it has come
    towards the chair by time t."""

    boxes: list
    circles: list = field(default_factory=list)
    moves: object = None
    appears_s: float = 0.0  # not there before this
    goes_s: float = math.inf  # nor from this on (a lift door opening)

    def at(self, t: float) -> tuple[list, list]:
        if not self.appears_s <= t < self.goes_s:
            return [], []
        dx = self.moves(t) if self.moves else 0.0
        boxes = [(x0 - dx, x1 - dx, y0, y1, z0, z1) for x0, x1, y0, y1, z0, z1 in self.boxes]
        return boxes, [((x - dx, y), r) for (x, y), r in self.circles]


def wall(x, top=2.5):
    return Thing([(x, x + 0.2, -3.0, 3.0, 0.0, top)])


def person(x, y=0.0):
    """Standing: a box 0.44 m wide, 0.25 m deep for the 3D camera, a round torso for the lidar."""
    return Thing(
        [(x, x + 0.25, y - 0.22, y + 0.22, 0.0, 1.75)],
        [((x + 0.12, y + dy), 0.12) for dy in (-0.11, 0.0, 0.11)],
    )


def merged(*things) -> Thing:
    return Thing([b for t in things for b in t.boxes], [c for t in things for c in t.circles])


class Chair:
    """Its front at x; does what it was sent after reaction_s, changing speed at decel_mps2."""

    def __init__(self, x: float, mount: Mount = MOUNT, still: bool = False):
        self.mount, self.x, self.v, self.sent, self.still = mount, x, 0.0, [], still

    def step(self, t: float, stop: bool, speed_limit: float) -> None:
        self.sent.append((t, 0.0 if stop else speed_limit * self.mount.top_mps))
        if self.still:  # the host does not move it (nobody pushing the joystick)
            return
        due = [v for at, v in self.sent if at <= t - self.mount.reaction_s]
        want = due[-1] if due else 0.0
        dv = self.mount.decel_mps2 * DT
        self.v = min(want, self.v + dv) if want > self.v else max(want, self.v - dv)
        self.x += self.v * DT


def segments(boxes, z):
    """A box's sides where the lidar's level plane at height z cuts it."""
    out = []
    for x0, x1, y0, y1, z0, z1 in boxes:
        if z0 <= z <= z1:
            out += [((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))]
            out += [((x0, y0), (x1, y0)), ((x0, y1), (x1, y1))]
    return out


def scan(segs=(), circles=(), n=180, min_m=0.0):
    """A 180 degree lidar scan (SAHARA's: 180 samples) of line segments ((x0, y0), (x1, y1)) and
    circles ((x, y), r) in the lidar's frame; no echo nearer than min_m (Gazebo's range min)."""
    angle_min, inc = -math.pi / 2, math.pi / (n - 1)
    ranges = []
    for i in range(n):
        dx, dy = math.cos(angle_min + i * inc), math.sin(angle_min + i * inc)
        best = math.inf
        for (x0, y0), (x1, y1) in segs:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = (x0 * ey - y0 * ex) / den
            u = (x0 * dy - y0 * dx) / den
            if t > 0 and 0 <= u <= 1:
                best = min(best, t)
        for (cx, cy), r in circles:
            b = dx * cx + dy * cy
            disc = b * b - (cx * cx + cy * cy - r * r)
            if disc >= 0 and b - math.sqrt(disc) > 0:
                best = min(best, b - math.sqrt(disc))
        ok = math.isfinite(best) and best >= min_m
        ranges.append(round(best, 2) if ok else math.inf)  # 1 cm steps, as Gazebo's
    return ranges, angle_min, inc


def lidar_report(t, boxes, circles, base_x):
    """What sahara_node sends for this scan (on_scan), with its surface_m."""
    lx = base_x + LIDAR_X
    segs = [((a - lx, b), (c - lx, e)) for (a, b), (c, e) in segments(boxes, LIDAR_Z)]
    ranges, a0, inc = scan(segs, [((x - lx, y), r) for (x, y), r in circles], min_m=LIDAR_MIN)
    found = conv.nearest_in_path(ranges, a0, inc, 0.6, 4.0, LIDAR_MIN, HALF, 0.25)
    if found is None:
        return None
    d, bearing, passage = found
    label = NARROW_PASSAGE if passage else ""
    face = conv.surface_m(ranges, a0, inc, bearing, LIDAR_MIN)
    return ObstacleReport(t, 0.9, Source.LIDAR, d, label, face, bearing)


def depth_image(boxes, base_x):
    """SAHARA's 3D camera's frame of the boxes, rendered."""
    cx = base_x + DEPTH["xyz"][0]
    return syn.render_boxes(
        [(x0 - cx, x1 - cx, y0, y1, z0, z1) for x0, x1, y0, y1, z0, z1 in boxes],
        CAM,
        rows=240,
        cols=320,
    )


def depth_ground(t, image):
    """What depth_node sends on ground for this frame: depth.read_ground and structure.clear_m."""
    r = dp.read_ground(image, CAM)
    trust = 0.0 if r.ground == dp.UNKNOWN else 0.9
    clear = st.clear_m(st.way_points(image, CAM), SETTINGS)
    return GroundReport(
        t,
        trust,
        Source.DEPTH_CAMERA,
        Ground(r.ground),
        r.distance_m,
        r.step_height_m,
        r.seen_to_m,
        clear_m=clear,
    )


def depth_report(t, boxes, base_x):
    """What depth_node sends for this frame: structure.find and its face_m."""
    image = depth_image(boxes, base_x)
    pts = st.way_points(image, CAM)
    found = st.find(image, CAM, SETTINGS, pts=pts)
    if found is None:
        return None
    face = st.face_m(pts, found.distance_m, SETTINGS, CAM)
    return ObstacleReport(
        t, 0.9, Source.DEPTH_CAMERA, found.distance_m, found.label, face, found.bearing_rad
    )


@dataclass
class Run:
    gaps: list  # the chair's front to the nearest thing, each tick
    decisions: list
    overrides: int
    stops: list  # what the chair was sent: a stop, each tick

    @property
    def least(self) -> float:
        return min(self.gaps)

    @property
    def first_stop(self) -> float:
        """How far off the nearest thing was when the chair was first sent a stop within 2 m."""
        return next((g for g, s in zip(self.gaps, self.stops, strict=True) if s and g < 2.0), 0.0)

    @property
    def last(self) -> float:
        return self.gaps[-1]


def nearest_gap(boxes, x):
    ahead = [b[0] - x for b in boxes if b[2] < HALF and b[3] > -HALF and b[1] > x]
    return min(ahead, default=math.inf)


def drive(
    things,
    limits=None,
    mount=MOUNT,
    start=2.6,
    seconds=14.0,
    depth="on",  # "on", "dead" (nothing from it), "blind" (ground but no obstacle)
    detector="live",  # "live", "quiet" (no frames), or a callable t -> (label, trust) or None
    still=False,
    manual_speed=None,
    core=None,
    monitor=None,
    depth_off_below=None,  # the 3D camera stops reading obstacles once the gap is below this
    stop_until=None,  # the user's stop holds until then
    odometry=None,  # (t, real speed) -> the (stamp, speed) messages sent; default one, as measured
    depth_bias=0.0,  # the 3D camera reads everything this much further than it is
    real_ground=False,  # the 3D camera's ground report from the real readers (depth_ground)
    clock=None,  # t -> the stamp every report and tick carries (a clock that goes back)
    surround=None,  # the all-round view: gap -> (distance, bearing, label) of its report, or None
):
    """Runs the scene closed loop as core_node runs the core and the monitor; the monitor's output
    is what the chair is sent. Things stand `start` metres past the chair's front at first."""
    limits = limits or sahara_limits()
    core = core or DecisionCore(limits, mount)
    monitor = monitor or Monitor(limits, mount)
    chair = Chair(0.0, mount, still)
    dx = start - min(b[0] for t in things for b in t.boxes)  # the nearest `start` ahead
    things = [
        Thing(
            [(a + dx, b + dx, *rest) for a, b, *rest in t.boxes],
            [((x + dx, y), r) for (x, y), r in t.circles],
            t.moves,
            t.appears_s,
            t.goes_s,
        )
        for t in things
    ]
    if stop_until is not None:
        for who in (core, monitor):
            who.on_command(Command.STOP, 1.0)
    if manual_speed is not None:
        core.on_command(Command.SPEED_UP, 1.0)  # manual
        core.user_speed = manual_speed
    gaps, decisions, overrides, stops = [], [], 0, []
    t = 100.0
    for _ in range(int(seconds / DT)):
        t += DT
        ts = clock(t) if clock else t  # what the reports and the ticks are stamped
        if stop_until is not None and abs(t - stop_until) < DT / 2:
            for who in (core, monitor):
                who.on_command(Command.GO, 1.0)
        boxes, circles = [], []
        for th in things:
            b, c = th.at(t)
            boxes += b
            circles += c
        base = chair.x - FRONT
        gap = nearest_gap(boxes, chair.x)
        reports = [lidar_report(ts, boxes, circles, base)]
        if surround is not None and (seen := surround(gap)) is not None:
            reports.append(ObstacleReport(ts, 0.9, Source.SURROUND, seen[0], seen[2], 0.0, seen[1]))
        if depth == "on" and not (depth_off_below and gap < depth_off_below):
            r = depth_report(ts, boxes, base)
            reports.append(r and replace(r, distance_m=r.distance_m + depth_bias))
        frames = []  # detector_frame: each frame looked at, and the nearest thing named
        if detector == "live":
            frames.append(ObstacleReport(ts, 0.9, Source.DETECTOR, math.inf))
        elif callable(detector):
            seen = detector(t)
            if seen is not None:
                label, trust = seen  # "": a frame looked at with nothing found
                d = gap + FRONT - MOUNT.camera_m if label else math.inf
                frames.append(ObstacleReport(ts, trust, Source.DETECTOR, d, label, 0.0, 0.0))
                if label:  # and on the obstacle topic, as detector_node sends it
                    reports.append(frames[-1])
        # the 3D camera measures the ground up to what stands in the way (or 3 m), from itself;
        # with depth "blind" it reads the ground but not the wall
        ground_to = 3.0 if depth == "blind" else min(3.0, gap + FRONT - DEPTH["xyz"][0])
        sent = [(at + ts - t, v) for at, v in odometry(t, chair.v)] if odometry else [(ts, chair.v)]
        if real_ground:
            g = depth_ground(ts, depth_image([] if depth == "blind" else boxes, base))
        else:
            g = GroundReport(ts, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=ground_to)
            g = replace(g, clear_m=ground_to)  # all of the way clear up to what stands in it
        for who in (core, monitor):
            who.on_ground(GroundReport(ts, 0.9, Source.CAMERA, Ground.FLAT, seen_to_m=3.0))
            if depth != "dead":
                who.on_ground(g)
            who.on_motion(MotionReport(ts, 0.9))
            for stamp, speed in sent:
                who.on_odometry(stamp, speed)
            for f in frames:
                who.on_detector_frame(f)
            for r in reports:
                if r is not None:
                    who.on_obstacle(r)
        d = core.tick(ts)
        v = monitor.check(ts, d.stop, d.speed_limit)
        if v.overridden:
            overrides += 1
            core.on_override(v.stop, v.speed_limit)
        assert not (d.stop and not v.stop)  # the monitor never releases a stop of the core's
        decisions.append(d)
        stops.append(v.stop)
        chair.step(t, v.stop, v.speed_limit)
        gaps.append(nearest_gap(boxes, chair.x))
    return Run(gaps, decisions, overrides, stops)


FULL = 0.7  # at least this far off: the full margin held (main: 0.78 to 0.9 m in these scenes)


# ---- the close approach works where it should


@pytest.mark.parametrize("decel", [None, 1.5])  # sahara_core.yaml's, and the campus sim's measure
def test_sahara_crawls_to_about_0_2_m_of_a_wall_both_sensors_see(decel):
    mount = MOUNT if decel is None else replace(MOUNT, decel_mps2=decel)
    run = drive([wall(0.0)], mount=mount)
    assert 0.12 <= run.last <= 0.3, run.last
    assert run.decisions[-1].stop and run.decisions[-1].reason == "Obstacle ahead, stopping"
    assert any(d.reason == CLOSE_TO_WALL for d in run.decisions)
    assert run.overrides == 0


def test_a_door_frame_too_narrow_to_pass_keeps_the_full_margin():
    # cut: SAHARA's 3D camera sees too little of the wall beside a 0.66 m opening (its view is
    # 1.2 rad wide) to measure a 0.6 m face, and a face is not taken from the lidar alone
    frame = Thing([(0.0, 0.2, -3.0, -0.33, 0.0, 2.5), (0.0, 0.2, 0.33, 3.0, 0.0, 2.5)])
    run = drive([frame])
    assert run.least >= FULL, run.least


def test_on_a_landing_with_stairs_up_in_view_core_and_monitor_agree():
    # the reviewer's landing: a wall 0.5 m off, the 3D camera reading stairs up further on
    limits = sahara_limits()
    core, monitor = DecisionCore(limits, MOUNT), Monitor(limits, MOUNT)
    for who in (core, monitor):
        who.on_ground(GroundReport(100.0, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_UP, 2.6, 0.17))
    run = drive([wall(0.0)], core=core, monitor=monitor, seconds=10.0)
    assert run.overrides == 0


# ---- and keeps the full margin everywhere else


@pytest.mark.parametrize("depth", ["dead", "blind"])
def test_a_wall_the_lidar_alone_sees_keeps_the_full_margin(depth):
    run = drive([wall(0.0)], depth=depth)
    assert run.least >= FULL, run.least


@pytest.mark.parametrize("decel", [None, 1.5])
def test_a_person_lying_across_the_path_keeps_the_full_margin(decel):
    mount = MOUNT if decel is None else replace(MOUNT, decel_mps2=decel)
    body = Thing([(0.0, 0.35, -0.85, 0.85, 0.0, 0.35)])
    run = drive([body], mount=mount)
    assert run.least >= FULL, run.least


def test_a_low_flat_thing_a_cabinet_or_a_car_side_keeps_the_full_margin():
    run = drive([Thing([(0.0, 0.5, -0.45, 0.45, 0.0, 1.0)])])
    assert run.least >= FULL, run.least


@pytest.mark.parametrize("detector", ["live", "quiet"])
def test_two_people_shoulder_to_shoulder_keep_the_full_margin(detector):
    pair = merged(person(0.0, -0.23), person(0.0, 0.23))
    named = (lambda t: ("person", 0.9)) if detector == "live" else "quiet"
    run = drive([pair], detector=named)
    assert run.least >= FULL, run.least


@pytest.mark.parametrize("before", [0.08, 0.1])
@pytest.mark.parametrize("depth", ["on", "dead"])
def test_a_leg_or_a_person_just_before_a_wall_keeps_the_full_margin(before, depth):
    leg = Thing([(-before - 0.12, -before, -0.06, 0.06, 0.0, 0.9)], [((-before - 0.06, 0.0), 0.06)])
    run = drive([wall(0.0), leg], depth=depth)
    assert run.least >= FULL, run.least
    run = drive([wall(0.0), Thing(person(-before - 0.25).boxes, person(-before - 0.25).circles)])
    assert run.least >= FULL, run.least


def test_without_a_detector_running_the_full_margin_holds():
    run = drive([wall(0.0)], detector="quiet")  # SAHARA as launched
    assert run.least >= FULL, run.least


def test_a_person_the_detector_named_keeps_the_full_margin_after_its_frames_stop():
    run = drive([wall(0.0)], detector=lambda t: ("person", 0.9) if t < 105.0 else None)
    assert run.least >= FULL, run.least


def until(run: Run, t: float) -> float:
    """The least gap before time t."""
    return min(run.gaps[: int(round((t - 100.0) / DT))])


def test_a_person_named_at_low_trust_still_keeps_the_full_margin():
    # trust 0.45 (confidence 0.55 in dim light), then frames with nothing found: VETO_S after
    run = drive([wall(0.0)], detector=lambda t: ("person", 0.45) if t < 104.0 else ("", 0.9))
    assert until(run, 108.9) >= FULL, until(run, 108.9)


def test_a_person_named_once_keeps_the_full_margin_for_veto_s():
    # named once 1.9 m off, then the detector looking and finding nothing
    run = drive(
        [wall(0.0)], detector=lambda t: ("person", 0.9) if 102.8 <= t < 102.9 else ("", 0.9)
    )
    assert until(run, 107.7) >= FULL, until(run, 107.7)


DOOR = Thing([(0.0, 0.05, -1.5, 1.5, 0.0, 2.0)], appears_s=102.0)


def test_a_long_face_that_appears_in_front_of_a_stopped_chair_keeps_the_full_margin():
    # a door shut or a cart pushed 0.55 m in front of a chair held by its user, who then says go
    run = drive([DOOR], start=0.55, stop_until=104.0, seconds=10.0)
    assert run.least >= 0.5, run.least


@pytest.mark.parametrize("mps", [0.1, 0.2, 0.25])
def test_a_long_face_coming_at_a_chair_that_stands_still_keeps_the_full_margin(mps):
    cart = Thing([(0.0, 0.5, -1.5, 1.5, 0.0, 2.0)], moves=lambda t: mps * (t - 100.0))
    run = drive([cart], still=True, seconds=2.0 / mps + 2.0)
    first = next(g for g, d in zip(run.gaps, run.decisions, strict=True) if d.stop and g < 2.0)
    assert first >= 0.85, first


def test_a_close_face_lost_by_both_sensors_holds_the_stop():
    # crawling in, the 3D camera stops reading the wall inside the lidar's blind zone
    run = drive([wall(0.0)], depth_off_below=0.33)
    assert run.least > 0.1, run.least
    assert all(d.stop for d in run.decisions[-20:])


def test_at_full_manual_speed_it_never_hits_and_never_releases_towards_the_wall():
    run = drive([wall(0.0)], start=6.0, manual_speed=1.0, seconds=16.0)
    assert run.least >= 0.12, run.least
    assert run.overrides == 0


def test_looking_behind_with_no_lidar_there_keeps_the_full_margin():
    rear = replace(MOUNT, lidar_m=0.0)
    limits = sahara_limits()
    core, monitor = TwoWayCore(limits, MOUNT, rear), TwoWayMonitor(limits, MOUNT, rear)
    core.look(True)
    monitor.look(True)
    # only the 3D camera looks behind (sahara.core_mount: no rear lidar): a wall there is never
    # agreed by two sensors
    reports = []
    for i in range(40):
        t = 100.0 + i * DT
        for who in (core, monitor):
            who.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT), True)
            who.on_ground(GroundReport(t, 0.9, Source.CAMERA, Ground.FLAT), True)
            who.on_motion(MotionReport(t, 0.9))
            who.on_odometry(t, 0.0)
            who.on_detector_frame(ObstacleReport(t, 0.9, Source.DETECTOR, math.inf))
            who.on_obstacle(
                ObstacleReport(t, 0.9, Source.DEPTH_CAMERA, 1.0, "wall", 2.0, 0.0), True
            )
        reports.append(core.tick(t))
    assert not core.close.credited and reports[-1].stop


def test_the_defaults_are_off_and_stop_as_main():
    run = drive([wall(0.0)], limits=Limits())
    assert run.least >= 0.75 and run.decisions[-1].stop
    assert not any(d.reason == CLOSE_TO_WALL for d in run.decisions)
    assert Limits().static_clear_m == 0.0


def test_the_crawl_keeps_a_reason_a_host_acts_on():
    core = DecisionCore(sahara_limits(), MOUNT)
    core.now = 100.0
    core.close.credited = {Source.DEPTH_CAMERA}
    core.obstacles[Source.DEPTH_CAMERA] = ObstacleReport(100.0, 0.9, Source.DEPTH_CAMERA, 0.6)
    for mode, reason, said in (
        (Mode.TRACKS, "Going down the stairs on tracks", "Going down the stairs on tracks"),
        (Mode.WHEELS, "Level ground", CLOSE_TO_WALL),
    ):
        core.mode = mode
        core.decision = Decision(mode, False, 0.3, reason, Priority.WARNING)
        core._cap_near_structure()
        assert (core.decision.speed_limit, core.decision.reason) == (core.limits.crawl, said)


# ---- the monitor checks with the same rule: each part of it is needed (mutation checks)


class Broken(DecisionCore):
    """A core whose tree always says go at the crawl: only the monitor can stop."""

    def tick(self, now):
        super().tick(now)
        self.decision = Decision(Mode.WHEELS, False, self.limits.crawl, "Level ground", 0)
        return self.decision


LYING = Thing([(0.0, 0.35, -0.85, 0.85, 0.0, 0.35)])
MUTATIONS = {  # the monitor's CloseApproach part made to let everything by: a scene it guards
    "_ready": (lambda self, now: True, dict(things=[wall(0.0)], detector="quiet")),
    "_agree": (lambda self, d, li: True, dict(things=[LYING])),
    "_steady": (
        lambda self, s, now: True,
        dict(things=[Thing([(0.0, 0.5, -1.5, 1.5, 0.0, 2.0)], moves=lambda t: 0.2 * (t - 100.0))]),
    ),
    "_from_afar": (lambda self, s: True, dict(things=[DOOR], start=0.55, stop_until=104.0)),
    "_update_blind": (
        lambda self, now, credited, ground: None,
        dict(things=[wall(0.0)], depth_off_below=0.33),
    ),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_each_part_of_the_monitors_rule_is_needed(name, monkeypatch):
    permissive, scene = MUTATIONS[name]
    scene = dict(scene)
    things = scene.pop("things")
    limits = sahara_limits()
    scene.setdefault("seconds", 22.0)  # at the crawl all the way
    kept = drive(things, core=Broken(limits, MOUNT), monitor=Monitor(limits, MOUNT), **scene)
    monkeypatch.setattr(CloseApproach, name, permissive)
    lost = drive(things, core=Broken(limits, MOUNT), monitor=Monitor(limits, MOUNT), **scene)
    monkeypatch.undo()
    # with the part, the monitor stops the chair further off (first, or at the closest)
    gained = max(kept.first_stop - lost.first_stop, kept.least - lost.least)
    assert gained > 0.1, (name, kept.first_stop, lost.first_stop, kept.least, lost.least)


def test_each_way_keeps_its_own_close_approach_in_the_monitor():
    class Shared(TwoWayMonitor):  # the mutation: one close approach for both ways
        VIEW = tuple(v for v in TwoWayMonitor.VIEW if v != "close")
        SHARED = (*TwoWayMonitor.SHARED, "close")

        def __init__(self, *args):
            super().__init__(*args)
            del self._other["close"]

        def on_odometry(self, *args):
            self.close.on_odometry(*args)

    limits = sahara_limits()

    def backing(monitor) -> bool:
        """A wall agreed 0.4 m ahead, then backing towards a long low "wall" 0.4 m behind that
        only the rear 3D camera sees: the monitor, asked for the crawl, stops or not."""
        verdict = None
        for i in range(30):
            t = 100.0 + i * DT
            if i == 20:
                monitor.look(True)
            for behind in (False, True):
                monitor.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT), behind)
            monitor.on_odometry(t, 1.0 if i < 16 else 0.0)
            monitor.on_detector_frame(ObstacleReport(t, 0.9, Source.DETECTOR, math.inf))
            far = max(0.4, 2.0 - 0.1 * i)  # a wall come to from afar, 0.4 m ahead from 1.6 s
            ahead = [(Source.LIDAR, "")] + ([(Source.DEPTH_CAMERA, "wall")] if i < 20 else [])
            for src, label in ahead:
                raw = far + MOUNT.ahead_of_sensor(src, Mode.WHEELS, False, True)
                monitor.on_obstacle(ObstacleReport(t, 0.9, src, raw, label, 2.0, 0.0))
            if i >= 20:
                raw = 0.4 + MOUNT.ahead_of_sensor(Source.DEPTH_CAMERA, Mode.WHEELS, False, True)
                r = ObstacleReport(t, 0.9, Source.DEPTH_CAMERA, raw, "wall", 2.0, 0.0)
                monitor.on_obstacle(r, True)
            verdict = monitor.check(t, False, limits.crawl)
        return verdict.stop

    assert backing(TwoWayMonitor(limits, MOUNT, replace(MOUNT, lidar_m=0.0)))
    assert not backing(Shared(limits, MOUNT, replace(MOUNT, lidar_m=0.0)))


# ---- each sensor's face length


def face_ahead(ranges, angle_min, inc):
    found = conv.nearest_ahead(ranges, angle_min, inc, 0.6, 4.0, 0.3, 0.45)
    return conv.surface_m(ranges, angle_min, inc, found[1], 0.3)


def body(x, y=0.0):
    return [((x + 0.12, y + dy), 0.12) for dy in (-0.11, 0.0, 0.11)]


LIDAR_SCENES = {  # name: (segments, circles, a long face), in the lidar's frame
    "wall": ([((0.5, -3.0), (0.5, 3.0))], [], True),
    "wall at an angle": ([((0.4, -1.5), (1.2, 1.5))], [], True),
    "door frame": (
        [((0.5, -3.0), (0.5, -0.35)), ((0.5, -0.35), (0.6, -0.35))]
        + [((0.5, 0.35), (0.5, 3.0)), ((0.5, 0.35), (0.6, 0.35))]
        + [((1.5, -3.0), (1.5, 3.0))],
        [],
        True,
    ),
    "person": ([((3.0, -3.0), (3.0, 3.0))], body(0.5), False),
    "person against a wall": ([((0.8, -3.0), (0.8, 3.0))], body(0.55), False),
    "person 0.1 m before a wall": ([((0.85, -3.0), (0.85, 3.0))], body(0.5), False),
    "leg 0.08 m before a wall": ([((0.7, -3.0), (0.7, 3.0))], [((0.56, 0.0), 0.06)], False),
    "two legs": ([((3.0, -3.0), (3.0, 3.0))], [((0.5, -0.1), 0.06), ((0.5, 0.1), 0.06)], False),
    "pole": ([((3.0, -3.0), (3.0, 3.0))], [((0.5, 0.0), 0.05)], False),
}


@pytest.mark.parametrize("name", LIDAR_SCENES)
def test_the_lidar_tells_a_long_straight_face_from_a_person_legs_or_a_pole(name):
    segs, circles, long = LIDAR_SCENES[name]
    face = face_ahead(*scan(segs, circles))
    assert (face >= 0.6) == long, (name, face)


DEPTH_SCENES = {  # name: (boxes from SAHARA's 3D camera, a long face)
    "wall": ([(1.0, 1.1, -3.0, 3.0, 0.0, 2.5)], True),
    # too little of the wall beside it in view: see the closed loop door frame test
    "door frame": ([(1.0, 1.1, -3.0, -0.35, 0.0, 2.5), (1.0, 1.1, 0.35, 3.0, 0.0, 2.5)], False),
    "person": ([(1.0, 1.25, -0.22, 0.22, 0.0, 1.75)], False),
    "person before a wall": (
        [(1.0, 1.25, -0.22, 0.22, 0.0, 1.75), (1.5, 1.6, -3.0, 3.0, 0, 2.5)],
        False,
    ),
    "lying person": ([(1.0, 1.35, -0.85, 0.85, 0.0, 0.35)], False),
    "cabinet 1.0 m high": ([(1.0, 1.5, -0.45, 0.45, 0.0, 1.0)], False),
}


@pytest.mark.parametrize("name", DEPTH_SCENES)
def test_the_3d_camera_tells_a_long_tall_straight_face_from_a_person_or_low_things(name):
    boxes, long = DEPTH_SCENES[name]
    image = syn.render_boxes(boxes, CAM, rows=240, cols=320)
    for frame in (image, syn.noisy(image, np.random.default_rng(3))):
        pts = st.way_points(frame, CAM)
        found = st.find(frame, CAM, SETTINGS, pts=pts)
        face = st.face_m(pts, found.distance_m, SETTINGS, CAM)
        assert (face >= 0.6) == long, (name, found, face)


@pytest.mark.parametrize("width", [None, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
def test_the_3d_camera_sees_the_chairs_whole_width_clear_only_through_a_gap_wider_than_it(width):
    # a lift door 0.18 m past SAHARA's front, open `width` in the middle (None: no door)
    front = SETTINGS.body_m  # the front, ahead of the camera
    leaf = front + 0.185
    w = (width or 0.0) / 2.0
    boxes = [(leaf, leaf + 0.2, -3.0, -w, 0.0, 2.5), (leaf, leaf + 0.2, w, 3.0, 0.0, 2.5)]
    image = syn.render_boxes(boxes if width else [], CAM, rows=240, cols=320)
    wide = width is None or width > SETTINGS.device_width_m
    for frame in (image, syn.noisy(image, np.random.default_rng(3))):
        clear = st.clear_m(st.way_points(frame, CAM), SETTINGS) - front
        assert (clear >= 0.185 + BLIND_CLEAR_M) == wide, (width, clear)
        if width:  # the leaves too close to read: nothing seen through, nothing clear
            unread = np.where(frame < 1.1, np.nan, frame)
            assert st.clear_m(st.way_points(unread, CAM), SETTINGS) - front < 0.185, width


# ---- the all-round view (Mount.surround, Source.SURROUND: SAHARA's gate, mana_chair) sees the
# same wall from the front: it counts as the face both 3D sensors agreed on only where it is that
# face, and only when it is not a walker coming into the path, beside or behind, or beside the way


SURROUND = sahara_mount(surround=True)


def sees(gap):
    """The gate's report of what is nearest in the path, from the front (surround.report)."""
    return (gap, 0.0, "") if math.isfinite(gap) else None


def test_a_wall_the_all_round_view_also_sees_is_approached_to_about_0_2_m():
    run = drive([wall(0.0)], mount=SURROUND, surround=sees)
    assert 0.12 <= run.last <= 0.3 and run.overrides == 0, (run.last, run.overrides)


@pytest.mark.parametrize(
    "seen",
    [
        lambda gap: (gap - 0.4, 0.6, ""),  # a person beside the path, 0.4 m before the wall
        lambda gap: (gap, 0.9, ""),  # at the wall's distance, but well off to the side
        lambda gap: (gap, 0.0, WALKER),  # someone walking into the path there
        lambda gap: (gap, 0.0, "beside"),  # in the way of a turn
    ],
)
def test_an_all_round_report_that_is_not_the_agreed_wall_keeps_the_full_margin(seen):
    run = drive([wall(0.0)], mount=SURROUND, surround=lambda gap: seen(gap) if gap < 3 else None)
    assert run.least >= FULL, run.least


def test_the_all_round_view_alone_keeps_the_full_margin():
    run = drive([wall(0.0)], mount=SURROUND, surround=sees, depth="dead")
    assert run.least >= FULL, run.least


# ---- second review of #398: nothing lets a held face go but measured backing off, turning, or the
# ground seen past it; odometry is taken as any report


HELD = dict(things=[wall(0.0)], depth_off_below=0.33, seconds=20.0)  # held 0.18 m off, unseen


def held_to_the_end(run: Run) -> bool:
    return run.least > 0.1 and all(d.stop for d in run.decisions[-40:])


def test_a_wall_neither_sensor_sees_any_more_is_held_and_the_user_told_to_back_up():
    run = drive(**HELD)
    assert held_to_the_end(run) and run.decisions[-1].reason == BACK_UP


def test_a_late_odometry_message_does_not_let_a_held_wall_go():
    # one message stamped 0.12 s before the one before it, at 114 s
    def late(t, v):
        return [(t, v)] + ([(t - 0.22, v)] if abs(t - 114.0) < DT / 2 else [])

    assert held_to_the_end(drive(**HELD, odometry=late))


def test_a_clock_gone_back_does_not_let_a_held_wall_go():
    def back(t, v):
        return [(t - 30.0, v)] if t > 114.0 else [(t, v)]  # a bag played again from 30 s back

    assert held_to_the_end(drive(**HELD, odometry=back))


def test_a_gap_in_the_odometry_is_not_counted_as_backing_off():
    # one reading of -0.15 m/s, then none for 8 s, then zeros: the chair never moved
    def gap(t, v):
        if abs(t - 114.0) < DT / 2:
            return [(t, -0.15)]
        return [] if 114.0 < t < 122.0 else [(t, v)]

    run = drive(**{**HELD, "seconds": 26.0}, odometry=gap)
    assert held_to_the_end(run)


@pytest.mark.parametrize("at", [0.5, 0.8, 0.95])
def test_a_nan_in_the_odometry_never_switches_off_the_obstacle_stop(at):
    for who in (DecisionCore(sahara_limits(), MOUNT), Monitor(sahara_limits(), MOUNT)):
        for i in range(20):
            t = 100.0 + i * DT
            who.on_ground(GroundReport(t, 0.9, Source.CAMERA, Ground.FLAT, seen_to_m=3.0))
            who.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
            who.on_motion(MotionReport(t, 0.9))
            who.on_odometry(t, math.nan if i == 2 else 0.0)
            who.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, at))
            stop = (
                who.tick(t).stop if isinstance(who, DecisionCore) else who.check(t, False, 1.0).stop
            )
        assert stop


def test_a_nan_in_the_odometry_while_crawling_in_changes_nothing():
    def nan(t, v):
        return [(t, math.nan)] if abs(t - 104.0) < DT / 2 else [(t, v)]

    run = drive([wall(0.0)], odometry=nan)
    assert 0.12 <= run.last <= 0.3 and run.overrides == 0


def test_the_stop_is_for_the_nearer_of_the_two_sensors():
    # the 3D camera reads the wall 0.14 m further than it is (its mount is not measured)
    run = drive([wall(0.0)], depth_bias=0.14)
    assert run.least >= 0.12, run.least


def test_a_panel_that_appears_just_before_a_followed_wall_keeps_the_full_margin():
    # a wall 1.0 m ahead of a held chair; a panel 1.2 m wide, 2 m high appears 0.55 m ahead
    panel = Thing([(0.0, 0.05, -0.6, 0.6, 0.0, 2.0)], appears_s=102.0)
    run = drive([panel, wall(0.45)], start=0.55, stop_until=104.0, seconds=10.0)
    assert run.least >= 0.5, run.least


def first_go_after(run: Run, t: float) -> float:
    """When the chair was first let go after time t (inf: never)."""
    times = [100.0 + (i + 1) * DT for i in range(len(run.decisions))]
    return next(
        (s for s, d in zip(times, run.decisions, strict=True) if s > t and not d.stop), math.inf
    )


def test_a_lift_door_that_opens_lets_the_held_chair_go_on_after_half_a_second():
    door = Thing(wall(0.0).boxes, goes_s=112.0)  # the 3D camera then sees the ground past it
    run = drive([door], depth_off_below=0.33, seconds=20.0)
    assert any(d.reason == BACK_UP for d in run.decisions)  # held, unseen, before it opened
    assert 112.5 <= first_go_after(run, 112.0) <= 113.5, first_go_after(run, 112.0)
    assert not run.decisions[-1].stop


def test_a_glass_door_the_3d_camera_sees_through_keeps_the_chair_held():
    # held 0.18 m off a lift door, unseen; it is then a glass panel: the 3D camera and the lidar
    # see through it (Gazebo's lidar does not see glass either) and read the floor past it, but
    # the detector's glass segmentation names it
    door = Thing(wall(0.0).boxes, goes_s=112.0)
    run = drive(
        [door],
        depth_off_below=0.33,
        seconds=20.0,
        detector=lambda t: ("glass", 0.9) if t >= 111.0 else ("", 0.9),
    )
    assert first_go_after(run, 112.0) == math.inf
    assert run.decisions[-1].reason == BACK_UP


SLIT_AT = 112.0


def slit(width):
    """A lift door the chair is held at, 0.18 m off and seen by neither sensor, that from SLIT_AT
    stands open `width` in the middle: two leaves (review of #398)."""
    w = width / 2.0
    leaves = [(0.0, 0.2, -3.0, -w, 0.0, 2.5), (0.0, 0.2, w, 3.0, 0.0, 2.5)]
    return [Thing(wall(0.0).boxes, goes_s=SLIT_AT), Thing(leaves, appears_s=SLIT_AT)]


def limits_after(run: Run, t: float, seconds: float) -> list:
    """The speed limits sent from time t for so many seconds."""
    times = [100.0 + (i + 1) * DT for i in range(len(run.decisions))]
    return [
        d.speed_limit for s, d in zip(times, run.decisions, strict=True) if t <= s < t + seconds
    ]


@pytest.mark.parametrize("width", [0.4, 0.5, 0.6, 0.7, 0.8])
def test_a_lift_door_open_less_than_the_chair_is_wide_keeps_it_held(width):
    # SAHARA is 0.75 m wide. The 3D camera's ground report is the real readers' on the rendered
    # frame: the median down the middle reads level ground to 3 m through a 0.4 m gap, but the
    # whole width is not seen clear (structure.clear_m) until the gap is wider than the chair
    run = drive(slit(width), depth_off_below=0.33, seconds=20.0, real_ground=True)
    assert any(d.reason == BACK_UP for d in run.decisions)  # held, unseen, before it opened
    go = first_go_after(run, SLIT_AT)
    if width < CONFIG["chair"]["width_m"]:
        assert go == math.inf and run.least > 0.1, (go, run.least)
    else:
        assert go <= SLIT_AT + 2.0, go
        assert max(limits_after(run, go, 1.0)) <= sahara_limits().crawl  # the crawl at first


@pytest.mark.parametrize("at", [102.2, 102.9])
def test_a_lift_door_that_opens_while_the_chair_is_still_well_off_lets_it_go(at):
    # fourth review of #398: crawling in from 0.9 m, the door opens 0.83 or 0.71 m off. The width
    # must be seen clear 0.5 m past it; clear_m looked only 1.0 m past the front, and the chair
    # was held until it backed off
    door = Thing(wall(0.0).boxes, goes_s=at)
    run = drive([door], start=0.9, seconds=12.0, real_ground=True)
    assert any(d.reason == BACK_UP for d in run.decisions)  # lost, held, then let go
    assert not run.decisions[-1].stop, run.decisions[-1].reason


def test_a_lift_door_that_opens_too_narrow_while_the_chair_is_still_well_off_keeps_it_held():
    shut, leaves = slit(0.6)
    run = drive(
        [Thing(shut.boxes, goes_s=102.9), Thing(leaves.boxes, appears_s=102.9)],
        start=0.9,
        seconds=12.0,
        real_ground=True,
    )
    assert run.decisions[-1].stop and run.least > 0.1, (run.decisions[-1].reason, run.least)


def test_after_a_held_face_is_let_go_the_chair_crawls_for_a_second():
    door = Thing(wall(0.0).boxes, goes_s=112.0)
    run = drive([door], depth_off_below=0.33, seconds=20.0, real_ground=True)
    go = first_go_after(run, 112.0)
    assert go < math.inf
    assert max(limits_after(run, go, RELEASE_CRAWL_S - DT / 2)) <= sahara_limits().crawl
    assert max(limits_after(run, go + RELEASE_CRAWL_S + DT, 5.0)) > sahara_limits().crawl


def test_the_lidar_seeing_anything_in_the_way_before_the_ground_seen_past_keeps_the_hold():
    c = CloseApproach(sahara_limits(), MOUNT)
    c.on_odometry(100.0, 0.0)
    c.watch, c.detector_at = (0.2, 0.0), 100.0
    c.clear = [99.4 + 0.1 * i for i in range(6)]
    ground = (100.0, 3.0, 1.0)
    assert c._seen_past(100.0, ground, 0.2)
    edge = ObstacleReport(100.0, 0.9, Source.LIDAR, 0.5, "", 0.0, 1.0)  # a leaf's edge, 0.5 m off
    c.on_obstacle(edge, 0.5)
    assert not c._seen_past(100.0, ground, 0.2)
    c.seen.clear()
    beside = replace(edge, label=NARROW_PASSAGE)  # a jamb beside the way, a hand from the chair
    c.on_obstacle(beside, 0.5)
    assert c._seen_past(100.0, ground, 0.2)


@pytest.mark.parametrize("label", [NARROW_PASSAGE, CLOSE_BESIDE, "beside", "behind"])
def test_a_report_beside_the_way_does_not_count_as_the_held_face_still_seen(label):
    c = CloseApproach(sahara_limits(), MOUNT)
    c.on_odometry(100.0, 0.0)
    c.watch = (0.2, 0.0)
    c.on_obstacle(ObstacleReport(100.0, 0.9, Source.LIDAR, 0.45, label, 0.0, 1.2), 0.2)
    c.update(100.0)
    assert c.blind == 0.2  # held: a jamb a hand off the way is not the face ahead


@pytest.mark.parametrize("back", [5.0, 10.0, 60.0])
def test_a_held_wall_is_let_go_by_what_is_seen_after_the_clock_went_back(back):
    # review of #398: held 0.18 m off, then at 112 s the clock goes back (a world reset) and the
    # way is open. The detector's last frame from before is ahead of the clock now; a held face
    # is let go once the clock has gone back, by what is seen after it. A stamp up to
    # clock_back_s back is a late one, which the core drops as such, until the clock catches up
    door = Thing(wall(0.0).boxes, goes_s=112.0)
    run = drive(
        [door], depth_off_below=0.33, seconds=26.0, clock=lambda t: t - back if t >= 112.0 else t
    )
    assert any(d.reason == BACK_UP for d in run.decisions)
    late = back if back <= sahara_limits().clock_back_s else 0.0
    assert first_go_after(run, 112.0) <= 114.0 + late, first_go_after(run, 112.0)


def test_the_3d_camera_alone_carries_on_only_with_a_long_face_at_the_same_place_and_side():
    c = CloseApproach(sahara_limits(), MOUNT)
    c.agreed = (100.0, 2.5, 0.0)

    def seen(surface, side, label="wall"):
        return _Seen(100.0, 0.9, 0.4, side, 2.5, label, surface)

    assert c._handover(seen(0.9, 0.0), 100.0)
    assert not c._handover(seen(0.0, 0.0, "narrow opening"), 100.0)  # no long face
    assert not c._handover(seen(0.9, 0.5), 100.0)  # off to the side (bearing 1.0 rad)


def test_with_no_static_structure_an_infinite_stop_distance_stops_for_nothing():
    # the demo server's own core is given obstacle_stop_m inf until core_node's limits come
    # (demo/ros_core.py): with the setting off and no obstacle, that is no stop
    core = DecisionCore(Limits(), MOUNT)
    core.obstacle_stop_m = lambda: math.inf
    assert not core._obstacle_stop_seen(0.0)
