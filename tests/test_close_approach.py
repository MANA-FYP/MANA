"""Close approach to static structure (Limits.static_clear_m): a device may crawl up to a wall, a
lift wall or a door frame that its 3D sensors see standing still, and keeps the full
obstacle_stop_m from people, moving things, unknown things, what only the camera sees, and glass.

SAHARA held 0.96 m off a wall at its lowest speed (0.8 m + its travel while stopping): on a 2.5 m
landing it had almost no legal move. The chair here is a small physical model: it does what it was
sent after reaction_s, changing speed at decel_mps2, so the tests do not trust the core's own
estimate of how far it went."""

import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from mana_core.decision import (
    CLOSE_TO_WALL,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.monitor import Monitor
from mana_core.two_way import TwoWayCore, TwoWayMonitor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))
from mana_perception import structure as st  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402
from mana_sim import converters as conv  # noqa: E402

DT = 0.1  # the sensors report and the core decides at 10 Hz
LONG = 2.0  # a wall's straight face, as the lidar measures it (ObstacleReport.surface_m)


def sahara(keys) -> dict:
    """These parameters as SAHARA's core runs with them (sahara_core.yaml)."""
    text = (ROOT / "src" / "mana_sim" / "config" / "sahara_core.yaml").read_text()
    return {k: float(re.search(rf"^\s*{k}:\s*([\d.]+)", text, re.M)[1]) for k in keys}


# SAHARA's top speed, reaction and deceleration, whatever the yaml says (1.0 m/s2 on main; 1.5
# measured in the campus simulation): the tests hold for both
MOUNT = Mount(**sahara(("top_mps", "reaction_s", "decel_mps2")))


def sahara_limits() -> Limits:
    """The Limits SAHARA's core runs with: those set in sahara_core.yaml, defaults for the rest."""
    keys = ("static_clear_m", "crawl", "static_nearer_m", "static_spread_m", "static_surface_m")
    return Limits(**sahara(keys))


class Chair:
    """Drives along a line towards things at fixed places (or moving ones): x is its front."""

    def __init__(self, mount: Mount = MOUNT):
        self.mount, self.x, self.v, self.sent = mount, 0.0, 0.0, []  # sent: (t, m/s)

    def step(self, t: float, stop: bool, speed_limit: float) -> None:
        self.sent.append((t, 0.0 if stop else speed_limit * self.mount.top_mps))
        due = [v for at, v in self.sent if at <= t - self.mount.reaction_s]
        want = due[-1] if due else 0.0
        dv = self.mount.decel_mps2 * DT
        self.v = min(want, self.v + dv) if want > self.v else max(want, self.v - dv)
        self.x += self.v * DT


def level(core, t: float, behind: bool = False) -> None:
    for src in (Source.CAMERA, Source.DEPTH_CAMERA):
        g = GroundReport(t, 0.9, src, Ground.FLAT, math.nan, seen_to_m=3.0)
        core.on_ground(g, behind) if behind else core.on_ground(g)
    core.on_motion(MotionReport(t, 0.9))


def drive(
    limits: Limits,
    things,
    seconds: float = 25.0,
    manual_speed: float | None = None,
    core=None,
    monitor=None,
    behind: bool = False,
):
    """Runs the core and the monitor as core_node does (the monitor's output is what the chair is
    sent) towards `things`: (source, label, place[, surface]) with place a number or a function of
    time, surface the straight face it lies on (0: none). Returns the chair, the decisions and the
    monitor's overrides."""
    core = core or DecisionCore(limits, MOUNT)
    monitor = monitor or Monitor(limits, MOUNT)
    chair = Chair()
    if manual_speed is not None:
        for _ in range(4):
            core.on_command(Command.SPEED_UP, 1.0)  # manual, at full speed
        core.user_speed = manual_speed
    decisions, overrides = [], 0
    t = 100.0
    for _ in range(int(seconds / DT)):
        t += DT
        for who in (core, monitor):
            level(who, t, behind)
            for source, label, place, *face in things:
                at = place(t) if callable(place) else place
                r = ObstacleReport(t, 0.9, source, at - chair.x, label, *face)
                who.on_obstacle(r, behind) if behind else who.on_obstacle(r)
        d = core.tick(t)
        v = monitor.check(t, d.stop, d.speed_limit)
        if v.overridden:
            overrides += 1
            core.on_override(v.stop, v.speed_limit)
        assert not (d.stop and not v.stop)  # the monitor never releases a stop of the core's
        decisions.append(d)
        chair.step(t, v.stop, v.speed_limit)
    return chair, decisions, overrides


WALL = [(Source.DEPTH_CAMERA, "wall", 3.0, 0.9), (Source.LIDAR, "", 3.0, LONG)]


def test_sahara_crawls_to_about_0_2_m_of_a_wall_with_its_own_reason():
    lim = sahara_limits()
    assert lim.static_clear_m == pytest.approx(0.2) and lim.crawl == pytest.approx(0.15)
    chair, decisions, overrides = drive(lim, WALL)
    gap = 3.0 - chair.x
    assert 0.12 <= gap <= 0.3, gap  # it stands about static_clear_m off the wall
    assert decisions[-1].stop and decisions[-1].reason == "Obstacle ahead, stopping"
    assert any(d.reason == CLOSE_TO_WALL and d.speed_limit <= lim.crawl for d in decisions)
    assert overrides == 0  # the monitor agrees with a healthy core all the way in


def test_without_the_setting_it_stops_as_before():
    chair, decisions, overrides = drive(Limits(), WALL)
    assert 3.0 - chair.x >= 0.75  # obstacle_stop_m 0.8 from the front, as on main
    assert decisions[-1].stop and overrides == 0
    assert not any(d.reason == CLOSE_TO_WALL for d in decisions)


def test_with_no_top_speed_nothing_is_static_and_the_full_margin_holds():
    c = DecisionCore(sahara_limits(), Mount())  # the phone and the scripted world: no tracks
    for i in range(20):
        t = 100.0 + i * DT
        level(c, t)
        c.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, 0.6, "", LONG))
        d = c.tick(t)
    assert d.stop


@pytest.mark.parametrize(
    "extra",
    [
        # the camera names a person, its distance a rough one (from the box's height): a metre
        # off from the wall, so its own stop does not decide
        (Source.DETECTOR, "person", 4.0),
        (Source.DETECTOR, "obstacle", 4.0),  # an unsure detection: could be a person
        (Source.DETECTOR, "glass", 4.0),  # a glass pane: the 3D camera sees through it
        (Source.DEPTH_CAMERA, "obstacle", 3.0),  # free-standing, not a wall: a person standing
    ],
)
def test_a_person_or_anything_not_static_structure_keeps_the_full_margin(extra):
    lim = sahara_limits()
    things = [extra, *(w for w in WALL if w[0] != extra[0])]
    chair, decisions, _ = drive(lim, things)
    assert 3.0 - chair.x >= 0.75
    assert decisions[-1].stop


def test_what_only_the_detector_sees_keeps_the_full_margin():
    chair, decisions, _ = drive(sahara_limits(), [(Source.DETECTOR, "wall", 3.0)])
    assert 3.0 - chair.x >= 0.75 and decisions[-1].stop


def test_a_lidar_wall_with_a_person_in_front_seen_by_the_3d_camera_stops_for_the_person():
    things = [(Source.LIDAR, "", 3.0, LONG), (Source.DEPTH_CAMERA, "obstacle", 2.5)]
    chair, _, _ = drive(sahara_limits(), things)
    assert 2.5 - chair.x >= 0.75


def test_a_static_thing_that_starts_moving_gets_the_full_margin_at_once():
    lim = sahara_limits()
    start = {}

    def place(t):  # still until the chair has crawled within 0.6 m, then comes at 0.5 m/s
        if "t" not in start and core.obstacles.get(Source.LIDAR) is not None:
            if core.obstacles[Source.LIDAR].distance_m < 0.6:
                start["t"] = t
        return 3.0 - 0.5 * (t - start["t"]) if "t" in start else 3.0

    core = DecisionCore(lim, MOUNT)
    things = [(Source.LIDAR, "", place, LONG), (Source.DEPTH_CAMERA, "wall", place, 0.9)]
    _, decisions, _ = drive(lim, things, seconds=20.0, core=core)
    began = int(round((start["t"] - 100.0) / DT)) - 1
    assert not decisions[began].stop  # it was crawling in
    # stopped once it read 0.15 m nearer than still (static_nearer_m 0.1, depth noise): 0.3 s
    assert any(d.stop for d in decisions[began : began + 4])


def test_a_static_thing_that_jumps_nearer_gets_the_full_margin_at_that_report():
    lim = sahara_limits()
    core = DecisionCore(lim, MOUNT)
    jumped = {}

    def place(t):  # a door swung 0.2 m towards the chair between two reports
        if "t" not in jumped and core.obstacles.get(Source.LIDAR) is not None:
            if core.obstacles[Source.LIDAR].distance_m < 0.6:
                jumped["t"] = t
        return 2.8 if "t" in jumped else 3.0

    things = [(Source.LIDAR, "", place, LONG), (Source.DEPTH_CAMERA, "wall", place, 0.9)]
    _, decisions, _ = drive(lim, things, seconds=20.0, core=core)
    at = int(round((jumped["t"] - 100.0) / DT)) - 1
    assert not decisions[at - 1].stop and decisions[at].stop


def test_the_monitor_stops_a_thing_coming_at_the_device_when_the_core_calls_it_static():
    lim = sahara_limits()
    m = Monitor(lim, MOUNT)
    for i in range(10):  # crawling at 0.15 m/s to a wall, into the full margin (0.89 m): passed
        t = 100.0 + i * DT
        level(m, t)
        m.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, 1.0 - 0.015 * i, "", LONG))
        assert not m.check(t, False, lim.crawl).stop
    for i in range(10, 13):  # then it comes at 0.5 m/s: the core (wrongly) still says crawl
        t = 100.0 + i * DT
        level(m, t)
        m.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, 0.865 - 0.065 * (i - 9), "", LONG))
        v = m.check(t, False, lim.crawl)
    assert v.stop and v.overridden  # at 0.67 m, well before static structure's 0.29 m


def test_the_monitor_gives_no_clearance_above_crawl_or_without_the_setting():
    for lim, speed in ((sahara_limits(), 0.3), (Limits(), 0.15)):
        m = Monitor(lim, MOUNT)
        for i in range(10):
            t = 100.0 + i * DT
            level(m, t)
            m.on_obstacle(ObstacleReport(t, 0.9, Source.DEPTH_CAMERA, 0.5, "wall", LONG))
            v = m.check(t, False, speed)
        assert v.stop


def test_at_higher_speed_the_static_stop_still_covers_braking():
    # in manual at full speed, with the crawl cap off (crawl 1.0): the stop distance is the
    # clearance plus the travel at the speed the chair goes, so it still stands clear of the wall
    lim = replace(sahara_limits(), crawl=1.0)
    chair, decisions, _ = drive(lim, [(Source.LIDAR, "", 6.0, LONG)], manual_speed=1.0)
    assert 6.0 - chair.x >= 0.1
    assert decisions[-1].stop
    c = DecisionCore(lim, MOUNT)
    assert c.static_stop_m() == pytest.approx(lim.static_clear_m + MOUNT.travel_m(lim.crawl))


def test_in_manual_at_full_speed_the_crawl_cap_slows_it_well_before_the_wall():
    lim = sahara_limits()
    chair, decisions, overrides = drive(lim, [(Source.LIDAR, "", 6.0, LONG)], manual_speed=1.0)
    assert 0.12 <= 6.0 - chair.x <= 0.3
    assert any(d.reason == CLOSE_TO_WALL for d in decisions) and overrides == 0


def test_looking_behind_uses_the_same_rule():
    lim = sahara_limits()
    core, monitor = TwoWayCore(lim, MOUNT, MOUNT), TwoWayMonitor(lim, MOUNT, MOUNT)
    core.look(True)
    monitor.look(True)
    chair, decisions, overrides = drive(lim, WALL, core=core, monitor=monitor, behind=True)
    assert 0.12 <= 3.0 - chair.x <= 0.3
    assert decisions[-1].stop
    assert overrides == 0
    # and a person behind keeps the full margin
    core, monitor = TwoWayCore(lim, MOUNT, MOUNT), TwoWayMonitor(lim, MOUNT, MOUNT)
    core.look(True)
    monitor.look(True)
    things = [*WALL, (Source.DETECTOR, "person", 4.0)]
    chair, _, _ = drive(lim, things, core=core, monitor=monitor, behind=True)
    assert 3.0 - chair.x >= 0.75


def test_the_defaults_are_off():
    lim = Limits()
    assert lim.static_clear_m == 0.0
    c = DecisionCore(lim, MOUNT)
    assert c.static_stop_m() == c.obstacle_stop_m()


# ---- shape: only a long straight face (a wall, the wall beside a door frame) is structure


@pytest.mark.parametrize(
    "things",
    [
        # a person standing still, missed by the detector, seen by the lidar alone: a short face
        [(Source.LIDAR, "", 3.0, 0.35)],
        # and by the 3D camera as a narrow opening (beside a wall) with no long face either
        [(Source.LIDAR, "", 3.0, 0.35), (Source.DEPTH_CAMERA, "narrow opening", 3.0, 0.4)],
        # the 3D camera's strip of face alone, with no long face from either sensor
        [(Source.DEPTH_CAMERA, "wall", 3.0, 0.4)],
        # a long face, but further off than the short one in the path (a person before a wall)
        [(Source.LIDAR, "", 3.0, 0.35), (Source.DEPTH_CAMERA, "wall", 3.3, 0.9)],
    ],
)
def test_a_still_thing_that_is_not_part_of_a_long_face_keeps_the_full_margin(things):
    chair, decisions, overrides = drive(sahara_limits(), things)
    assert 3.0 - chair.x >= 0.75
    assert decisions[-1].stop and overrides == 0


def test_close_up_the_3d_cameras_strip_of_a_wall_is_the_lidars_long_face():
    # the 3D camera sees less of the wall the nearer it comes; the lidar sees all of it, at the
    # same distance from the front
    things = [(Source.DEPTH_CAMERA, "wall", 3.0, 0.3), (Source.LIDAR, "", 3.0, LONG)]
    chair, _, overrides = drive(sahara_limits(), things)
    assert 0.12 <= 3.0 - chair.x <= 0.3 and overrides == 0


def scan(segments=(), circles=(), n=180):
    """A 180 degree lidar scan (as SAHARA's: 1 degree steps) of line segments ((x0, y0), (x1, y1))
    and circles ((x, y), radius), x ahead, y left of the lidar."""
    angle_min, inc = -math.pi / 2, math.pi / (n - 1)
    ranges = []
    for i in range(n):
        dx, dy = math.cos(angle_min + i * inc), math.sin(angle_min + i * inc)
        best = math.inf
        for (x0, y0), (x1, y1) in segments:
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
        ranges.append(round(best, 2) if math.isfinite(best) else math.inf)  # 1 cm, as Gazebo's
    return ranges, angle_min, inc


def face_ahead(ranges, angle_min, inc):
    found = conv.nearest_ahead(ranges, angle_min, inc, 0.6, 4.0, 0.3, 0.45)
    return conv.surface_m(ranges, angle_min, inc, found[1], 0.3)


def body(x, y=0.0):
    """A person seen at lidar height from the front: a torso about 0.45 m by 0.25 m."""
    return [((x + 0.12, y + dy), 0.12) for dy in (-0.11, 0.0, 0.11)]


LIDAR_SCENES = {  # name: (segments, circles, a long face)
    "wall": ([((0.5, -3.0), (0.5, 3.0))], [], True),
    "wall at an angle": ([((0.4, -1.5), (1.2, 1.5))], [], True),
    # a doorway 0.7 m wide too narrow for the chair, jambs 0.1 m deep: the wall beside it
    "door frame": (
        [((0.5, -3.0), (0.5, -0.35)), ((0.5, -0.35), (0.6, -0.35))]
        + [((0.5, 0.35), (0.5, 3.0)), ((0.5, 0.35), (0.6, 0.35))]
        + [((1.5, -3.0), (1.5, 3.0))],
        [],
        True,
    ),
    "person": ([((3.0, -3.0), (3.0, 3.0))], body(0.5), False),
    "person against a wall": ([((0.8, -3.0), (0.8, 3.0))], body(0.55), False),
    "two legs": ([((3.0, -3.0), (3.0, 3.0))], [((0.5, -0.1), 0.06), ((0.5, 0.1), 0.06)], False),
    "pole": ([((3.0, -3.0), (3.0, 3.0))], [((0.5, 0.0), 0.05)], False),
    "two people side by side": (
        [((3.0, -3.0), (3.0, 3.0))],
        body(0.5, -0.3) + body(0.5, 0.3),
        False,
    ),
}


@pytest.mark.parametrize("name", LIDAR_SCENES)
def test_the_lidar_tells_a_long_straight_face_from_a_person_legs_or_a_pole(name):
    segments, circles, long = LIDAR_SCENES[name]
    face = face_ahead(*scan(segments, circles))
    assert (face >= 0.6) == long, (name, face)


W = 3.0
DEPTH_SCENES = {  # name: (boxes, a long face), in the frame of the 3D camera's test mount
    "wall": ([(1.5, 1.6, -W, W, 0.0, 2.5)], True),
    "door frame": ([(1.5, 1.6, -W, -0.35, 0.0, 2.5), (1.5, 1.6, 0.35, W, 0.0, 2.5)], True),
    "person": ([(1.5, 1.75, -0.22, 0.22, 0.0, 1.75)], False),
    "person before a wall": (
        [(1.5, 1.75, -0.22, 0.22, 0.0, 1.75), (2.0, 2.1, -W, W, 0, 2.5)],
        False,
    ),
    "two people side by side": (
        [(1.5, 1.75, -0.6, -0.2, 0.0, 1.75), (1.5, 1.75, 0.2, 0.6, 0.0, 1.75)],
        False,
    ),
}


@pytest.mark.parametrize("name", DEPTH_SCENES)
def test_the_3d_camera_tells_a_long_straight_face_from_a_person(name):
    boxes, long = DEPTH_SCENES[name]
    image = syn.render_boxes(boxes)
    pts = st.way_points(image, syn.CAMERA)
    found = st.find(image, syn.CAMERA, pts=pts)
    face = st.face_m(pts, found.distance_m)
    assert (face >= 0.6) == long, (name, found, face)
    noisy = syn.noisy(image, np.random.default_rng(3))
    pts = st.way_points(noisy, syn.CAMERA)
    assert (st.face_m(pts, st.find(noisy, syn.CAMERA, pts=pts).distance_m) >= 0.6) == long
