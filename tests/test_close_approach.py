"""Close approach to static structure (Limits.static_clear_m): a device may crawl up to a wall, a
lift wall or a door frame that its 3D sensors see standing still, and keeps the full
obstacle_stop_m from people, moving things, unknown things, what only the camera sees, and glass.

SAHARA held 0.96 m off a wall at its lowest speed (0.8 m + its travel while stopping): on a 2.5 m
landing it had almost no legal move. The chair here is a small physical model: it does what it was
sent after reaction_s, changing speed at decel_mps2, so the tests do not trust the core's own
estimate of how far it went."""

import math
import re
from dataclasses import replace
from pathlib import Path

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

DT = 0.1  # the sensors report and the core decides at 10 Hz
MOUNT = Mount(top_mps=1.0, reaction_s=0.5, decel_mps2=1.0)  # SAHARA's (sahara_core.yaml)


def sahara_limits() -> Limits:
    """The Limits SAHARA's core runs with: those set in sahara_core.yaml, defaults for the rest."""
    path = Path(__file__).resolve().parents[1] / "src" / "mana_sim" / "config" / "sahara_core.yaml"
    text = path.read_text()
    keys = ("static_clear_m", "crawl", "static_nearer_m", "static_spread_m")
    return Limits(**{k: float(re.search(rf"^\s*{k}:\s*([\d.]+)", text, re.M)[1]) for k in keys})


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
    sent) towards `things`: (source, label, place) with place a number or a function of time.
    Returns the chair, the decisions and the monitor's overrides."""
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
            for source, label, place in things:
                at = place(t) if callable(place) else place
                r = ObstacleReport(t, 0.9, source, at - chair.x, label)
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


WALL = [(Source.DEPTH_CAMERA, "wall", 3.0), (Source.LIDAR, "", 3.0)]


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
        c.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, 0.6))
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
    things = [(Source.LIDAR, "", 3.0), (Source.DEPTH_CAMERA, "obstacle", 2.5)]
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
    things = [(Source.LIDAR, "", place), (Source.DEPTH_CAMERA, "wall", place)]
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

    things = [(Source.LIDAR, "", place), (Source.DEPTH_CAMERA, "wall", place)]
    _, decisions, _ = drive(lim, things, seconds=20.0, core=core)
    at = int(round((jumped["t"] - 100.0) / DT)) - 1
    assert not decisions[at - 1].stop and decisions[at].stop


def test_the_monitor_stops_a_thing_coming_at_the_device_when_the_core_calls_it_static():
    lim = sahara_limits()
    m = Monitor(lim, MOUNT)
    for i in range(10):  # crawling at 0.15 m/s to a wall, into the full margin (0.89 m): passed
        t = 100.0 + i * DT
        level(m, t)
        m.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, 1.0 - 0.015 * i))
        assert not m.check(t, False, lim.crawl).stop
    for i in range(10, 13):  # then it comes at 0.5 m/s: the core (wrongly) still says crawl
        t = 100.0 + i * DT
        level(m, t)
        m.on_obstacle(ObstacleReport(t, 0.9, Source.LIDAR, 0.865 - 0.065 * (i - 9)))
        v = m.check(t, False, lim.crawl)
    assert v.stop and v.overridden  # at 0.67 m, well before static structure's 0.29 m


def test_the_monitor_gives_no_clearance_above_crawl_or_without_the_setting():
    for lim, speed in ((sahara_limits(), 0.3), (Limits(), 0.15)):
        m = Monitor(lim, MOUNT)
        for i in range(10):
            t = 100.0 + i * DT
            level(m, t)
            m.on_obstacle(ObstacleReport(t, 0.9, Source.DEPTH_CAMERA, 0.5, "wall"))
            v = m.check(t, False, speed)
        assert v.stop


def test_at_higher_speed_the_static_stop_still_covers_braking():
    # in manual at full speed, with the crawl cap off (crawl 1.0): the stop distance is the
    # clearance plus the travel at the speed the chair goes, so it still stands clear of the wall
    lim = replace(sahara_limits(), crawl=1.0)
    chair, decisions, _ = drive(lim, [(Source.LIDAR, "", 6.0)], manual_speed=1.0)
    assert 6.0 - chair.x >= 0.1
    assert decisions[-1].stop
    c = DecisionCore(lim, MOUNT)
    assert c.static_stop_m() == pytest.approx(0.2 + MOUNT.travel_m(lim.crawl))


def test_in_manual_at_full_speed_the_crawl_cap_slows_it_well_before_the_wall():
    lim = sahara_limits()
    chair, decisions, overrides = drive(lim, [(Source.LIDAR, "", 6.0)], manual_speed=1.0)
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
