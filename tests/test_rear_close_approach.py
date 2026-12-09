"""The close approach behind (D21, Mount.ring_clear_m): SAHARA backs up to a wall that its rear
3D camera and its rear ultrasonic ring both see as a straight face wider than a person, standing
still, and stops 0.3 m off it (plus its travel at the crawl). Everything else behind keeps the full
obstacle_stop_m (0.8 m), measured from where the tracks would reach (0.46 m further back): on
campus5's half landing that held the autopilot's chair 1.35 m off the east wall, off flight B's
line (go_to._to_line: its middle within 0.16 m of x 3.04, the back within 0.59 m of the wall).

Closed loop as core_node runs it: TwoWayCore and TwoWayMonitor looking behind, SAHARA's rear mount
(sahara_mounts.yaml), a chair reversing at what it is sent after its reaction time, odometry from
its real speed. The ring's report is what proximity_node sends behind (proximity.ring_read,
ring_face and with_face on each cone's nearest echo); the 3D camera's is its reader's label and
face length."""

import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mana_core.decision import (
    WALKER,
    Command,
    Ground,
    GroundReport,
    Limits,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.two_way import TwoWayCore, TwoWayMonitor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mana_perception"))
sys.path.insert(0, str(ROOT / "src" / "mana_sim"))
from mana_perception import depth as dp  # noqa: E402
from mana_perception import proximity as px  # noqa: E402
from mana_perception import structure as st  # noqa: E402
from mana_perception import synthetic as syn  # noqa: E402
from mana_sim import sahara  # noqa: E402

DT = 0.1
CONFIG = sahara.load(str(ROOT / "src" / "mana_sim" / "config" / "sahara_mounts.yaml"))
CORE_YAML = (ROOT / "src" / "mana_sim" / "config" / "sahara_core.yaml").read_text()
BACK_MPS = 0.3  # the autopilot backs at this (go_to's back_mps)
STOP_M = 0.39  # D21: 0.3 m and the travel at the crawl (0.08 m), where the stop comes
# the full margin behind: obstacle_stop_m from the furthest point the tracks would reach (0.46 m
# behind the wheels' end), less what the chair travels at the autopilot's speed after the stop
FULL = 1.0


def yaml_value(name: str) -> float:
    return float(re.search(rf"^\s*{name}:\s*([-\d.]+)", CORE_YAML, re.M)[1])


def mounts() -> tuple[Mount, Mount]:
    values = sahara.core_mount(CONFIG)
    speeds = {k: yaml_value(k) for k in ("top_mps", "reaction_s", "decel_mps2", "switch_s")}
    # sahara_mana.yaml: surround, an obstacle stop holds until the all-round view sees it clear
    common = dict(**speeds, ground_sensors=2, depth_required=True, surround=True)
    front = Mount(**{k: v for k, v in values.items() if "." not in k}, **common)
    rear = replace(
        front,
        **{k[5:]: v for k, v in values.items() if k.startswith("rear.")},
        ring_clear_m=yaml_value("ring_clear_m"),
    )
    return front, rear


FRONT, REAR = mounts()
END = REAR.front_wheels_m  # the back of the chair on its wheels, behind base_link
LIMITS = Limits(
    **{
        k: yaml_value(k)
        for k in ("static_clear_m", "crawl", "static_nearer_m", "static_spread_m")
        + ("static_surface_m",)
    }
)
# proximity_node's rear ring: the middle cone for the path, all three for the face
HALF = 0.3
PATH = px.RingSettings(cones=(px.Cone(0.0, HALF),), half_width_m=0.4, report_m=1.0)
FACE = tuple(px.Cone(c, HALF) for c in (-0.55, 0.0, 0.55))
# SAHARA's rear 3D camera (sahara_mounts.yaml rear_depth_link) and its reader's settings
RDEPTH = CONFIG["sensors"]["rear_depth_link"]
RCAM = dp.Camera.from_fov(320, 240, 1.2, RDEPTH["xyz"][2], RDEPTH["pitch"])
RSET = st.Settings(
    **{
        k: v
        for k, v in sahara.depth_settings(CONFIG, "rear_depth_link").items()
        if k in ("body_m", "device_width_m")
    }
)


def people(n: int) -> list[tuple[float, float]]:
    """n people shoulder to shoulder, as test_close_approach's person(): 0.44 m wide each."""
    return [(-0.22 * n + 0.44 * i, -0.22 * n + 0.44 * (i + 1)) for i in range(n)]


def rendered(t, gap, spans):
    """What the rear 3D camera's reader (structure.find, face_m) sends for people standing
    side by side gap behind the chair's back, 0.25 m deep and 1.75 m tall each."""
    x = gap + END - REAR.depth_camera_m  # from the camera
    boxes = [(x, x + 0.25, y0, y1, 0.0, 1.75) for y0, y1 in spans]
    image = syn.render_boxes(boxes, RCAM, rows=240, cols=320)
    pts = st.way_points(image, RCAM)
    found = st.find(image, RCAM, RSET, pts=pts)
    if found is None:
        return None
    face = st.face_m(pts, found.distance_m, RSET, RCAM)
    return ObstacleReport(
        t, 0.9, Source.DEPTH_CAMERA, found.distance_m, found.label, face, found.bearing_rad
    )


def cone_echoes_of(r: float, spans, cones) -> list[float]:
    """Each cone's nearest echo of flat-fronted things r off the ring across spans (left, m)."""
    out = []
    for c in cones:
        lo, hi = c.centre_rad - c.half_rad, c.centre_rad + c.half_rad
        best = math.inf
        for y0, y1 in spans:
            a0, a1 = math.atan2(y0, r), math.atan2(y1, r)
            if a1 < lo or a0 > hi:
                continue
            lo2, hi2 = max(a0, lo), min(a1, hi)  # where the cone meets it
            near = 0.0 if lo2 <= 0.0 <= hi2 else min(abs(lo2), abs(hi2))
            best = min(best, r / math.cos(near))
        out.append(best)
    return out


def cone_echoes(r: float, half_wide: float, cones) -> list[float]:
    """Each cone's nearest echo of a flat face r off, square, half_wide either side (inf: a
    wall). Its nearest point in a cone is at the cone's bearing nearest square."""
    out = []
    for c in cones:
        near = max(0.0, abs(c.centre_rad) - c.half_rad)
        hit = r * math.tan(near) <= half_wide
        out.append(r / math.cos(near) if hit else math.inf)
    return out


def ring_report(t, gap, half_wide, spans=None, low=None, thing=math.inf):
    """What proximity_node sends behind for a face gap behind the chair's back (or people across
    spans), and a low thing `thing` behind the back across low[2]..low[3] (right negative)."""
    r = gap + END - REAR.ultrasonic_m  # from the ring
    if not math.isfinite(r):
        return ObstacleReport(t, 0.8, Source.ULTRASONIC, math.inf, "", 0.0, 0.0)
    things = spans if spans is not None else [(-half_wide, half_wide)]

    def echoes(cones):
        out = cone_echoes_of(r, things, cones)
        if low is not None and math.isfinite(thing):
            lr = thing + END - REAR.ultrasonic_m
            out = [
                min(a, b) for a, b in zip(out, cone_echoes_of(lr, [low[2:]], cones), strict=True)
            ]
        return out

    path = px.ring_read(echoes(PATH.cones), PATH)
    sides = echoes(FACE)
    face = px.ring_face(sides, FACE)
    broken = px.broken_by(sides, FACE, PATH.half_width_m)
    d, b, surface = px.with_face(path, face, 1.6, broken=broken)
    return ObstacleReport(t, 0.8, Source.ULTRASONIC, d, "", surface, b if math.isfinite(d) else 0.0)


def depth_report(t, gap, label, face, bearing=0.0):
    return ObstacleReport(
        t, 0.9, Source.DEPTH_CAMERA, gap + END - REAR.depth_camera_m, label, face, bearing
    )


def ground(t, gap=math.inf):
    """The rear 3D camera's ground: level, until the wall fills its view (Gazebo: unknown, trust
    0, from about 0.9 m off the east wall)."""
    if gap < 0.9:
        return GroundReport(t, 0.0, Source.DEPTH_CAMERA, Ground.UNKNOWN, math.nan, math.nan, 0.6)
    seen = min(3.0, gap + END - REAR.depth_camera_m)  # level ground up to the wall's foot
    return GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, math.nan, math.nan, seen)


def cliff(t):
    """The rear cliff line: level floor 0.37 m behind it (Gazebo)."""
    return GroundReport(t, 0.9, Source.CLIFF, Ground.FLAT, math.nan, math.nan, 0.37)


def back_up(
    start=3.0,
    seconds=16.0,
    half_wide=3.0,  # the face's half width (a wall: far beyond the cones)
    label="wall",  # the 3D camera's label for it
    face=3.0,  # and the face length it measures
    camera=True,
    ring=True,
    moves=None,  # t -> how far the face has come towards the chair
    pitch=0.0,
    tracks=False,
    near=None,  # (label, bearing) the 3D camera gives the face within 1.2 m instead
    ring_miss=0,  # every this many scans the ring finds no face (inf)
    face_dips=0,  # every this many frames the 3D camera measures the face 0.52 m long
    cliff_on=True,  # the rear cliff line reads level floor
    cliff_until=-math.inf,  # and stops reporting from this gap in (its node gone)
    drop_m=None,  # a drop this far in front of the face (between the chair and the wall)
    person_from=None,  # from this gap in, a person stands 0.25 m behind the chair's back
    spans=None,  # people standing side by side instead of the wall (people()), rendered
    low=None,  # (from gap, before the wall, right, left): a low thing steps in, under the camera
    surround=True,  # the all-round view (Mount.surround, sahara_mana.yaml)
    ring_from=math.inf,  # the ring reports only from this gap in
    ring_face_after=None,  # (gap): from this gap in the ring's face is never whole (surface 0)
    ring_moves=None,  # t -> how far the ring's face has come (the 3D camera's stays put)
    camera_face=None,  # gap -> the face length the 3D camera measures (default: face)
    ring_width=math.inf,  # the most the ring's face ever measures wide
    ring_wide=False,  # the ring's face always measures at least 0.7 m wide
    ring_silent=None,  # (gap): from this gap in the ring says nothing for 0.6 s
    ring_jitter=0.0,  # the ring's face reads this much nearer every other scan
    surround_sees_low=True,  # the all-round view reports the low thing
):
    """Backs the chair at BACK_MPS towards the face, start behind its back; the gaps and what
    the monitor (the chair's last check) let through, each tick."""
    front, rear = (
        (FRONT, REAR)
        if surround
        else (
            replace(FRONT, surround=False),
            replace(REAR, surround=False),
        )
    )
    core, monitor = TwoWayCore(LIMITS, front, rear), TwoWayMonitor(LIMITS, front, rear)
    if tracks:
        core.on_command(Command.TRACKS, 1.0)
    gap, v, sent, gaps, out = start, 0.0, [], [], []
    t, person, cliff_gone, low_at, silent_until = 100.0, None, False, None, None
    for k in range(int(seconds / DT)):
        t += DT
        here = gap - (moves(t) if moves else 0.0)  # the face behind the back on wheels
        core.look(True)
        monitor.look(True)
        if person_from is not None and person is None and here < person_from:
            person = gap - 0.25  # where the person stands, counted as the chair's gap is
        people = gap - person if person is not None else math.inf  # behind its back now
        cliff_gone = cliff_gone or here < cliff_until
        if low is not None and low_at is None and here < low[0]:
            low_at = gap - (here - low[1])  # where it stands, counted as the chair's gap is
        thing = gap - low_at if low_at is not None else math.inf  # the low thing behind now
        edge = here - drop_m if drop_m is not None else math.inf  # the drop's edge, behind
        for who in (core, monitor):
            who.on_odometry(t, -v)
            who.on_motion(MotionReport(t, 1.0, pitch, 0.0, False))
            if edge < 0.9 + END - REAR.depth_camera_m and here >= 0.9:  # the camera sees it
                g = GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.DROP, edge, 0.5, edge)
                who.on_ground(g, behind=True)
            else:
                who.on_ground(ground(t, min(here, edge)), behind=True)
            if cliff_on and not cliff_gone:
                c = cliff(t)
                if edge <= 0.37 + END - REAR.cliff_m:  # the cliff line's beams are over it
                    c = replace(c, ground=Ground.DROP, distance_m=edge, step_height_m=0.5)
                who.on_ground(c, behind=True)
            if math.isfinite(people):  # standing: the 3D camera's obstacle, the ring's echo
                for r in (
                    depth_report(t, people, "obstacle", 0.44),
                    ring_report(t, people, 0.22),
                    ObstacleReport(t, 0.9, Source.SURROUND, people - 0.04, "", 0.0, 0.0),
                ):
                    who.on_obstacle(r, behind=True)
                continue
            if camera and spans is not None:
                r = rendered(t, here, spans)
                if r is not None:
                    who.on_obstacle(r, behind=True)
            elif camera:
                lab, bearing = near if near and here < 1.2 else (label, 0.0)
                f = camera_face(here) if camera_face else face
                f = 0.52 if face_dips and k % face_dips == 0 else f
                who.on_obstacle(depth_report(t, here, lab, f, bearing), behind=True)
            # the gate's all-round view: the nearest point, from the back on wheels, 0.04 m
            # nearer than the 3D camera; on the east wall its bearing read 0.23 to 0.27 rad
            # (Gazebo, 9 Dec), and a face it must match there was held to 0.3 m across
            bearing = 0.27 if half_wide > 1.0 and spans is None else 0.0
            near_thing = min(here, thing) if low is not None and surround_sees_low else here
            if surround:
                at = near_thing - 0.04
                who.on_obstacle(
                    ObstacleReport(t, 0.9, Source.SURROUND, at, "", 0.0, bearing), behind=True
                )
            if ring_silent is not None and here < ring_silent and silent_until is None:
                silent_until = t + 0.6
            quiet = silent_until is not None and t < silent_until
            if ring and here < ring_from and not quiet:
                missed = ring_miss and k % ring_miss == 0
                ring_here = here - (ring_moves(t) if ring_moves else 0.0)
                ring_here -= ring_jitter if k % 2 else 0.0
                rr = ring_report(t, math.inf if missed else ring_here, half_wide, spans, low, thing)
                if ring_face_after is not None and here < ring_face_after:
                    rr = replace(rr, surface_m=0.0)
                rr = replace(rr, surface_m=min(rr.surface_m, ring_width))
                if ring_wide and math.isfinite(rr.distance_m):
                    rr = replace(rr, surface_m=max(rr.surface_m, 0.7))
                who.on_obstacle(rr, behind=True)
        d = core.tick(t)
        verdict = monitor.check(t, d.stop, d.speed_limit)
        stop, limit = verdict.stop, verdict.speed_limit
        want = 0.0 if stop else min(BACK_MPS, limit * REAR.top_mps)
        sent.append((t, want))
        due = [w for at, w in sent if at <= t - REAR.reaction_s]
        w = due[-1] if due else 0.0
        dv = REAR.decel_mps2 * DT
        v = min(w, v + dv) if w > v else max(w, v - dv)
        gap -= v * DT
        gaps.append(min(gap - (moves(t) if moves else 0.0), people, edge, thing))
        out.append((stop, limit, d.reason, core.mode))
    return gaps, out


def test_a_wall_behind_both_sensors_see_is_backed_up_to_within_the_line():
    gaps, out = back_up()
    assert 0.25 <= min(gaps) <= STOP_M, min(gaps)
    assert out[-1][0]  # it stands, stopped for the wall
    # within the full stop distance it crawls
    assert all(
        limit <= LIMITS.crawl + 1e-9
        for (_stop, limit, *_), g in zip(out, gaps, strict=True)
        if g < 0.8
    )


def test_without_the_ring_rule_the_wall_holds_the_chair_at_the_full_margin():
    global REAR
    kept = REAR
    REAR = replace(REAR, ring_clear_m=0.0)
    try:
        gaps, _ = back_up()
    finally:
        REAR = kept
    assert min(gaps) >= FULL


@pytest.mark.parametrize(
    "label, face, half_wide",
    [
        ("obstacle", 0.44, 0.22),  # a person standing: the 3D camera's free-standing obstacle
        ("wall", 3.0, 0.22),  # even called structure, the ring never saw it wide from afar
    ],
    ids=["person", "narrow-to-the-ring"],
)
def test_a_person_behind_keeps_the_full_margin(label, face, half_wide):
    gaps, _ = back_up(label=label, face=face, half_wide=half_wide)
    assert min(gaps) >= FULL


def test_a_person_walking_up_behind_keeps_the_full_margin():
    """A person walks 1.2 m towards the backing chair and stands: stopped at the full margin."""
    gaps, out = back_up(
        label="obstacle", face=0.44, half_wide=0.22, moves=lambda t: min(0.2 * (t - 100), 1.2)
    )
    assert min(gaps) >= 0.5  # the chair stopped; the person walked on into its margin
    assert all(o[0] for g, o in zip(gaps, out, strict=True) if g < 0.8)


@pytest.mark.parametrize("which", ["ring alone", "camera alone"])
def test_one_sensor_alone_keeps_the_full_margin(which):
    gaps, _ = back_up(camera=which == "camera alone", ring=which == "ring alone")
    assert min(gaps) >= FULL


def test_a_wall_that_starts_moving_is_stopped_for():
    """Credited and crawling in, then the face comes at the chair: a new track, the full margin,
    and the chair is stopped within a tick or two."""
    gaps, out = back_up()
    near = next(i for i, g in enumerate(gaps) if g < 0.6)
    starts = 100.0 + (near + 1) * DT
    gaps, out = back_up(moves=lambda t: max(0.0, 0.3 * (t - starts)))
    first = near + 1
    assert not any(stop for stop, *_ in out[first - 3 : first])  # crawling in before
    assert all(stop for stop, *_ in out[first + 3 :])  # stopped once it moves, and held


def test_never_on_tracks_or_tilted():
    for kwargs in ({"tracks": True}, {"pitch": 0.1}):
        gaps, out = back_up(**kwargs)
        assert min(gaps) >= FULL, kwargs


def test_ring_face_tells_a_wall_from_a_person_only_from_afar():
    """A person 0.44 m wide fills the side cones within 0.9 m; a wall's width bound reaches 0.6 m
    at 1.25 m. The track must have been wide since it began (CloseApproach._agree_ring)."""
    wall_far = px.ring_face(cone_echoes(1.3, 3.0, FACE), FACE)
    person_far = px.ring_face(cone_echoes(1.3, 0.22, FACE), FACE)
    person_near = px.ring_face(cone_echoes(0.8, 0.22, FACE), FACE)
    assert wall_far is not None and wall_far.width_m >= LIMITS.static_surface_m
    assert person_far is None
    assert person_near is not None and person_near.width_m < LIMITS.static_surface_m
    # a face askew more than FACE_SQUARE_RAD, or two faces, is not one straight face
    assert px.ring_face([1.0, 1.0 / math.cos(0.25), 1.5], FACE) is None


def test_the_ring_reports_a_wide_face_past_its_path_reach():
    far = ring_report(0.0, 1.4, 3.0)
    assert 1.3 < far.distance_m < 1.5 and far.surface_m >= LIMITS.static_surface_m
    near = ring_report(0.0, 0.7, 3.0)
    assert near.distance_m < 1.0 and 0 < near.surface_m < LIMITS.static_surface_m
    person = ring_report(0.0, 1.4, 0.22)
    assert math.isinf(person.distance_m)


def test_only_on_wheels_level_and_not_changing():
    core = TwoWayCore(LIMITS, FRONT, REAR)
    core.on_motion(MotionReport(100.0, 1.0, 0.0, 0.0, False))
    core.tick(100.0)
    assert core.mode == Mode.WHEELS and core._close_level()
    core.mode_changed_at = 100.0  # the arms on the way (switch_s)
    assert not core._close_level()
    core.mode_changed_at = -100.0
    core.mode = Mode.TRACKS
    assert not core._close_level()


def test_ring_face_holds_on_the_logged_east_wall():
    """Gazebo, campus5 half landing, 9 Dec: the east wall behind, the rear ring's cones (right,
    middle, left) read these; at a 0.1 rad tolerance every other scan lost the face."""
    for echoes in ([1.359, 1.312, 1.389], [1.367, 1.305, 1.388], [1.354, 1.31, 1.393]):
        face = px.ring_face(echoes, FACE)
        assert face is not None and face.width_m >= LIMITS.static_surface_m, echoes


def test_the_east_wall_called_an_obstacle_near_by_the_3d_camera_is_still_the_wall():
    """Gazebo, campus5 half landing, 9 Dec: SAHARA's rear reader called the east wall "wall" at
    1.35 m and "obstacle" from 1.2 m in, a face 1.6 m long at -0.34 rad; with structure required
    the chair was held 1.1 m off it. Its face's length tells it from a person."""
    gaps, _ = back_up(face=1.6, near=("obstacle", -0.34))
    assert min(gaps) <= STOP_M
    gaps, _ = back_up(face=1.6, near=(WALKER, -0.34))  # never a walker
    assert min(gaps) >= 0.75


def test_a_missed_ring_scan_or_a_short_camera_frame_does_not_drop_the_wall():
    """Gazebo, 9 Dec: one ring scan in a few found no face, and the rear 3D camera's face length
    on the east wall read 0.52 to 1.8 m frame by frame; each dropped the credit for a tick and
    the stop then held the chair 1.1 m off for good. A missed scan is not the face gone, and the
    face is as long as the longest frame of the last second shows."""
    gaps, _ = back_up(ring_miss=3, face_dips=3, face=1.6, near=("obstacle", -0.34))
    assert min(gaps) <= STOP_M
    # still never on one sensor: the ring missing every scan keeps the full margin
    gaps, _ = back_up(ring_miss=1)
    assert min(gaps) >= FULL


def test_with_the_3d_camera_s_view_filled_by_the_wall_the_cliff_line_keeps_the_ground():
    """Gazebo, 9 Dec: 0.9 m off the east wall the rear 3D camera's ground went unknown (the wall
    fills its view) and D20 stopped SAHARA 0.6 m off it. With the face agreed and the cliff line
    reading level floor behind, the static stop holds; without the cliff line, D20 does."""
    gaps, _ = back_up()
    assert min(gaps) <= STOP_M
    gaps, _ = back_up(cliff_on=False)
    assert min(gaps) > STOP_M


def test_a_drop_behind_with_a_wall_just_past_it_still_stops_the_chair():
    """A drop 0.3 m in front of the wall: the face is agreed, but the cliff line reads the
    drop, not level floor, so D20 (and the drop itself) stop the chair short of its edge."""
    gaps, out = back_up(drop_m=0.3)
    assert min(gaps) > 0.0  # the back never over the edge
    assert out[-1][0]


def test_a_person_stepping_in_behind_during_the_crawl_gets_the_full_margin():
    """Crawling in to the agreed wall, a person steps in 0.25 m behind the chair's back: a new,
    near, narrow track, the full margin, a stop at once."""
    gaps, out = back_up(person_from=0.7)
    first = next(i for i, g in enumerate(gaps) if g < 0.3)  # the person is in
    assert all(stop for stop, *_ in out[first + 1 :])


def test_the_rear_cliff_report_going_stale_mid_crawl_stops_the_chair():
    """The wall fills the 3D camera's view; the cliff line's reports stop 0.7 m off the wall:
    after max_age_s D20 stops the chair, short of the line."""
    gaps, out = back_up(cliff_until=0.7)
    assert min(gaps) > STOP_M
    assert out[-1][0]


# ---- review of #480


@pytest.mark.parametrize("surround", [True, False], ids=["all-round view", "no view"])
@pytest.mark.parametrize(
    "low",
    [(0.6, 0.30, -0.35, -0.15), (0.6, 0.30, -0.30, -0.10), (0.6, 0.25, -0.37, -0.13)]
    + [(0.6, 0.40, -0.35, -0.15)],
    ids=["0.30 before, 0.15-0.35", "0.30 before, 0.10-0.30", "0.25 before", "0.40 before"],
)
def test_a_low_thing_stepping_into_a_side_cone_is_not_hit(low, surround):
    """Waqas's review of #480: crawling in to the wall, something low and 0.2 m wide steps in
    behind at gap 0.6 m, in the chair's width but in a side cone of the ring and under the 3D
    camera's view. Its echo nearer than the face's breaks the face: the credit goes at once and
    the ring's track must be wide from afar again. Without the all-round view the ring pair is
    off altogether (the full margin)."""
    gaps, out = back_up(low=low, surround=surround)
    assert min(gaps) > 0.05, min(gaps)  # never into it
    if not surround:
        assert min(gaps) >= FULL


@pytest.mark.parametrize("n", [1, 2, 3], ids=["one person", "two people", "three people"])
def test_people_standing_still_behind_keep_the_full_margin(n):
    """Waqas's review of #480: SAHARA's rear 3D camera reads two people shoulder to shoulder as a
    wall with a 0.91 m face, three as 1.3 m; the ring's cones as wide from afar. Behind, the
    3D camera's track must have measured a face at least RING_FACE_M (1.6 m) long: they keep
    the full margin, with the all-round view too."""
    gaps, _ = back_up(spans=people(n), start=2.5, seconds=14.0)
    assert min(gaps) >= FULL, min(gaps)


def test_the_rendered_wall_behind_still_qualifies():
    """The same reader on a wall 3 m wide behind: long enough from afar (1.6 to 2.6 m)."""
    gaps, _ = back_up(spans=[(-1.5, 1.5)], start=2.5, seconds=16.0)
    assert min(gaps) <= STOP_M, min(gaps)


# one test per guard, each with only that guard between the chair and the thing (Waqas's
# mutations: each of these was deleted and every test before still passed)


def test_guard_the_ring_wide_from_afar():
    """The ring's face is never measured 0.6 m wide (0.5 m at most), all else a wall's: the
    full margin."""
    gaps, _ = back_up(ring_width=0.5)
    assert min(gaps) >= FULL


def test_guard_the_3d_camera_face_length():
    """The 3D camera's face is 1.2 m long (three people's), everything else a wall's."""
    gaps, _ = back_up(face=1.2)
    assert min(gaps) >= FULL


def test_guard_the_3d_camera_face_in_the_window():
    """A wall's length from afar, then from 1.3 m in only 0.4 m long, at the same place."""
    gaps, _ = back_up(camera_face=lambda g: 3.0 if g > 1.3 else 0.4)
    assert min(gaps) >= FULL - 0.4


def test_guard_the_ring_face_in_the_window():
    """Wide from afar, then from 1.4 m on the ring's cones never on one face again."""
    gaps, _ = back_up(ring_face_after=1.4)
    assert min(gaps) >= FULL


def test_guard_the_ring_from_afar():
    """Crawling in, at 0.7 m the ring says nothing for 0.6 s: its track lapses and the chair
    stops. It comes back near, measured wide (0.7 m): a track begun this near was not
    followed from afar, and the chair stays stopped."""
    gaps, _ = back_up(ring_wide=True, ring_silent=0.7)
    assert min(gaps) >= 0.5


def test_guard_the_ring_steady():
    """Crawling in, the ring's face comes 0.12 m nearer over a second while the 3D camera's
    stays put (still within AGREE_M of it): not still, so the chair is stopped meanwhile."""
    gaps, _ = back_up()
    near = next(i for i, g in enumerate(gaps) if g < 0.9)
    t0 = 100.0 + (near + 1) * DT
    gaps, out = back_up(ring_moves=lambda t: min(0.12, max(0.0, 0.12 * (t - t0))))
    assert any(stop for stop, *_ in out[near + 2 : near + 14])


def test_the_monitor_alone_needs_level_motion():
    """Waqas's review of #480: the monitor cannot see the mode; it credits the ring pair only on
    a fresh, level motion report. With the core asking the crawl throughout, the monitor alone
    keeps the full margin when tilted, and lets the chair in (to its own ground rules) when
    level."""

    def monitor_only(pitch):
        monitor = TwoWayMonitor(LIMITS, FRONT, REAR)
        monitor.look(True)
        gap, v, sent, least = 3.0, 0.0, [], math.inf
        t = 100.0
        for _ in range(160):
            t += DT
            monitor.on_odometry(t, -v)
            monitor.on_motion(MotionReport(t, 1.0, pitch, 0.0, False))
            monitor.on_ground(ground(t, gap), behind=True)
            monitor.on_ground(cliff(t), behind=True)
            monitor.on_obstacle(depth_report(t, gap, "wall", 3.0), behind=True)
            monitor.on_obstacle(
                ObstacleReport(t, 0.9, Source.SURROUND, gap - 0.04, "", 0.0, 0.0), behind=True
            )
            monitor.on_obstacle(ring_report(t, gap, 3.0), behind=True)
            verdict = monitor.check(t, False, LIMITS.crawl)
            want = 0.0 if verdict.stop else min(BACK_MPS, verdict.speed_limit * REAR.top_mps)
            sent.append((t, want))
            due = [w for at, w in sent if at <= t - REAR.reaction_s]
            w = due[-1] if due else 0.0
            dv = REAR.decel_mps2 * DT
            v = min(w, v + dv) if w > v else max(w, v - dv)
            gap -= v * DT
            least = min(least, gap)
        return least

    level, tilted = monitor_only(0.0), monitor_only(0.1)
    assert tilted >= FULL and level < FULL - 0.3, (level, tilted)


@pytest.mark.parametrize("drop_m", [0.05, 0.15, 0.3, 0.4])
def test_a_drop_at_the_foot_of_the_agreed_wall_still_stops_the_chair(drop_m):
    """Waqas's review of #480: a kerb down or a stair edge at the foot of the wall, inside 0.4 m:
    the cliff line reads it before the chair's back gets there, D20 and the drop stop it."""
    gaps, _ = back_up(drop_m=drop_m)
    assert min(gaps) > 0.0


def test_a_low_thing_the_all_round_view_misses_still_breaks_the_face():
    """The low thing in a side cone, and the all-round view not reporting it: the ring's side
    echo, nearer than the face, is reported at its own range (proximity.broken_by), a new
    track that is not wide from afar: the credit goes and the chair stops short of it."""
    gaps, _ = back_up(low=(0.6, 0.30, -0.35, -0.15), surround_sees_low=False)
    assert min(gaps) > 0.05, min(gaps)
