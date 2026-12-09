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
from mana_perception import proximity as px  # noqa: E402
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


def cone_echoes(r: float, half_wide: float, cones) -> list[float]:
    """Each cone's nearest echo of a flat face r off, square, half_wide either side (inf: a
    wall). Its nearest point in a cone is at the cone's bearing nearest square."""
    out = []
    for c in cones:
        near = max(0.0, abs(c.centre_rad) - c.half_rad)
        hit = r * math.tan(near) <= half_wide
        out.append(r / math.cos(near) if hit else math.inf)
    return out


def ring_report(t, gap, half_wide, bearing=0.0):
    """What proximity_node sends behind for a face gap behind the chair's back."""
    r = gap + END - REAR.ultrasonic_m  # from the ring
    if not math.isfinite(r):
        return ObstacleReport(t, 0.8, Source.ULTRASONIC, math.inf, "", 0.0, 0.0)
    path = px.ring_read(cone_echoes(r, half_wide, PATH.cones), PATH)
    face = px.ring_face(cone_echoes(r, half_wide, FACE), FACE)
    d, b, surface = px.with_face(path, face, 1.6)
    return ObstacleReport(t, 0.8, Source.ULTRASONIC, d, "", surface, bearing if b else 0.0)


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
):
    """Backs the chair at BACK_MPS towards the face, start behind its back; the gaps and what
    the monitor (the chair's last check) let through, each tick."""
    core, monitor = TwoWayCore(LIMITS, FRONT, REAR), TwoWayMonitor(LIMITS, FRONT, REAR)
    if tracks:
        core.on_command(Command.TRACKS, 1.0)
    gap, v, sent, gaps, out = start, 0.0, [], [], []
    t, person, cliff_gone = 100.0, None, False
    for k in range(int(seconds / DT)):
        t += DT
        here = gap - (moves(t) if moves else 0.0)  # the face behind the back on wheels
        core.look(True)
        monitor.look(True)
        if person_from is not None and person is None and here < person_from:
            person = gap - 0.25  # where the person stands, counted as the chair's gap is
        people = gap - person if person is not None else math.inf  # behind its back now
        cliff_gone = cliff_gone or here < cliff_until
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
            if camera:
                lab, bearing = near if near and here < 1.2 else (label, 0.0)
                f = 0.52 if face_dips and k % face_dips == 0 else face
                who.on_obstacle(depth_report(t, here, lab, f, bearing), behind=True)
            # the gate's all-round view: the nearest point, from the back on wheels, 0.04 m
            # nearer than the 3D camera; on the east wall its bearing read 0.23 to 0.27 rad
            # (Gazebo, 9 Dec), and a face it must match there was held to 0.3 m across
            bearing = 0.27 if half_wide > 1.0 else 0.0
            who.on_obstacle(
                ObstacleReport(t, 0.9, Source.SURROUND, here - 0.04, "", 0.0, bearing), behind=True
            )
            if ring:
                missed = ring_miss and k % ring_miss == 0
                who.on_obstacle(
                    ring_report(t, math.inf if missed else here, half_wide), behind=True
                )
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
        gaps.append(min(gap - (moves(t) if moves else 0.0), people, edge))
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
