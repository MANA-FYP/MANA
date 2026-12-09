"""Decision core: every branch of the tree, with edge cases (limits) and failure cases (lost or
untrusted sensors). Pure Python; the ROS node has its own test in src/mana_core/test."""

import math
import re
from dataclasses import replace
from pathlib import Path

import pytest
from mana_core.decision import (
    ASK_DOWN,
    BUMP_SLOW,
    NARROW_PASSAGE,
    NO_DEPTH,
    STEP_STOP,
    WAITING,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    HealthReport,
    Limits,
    Link,
    LinkReport,
    Mode,
    MotionReport,
    Mount,
    ObstacleReport,
    PositionReport,
    PositionSource,
    PresenceReport,
    PresenceSource,
    Priority,
    SoundKind,
    SoundReport,
    Source,
)
from mana_core.evaluate import run
from mana_core.proprio import BumpVote
from mana_core.scenarios import SCENARIOS
from mana_core.world import World

from tests.test_proprio import curb_down_pitch, riser_pitch

NOW = 100.0
LIM = Limits()
CAM, DEPTH, LIDAR = Source.CAMERA, Source.DEPTH_CAMERA, Source.LIDAR


def ground(source, kind, distance=math.nan, trust=0.9, age=0.0, step=math.nan):
    if source == Source.DEPTH_CAMERA and kind == Ground.STAIRS_DOWN and math.isnan(step):
        step = 0.17  # the 3D camera's own stairs down come with a flight's riser (#342)
    return GroundReport(NOW - age, trust, source, kind, distance, step_height_m=step)


def level(age=0.0, slip=False, pitch=0.0):
    return MotionReport(NOW - age, 0.9, pitch_rad=pitch, wheel_slip=slip)


def core(*reports, motion=None, at=NOW):
    """A core fed with the reports (flat ground from both cameras by default), ticked once."""
    c = DecisionCore()
    for r in reports or (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
        (c.on_obstacle if isinstance(r, ObstacleReport) else c.on_ground)(r)
    c.on_motion(motion or level())
    c.tick(at)
    return c


def obstacle(distance, source=LIDAR, trust=0.9):
    return ObstacleReport(NOW, trust, source, distance)


def stairs(distance=1.5, cam_trust=0.9):
    return ground(CAM, Ground.STAIRS_UP, trust=cam_trust), ground(DEPTH, Ground.STAIRS_UP, distance)


# ---- level ground


def test_level_ground_drives_on_wheels_at_full_speed():
    d = core().decision
    assert (d.mode, d.stop, d.speed_limit, d.reason) == (Mode.WHEELS, False, 1.0, "Level ground")


# ---- 1. the user's stop always wins


def test_spoken_stop_wins_over_everything_until_go():
    c = core(*stairs(), obstacle(1.0))
    c.on_command(Command.STOP, 0.9)
    assert c.tick(NOW).stop and c.decision.reason == "Stopped by you"
    c.on_command(Command.GO, 0.2)  # a low-trust "go" is not enough
    assert c.tick(NOW).stop
    c.on_command(Command.GO, 0.9)
    assert not c.tick(NOW).stop


def test_stop_is_obeyed_even_at_low_trust():
    c = core()
    c.on_command(Command.STOP, 0.1)
    d = c.tick(NOW)
    assert d.stop and d.priority == Priority.URGENT


# ---- 2. safety: drops and obstacles


@pytest.mark.parametrize(
    ("distance", "stop", "reason"),
    [
        (0.3, True, "Drop ahead, stopping"),
        (0.5, True, "Drop ahead, stopping"),
        (1.0, False, "Drop ahead, slowing down"),
    ],
)
def test_drop_stops_at_the_edge_and_slows_before_it(distance, stop, reason):
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, distance)).decision
    assert (d.stop, d.reason) == (stop, reason)


def test_drop_without_a_distance_slows_but_does_not_stop():
    d = core(ground(CAM, Ground.DROP)).decision
    assert (d.stop, d.reason) == (False, "Drop ahead, slowing down")


@pytest.mark.parametrize(
    ("distance", "stop", "speed"),
    [(0.5, True, 0.0), (0.8, True, 0.0), (1.5, False, LIM.slow), (3.0, False, 1.0)],
)
def test_obstacle_stops_close_and_slows_further_out(distance, stop, speed):
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(distance)).decision
    assert (d.stop, d.speed_limit) == (stop, speed)


def test_obstacle_stop_m_is_the_distance_the_tick_stops_at():
    # the demo tells an obstacle within this at once (no frames in a row); it must be the core's own
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    assert c.obstacle_stop_m() == c.limits.obstacle_stop_m + c.mount.travel_m(c.moving_speed)
    at = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(c.obstacle_stop_m()))
    assert at.decision.stop


def passage(distance):
    """A return just beside the chair's path, as the lidar sends one by a door jamb."""
    return ObstacleReport(NOW, 0.9, LIDAR, distance, NARROW_PASSAGE)


@pytest.mark.parametrize("distance", [0.1, 0.5, 0.8, 1.5])
def test_a_narrow_passage_slows_down_at_any_distance_and_never_stops(distance):
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), passage(distance)).decision
    assert (d.stop, d.speed_limit, d.reason) == (False, LIM.slow, "Narrow passage, slowing down")


def test_a_narrow_passage_further_than_the_slow_distance_does_nothing():
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), passage(3.0)).decision
    assert (d.stop, d.speed_limit, d.reason) == (False, 1.0, "Level ground")


def test_an_obstacle_in_the_path_still_stops_with_a_passage_reported_beside_it():
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    both = core(*flat, passage(1.5), ObstacleReport(NOW, 0.9, DEPTH, 0.5)).decision
    assert (both.stop, both.reason) == (True, "Obstacle ahead, stopping")


# ---- a stop holds through one reading (#97)


def ticks(c, reports, start_s, seconds, obstacles=()):
    """Feed the same readings at 10 Hz from start_s; return the decisions."""
    out = []
    for i in range(round(seconds * 10)):
        t = NOW + start_s + i / 10
        for o in obstacles:
            c.on_obstacle(ObstacleReport(t, 0.9, LIDAR, o))
        out.append(fed(c, reports, t))
    return out


def test_a_drop_stop_is_not_released_by_readings_just_past_the_edge():
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.4))
    assert c.decision.stop
    just_past = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, LIM.edge_m + 0.05))
    assert all(d.stop for d in ticks(c, just_past, 0.1, 2.0))  # within release_m: still held
    gone = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, LIM.edge_m + LIM.release_m + 0.05))
    after = ticks(c, gone, 2.1, 1.0)
    assert after[0].stop  # held for hold_s
    assert after[-1].reason == "Drop ahead, slowing down"


def test_an_obstacle_stop_is_not_released_by_readings_just_past_the_stop_distance():
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    c = core(*flat, obstacle(0.7))
    assert c.decision.stop
    assert all(d.stop for d in ticks(c, flat, 0.1, 2.0, obstacles=[0.85]))
    after = ticks(c, flat, 2.1, 1.0, obstacles=[0.95])
    assert after[0].stop
    assert (after[-1].stop, after[-1].reason) == (False, "Obstacle ahead, slowing down")


def test_a_drop_further_than_the_edge_does_not_stop_before_any_stop():
    # the band past the limit counts only while a stop holds, not for the first stop
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, LIM.edge_m + 0.05)).decision
    assert (d.stop, d.reason) == (False, "Drop ahead, slowing down")


def test_a_hold_counts_from_its_own_hazard_whichever_branch_stopped():
    # the drop stops first; the obstacle seen at the same time still holds once the drop is gone
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.4), obstacle(0.7))
    assert c.decision.reason == "Drop ahead, stopping"
    c.on_obstacle(ObstacleReport(NOW + 0.6, 0.9, LIDAR, 0.85))
    d = fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + 0.6)
    assert not d.stop  # both were last seen 0.6 s ago
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.4), obstacle(0.7))
    c.on_obstacle(ObstacleReport(NOW + 0.3, 0.9, LIDAR, 0.7))
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    assert fed(c, flat, NOW + 0.3).reason == "Drop ahead, stopping"  # the drop's hold, from 0 s
    c.on_obstacle(ObstacleReport(NOW + 0.6, 0.9, LIDAR, 0.85))
    d = fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + 0.6)
    assert d.reason == "Obstacle ahead, stopping"  # seen at 0.3 s, behind the drop's stop


def test_after_the_clock_goes_back_a_stop_from_before_is_not_held():
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.4))
    assert c.decision.stop
    for source in (CAM, DEPTH):  # a world reset: the clock starts again near 0
        c.on_ground(GroundReport(1.0, 0.9, source, Ground.FLAT, 3.0))
    c.on_motion(MotionReport(1.0, 0.9))
    assert not c.tick(1.0).stop


def test_a_user_go_is_not_held():
    c = core()
    c.on_command(Command.STOP, 0.9)
    assert c.tick(NOW + 0.1).stop
    c.on_command(Command.GO, 0.9)
    assert not c.tick(NOW + 0.2).stop


# ---- 3. manual mode: the user drives, safety still guards


def test_manual_mode_follows_the_user_but_safety_still_stops():
    c = core()
    c.on_command(Command.TRACKS, 0.9)  # choosing a mode hands control to the user
    d = c.tick(NOW)
    assert (d.mode, d.reason, c.automatic) == (Mode.TRACKS, "Manual mode", False)
    c.on_obstacle(obstacle(0.4))
    assert c.tick(NOW).stop
    c.on_command(Command.AUTOMATIC, 0.9)
    c.on_obstacle(obstacle(5.0))
    assert c.tick(NOW).reason != "Manual mode"


def test_in_manual_mode_with_no_ground_sensor_mana_slows_down_on_the_users_undercarriage():
    # it cannot see a drop: as in automatic mode it slows, but keeps the mode the user chose (#85)
    c = core(ground(CAM, Ground.FLAT, age=1.0), ground(DEPTH, Ground.FLAT, age=1.0))
    c.on_command(Command.TRACKS, 0.9)
    d = c.tick(NOW)
    assert (d.mode, d.stop, d.speed_limit) == (Mode.TRACKS, False, pytest.approx(0.3))
    assert (d.reason, d.priority) == (
        "Ground sensors not available, slowing down",
        Priority.WARNING,
    )
    c.on_ground(ground(DEPTH, Ground.FLAT))  # one ground sensor back: the user's speed again
    assert (c.tick(NOW).reason, c.decision.speed_limit) == ("Manual mode", 1.0)


def test_speed_commands_stay_within_range():
    c = core()
    for _ in range(10):
        c.on_command(Command.SLOW_DOWN, 0.9)
    assert c.tick(NOW).speed_limit == 0.25
    for _ in range(10):
        c.on_command(Command.SPEED_UP, 0.9)
    assert c.tick(NOW).speed_limit == 1.0


# ---- 4. tracks: two sources must agree


def test_stairs_seen_by_both_cameras_change_to_tracks():
    d = core(*stairs()).decision
    assert (d.mode, d.speed_limit, d.reason) == (
        Mode.TRACKS,
        LIM.slow,
        "Stairs ahead, changing to tracks",
    )
    assert d.priority == Priority.WARNING


def test_curb_seen_by_both_cameras_changes_to_tracks():
    d = core(ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.0)).decision
    assert (d.mode, d.reason) == (Mode.TRACKS, "Curb ahead, changing to tracks")


def test_one_camera_is_not_enough_to_change_mode():
    d = core(ground(CAM, Ground.STAIRS_UP), ground(DEPTH, Ground.FLAT)).decision
    assert (d.mode, d.reason) == (Mode.WHEELS, "Possible step ahead, slowing down")


def test_stairs_further_than_the_step_distance_only_slow_down():
    d = core(*stairs(distance=LIM.step_m + 0.5)).decision
    assert d.mode == Mode.WHEELS and d.speed_limit == LIM.slow


def test_wheel_slip_changes_to_tracks():
    d = core(motion=level(slip=True)).decision
    assert (d.mode, d.reason) == (Mode.TRACKS, "Wheel slip, changing to tracks")
    assert (d.stop, d.speed_limit) == (False, LIM.slow)  # slip slows down, it does not stop


def test_each_limit_is_reached_at_its_own_value():
    """A report exactly max_age_s old or exactly at min_trust is used, and a hazard exactly at
    its distance is acted on, as the limits are written: "this close", "older than this"."""
    assert core(*stairs(distance=LIM.step_m)).decision.mode == Mode.TRACKS
    one = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_UP, LIM.step_m)).decision
    assert one.reason == "Possible step ahead, slowing down"
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(LIM.obstacle_slow_m))
    assert d.decision.reason == "Obstacle ahead, slowing down"
    at_limits = (
        ground(CAM, Ground.STAIRS_UP, trust=LIM.min_trust, age=LIM.max_age_s),
        ground(DEPTH, Ground.STAIRS_UP, 1.5, trust=LIM.min_trust, age=LIM.max_age_s),
    )
    assert core(*at_limits).decision.mode == Mode.TRACKS
    c = core()
    c.on_command(Command.STOP, 0.9)
    c.on_command(Command.GO, LIM.min_trust)
    assert not c.tick(NOW + 0.1).stop


# ---- 4b. two sensors must agree: the vision models on one camera image count as the camera

CLS, DET = Source.CLASSIFIER, Source.DETECTOR


def test_the_classifier_and_the_detector_on_one_camera_only_slow_down():
    d = core(ground(CLS, Ground.STAIRS_UP, 1.5), ground(DET, Ground.STAIRS_UP, 1.5)).decision
    assert (d.mode, d.reason) == (Mode.WHEELS, "Possible step ahead, slowing down")


def test_the_classifier_alone_is_not_enough_to_change_mode():
    d = core(ground(CLS, Ground.STAIRS_UP, 1.5), ground(DET, Ground.FLAT)).decision
    assert d.mode == Mode.WHEELS


def test_agreeing_sensors_need_only_one_known_distance():
    d = core(ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_UP, 1.2)).decision
    assert d.mode == Mode.TRACKS


def test_agreeing_sensors_without_any_distance_do_not_change_mode():
    d = core(ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_UP)).decision
    assert (d.mode, d.reason) == (Mode.WHEELS, "Possible step ahead, slowing down")


def test_a_slow_down_holds_a_moment_after_its_reason_goes():
    """One camera's report coming late now and then made "Possible step ahead, slowing down" and
    "Level ground" take turns several times a second (Gazebo). The slow-down holds slow_hold_s."""
    c = core(ground(CAM, Ground.STAIRS_UP), ground(DEPTH, Ground.FLAT))
    assert c.decision.reason == "Possible step ahead, slowing down"
    level = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    assert fed(c, level, NOW + 0.5).reason == "Possible step ahead, slowing down"
    assert fed(c, level, NOW + LIM.slow_hold_s + 0.1).reason == "Level ground"


def test_a_stale_source_cannot_confirm_a_step():
    stale = ground(CLS, Ground.STAIRS_UP, 1.5, age=1.0)
    d = core(stale, ground(DEPTH, Ground.STAIRS_UP, 1.5)).decision
    assert d.mode == Mode.WHEELS


def test_a_phone_source_and_a_depth_camera_can_agree():
    d = core(ground(DET, Ground.CURB, 1.0), ground(DEPTH, Ground.CURB, 1.0)).decision
    assert (d.mode, d.reason) == (Mode.TRACKS, "Curb ahead, changing to tracks")


# ---- back to wheels: level for 2 s


def test_back_to_wheels_only_after_level_for_two_seconds():
    c = core(*stairs())
    assert c.mode == Mode.TRACKS
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for t in (0.0, 1.0, 1.9):  # level on the landing, but not long enough
        for r in flat:
            c.on_ground(GroundReport(NOW + t, 0.9, r.source, r.ground))
        c.on_motion(MotionReport(NOW + t, 0.9))
        assert c.tick(NOW + t).mode == Mode.TRACKS
    for t in (2.0, LIM.tracks_min_s):  # level long enough, but a step was read tracks_min_s ago
        for r in flat:
            c.on_ground(GroundReport(NOW + t, 0.9, r.source, r.ground))
        c.on_motion(MotionReport(NOW + t, 0.9))
        mode = c.tick(NOW + t).mode
        assert mode == (Mode.TRACKS if t < LIM.tracks_min_s else Mode.WHEELS)


def test_tilt_resets_the_level_timer():
    c = core(*stairs())
    c.on_ground(ground(CAM, Ground.FLAT))
    c.on_ground(ground(DEPTH, Ground.FLAT))
    c.on_motion(level(pitch=0.2))  # still on the slope
    assert c.tick(NOW).mode == Mode.TRACKS and c.level_since is None


# ---- failure cases: lost or untrusted sensors


def test_stays_on_tracks_when_the_imu_is_lost():
    c = core(*stairs())
    c.on_ground(ground(CAM, Ground.FLAT))
    c.on_ground(ground(DEPTH, Ground.FLAT))
    c.on_motion(level(age=5.0))  # stale: level cannot be confirmed
    d = c.tick(NOW + 3.0)
    assert d.mode == Mode.TRACKS
    assert (d.stop, d.reason) == (False, "On tracks until the ground is level")


def test_dark_corridor_untrusted_camera_is_ignored_but_depth_still_stops():
    d = core(*stairs(cam_trust=0.2)).decision  # camera labels not trusted in the dark
    assert d.mode == Mode.WHEELS
    d = core(ground(CAM, Ground.FLAT, trust=0.2), ground(DEPTH, Ground.DROP, 0.4)).decision
    assert d.stop


def test_stale_reports_are_ignored_and_the_core_slows_down():
    d = core(ground(CAM, Ground.FLAT, age=2.0), ground(DEPTH, Ground.FLAT, age=2.0)).decision
    assert (d.speed_limit, d.reason) == (LIM.slow, "Ground sensors not available, slowing down")
    assert not d.stop


def test_untrusted_obstacle_is_ignored():
    d = core(
        ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(0.3, trust=0.1)
    ).decision
    assert not d.stop


def test_ramp_slows_down_on_wheels():
    d = core(ground(CAM, Ground.RAMP), ground(DEPTH, Ground.RAMP, 1.0)).decision
    assert (d.mode, d.reason) == (Mode.WHEELS, "Ramp ahead, slowing down")


# ---- the first tick


def test_the_first_tick_decides_before_any_imu_report():
    c = DecisionCore()
    for r in (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
        c.on_ground(r)
    d = c.tick(NOW)  # no motion report yet: the tilt is unknown, which is no hazard on wheels
    assert (d.mode, d.stop) == (Mode.WHEELS, False)


def test_a_stop_on_the_first_tick_keeps_the_wheels():
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.3)).decision
    assert (d.mode, d.stop) == (Mode.WHEELS, True)


def test_manual_mode_before_any_mode_is_chosen_stays_on_wheels():
    c = DecisionCore()
    c.on_command(Command.MANUAL, 0.9)
    d = fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW)
    assert (d.mode, d.reason) == (Mode.WHEELS, "Manual mode")


# ---- reports that arrive late (#109)


def test_an_older_report_arriving_late_does_not_replace_a_newer_one():
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.3))
    assert c.decision.stop
    c.on_ground(GroundReport(NOW - 0.4, 0.9, DEPTH, Ground.FLAT, 3.0))  # older, arrives later
    assert c.tick(NOW).stop
    c.on_obstacle(obstacle(0.5))
    c.on_obstacle(ObstacleReport(NOW - 0.4, 0.9, LIDAR, 3.0))
    assert c.obstacles[LIDAR].distance_m == 0.5
    c.on_motion(MotionReport(NOW - 0.4, 0.9, pitch_rad=0.3))
    assert c.motion.pitch_rad == 0.0
    c.on_position(gps())
    c.on_position(PositionReport(NOW - 0.4, 0.2, PositionSource.GPS, 50.0))
    assert c.positions[PositionSource.GPS].trust == 0.9
    c.on_link(wifi())
    c.on_link(LinkReport(NOW - 0.4, 0.9, Link.WIFI, False, 5))
    assert c.links[Link.WIFI].connected


def test_after_the_clock_goes_back_new_reports_are_used_again():
    # a Gazebo world reset or a bag played again: the stamps start again near 0
    c = DecisionCore()
    c.on_motion(MotionReport(500.0, 0.9))
    for source in (CAM, DEPTH):
        c.on_ground(GroundReport(500.0, 0.9, source, Ground.FLAT, 3.0))
    c.tick(500.0)
    c.on_motion(MotionReport(5.0, 0.9))
    c.on_ground(GroundReport(5.0, 0.9, DEPTH, Ground.DROP, 0.3))
    assert c.tick(5.0).stop
    assert c.motion.stamp == 5.0


def test_after_the_clock_goes_back_a_little_a_drop_still_stops_the_chair():
    # a reset from 3.0 s to 0.1 s: less than clock_back_s, as in a bag looped every few seconds
    c = DecisionCore()
    for i in range(31):
        t = i / 10
        for source in (CAM, DEPTH):
            c.on_ground(GroundReport(t, 0.9, source, Ground.FLAT, 3.0))
        c.on_motion(MotionReport(t, 0.9))
        c.tick(t)
    after = []
    for i in range(1, 41):  # a drop 0.3 m ahead, reported every 0.5 s
        t = round(i / 10, 2)
        if i % 5 == 1:
            c.on_ground(GroundReport(t, 0.9, DEPTH, Ground.DROP, 0.3))
            c.on_ground(GroundReport(t, 0.9, CAM, Ground.FLAT, 3.0))
            c.on_motion(MotionReport(t, 0.9))
        after.append((t, c.tick(t)))
    assert all(d.speed_limit < 1.0 for _, d in after)  # never on the reports from before
    assert all(d.stop for t, d in after if t >= 0.6)


def test_a_report_stamped_well_ahead_of_the_clock_is_not_used():
    c = DecisionCore()
    for source in (CAM, DEPTH):
        c.on_ground(GroundReport(NOW + 10.0, 0.9, source, Ground.FLAT, 3.0))
    c.on_motion(level())
    d = c.tick(NOW)  # the reports held come from a clock that has since gone back
    assert d.reason == "Ground sensors not available, slowing down"


def test_a_report_with_the_same_stamp_replaces_the_one_held_even_untrusted():
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.3))
    c.on_ground(GroundReport(NOW, 0.2, DEPTH, Ground.FLAT, 3.0))  # the newest frame counts
    assert c.ground[DEPTH].trust == 0.2


# ---- distances from the device's front, not from each sensor (#96)

CHAIR = Mount(
    front_wheels_m=0.45, front_tracks_m=1.1, camera_m=0.35, depth_camera_m=0.35, lidar_m=0.4
)


def mounted(*reports, mode=Mode.WHEELS, at=NOW):
    c = DecisionCore(mount=CHAIR)
    c.mode = mode
    for r in reports:
        (c.on_obstacle if isinstance(r, ObstacleReport) else c.on_ground)(r)
    c.on_motion(level())
    c.tick(at)
    return c


def test_a_drop_past_the_edge_from_the_camera_but_within_it_from_the_front_stops():
    # on wheels the front is 0.10 m ahead of the 3D camera
    reports = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.55))
    assert not core(*reports).decision.stop  # measured from the sensor: 0.55 m
    c = mounted(*reports)
    assert c.decision.stop and c.ground[DEPTH].distance_m == pytest.approx(0.45)


def test_on_tracks_the_front_is_further_ahead():
    c = mounted(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 1.2), mode=Mode.TRACKS)
    assert c.ground[DEPTH].distance_m == pytest.approx(0.45) and c.decision.stop


def test_while_the_slides_move_the_longer_front_counts():
    c = mounted(*stairs(1.5))  # changes to tracks on this tick
    assert c.decision.mode == Mode.TRACKS
    c.mode = Mode.WHEELS  # as if it had just changed back
    c.mode_changed_at = NOW
    c.on_ground(GroundReport(NOW + 0.1, 0.9, DEPTH, Ground.DROP, 1.2))
    assert c.ground[DEPTH].distance_m == pytest.approx(0.45)  # the tracks' front, 0.75 m ahead


def test_an_obstacle_from_the_lidar_is_measured_from_the_front_too():
    # on wheels too, from the lifted tracks' tip, 0.7 m ahead of the lidar: they meet it first
    c = mounted(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(1.5))
    assert c.obstacles[LIDAR].distance_m == pytest.approx(0.80) and c.decision.stop


def test_an_unknown_distance_stays_unknown_and_a_hazard_under_the_front_is_at_0_m():
    c = mounted(ground(CAM, Ground.STAIRS_UP), ground(DEPTH, Ground.DROP, 0.05))
    assert math.isnan(c.ground[CAM].distance_m)
    assert c.ground[DEPTH].distance_m == 0.0


def test_on_wheels_tracks_are_asked_for_when_the_step_is_step_m_from_their_tip():
    # the tracks' tip is 0.65 m ahead of the front wheels: a step 2.5 m from the wheels is
    # 1.85 m from the tip (#144)
    c = mounted(*stairs(2.5 + 0.10))  # from the 3D camera, 0.10 m behind the front wheels
    assert c.ground[DEPTH].distance_m == pytest.approx(2.5)
    assert c.decision.mode == Mode.TRACKS
    far = mounted(*stairs(2.7 + 0.10))  # 2.05 m from the tip: not yet
    assert far.decision.mode == Mode.WHEELS


def test_the_tips_lead_is_counted_on_wheels_only():
    assert CHAIR.tip_lead_m(Mode.WHEELS, switching=False) == pytest.approx(0.65)
    assert CHAIR.tip_lead_m(Mode.WHEELS, switching=True) == 0.0  # the tracks' front counts
    assert CHAIR.tip_lead_m(Mode.TRACKS, switching=False) == 0.0
    assert Mount().tip_lead_m(Mode.WHEELS, switching=False) == 0.0


def test_with_no_mount_the_distances_are_as_reported():
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.55))
    assert c.ground[DEPTH].distance_m == 0.55


# ---- the stop distances hold where the device stands still, not where the stop is decided

BRAKES = Mount(top_mps=1.2, reaction_s=0.4, decel_mps2=3.0)


def test_on_tracks_for_a_curb_a_late_camera_report_does_not_send_the_chair_back_to_wheels():
    """The Gazebo flap: the chair creeps up to a curb on tracks, level for seconds, and the
    camera's report comes late. The 3D camera alone still measures the curb ahead: the tracks stay
    down, with the same words (without it, "hold tracks" has long run out on the level ground and
    the chair went to wheels and back several times a second)."""
    c = DecisionCore()
    both = (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5))
    for i in range(51):  # 5 s on tracks, level, the curb in sight of both
        d = fed(c, both, NOW + i * 0.1)
    assert (d.mode, d.reason) == (Mode.TRACKS, "Curb ahead, changing to tracks")
    t = NOW + 5.0
    for i in range(1, 11):  # the camera's report is late: the 3D camera alone sees the curb
        d = fed(c, (ground(DEPTH, Ground.CURB, 1.4),), t + i * 0.1)
        assert (d.mode, d.reason, d.stop) == (Mode.TRACKS, "Curb ahead, changing to tracks", False)
    t += 1.0
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for i in range(1, 31):  # the curb is past: tracks until level for level_hold_s, then wheels
        d = fed(c, flat, t + i * 0.1)
    assert (d.mode, d.reason) == (Mode.WHEELS, "Level ground")


def test_on_tracks_a_lone_stairs_down_report_is_not_held_as_stairs_ahead():
    """Stairs down are asked about, never changed to tracks for: one sensor still seeing them
    does not hold the tracks with the words for stairs up."""
    c = core(ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5))
    assert c.mode == Mode.TRACKS
    d = fed(c, (ground(DEPTH, Ground.STAIRS_DOWN, 1.4),), NOW + 0.6)  # the camera's report is late
    assert d.reason != "Stairs ahead, changing to tracks"
    assert c._step_still_ahead() is None


def test_the_travel_is_the_reaction_then_the_braking():
    assert BRAKES.travel_m(1.0) == pytest.approx(1.2 * 0.4 + 1.2**2 / 6)  # 0.72 m
    assert BRAKES.travel_m(0.3) == pytest.approx(0.36 * 0.4 + 0.36**2 / 6)  # 0.17 m
    assert Mount(top_mps=1.2, reaction_s=0.4).travel_m(1.0) == pytest.approx(0.48)  # no braking
    assert Mount().travel_m(1.0) == 0.0


def braked(*steps):
    """A core with BRAKES, ticked once per (drop distance, time) step."""
    c = DecisionCore(mount=BRAKES)
    for distance, at in steps:
        c.on_ground(GroundReport(at, 0.9, CAM, Ground.FLAT))
        c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.DROP, distance))
        c.on_motion(MotionReport(at, 0.9))
        c.tick(at)
    return c


def test_at_full_speed_a_drop_the_device_cannot_stop_short_of_stops_it_now():
    assert not core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 1.0)).decision.stop
    assert braked((1.0, NOW)).decision.stop  # 0.5 m + 0.72 m


def test_slowed_down_the_same_drop_does_not_stop_it_yet():
    c = braked((1.9, NOW), (1.0, NOW + 0.1))
    assert not c.decision.stop and c.decision.speed_limit == pytest.approx(0.3)
    assert braked((1.9, NOW), (1.0, NOW + 0.1), (0.6, NOW + 0.2)).decision.stop  # 0.5 + 0.17 m


def test_a_walker_is_stopped_for_a_drop_early_enough_to_stand_still_before_it():
    """A person walking is not slowed by a speed limit: a drop 2 m off stops them, as they need
    about 2.1 m from the frame to standing still (Mount.walker_reach_m). An obstacle does not get
    the allowance: a cane meets it first."""
    walker = DecisionCore(mount=Mount(unknown_drop_stops=True, walker_reach_m=2.1))
    walker.on_ground(ground(CAM, Ground.DROP, 2.0))
    walker.on_motion(level())
    d = walker.tick(NOW)
    assert d.stop and d.reason == "Drop ahead, stopping"
    chair = core(ground(CAM, Ground.DROP, 2.0), ground(DEPTH, Ground.FLAT))
    assert not chair.decision.stop  # no allowance: its own limit slows it first
    far = DecisionCore(mount=Mount(unknown_drop_stops=True, walker_reach_m=2.1))
    far.on_ground(ground(CAM, Ground.DROP, 3.0))
    far.on_motion(level())
    assert not far.tick(NOW).stop


def test_once_stopped_the_travel_of_the_last_speed_still_counts():
    # standing still, the speed limit is 0: the stop must not release because the travel at 0 is 0
    c = braked((1.0, NOW), (1.1, NOW + 0.1), (1.2, NOW + 0.2))
    assert c.decision.stop and c.moving_speed == 1.0


# ---- an obstacle coming towards the device counts nearer by how far it comes while it stops


def meet(walker_mps, mount=BRAKES, limits=None, start_m=8.0, noise_m=0.0, seconds=15.0):
    """The chair drives at a person walking towards it at walker_mps (0: standing), on flat
    ground, with the lidar's report every 0.1 s. The chair goes at the speed it is allowed and
    brakes as the mount says. Returns the gap when the chair first stands still after a stop,
    and where the chair is then."""
    import random

    rnd = random.Random(1)
    c = DecisionCore(limits or Limits(), mount)
    chair, person, v, stopped_at = 0.0, start_m, 0.0, None
    for i in range(int(seconds / 0.1)):
        t = NOW + i * 0.1
        c.on_ground(GroundReport(t, 0.9, CAM, Ground.FLAT))
        c.on_ground(GroundReport(t, 0.9, DEPTH, Ground.FLAT))
        c.on_motion(MotionReport(t, 0.9))
        c.on_obstacle(ObstacleReport(t, 0.9, LIDAR, person - chair + rnd.gauss(0, noise_m)))
        d = c.tick(t)
        if d.stop and stopped_at is None:
            stopped_at, braking_from = t, v
        if stopped_at is None:
            v = d.speed_limit * mount.top_mps
        else:
            v = mount.speed_mps(braking_from / mount.top_mps, t - stopped_at)
        if stopped_at is not None and v == 0.0:
            return person - chair, chair
        chair += v * 0.1
        person -= walker_mps * 0.1
    return None, chair


OFF = Limits(approach_mps=math.inf)


def test_a_person_walking_at_the_chair_is_stopped_for_sooner():
    for walker in (1.4, 2.0):
        on, _ = meet(walker)
        off, _ = meet(walker, limits=OFF)
        # the chair stands still well short of them; without, they reach it first (a gap below
        # 0). Short of obstacle_stop_m by up to a tick (0.1 s) of both coming closer.
        assert on >= 0.45 and off < 0.0, (walker, on, off)


def test_a_standing_obstacle_is_stopped_for_where_it_was_before():
    # the core's own braking counts as its own travel, not as the obstacle coming nearer
    on, at = meet(0.0)
    off, at_off = meet(0.0, limits=OFF)
    assert on is not None and on == pytest.approx(off) and at == pytest.approx(at_off)


def test_depth_noise_alone_does_not_count_as_an_approach():
    on, at = meet(0.0, noise_m=0.03)
    off, at_off = meet(0.0, limits=OFF, noise_m=0.03)
    assert on is not None and at == pytest.approx(at_off, abs=0.15)


def test_with_no_top_speed_the_approach_is_not_counted():
    # the scripted world and the phone: the device's own speed is not known to the core
    still = Mount(reaction_s=0.4)
    c, off = DecisionCore(mount=still), DecisionCore(Limits(approach_mps=math.inf), still)
    for i in range(10):
        for x in (c, off):
            x.on_obstacle(ObstacleReport(NOW + i * 0.1, 0.9, LIDAR, 3.0 - 0.2 * i))
            x.tick(NOW + i * 0.1)
    assert c.tracks == {} and c.decision == off.decision


def test_a_jump_to_another_obstacle_starts_its_trend_again():
    c = DecisionCore(mount=BRAKES)
    for i, d in enumerate((6.0, 6.0, 6.0, 2.0)):  # someone steps in front, nearer
        c.on_obstacle(ObstacleReport(NOW + i * 0.1, 0.9, LIDAR, d))
        c.tick(NOW + i * 0.1)
    assert len(c.tracks[LIDAR]) == 1


# ---- position and alert link


def gps(age=0.0, trust=0.9):
    return PositionReport(NOW - age, trust, PositionSource.GPS, 3.0)


def wifi(connected=True, missed=0, age=0.0, trust=0.9):
    return LinkReport(NOW - age, trust, Link.WIFI, connected, missed)


STALE = LIM.link_max_age_s + 0.5  # older than a link or position report may be


def with_reports(*reports, ground_reports=(), commands=()):
    c = DecisionCore()
    for command in commands:
        c.on_command(command, 1.0)
    for r in ground_reports or (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
        c.on_ground(r)
    for r in reports:
        (c.on_position if isinstance(r, PositionReport) else c.on_link)(r)
    c.on_motion(level())
    c.tick(NOW)
    return c.decision


def test_a_host_without_position_or_link_modules_is_not_slowed_down():
    assert with_reports().reason == "Level ground"


def test_a_fresh_position_and_a_working_link_keep_full_speed():
    d = with_reports(gps(), wifi())
    assert (d.speed_limit, d.reason) == (1.0, "Level ground")


@pytest.mark.parametrize("position", [gps(age=STALE), gps(trust=0.2)], ids=["stale", "untrusted"])
def test_a_lost_position_slows_down(position):
    d = with_reports(position, wifi())
    assert (d.mode, d.stop, d.speed_limit) == (Mode.WHEELS, False, LIM.slow)
    assert (d.reason, d.priority) == ("Position unknown, slowing down", Priority.WARNING)


def test_any_one_fresh_position_source_is_enough():
    lidar_map = PositionReport(NOW, 0.9, PositionSource.LIDAR_MAP, 0.5)
    assert with_reports(gps(age=STALE), lidar_map, wifi()).reason == "Level ground"


def test_reports_once_a_second_keep_full_speed_between_them():
    # GPS and the heartbeats come about once a second, so a report 0.8 s old is still current
    assert with_reports(gps(age=0.8), wifi(age=0.8)).reason == "Level ground"


def test_odometry_alone_counts_as_a_lost_position():
    odometry = PositionReport(NOW, 0.9, PositionSource.ODOMETRY, 0.2)
    assert with_reports(gps(age=STALE), odometry, wifi()).reason == "Position unknown, slowing down"


def test_one_heartbeat_short_of_the_limit_still_carries_alerts():
    assert with_reports(gps(), wifi(missed=LIM.missed_heartbeats - 1)).reason == "Level ground"


@pytest.mark.parametrize(
    "link",
    [wifi(connected=False), wifi(missed=LIM.missed_heartbeats), wifi(age=STALE), wifi(trust=0.2)],
    ids=["disconnected", "missed heartbeats", "stale", "untrusted"],
)
def test_no_alert_link_slows_down(link):
    d = with_reports(gps(), link)
    assert (d.speed_limit, d.reason) == (LIM.slow, "No alert link, slowing down")


def test_bluetooth_carries_the_alerts_when_wifi_is_gone():
    bluetooth = LinkReport(NOW, 0.9, Link.BLUETOOTH, True, 0)
    assert with_reports(gps(), wifi(connected=False), bluetooth).reason == "Level ground"


def test_a_hazard_is_named_before_a_lost_link():
    ramp = (ground(CAM, Ground.RAMP), ground(DEPTH, Ground.RAMP, 1.0))
    d = with_reports(gps(age=STALE), wifi(connected=False), ground_reports=ramp)
    assert d.reason == "Ramp ahead, slowing down"


def test_a_lost_link_and_position_never_stop_the_device():
    d = with_reports(gps(age=STALE), wifi(connected=False))
    assert not d.stop and d.reason == "No alert link, slowing down"


def test_the_users_stop_still_wins_with_link_and_position_lost():
    d = with_reports(gps(age=STALE), wifi(connected=False), commands=[Command.STOP])
    assert (d.stop, d.reason) == (True, "Stopped by you")


def test_manual_mode_follows_the_user_with_the_link_lost():
    # in manual mode the user drives, so the warning waits until MANA is in control again
    d = with_reports(gps(), wifi(connected=False), commands=[Command.MANUAL])
    assert (d.reason, d.speed_limit) == ("Manual mode", 1.0)


# ---- someone sensed by Wi-Fi, not seen: slow down, never stop (#194, D15)


FLAT = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))


def sensed(present=True, trust=0.9, age=0.0, zone="zone 1"):
    return PresenceReport(NOW - age, trust, PresenceSource.WIFI_CSI, present, zone)


def with_presence(*presence, reports=(), commands=()):
    c = DecisionCore()
    for command in commands:
        c.on_command(command, 1.0)
    for r in reports or (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
        (c.on_obstacle if isinstance(r, ObstacleReport) else c.on_ground)(r)
    for p in presence:
        c.on_presence(p)
    c.on_motion(level())
    c.tick(NOW)
    return c.decision


def test_someone_sensed_by_wifi_slows_down_and_says_where():
    d = with_presence(sensed())
    assert (d.mode, d.stop, d.speed_limit) == (Mode.WHEELS, False, LIM.slow)
    assert (d.reason, d.priority) == (
        "Someone may be near (zone 1), slowing down",
        Priority.WARNING,
    )
    assert with_presence(sensed(zone="")).reason == "Someone may be near, slowing down"


@pytest.mark.parametrize(
    "presence",
    [sensed(present=False), sensed(age=LIM.presence_max_age_s + 0.5), sensed(trust=0.2)],
    ids=["empty room", "stale", "untrusted"],
)
def test_an_empty_room_or_an_old_or_doubtful_verdict_keeps_full_speed(presence):
    assert with_presence(presence).reason == "Level ground"


def test_a_verdict_a_second_old_still_counts():
    # one verdict a second: the last one is still current between them
    assert with_presence(sensed(age=1.0)).speed_limit == LIM.slow


def test_wifi_presence_never_stops_and_every_hazard_comes_first():
    """It has no distance, so an obstacle the cameras or the lidar place decides, at its own
    distance; the presence is only the last word before full speed."""
    d = with_presence(sensed(), reports=(*FLAT, obstacle(0.5)))
    assert (d.stop, d.reason) == (True, "Obstacle ahead, stopping")
    d = with_presence(sensed(), reports=(*FLAT, obstacle(1.5)))
    assert (d.stop, d.reason) == (False, "Obstacle ahead, slowing down")
    ramp = (ground(CAM, Ground.RAMP), ground(DEPTH, Ground.RAMP, 1.0))
    assert with_presence(sensed(), reports=ramp).reason == "Ramp ahead, slowing down"


def test_the_user_stop_and_manual_mode_win_over_wifi_presence():
    assert with_presence(sensed(), commands=[Command.STOP]).reason == "Stopped by you"
    d = with_presence(sensed(), commands=[Command.MANUAL])
    assert (d.reason, d.speed_limit) == ("Manual mode", 1.0)


def test_the_newest_wifi_verdict_wins():
    c = DecisionCore()
    for r in (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
        c.on_ground(r)
    c.on_motion(level())
    c.tick(NOW)  # the core's clock is running, as in the node
    c.on_presence(sensed(age=0.5))
    c.on_presence(sensed(present=False))  # the room is empty now
    c.on_presence(sensed(age=0.8))  # an older one, arriving late, does not undo that
    assert c.tick(NOW).reason == "Level ground"


# ---- a siren or a horn heard: slow down and say so, never stop or speed up or release (#47)


def heard(kind=SoundKind.SIREN, confidence=0.9, trust=0.9, age=0.0, bearing=math.nan):
    return SoundReport(NOW - age, trust, kind, confidence, bearing)


def with_sound(*sounds, reports=(), commands=(), at=NOW):
    c = DecisionCore()
    for command in commands:
        c.on_command(command, 1.0)
    for r in reports or FLAT:
        (c.on_obstacle if isinstance(r, ObstacleReport) else c.on_ground)(r)
    for x in sounds:
        c.on_sound(x)
    c.on_motion(level())
    c.tick(NOW)
    return c.tick(at)


def test_a_siren_slows_down_and_says_so():
    d = with_sound(heard())
    assert (d.mode, d.stop, d.speed_limit) == (Mode.WHEELS, False, LIM.slow)
    assert (d.reason, d.priority) == ("A siren nearby, slowing down", Priority.WARNING)
    assert with_sound(heard(SoundKind.HORN)).reason == "A horn nearby, slowing down"


@pytest.mark.parametrize(
    ("bearing", "said"),
    [
        (0.0, "A siren ahead, slowing down"),
        (math.pi / 2, "A siren on your left, slowing down"),
        (-math.pi / 2, "A siren on your right, slowing down"),
        (math.pi, "A siren behind you, slowing down"),
    ],
)
def test_it_says_which_way_when_the_direction_is_known(bearing, said):
    assert with_sound(heard(bearing=bearing)).reason == said


@pytest.mark.parametrize(
    "sound",
    [
        heard(confidence=LIM.siren_min_confidence - 0.01),
        heard(SoundKind.HORN, confidence=LIM.horn_min_confidence - 0.01),
        heard(trust=0.2),
        heard(age=LIM.sound_max_age_s + 0.5),
    ],
    ids=["siren below its floor", "horn below its floor", "untrusted", "stale"],
)
def test_a_doubtful_or_old_sound_is_ignored(sound):
    assert with_sound(sound).reason == "Level ground"


def test_a_sound_at_its_floor_counts():
    assert with_sound(heard(confidence=LIM.siren_min_confidence)).speed_limit == LIM.slow
    assert with_sound(heard(SoundKind.HORN, LIM.horn_min_confidence)).speed_limit == LIM.slow


def test_a_siren_ages_out_and_full_speed_returns():
    c = DecisionCore()
    c.on_sound(heard())  # heard at NOW

    def tick(at):  # the ground is measured again each time, as the sensors do
        for r in (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
            c.on_ground(replace(r, stamp=at))
        c.on_motion(replace(level(), stamp=at))
        return c.tick(at)

    assert tick(NOW + LIM.sound_max_age_s - 0.1).speed_limit == LIM.slow
    d = tick(NOW + LIM.sound_max_age_s + 0.1)
    assert (d.speed_limit, d.reason) == (1.0, "Level ground")


def test_a_siren_before_a_horn_and_the_newest_report_wins():
    assert with_sound(heard(SoundKind.HORN, 0.9), heard(confidence=0.3)).reason.startswith(
        "A siren"
    )
    c = DecisionCore()
    for r in FLAT:
        c.on_ground(r)
    c.on_motion(level())
    c.tick(NOW)
    c.on_sound(heard(age=0.5, bearing=math.pi / 2))
    c.on_sound(heard(age=0.2, bearing=-math.pi / 2))
    c.on_sound(heard(age=0.8, bearing=math.pi / 2))  # an older one, arriving late
    assert c.tick(NOW).reason == "A siren on your right, slowing down"


def test_sound_never_stops_on_its_own():
    d = with_sound(heard(), heard(SoundKind.HORN, 1.0))
    assert not d.stop and d.speed_limit > 0.0


STOPS = {
    "user stop": dict(commands=[Command.STOP]),
    "drop": dict(reports=(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.3))),
    "obstacle": dict(reports=(*FLAT, obstacle(0.5))),
    "lone step": dict(reports=(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.CURB, 0.5))),
    "stairs down": dict(
        reports=(ground(CAM, Ground.STAIRS_DOWN), ground(DEPTH, Ground.STAIRS_DOWN, 1.0))
    ),
}


@pytest.mark.parametrize("stop", STOPS)
def test_a_siren_never_releases_a_stop_or_changes_its_words(stop):
    quiet = with_sound(**STOPS[stop])
    loud = with_sound(heard(), heard(SoundKind.HORN, 1.0), **STOPS[stop])
    assert quiet.stop
    assert (loud.stop, loud.speed_limit, loud.reason) == (True, 0.0, quiet.reason)


SITUATIONS = {
    "level": {},
    "ramp": dict(reports=(ground(CAM, Ground.RAMP), ground(DEPTH, Ground.RAMP, 1.0))),
    "obstacle 1.5 m": dict(reports=(*FLAT, obstacle(1.5))),
    "stairs up": dict(reports=stairs()),
    "manual": dict(commands=[Command.MANUAL]),
    "one camera only": dict(reports=(ground(CAM, Ground.FLAT),)),
}


@pytest.mark.parametrize("situation", SITUATIONS)
def test_a_siren_never_raises_the_speed(situation):
    quiet = with_sound(**SITUATIONS[situation])
    loud = with_sound(heard(), **SITUATIONS[situation])
    assert loud.stop == quiet.stop and loud.speed_limit <= quiet.speed_limit
    assert loud.mode == quiet.mode


def test_a_siren_is_the_last_word_before_full_speed_and_below_every_other_slow_down():
    ramp = dict(reports=(ground(CAM, Ground.RAMP), ground(DEPTH, Ground.RAMP, 1.0)))
    assert with_sound(heard(), **ramp).reason == "Ramp ahead, slowing down"
    assert with_sound(heard(), reports=(*FLAT, obstacle(1.5))).reason == (
        "Obstacle ahead, slowing down"
    )


def test_the_user_driving_is_slowed_too_by_a_siren_never_sped_up():
    d = with_sound(heard(), commands=[Command.MANUAL])
    assert (d.speed_limit, d.reason) == (LIM.slow, "A siren nearby, slowing down")
    d = with_sound(heard(), commands=[Command.MANUAL, Command.SLOW_DOWN, Command.SLOW_DOWN])
    assert d.speed_limit <= LIM.slow


# ---- the codes match mana_msgs


def constants(msg, field):
    """Constants declared just above a field in a .msg file."""
    found, block = {}, {}
    for line in (
        (Path(__file__).parents[1] / "src/mana_msgs/msg" / f"{msg}.msg").read_text().splitlines()
    ):
        line = line.split("#", 1)[0].strip()
        if m := re.fullmatch(r"\w+ (\w+)=(\d+)", line):
            block[m[1]] = int(m[2])
        elif line:
            if line.split()[-1] == field:
                found = block
            block = {}
    return found


@pytest.mark.parametrize(
    ("msg", "field", "enum"),
    [
        ("GroundReport", "ground", Ground),
        ("ObstacleReport", "source", Source),
        ("PositionReport", "source", PositionSource),
        ("LinkReport", "link", Link),
        ("PresenceReport", "source", PresenceSource),
        ("SoundReport", "kind", SoundKind),
        ("UserCommand", "command", Command),
        ("DriveRequest", "mode", Mode),
        ("UserMessage", "priority", Priority),
    ],
)
def test_codes_match_the_message_types(msg, field, enum):
    assert constants(msg, field) == {e.name: e.value for e in enum}


# ---- stairs down: stop at the top, go down only after a yes


def stairs_down(distance=1.0):
    # the 3D camera's own, with a flight's riser: a step it does not give is not known to be one
    return (
        ground(CAM, Ground.STAIRS_DOWN),
        GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, distance, step_height_m=0.17),
    )


def fed(c, reports, at, motion=None):
    for r in reports:
        c.on_ground(
            GroundReport(
                at,
                r.trust,
                r.source,
                r.ground,
                r.distance_m,
                step_height_m=r.step_height_m,
                seen_to_m=r.seen_to_m,
            )
        )
    c.on_motion(MotionReport(at, 0.9, pitch_rad=motion or 0.0))
    return c.tick(at)


def test_stairs_down_seen_by_two_sensors_stop_and_ask():
    d = core(*stairs_down()).decision
    assert (d.stop, d.reason, d.priority) == (True, ASK_DOWN, Priority.URGENT)


def test_stairs_down_seen_by_one_sensor_only_slow_down():
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 1.0)).decision
    assert (d.stop, d.reason) == (False, "Possible step ahead, slowing down")


def test_yes_goes_down_on_tracks_and_no_stays_at_the_top():
    c = core(*stairs_down())
    c.on_command(Command.NO, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    d = fed(c, stairs_down(), NOW + 0.2)
    assert (d.mode, d.stop, d.speed_limit) == (Mode.TRACKS, False, LIM.slow)
    assert d.reason == "Going down the stairs on tracks"


def test_an_early_or_unsure_yes_does_not_approve_the_stairs():
    c = core()
    c.on_command(Command.YES, 0.9)  # nothing was asked yet
    assert fed(c, stairs_down(), NOW + 0.1).reason == ASK_DOWN
    c.on_command(Command.YES, 0.2)  # heard, but not trusted
    assert fed(c, stairs_down(), NOW + 0.2).stop


def test_the_next_stairs_down_are_asked_again_once_level_at_the_bottom():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    assert fed(c, stairs_down(), NOW + 0.1, motion=0.4).mode == Mode.TRACKS  # going down
    fed(c, flat, NOW + 1.0)  # at the bottom, level
    assert fed(c, flat, NOW + 1.0 + LIM.level_hold_s).reason == "Level ground"
    assert fed(c, stairs_down(), NOW + 4.0).reason == ASK_DOWN


def test_the_yes_holds_while_the_device_is_still_pitched_on_the_flight():
    # Gazebo, stairs_down: pitched 0.34 rad on the steps the sensors lost the flight (the classifier
    # flat, the 3D camera blind); 1.5 s on the yes lapsed and the chair stopped to ask again there
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1, motion=0.35).mode == Mode.TRACKS
    lost = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.UNKNOWN, trust=0.0))
    for i in range(1, 41):  # 4 s with nothing seen of the flight, still pitched
        d = fed(c, lost, NOW + 0.1 + i / 10, motion=0.35)
        assert (d.stop, d.reason) != (True, ASK_DOWN)
        assert not d.stop
    assert d.mode == Mode.TRACKS


BLIND = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.UNKNOWN, trust=0.0))


def yes_on_tracks_blind(ahead_m=1.0):
    """The yes to stairs down ahead_m ahead, odometry on, the tracks down."""
    c = core(*stairs_down(ahead_m))
    c.on_odometry(NOW, 0.0)
    c.on_command(Command.YES, 0.9)
    c.on_odometry(NOW + 0.1, 0.0)
    assert fed(c, stairs_down(ahead_m), NOW + 0.1).mode == Mode.TRACKS
    return c


def blind_for(c, start, seconds, speed=0.0, turn=0.0, motion=0.0):
    """Ticks of 0.1 s with the 3D camera blind and odometry at speed and turn."""
    d = None
    for i in range(1, round(seconds * 10) + 1):
        t = start + i / 10
        c.on_odometry(t, speed, turn)
        d = fed(c, BLIND, t, motion=motion)
    return d


def test_the_yes_holds_level_on_the_tracks_short_of_the_flight_with_the_3d_camera_blind():
    """Gazebo, campus5 flight B, 9 Dec: after the yes SAHARA's tracks came down 1 m before the top
    edge; leaning back 46 degrees on them its 3D camera looks 0.2 rad up and sees no ground, and
    1.5 s on the yes lapsed and MANA asked again, the chair level at the top for good. Short of
    where the flight began, the camera blind, the yes holds; level ground seen there ends it."""
    c = yes_on_tracks_blind()
    for i in range(1, 31):  # 3 s, twice down_forget_s, nothing seen of the ground, standing
        c.on_odometry(NOW + 0.1 + i / 10, 0.0)
        d = fed(c, BLIND, NOW + 0.1 + i / 10)
        assert d.reason != ASK_DOWN and d.mode == Mode.TRACKS and c.down_ok, i
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for i in range(1, 31):
        c.on_odometry(NOW + 3.1 + i / 10, 0.0)
        fed(c, flat, NOW + 3.1 + i / 10)
    assert not c.down_ok  # the camera reads level ground where the stairs were: gone


def test_with_the_3d_camera_blind_the_yes_still_lapses_past_the_flight():
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, 5.0, speed=0.3)  # 1.5 m on, the front far past where they began
    assert not c.down_ok


def test_with_the_3d_camera_blind_odometry_measures_the_way_to_the_flight():
    """By odometry: standing while the tracks come down is no way gone."""
    c = yes_on_tracks_blind()
    c.travelled_m += 5.0  # the speeds allowed would have it far past
    blind_for(c, NOW + 0.1, 3.0)  # it stands
    assert c.down_ok


def test_with_the_3d_camera_blind_and_no_odometry_the_yes_is_not_kept():
    """Without odometry neither the way gone nor a turn is known (review of #417)."""
    c = core(*stairs_down(1.0))
    c.on_command(Command.YES, 0.9)
    fed(c, stairs_down(1.0), NOW + 0.1)
    for i in range(1, 31):
        fed(c, BLIND, NOW + 0.1 + i / 10)
    assert not c.down_ok


def test_with_the_3d_camera_blind_a_turn_after_the_yes_ends_it():
    """Review of #417: after the yes, a turn of 90 degrees at the top and 1 m along the edge, the
    camera blind, kept the yes and D20 could not stop the chair. A turn of depth_strip_rad or more
    since the yes and the flight is no longer ahead."""
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, 1.0, turn=0.5)  # 0.5 rad on the spot
    assert not c._short_of_the_flight()
    blind_for(c, NOW + 1.1, 1.0)  # and past down_forget_s since the flight was seen
    assert not c.down_ok
    assert blind_for(c, NOW + 2.1, 1.0, speed=0.3).stop  # along the edge, blind: D20 stops it


def test_with_the_3d_camera_blind_back_and_forth_counts_as_path():
    """Back 1.5 m and forward 1.5 m is 3 m gone, not none (review of #417)."""
    c = yes_on_tracks_blind()
    d = blind_for(c, NOW + 0.1, 5.0, speed=-0.3)
    d = blind_for(c, NOW + 5.1, 5.0, speed=0.3)
    assert not c.down_ok
    assert d.stop


def test_with_the_3d_camera_blind_an_odometry_gap_ends_it():
    """A gap in odometry, the way gone in it not known (review of #417)."""
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, 0.5)
    c.on_odometry(NOW + 0.6 + 2.0, 0.0)  # 2 s with no odometry
    blind_for(c, NOW + 2.6, 2.0)
    assert not c.down_ok


def test_with_the_3d_camera_blind_the_yes_is_not_kept_for_good():
    """Standing blind, the yes lapses down_hold_s after it was given (review of #417)."""
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, LIM.down_hold_s - 1.0)
    assert c.down_ok
    blind_for(c, NOW + LIM.down_hold_s - 0.9, 2.0)
    assert not c.down_ok


@pytest.mark.parametrize("pitch", [0.08, 0.12], ids=["1-in-12-ramp", "1-in-8-kerb-ramp"])
def test_with_the_3d_camera_blind_on_a_ramp_the_short_of_the_flight_hold_ends(pitch):
    """With #418 a ramp's pitch alone no longer keeps the yes; this hold must not stand in for it:
    it ends past the flight and after down_hold_s, pitched or not (review of #417)."""
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, LIM.down_hold_s + 1.0, motion=pitch)
    assert not c._short_of_the_flight()
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, 5.0, speed=0.3, motion=pitch)
    assert not c._short_of_the_flight()


RAMP_ONLY = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))


@pytest.mark.parametrize("pitch", [0.08, 0.12], ids=["1-in-12-ramp", "1-in-8-kerb-ramp"])
@pytest.mark.parametrize(
    "last, reason",
    [
        ((ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 0.3, step=0.17)), None),
        ((ground(CAM, Ground.STAIRS_DOWN), ground(DEPTH, Ground.DROP, 0.3, step=0.7)), "Drop"),
    ],
    ids=["one-sensors-stairs-down", "a-drop-the-camera-calls-stairs"],
)
def test_a_yes_lapses_on_a_ramp_away_from_its_flight(pitch, last, reason):
    """Review of #354: pitched nose down on a ramp is not being on the flight. The yes was given
    at a flight 1 m ahead; then 5 s down a ramp with only level ground in sight. Stairs down one
    sensor sees there are asked about again, and a deep drop is a drop (main: neither stopped)."""
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).mode == Mode.TRACKS
    for i in range(1, 51):
        d = fed(c, RAMP_ONLY, NOW + 0.1 + i / 10, motion=pitch)
        assert not d.stop, d.reason
    assert not c.down_ok
    d = fed(c, last, NOW + 5.2, motion=pitch)
    assert d.stop, d.reason
    assert d.reason.startswith(reason or "Stairs down ahead"), d.reason


def test_a_yes_used_on_one_flight_lapses_on_the_sloped_path_after_it():
    """Review of #354, case C: down a flight (pitched 0.35 rad), then a sloped path that is never
    level for level_hold_s, then a second flight that one sensor sees: asked again."""
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    for i in range(1, 31):
        assert not fed(c, stairs_down(0.5), NOW + i / 10, motion=0.35).stop
    assert c.down_went
    for i in range(31, 81):
        assert not fed(c, RAMP_ONLY, NOW + i / 10, motion=0.08).stop
    assert not c.down_ok and not c.down_went
    last = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 0.3, step=0.17))
    d = fed(c, last, NOW + 8.1, motion=0.08)
    assert (d.stop, d.reason[:17]) == (True, "Stairs down ahead")


def test_tipping_over_onto_the_flight_keeps_the_yes_while_its_stairs_were_just_seen():
    """The top edge: pitched less than a flight while tipping over, the stairs seen a moment ago.
    The yes holds there as before; only a pitch with no flight in sight lets it lapse."""
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(0.2), NOW + 0.1, motion=0.1).mode == Mode.TRACKS
    assert c._descending()
    for i in range(2, 12):  # 1 s with nothing of the flight in sight, pitched 0.1 rad
        assert not fed(c, RAMP_ONLY, NOW + i / 10, motion=0.1).stop
    assert c.down_ok and c._descending()


@pytest.mark.parametrize("pitch", [0.10, 0.15, 0.19])
def test_a_slow_tip_over_the_top_edge_keeps_the_yes_within_a_flight_s_run_of_it(pitch):
    """Review of #418: on tracks at a crawl (0.15 m/s) the chair tips for 3 s, longer than
    down_forget_s, with the flight out of view under the camera. Within FLIGHT_RUN_M of the
    yes by odometry the yes holds, and the flight coming into view again is gone down."""
    c = core(*stairs_down())
    c.on_odometry(NOW, 0.15)
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(0.2), NOW + 0.1, motion=0.05).mode == Mode.TRACKS
    for i in range(2, 32):
        c.on_odometry(NOW + i / 10, 0.15)
        assert not fed(c, RAMP_ONLY, NOW + i / 10, motion=pitch).stop
    assert c.down_ok
    c.on_odometry(NOW + 3.2, 0.15)
    d = fed(c, stairs_down(0.2), NOW + 3.2, motion=pitch)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")


def test_with_odometry_a_yes_still_lapses_on_a_ramp_a_flight_s_run_from_it():
    """The distance holds a tip, not a ramp: 5 s at 0.3 m/s down a 1:12 ramp is 1.5 m on from
    the yes, and stairs down one sensor sees there are asked about again."""
    c = core(*stairs_down())
    c.on_odometry(NOW, 0.3)
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).mode == Mode.TRACKS
    for i in range(1, 51):
        c.on_odometry(NOW + 0.1 + i / 10, 0.3)
        assert not fed(c, RAMP_ONLY, NOW + 0.1 + i / 10, motion=0.08).stop
    assert not c.down_ok
    c.on_odometry(NOW + 5.2, 0.3)
    last = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 0.3, step=0.17))
    d = fed(c, last, NOW + 5.2, motion=0.08)
    assert (d.stop, d.reason[:17]) == (True, "Stairs down ahead")


@pytest.mark.parametrize("pitch", [0.08, 0.12], ids=["1-in-12-ramp", "1-in-8-kerb-ramp"])
def test_with_the_3d_camera_blind_on_a_ramp_the_yes_ends_past_the_flight(pitch):
    """#417 and #418 together (review of #417): the 3D camera blind on the tracks, on a ramp, the
    yes is kept neither by the hold short of the flight nor by the pitch once the chair is past
    both the flight and FLIGHT_RUN_M from the yes."""
    c = yes_on_tracks_blind()
    blind_for(c, NOW + 0.1, 8.0, speed=0.3, motion=pitch)  # 2.4 m on
    assert not c.down_ok


def test_after_the_yes_the_floor_at_the_foot_of_the_stairs_is_not_a_drop():
    # past the top edge the 3D camera sees one step down, to the floor at the stairs' foot, and
    # reads it as a drop: 0.52 m in Gazebo for three steps (#52)
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).mode == Mode.TRACKS
    at_the_edge = (
        GroundReport(NOW + 0.2, 0.9, CAM, Ground.STAIRS_DOWN),
        GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.DROP, 0.0, step_height_m=0.52),
    )
    for r in at_the_edge:
        c.on_ground(r)
    d = c.tick(NOW + 0.2)
    assert (d.stop, d.mode, d.reason) == (False, Mode.TRACKS, "Going down the stairs on tracks")


@pytest.mark.parametrize("height", [0.17, 0.25, 0.52, 0.69])
def test_after_the_yes_a_drop_just_after_the_stairs_were_seen_down_is_them(height):
    """Past the top edge the 3D camera reads the hidden risers as one drop: 0.69 m for four on the
    campus's 12-riser flight (Gazebo). Pitched nose down on them, where a sensor saw riser-high
    stairs down just before, it is them (level, it stops: the classifier cannot vouch for it)."""
    c = yes_at(0.0)
    reports = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT))  # the camera's own gone
    d = fed(c, (*reports, drop(NOW + 0.2, 0.0, height)), NOW + 0.2, motion=0.3)
    assert (d.stop, d.mode, d.reason) == (False, Mode.TRACKS, "Going down the stairs on tracks")


@pytest.mark.parametrize("height", [0.5, 0.8])
def test_after_the_yes_a_deep_drop_while_level_stops(height):
    """The same drop with the chair level, approaching the flight's start: a pit, it stops."""
    c = yes_at(0.0)
    reports = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT))
    d = fed(c, (*reports, drop(NOW + 0.2, 0.0, height)), NOW + 0.2, motion=0.0)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


@pytest.mark.parametrize("height", [0.5, 0.65, 0.8])
def test_after_the_yes_the_classifiers_stairs_never_vouch_for_a_drop(height):
    """A real 0.5 to 0.8 m drop, with only the classifier's stairs and the 3D camera's drop once
    the stairs down were last seen too long ago: it stops (review of #262)."""
    c = said_yes_to_stairs_down()
    for k in range(30):  # 3 s, past down_forget_s, the classifier seeing stairs all along
        at = NOW + 0.2 + k / 10
        drop = GroundReport(at, 0.9, DEPTH, Ground.DROP, 0.0, height)
        d = fed(c, (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), drop), at)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_after_the_yes_a_drop_past_where_the_stairs_began_does_not_vouch():
    """The memory of the stairs down is bounded by where they began (second review of #262): the
    chair rolls on 0.4 m past the start within down_forget_s, and a drop there is a drop."""
    c = yes_at(0.0, SIM)
    at = slides_moved(c, 0.0)
    flat = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for k in range(1, 12):  # 1.1 s at 0.36 m/s
        fed(c, flat, at + k / 10, motion=0.3)
    # a drop at the 3D camera's own 0 m is this far past where they began
    assert c.travelled_m + SIM.depth_camera_m - c.down_start_m > LIM.down_near_m
    reports = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), drop(at + 1.2, 0.0, 0.6))
    assert fed(c, reports, at + 1.2, motion=0.3).stop


def test_on_the_flight_after_a_yes_one_sensors_stairs_down_do_not_stop_the_chair():
    """Two-thirds of the way down, the camera sees the level floor at the foot of the flight; the
    3D camera's stairs down alone are the flight the chair is on (Gazebo). Level, they stop it."""
    c = said_yes_to_stairs_down()
    on_flight = (ground(CLS, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    d = fed(c, on_flight, NOW + 0.2, motion=0.45)  # pitched nose down on the stairs
    assert (d.stop, d.mode) == (False, Mode.TRACKS)
    c = said_yes_to_stairs_down()
    c.on_ground(GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.DROP, 0.0, step_height_m=1.0))
    c.on_motion(MotionReport(NOW + 0.2, 0.9, pitch_rad=0.45))
    assert c.tick(NOW + 0.2).stop  # a deep drop still stops, on the flight too


def test_going_down_after_a_yes_the_lidars_obstacle_is_the_steps_below():
    """Pitched nose down on the flight, the lidar's plane meets the steps below: it stopped the
    chair on the campus's flight (Gazebo). The 3D camera's obstacle still stops it."""
    c = said_yes_to_stairs_down()
    c.mount = Mount(lidar_height_m=0.3)  # at 0.5 rad, its plane meets the ground 0.55 m ahead
    reports = (ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    c.on_obstacle(ObstacleReport(NOW + 0.2, 0.9, Source.LIDAR, 0.9))
    assert not fed(c, reports, NOW + 0.2, motion=0.5).stop
    c.on_obstacle(ObstacleReport(NOW + 0.3, 0.9, Source.DEPTH_CAMERA, 0.6, "person"))
    assert fed(c, reports, NOW + 0.3, motion=0.5).stop


def test_at_the_top_edge_after_a_yes_a_drop_just_after_the_stairs_is_them():
    """Standing at the top edge the camera looks over it and sees level floor far below; the 3D
    camera reads the hidden risers as one drop. Just after the stairs were seen down, that drop is
    them; long after, it is a drop again."""
    c = said_yes_to_stairs_down()
    edge = (ground(CLS, Ground.FLAT), GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.DROP, 0.0, 0.69))
    assert not fed(c, edge, NOW + 0.2).stop
    late = NOW + 0.2 + LIM.down_forget_s + 0.5
    edge = (ground(CLS, Ground.FLAT), GroundReport(late, 0.9, DEPTH, Ground.DROP, 0.0, 0.69))
    assert fed(c, edge, late).stop


def test_after_a_yes_the_classifiers_stairs_keep_the_yes_but_not_the_drop():
    """At the top edge the 3D camera read the hidden risers as a 0.35 m drop for seconds. The
    classifier still seeing the stairs keeps the yes, so it is not asked again, but a drop it
    alone sees stops the chair (review of #262); the 3D camera's stairs down go on down."""
    c = said_yes_to_stairs_down()
    for k in range(40):  # 4 s, longer than down_forget_s
        at = NOW + 0.2 + k / 10
        edge = (ground(CLS, Ground.STAIRS_UP), GroundReport(at, 0.9, DEPTH, Ground.DROP, 0.0, 0.35))
        d = fed(c, edge, at)
    assert c.down_ok and (d.stop, d.reason) == (True, "Drop ahead, stopping")
    steps = (ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    for k in range(10):  # the drop's stop holds hold_s
        d = fed(c, steps, NOW + 4.2 + k / 10)
    assert (d.stop, d.mode) == (False, Mode.TRACKS)


def test_level_at_the_top_edge_after_a_yes_the_3d_cameras_stairs_down_with_the_classifier_go_on():
    """The 3D camera over the top of the campus's flight reads its steps as stairs down (not a
    drop), the classifier sees the stairs: level, at 0 m, for seconds, the chair does not stop."""
    c = said_yes_to_stairs_down()
    steps = (ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    for k in range(60):
        d = fed(c, steps, NOW + 0.2 + k / 10)
    assert (d.stop, d.mode, d.reason) == (False, Mode.TRACKS, "Going down the stairs on tracks")


def test_without_a_yes_the_classifiers_stairs_do_not_turn_a_drop_into_stairs():
    c = core(ground(CLS, Ground.STAIRS_UP), GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 0.0, 0.69))
    assert c.decision.stop and c.decision.reason == "Drop ahead, stopping"


@pytest.mark.parametrize("height", [1.0, math.nan], ids=["deep", "unknown"])
def test_after_the_yes_a_deep_drop_or_one_of_unknown_depth_still_stops(height):
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    fed(c, stairs_down(), NOW + 0.1)
    c.on_ground(GroundReport(NOW + 0.2, 0.9, CAM, Ground.STAIRS_DOWN))
    c.on_ground(GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.DROP, 0.0, step_height_m=height))
    d = c.tick(NOW + 0.2)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def said_yes_to_stairs_down():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).mode == Mode.TRACKS
    return c


@pytest.mark.parametrize("other", [Ground.CURB, Ground.FLAT])
def test_after_the_yes_a_ledge_seen_with_a_curb_or_flat_ground_is_still_a_drop(other):
    # A (#173 review): a 0.5 m ledge is not those stairs; the camera's curb must not confirm it
    c = said_yes_to_stairs_down()
    ledge = (
        GroundReport(NOW + 0.2, 0.9, CAM, other, 0.3),
        GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.DROP, 0.3, step_height_m=0.5),
    )
    d = fed(c, ledge, NOW + 0.2)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_a_ledge_held_long_after_the_yes_does_not_keep_the_yes():
    # B (#173 review): stopped at the ledge (A), then held there at 0.55 m for 20 s. Only the
    # sensors' own stairs down keep a yes alive, so it lapses and the chair stays stopped
    c = said_yes_to_stairs_down()
    at = (
        GroundReport(NOW, 0.9, CAM, Ground.CURB, 0.3),
        GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 0.3, step_height_m=0.5),
    )
    assert fed(c, at, NOW + 0.2).stop
    held = (
        GroundReport(NOW, 0.9, CAM, Ground.CURB, 0.55),
        GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 0.55, step_height_m=0.5),
    )
    ds = [fed(c, held, NOW + 0.3 + i / 10) for i in range(200)]
    assert not c.down_ok
    assert all(d.stop and d.reason == "Drop ahead, stopping" for d in ds)


def test_after_the_yes_a_shallow_drop_further_on_stays_a_drop():
    c = said_yes_to_stairs_down()
    far = (
        GroundReport(NOW + 0.2, 0.9, CAM, Ground.STAIRS_DOWN),
        GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.DROP, 3.0, step_height_m=0.5),
    )
    for r in far:
        c.on_ground(r)
    c.tick(NOW + 0.2)
    assert [r.ground for r in c._grounds() if r.source == DEPTH] == [Ground.DROP]


def test_without_a_yes_a_shallow_drop_still_stops():
    d = core(ground(CAM, Ground.FLAT), GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 0.3, 0.52))
    assert (d.decision.stop, d.decision.reason) == (True, "Drop ahead, stopping")


def test_stairs_up_still_change_to_tracks_without_asking():
    assert core(*stairs()).decision.reason == "Stairs ahead, changing to tracks"


def test_mixed_step_labels_with_stairs_down_still_ask():
    # the camera names the ground but measures no distance
    d = core(ground(CAM, Ground.STAIRS_DOWN), ground(DEPTH, Ground.CURB, 1.0)).decision
    assert (d.stop, d.reason) == (True, ASK_DOWN)


def test_a_no_after_the_yes_takes_it_back():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).mode == Mode.TRACKS
    c.on_command(Command.NO, 0.9)
    assert fed(c, stairs_down(), NOW + 0.2).reason == ASK_DOWN


def test_a_yes_lapses_once_the_stairs_are_out_of_sight_even_without_level_ground():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for i in range(1, 20):  # no motion reports, so level ground is never confirmed
        t = NOW + i / 10
        for r in flat:
            c.on_ground(GroundReport(t, r.trust, r.source, r.ground, r.distance_m))
        c.tick(t)
    assert fed(c, stairs_down(), NOW + 2.0).reason == ASK_DOWN


def test_a_yes_is_kept_when_the_stairs_drop_out_of_sight_for_a_moment():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).mode == Mode.TRACKS
    fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + 0.2)  # one lost frame
    assert fed(c, stairs_down(), NOW + 0.3).reason == "Going down the stairs on tracks"


def test_a_yes_heard_before_the_first_tick_does_not_approve_the_stairs():
    c = DecisionCore()
    c.on_command(Command.YES, 0.9)  # nothing has been asked: the core has not decided yet
    assert fed(c, stairs_down(), NOW).reason == ASK_DOWN


def test_the_question_holds_through_one_lost_report_and_a_yes_then_still_counts():
    c = core(*stairs_down())
    one_sensor = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 1.0))
    assert fed(c, one_sensor, NOW + 0.1).reason == ASK_DOWN  # was "Possible step ahead"
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 0.2).reason == "Going down the stairs on tracks"


def test_the_question_holds_while_the_stairs_read_just_past_the_step_distance():
    c = core(*stairs_down(LIM.step_m - 0.1))
    assert c.decision.reason == ASK_DOWN
    just_past = stairs_down(LIM.step_m + 0.05)  # within release_m of step_m
    assert all(d.reason == ASK_DOWN for d in ticks(c, just_past, 0.1, 2.0))
    c.on_command(Command.YES, 0.9)
    assert fed(c, just_past, NOW + 2.1).reason == "Going down the stairs on tracks"


def test_a_yes_just_after_the_question_still_answers_it():
    # one reading can end the question a moment before the user's yes is heard
    c = core(*stairs_down())
    one_sensor = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 1.0))
    for t in (0.1, 0.6, 1.1):  # longer than hold_s, so the question has ended
        fed(c, one_sensor, NOW + t)
    assert c.decision.reason != ASK_DOWN
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(), NOW + 1.2).reason == "Going down the stairs on tracks"


def test_a_yes_long_after_the_question_does_not_answer_it():
    c = core(*stairs_down())
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for t in (0.5, 1.0, 1.5, 2.0, 2.5):
        fed(c, flat, NOW + t)
    c.on_command(Command.YES, 0.9)  # more than answer_s after it was last asked
    assert fed(c, stairs_down(), NOW + 2.6).reason == ASK_DOWN


def test_stop_then_go_asks_again():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    c.on_command(Command.STOP, 0.9)
    c.on_command(Command.GO, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).reason == ASK_DOWN


@pytest.mark.parametrize(
    "command", [Command.SPEED_UP, Command.SLOW_DOWN, Command.WHEELS, Command.MANUAL]
)
def test_a_driving_command_at_the_question_does_not_drive_on(command):
    c = core(*stairs_down())
    c.on_command(command, 0.9)
    d = fed(c, stairs_down(), NOW + 0.1)
    assert (d.stop, d.reason) == (True, ASK_DOWN)


@pytest.mark.parametrize(
    ("before", "after"),
    [([Command.MANUAL], []), ([], [Command.SPEED_UP]), ([], [Command.WHEELS])],
    ids=["manual then yes", "yes then speed up", "yes then wheels"],
)
def test_after_a_yes_the_stairs_are_gone_down_on_tracks_whatever_the_mode(before, after):
    c = core()
    for command in before:
        c.on_command(command, 0.9)
    assert fed(c, stairs_down(), NOW + 0.1).reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    for command in after:
        c.on_command(command, 0.9)
    d = fed(c, stairs_down(), NOW + 0.2)
    assert (d.mode, d.stop, d.speed_limit) == (Mode.TRACKS, False, LIM.slow)
    assert d.reason == "Going down the stairs on tracks"


def test_an_unsure_no_still_takes_the_yes_back():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    c.on_command(Command.NO, 0.2)
    assert fed(c, stairs_down(), NOW + 0.1).reason == ASK_DOWN


def test_stairs_down_seen_by_one_sensor_stop_at_the_edge_like_a_drop():
    # StairNet has no stairs down, so often only the 3D camera sees them: a fall needs no second
    # opinion, so they stop at the edge instead of rolling on slowly
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 0.4)).decision
    assert (d.stop, d.reason) == (True, "Stairs down ahead, stopping")  # what the user can see
    d = core(ground(CAM, Ground.DROP, 0.4), ground(DEPTH, Ground.STAIRS_DOWN, 0.4)).decision
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")  # a drop seen: told as one


@pytest.mark.parametrize("distance", [0.4, 0.0])
def test_after_a_yes_confirmed_stairs_down_are_gone_down_also_at_the_edge(distance):
    # the edge stop for stairs down is for one sensor; a confirmed yes must still go down
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    d = fed(c, stairs_down(distance), NOW + 0.1)
    assert (d.mode, d.stop, d.speed_limit) == (Mode.TRACKS, False, LIM.slow)
    assert d.reason == "Going down the stairs on tracks"


def test_confirmed_stairs_down_first_seen_at_the_edge_stop_and_ask():
    # not "Drop ahead": that would leave no question to say yes to
    d = core(*stairs_down(0.4)).decision
    assert (d.stop, d.reason, d.priority) == (True, ASK_DOWN, Priority.URGENT)


def test_a_drop_at_the_edge_stops_even_after_a_yes_to_stairs_down():
    c = core(*stairs_down())
    c.on_command(Command.YES, 0.9)
    d = fed(c, (*stairs_down(1.0), ground(DEPTH, Ground.DROP, 0.4)), NOW + 0.1)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def flight_ahead(c, left):
    """The 3D camera's stairs down where they began when the yes was given, `left` further on,
    from the 3D camera, with a flight's 0.17 m riser."""
    d = max(0.0, c.down_flight_m - c.travelled_m - SIM.depth_camera_m) + left
    return GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, d, step_height_m=0.17)


@pytest.mark.parametrize(
    ("left", "pitch"), [(0.4, 0.0), (0.4, 0.04), (0.4, 0.3), (0.6, 0.0), (0.6, 0.04), (0.0, 0.3)]
)
def test_after_a_yes_stairs_down_seen_by_one_sensor_near_the_edge_go_on_down(left, pitch):
    """Near the top edge after the yes the camera looks over it, and the 3D camera's stairs down
    stand alone, level or just tipping over. They are the flight the yes was for: in Gazebo
    "Stairs down ahead, stopping" held the chair for 0.4 to 1 s there, and a latched stop would
    hold it for good. `left`: how far further on they are than where it was asked."""
    c = yes_at(1.0, SIM)
    for k in range(1, 6):  # 0.5 s of it, past hold_s
        reports = (ground(CAM, Ground.FLAT), flight_ahead(c, left))
        d = fed(c, reports, NOW + 0.1 + k / 10, motion=pitch)
        assert (d.stop, d.mode) == (False, Mode.TRACKS)


@pytest.mark.parametrize("pitch", [0.0, 0.04])
def test_after_a_yes_one_level_sensors_stairs_down_at_the_edge_still_stop(pitch):
    """Review of #318: level at the edge itself, one sensor's stairs down do not let the chair on;
    a second sensor's stairs down there, or the chair pitched on the flight, do."""
    c = yes_at(1.0, SIM)
    at = slides_moved(c, 1.0)
    for k in range(1, 30):
        d = fed(c, (ground(CAM, Ground.FLAT), flight_ahead(c, 0.0)), at + k / 10, pitch)
        if d.stop:
            break
    assert (d.stop, d.reason) == (True, "Stairs down ahead, stopping")
    assert c.ground[DEPTH].distance_m <= SIM.travel_m(0.3)  # within the chair's stop of the edge
    both = (ground(CAM, Ground.STAIRS_DOWN), flight_ahead(c, 0.0))
    for j in range(1, 8):  # past hold_s
        d = fed(c, both, at + (k + j) / 10, pitch)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")


def test_a_pit_beside_the_flight_read_as_stairs_down_stops_even_while_the_yes_is_kept():
    """Gazebo drop run: yes at the flight top, then 2.5 m sideways to a 0.65 m pit that the
    sensors read as stairs down. The flight in sight kept the yes alive, but the pit is not
    where the yes was given: it stops, whether one sensor or two read it (a drop, relabelled
    or not, would too). The flight in sight is the camera's stairs down, which have no distance:
    the 3D camera's, kept 1.0 m ahead for 2.5 m, are no longer where the yes was given."""
    for both in (False, True):
        c = yes_at(1.0, SIM)
        flight = (ground(CAM, Ground.STAIRS_DOWN), ground(DEPTH, Ground.FLAT))
        k, t0 = 0, c.travelled_m
        while c.travelled_m - t0 < 2.5 and k < 100:  # on, level, 2.5 m from the yes
            k += 1
            fed(c, flight, NOW + 0.2 + k / 10)
        assert c.travelled_m > 2.0
        at = NOW + 0.3 + k / 10
        pit = GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.3, step_height_m=0.65)
        cam = ground(CAM, Ground.STAIRS_DOWN if both else Ground.FLAT)
        d = fed(c, (cam, pit), at)
        assert d.stop, both


@pytest.mark.parametrize("gone", [0.3, 0.6, 0.9])
@pytest.mark.parametrize("height", [0.17, 0.5, 0.65, 0.75])
def test_after_a_yes_a_pit_near_the_flight_one_sensor_reads_as_stairs_down_stops_at_once(
    height, gone
):
    """Review of #318: after the yes, on along the flight (the camera flat, the 3D camera's
    stairs down 1.0 m ahead, risers of 0.17 m), then the 3D camera alone reads a 0.5 to 0.75 m
    pit near where the yes was given as stairs down, 0.3 m ahead and nearing. Its step is no
    flight's riser: it stops on the first tick and holds. With a riser's 0.17 m, as the 3D
    camera's blind-zone reading gives a ledge, it is too near for one level sensor: it stops."""
    c = yes_at(1.0, SIM)
    flight = GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.0, step_height_m=0.17)
    k, t0 = 0, c.travelled_m
    while c.travelled_m - t0 < gone and k < 100:
        k += 1
        fed(c, (ground(CAM, Ground.FLAT), flight), NOW + 0.1 + k / 10)
    assert c.travelled_m - t0 >= gone
    t1 = c.travelled_m
    for j in range(1, 16):  # 1.5 s
        at = NOW + 0.1 + (k + j) / 10
        near = max(0.0, 0.3 - (c.travelled_m - t1))
        pit = GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, near, step_height_m=height)
        d = fed(c, (ground(CAM, Ground.FLAT), pit), at)
        assert (d.stop, d.reason) == (True, "Stairs down ahead, stopping"), j


def test_after_a_yes_a_lidar_return_while_level_still_stops():
    """The lidar is only taken for the steps pitched nose down on the flight."""
    c = yes_at(1.0, SIM)
    c.on_obstacle(ObstacleReport(NOW + 0.2, 0.9, LIDAR, 1.2))  # 0.5 m from the front
    reports = (ground(CAM, Ground.FLAT), flight_ahead(c, 0.0))
    d = fed(c, reports, NOW + 0.2)
    assert (d.stop, d.reason) == (True, "Obstacle ahead, stopping")


def test_without_a_yes_stairs_down_seen_by_one_sensor_at_the_edge_still_stop():
    d = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_DOWN, 0.4)).decision
    assert (d.stop, d.reason) == (True, "Stairs down ahead, stopping")


@pytest.mark.parametrize("height", [0.9, 1.5])
def test_after_a_yes_stairs_down_deeper_than_a_flights_risers_still_stop(height):
    c = yes_at(0.0, SIM)
    deep = GroundReport(NOW + 0.2, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.2, step_height_m=height)
    d = fed(c, (ground(CAM, Ground.FLAT), deep), NOW + 0.2)
    assert (d.stop, d.reason) == (True, "Stairs down ahead, stopping")


def test_after_a_yes_a_real_drop_beside_the_stairs_down_still_stops_level_or_pitched():
    for pitch in (0.0, 0.3):
        c = yes_at(0.0, SIM)
        reports = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.2))
        d = fed(c, reports, NOW + 0.2, motion=pitch)
        assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


@pytest.mark.parametrize("pitch", [0.3, 0.6])
def test_pitched_over_the_edge_a_lidar_return_well_nearer_than_the_steps_still_stops(pitch):
    c = yes_at(0.0, SIM)
    c.on_obstacle(ObstacleReport(NOW + 0.2, 0.9, LIDAR, SIM.lidar_height_m / math.sin(pitch) - 0.8))
    reports = (ground(CLS, Ground.STAIRS_DOWN), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    d = fed(c, reports, NOW + 0.2, motion=pitch)
    assert (d.stop, d.reason) == (True, "Obstacle ahead, stopping")


# ---- a step that only one sensor sees (#103): stop at the edge, as in the dark


@pytest.mark.parametrize("kind", [Ground.STAIRS_UP, Ground.CURB])
def test_a_step_one_sensor_measures_at_the_edge_stops_the_chair(kind):
    # the camera cannot be trusted in the dark, so only the 3D camera sees the step
    d = core(ground(CAM, Ground.FLAT, trust=0.2), ground(DEPTH, kind, 0.4)).decision
    assert (d.stop, d.reason, d.priority) == (True, STEP_STOP, Priority.URGENT)
    assert d.mode == Mode.WHEELS  # one sensor is still not enough to change mode


def test_a_lone_step_further_than_the_edge_only_slows_down():
    d = core(ground(CAM, Ground.FLAT, trust=0.2), ground(DEPTH, Ground.STAIRS_UP, 1.0)).decision
    assert (d.stop, d.reason) == (False, "Possible step ahead, slowing down")


def test_a_lone_step_without_a_distance_only_slows_down():
    # the picture of stairs: the camera alone, and it measures no distance
    d = core(ground(CAM, Ground.STAIRS_UP), ground(DEPTH, Ground.FLAT)).decision
    assert (d.stop, d.reason) == (False, "Possible step ahead, slowing down")


def test_a_confirmed_step_at_the_edge_still_changes_to_tracks():
    d = core(*stairs(0.4)).decision
    assert (d.mode, d.stop) == (Mode.TRACKS, False)


def test_already_on_tracks_a_lone_step_does_not_stop():
    c = core(*stairs(1.5))
    assert c.decision.mode == Mode.TRACKS
    c.on_ground(GroundReport(NOW + 0.1, 0.2, CAM, Ground.STAIRS_UP))  # the camera goes dark
    c.on_ground(GroundReport(NOW + 0.1, 0.9, DEPTH, Ground.STAIRS_UP, 0.4))
    c.on_motion(MotionReport(NOW + 0.1, 0.9))
    assert not c.tick(NOW + 0.1).stop


def test_the_user_can_cross_a_lone_step_on_tracks_in_manual_mode():
    c = core(ground(CAM, Ground.FLAT, trust=0.2), ground(DEPTH, Ground.STAIRS_UP, 0.4))
    assert c.decision.stop
    c.on_command(Command.TRACKS, 0.9)  # touch or button: manual mode, on tracks
    c.on_ground(GroundReport(NOW + 0.1, 0.9, DEPTH, Ground.STAIRS_UP, 0.4))
    c.on_motion(MotionReport(NOW + 0.1, 0.9))
    d = c.tick(NOW + 0.1)
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Manual mode")


def test_manual_mode_on_wheels_still_stops_at_a_lone_step():
    c = DecisionCore()
    c.on_command(Command.SPEED_UP, 0.9)  # manual mode, on wheels
    c.on_ground(ground(DEPTH, Ground.CURB, 0.3))
    c.on_motion(level())
    assert c.tick(NOW).reason == STEP_STOP


# ---- start-up: slow until each of the host's ground sensors has reported once (#151)


def started(*reports, sensors=2):
    c = DecisionCore(mount=Mount(ground_sensors=sensors))
    for r in reports:
        c.on_ground(r)
    c.on_motion(level())
    c.tick(NOW)
    return c


def test_the_first_sensor_up_alone_does_not_set_full_speed():
    # the 3D camera's level ground came first; the camera has not reported yet
    d = started(ground(DEPTH, Ground.FLAT)).decision
    assert (d.speed_limit, d.mode) == (LIM.slow, Mode.WHEELS)
    # it says which sensors are up, so a helper knows what to check (Waqas, #152)
    assert d.reason == f"{WAITING} (1 of 2 up: the 3D camera), slowing down"


def test_once_both_have_reported_it_drives_on_at_full_speed():
    d = started(ground(DEPTH, Ground.FLAT), ground(CAM, Ground.FLAT)).decision
    assert (d.speed_limit, d.reason) == (1.0, "Level ground")


def test_a_sensor_that_has_reported_counts_even_when_its_report_is_old_or_untrusted():
    # as in the dark corridor: the camera reports but cannot be trusted; it is up
    reports = (ground(DEPTH, Ground.FLAT), ground(CAM, Ground.FLAT, trust=0.1))
    assert started(*reports).decision.speed_limit == 1.0


def test_the_classifier_and_the_detector_are_the_camera_not_a_second_sensor():
    reports = (ground(Source.CLASSIFIER, Ground.FLAT), ground(Source.DETECTOR, Ground.FLAT))
    reason = started(*reports).decision.reason
    assert reason == f"{WAITING} (1 of 2 up: the camera), slowing down"


def test_a_more_telling_reason_to_slow_down_comes_first():
    reports = (ground(CAM, Ground.STAIRS_UP),)  # a picture of stairs, the 3D camera not up yet
    assert started(*reports).decision.reason == "Possible step ahead, slowing down"


def test_a_host_with_one_ground_sensor_or_none_set_does_not_wait():
    assert started(ground(DEPTH, Ground.FLAT), sensors=1).decision.speed_limit == 1.0
    assert core(ground(DEPTH, Ground.FLAT)).decision.speed_limit == 1.0  # ground_sensors 0


# ---- the 3D camera, the one sensor that sees a drop: gone, the chair slows (readiness review)


def with_depth(*reports, automatic=True):
    c = DecisionCore(mount=Mount(ground_sensors=2, depth_required=True, top_mps=1.2))
    # it was up three seconds ago, and measured level ground 3 m on: the chair, which has not
    # moved since, may still go on slowly (D20)
    c.on_ground(replace(ground(DEPTH, Ground.FLAT, age=3.0), seen_to_m=3.0))
    if not automatic:
        c.on_command(Command.MANUAL, 1.0)
    for r in reports:
        c.on_ground(r)
    c.on_motion(level())
    c.tick(NOW)
    return c.decision


def test_with_the_3d_camera_gone_the_cameras_level_ground_does_not_give_full_speed():
    d = with_depth(ground(CAM, Ground.FLAT))
    assert (d.speed_limit, d.stop, d.reason) == (LIM.slow, False, NO_DEPTH)


def test_a_depth_hole_read_as_unknown_at_no_trust_slows_down_too():
    d = with_depth(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.UNKNOWN, trust=0.0))
    assert (d.speed_limit, d.reason) == (LIM.slow, NO_DEPTH)


def test_with_the_3d_camera_back_it_drives_on():
    d = with_depth(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    assert (d.speed_limit, d.reason) == (1.0, "Level ground")


def test_in_manual_mode_without_the_3d_camera_the_users_speed_is_capped():
    d = with_depth(ground(CAM, Ground.FLAT), automatic=False)
    assert (d.speed_limit, d.reason) == (LIM.slow, NO_DEPTH)


def test_in_manual_mode_before_the_3d_camera_has_ever_reported_the_users_speed_is_capped():
    # found by tools/verify_tree.py (#303): the camera's level ground alone, the 3D camera not yet
    # up, gave the user's full speed in manual mode; automatic mode waits at the slow speed
    # since D20 it stops: no ground measured yet by the one sensor that sees a drop
    c = DecisionCore(mount=Mount(ground_sensors=2, depth_required=True))
    c.on_command(Command.MANUAL, 1.0)
    c.on_ground(ground(CAM, Ground.FLAT))
    c.on_motion(level())
    d = c.tick(NOW)
    assert d.speed_limit == 0.0 and d.stop
    assert d.reason == "Waiting for the ground sensors (1 of 2 up: the camera), stopping"
    c.on_ground(ground(DEPTH, Ground.FLAT))  # both up: the user's speed again
    assert c.tick(NOW).reason == "Manual mode"


def test_a_host_without_a_3d_camera_set_is_not_slowed_for_it():
    c = DecisionCore()  # the scripted world and the phone: depth_required False
    c.on_ground(ground(DEPTH, Ground.FLAT, age=3.0))
    c.on_ground(ground(CAM, Ground.FLAT))
    c.on_motion(level())
    assert c.tick(NOW).speed_limit == 1.0


# ---- on foot, a drop with no distance stops (readiness review)


def test_on_foot_a_drop_or_stairs_down_with_no_distance_stops_on_the_chair_it_slows():
    for kind in (Ground.DROP, Ground.STAIRS_DOWN):
        walker = DecisionCore(mount=Mount(unknown_drop_stops=True))
        walker.on_ground(ground(CAM, kind))  # no distance: the phone's tilt was not known
        walker.on_motion(level())
        d = walker.tick(NOW)
        said = "Drop ahead, stopping" if kind == Ground.DROP else "Stairs down ahead, stopping"
        assert d.stop and d.reason == said, kind
        chair = core(ground(CAM, kind), ground(DEPTH, Ground.FLAT))
        assert not chair.decision.stop, kind  # its 3D camera measures it: no distance, a slow-down


def test_on_foot_stairs_down_that_two_sensors_confirm_still_ask_not_stop_as_a_drop():
    walker = DecisionCore(mount=Mount(unknown_drop_stops=True))
    walker.on_ground(ground(CAM, Ground.STAIRS_DOWN))
    walker.on_ground(ground(DEPTH, Ground.STAIRS_DOWN, 1.0))
    walker.on_motion(level())
    assert walker.tick(NOW).reason == ASK_DOWN


def test_on_wheels_an_obstacle_is_measured_from_the_lifted_tracks_tip_a_drop_from_the_wheels():
    """The simulated chair's tracks lift but stay 1.1 m ahead of its centre: an obstacle meets
    them first. A drop is met where the wheels touch the ground (readiness review, #240)."""
    mount = Mount(front_wheels_m=0.47, front_tracks_m=1.1, lidar_m=0.4, depth_camera_m=0.35)
    c = DecisionCore(mount=mount)
    c.on_ground(ground(CAM, Ground.FLAT))
    c.on_ground(ground(DEPTH, Ground.FLAT))
    c.on_obstacle(obstacle(1.5))  # 1.5 m from the lidar: 0.8 m from the tracks' tip
    c.on_motion(level())
    d = c.tick(NOW)
    assert d.mode == Mode.WHEELS and d.stop and d.reason == "Obstacle ahead, stopping"
    assert c.obstacles[LIDAR].distance_m == pytest.approx(0.8)
    c2 = DecisionCore(mount=mount)
    c2.on_ground(ground(CAM, Ground.FLAT))
    c2.on_ground(ground(DEPTH, Ground.DROP, 0.95))  # from the 3D camera: 0.83 m from the wheels
    c2.on_motion(level())
    assert not c2.tick(NOW).stop  # beyond edge_m (0.5) from the wheels: not yet a stop
    assert c2.ground[DEPTH].distance_m == pytest.approx(0.83)


# ---- the lidar's plane cuts a flight of stairs: its "obstacle" there is the step (review)


def test_at_a_flight_higher_than_the_lidar_its_obstacle_is_the_step_not_a_wall():
    # at the foot of the flight, as in Gazebo: the 3D camera's stairs up 0.45 m from the wheels;
    # the lidar's plane cuts the flight 1.3 m from it, where its risers look like a wall
    c = mounted(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_UP, 0.55), obstacle(1.3))
    assert c.decision.reason == STEP_STOP  # one sensor sees the step: a lone step, not a wall


def test_with_the_users_tracks_the_chair_climbs_past_the_lidars_view_of_the_flight():
    c = DecisionCore(mount=CHAIR)
    c.on_command(Command.MANUAL, 1.0)
    c.on_command(Command.TRACKS, 1.0)
    for r in (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_UP, 0.55), obstacle(1.3)):
        (c.on_obstacle if isinstance(r, ObstacleReport) else c.on_ground)(r)
    c.on_motion(level())
    d = c.tick(NOW)
    assert not d.stop and d.mode == Mode.TRACKS


def test_a_lidar_obstacle_nearer_than_the_step_still_stops_and_without_stairs_too():
    near = mounted(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.STAIRS_UP, 2.0), obstacle(1.4))
    assert near.decision.reason == "Obstacle ahead, stopping"  # 1.4 m: well before the stairs
    flat = mounted(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(1.4))
    assert flat.decision.reason == "Obstacle ahead, stopping"


@pytest.mark.parametrize("height", [0.0, 0.3])
def test_going_down_a_lidar_obstacle_nearer_than_its_plane_meets_the_ground_still_stops(height):
    """The lidar is taken for the steps only from where its plane meets the ground: 0.3 m up,
    pitched 0.5 rad, 0.55 m ahead. A person 0.2 m ahead is above the steps, and stops the chair.
    With the lidar's height unknown (0), it is never taken for the steps (review of #262)."""
    c = said_yes_to_stairs_down()
    c.mount = Mount(lidar_height_m=height)
    reports = (ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    c.on_obstacle(ObstacleReport(NOW + 0.2, 0.9, Source.LIDAR, 0.2 if height else 0.5))
    assert fed(c, reports, NOW + 0.2, motion=0.5).stop


def test_a_second_flight_after_a_level_landing_is_asked_again():
    """Down one flight after a yes, then level on a landing for level_hold_s, with the next flight
    down in sight all along: the yes ends, and the next flight is asked (review of #262)."""
    c = said_yes_to_stairs_down()
    assert fed(c, stairs_down(0.0), NOW + 0.2, motion=0.4).mode == Mode.TRACKS  # going down
    for k in range(int(LIM.level_hold_s * 10) + 2):  # the landing, the next flight in view
        d = fed(c, stairs_down(), NOW + 0.3 + k / 10)
    assert not c.down_ok and (d.stop, d.reason) == (True, ASK_DOWN)


def test_level_at_the_top_after_a_yes_does_not_end_it():
    """Before going down, the chair is level at the top for as long as it takes: the yes holds."""
    c = said_yes_to_stairs_down()
    for k in range(int(LIM.level_hold_s * 10) + 5):
        d = fed(c, stairs_down(), NOW + 0.2 + k / 10)
    assert c.down_ok and d.mode == Mode.TRACKS and d.reason == "Going down the stairs on tracks"


def test_a_way_report_is_measured_from_the_chairs_furthest_point():
    """The glass door in Gazebo was 1.62 m from the 3D camera when the chair stopped: 0.87 m from
    its lifted tracks' tip, so the way ahead was blocked and the user is told so."""
    c = DecisionCore(mount=Mount(front_wheels_m=0.47, front_tracks_m=1.1, depth_camera_m=0.35))
    assert c.from_front_m(Source.DEPTH_CAMERA, 1.62) == pytest.approx(0.87)
    assert c.from_front_m(Source.DEPTH_CAMERA, math.inf) == math.inf
    assert math.isnan(c.from_front_m(Source.DEPTH_CAMERA, math.nan))
    assert c.from_front_m(Source.DEPTH_CAMERA, 0.5) == 0.0


# ---- the proprioceptive vote: the chair's own front meeting a riser (proprio.py, D17)

FEELS = Mount(proprio_vote=True)
DARK_CAM = ground(CAM, Ground.FLAT, trust=0.2)  # the camera cannot be trusted in the dark


def felt(*reports, bump=True, age=0.0, trust=0.9, mount=FEELS, at=NOW, motion=None):
    """A core of a host with the vote, fed the reports and, if bump, a bump `age` seconds old."""
    c = DecisionCore(mount=mount)
    for r in reports:
        (c.on_obstacle if isinstance(r, ObstacleReport) else c.on_ground)(r)
    c.on_motion(motion or level())
    if bump:
        c.proprio.vote = BumpVote(NOW - age, trust, 0.19, "jump")
    c.tick(at)
    return c


def test_camera_dark_3d_camera_curb_and_a_bump_change_to_tracks():
    d = felt(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0)).decision
    assert (d.mode, d.stop, d.speed_limit, d.reason) == (
        Mode.TRACKS,
        False,
        LIM.slow,
        "Curb ahead, changing to tracks",
    )


def test_the_same_curb_without_a_bump_is_as_before():
    d = felt(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0), bump=False).decision
    assert (d.mode, d.stop, d.reason) == (Mode.WHEELS, False, "Possible step ahead, slowing down")
    plain = core(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0)).decision  # a host without the vote
    assert plain == d


def test_a_host_without_the_vote_ignores_a_bump():
    # the vote is the host's to turn on (Mount.proprio_vote); the phone's core has none
    c = DecisionCore()
    assert c.proprio is None
    c.on_ground(DARK_CAM)
    c.on_ground(ground(DEPTH, Ground.CURB, 1.0))
    c.on_motion(level())
    assert c.tick(NOW).mode == Mode.WHEELS


def test_the_stairs_up_are_confirmed_by_a_bump_too():
    d = felt(DARK_CAM, ground(DEPTH, Ground.STAIRS_UP, 1.0)).decision
    assert (d.mode, d.reason) == (Mode.TRACKS, "Stairs ahead, changing to tracks")


def test_a_bump_needs_a_step_report_with_a_distance():
    # the picture of stairs: the camera alone, no distance. A bump on a rough floor is not enough
    d = felt(ground(CAM, Ground.STAIRS_UP), ground(DEPTH, Ground.FLAT)).decision
    assert (d.mode, d.reason) == (Mode.WHEELS, "Possible step ahead, slowing down")


def test_a_bump_with_a_step_that_is_too_far_only_slows_down():
    d = felt(DARK_CAM, ground(DEPTH, Ground.CURB, LIM.step_m + 0.5)).decision
    assert (d.mode, d.speed_limit, d.reason) == (Mode.WHEELS, LIM.slow, BUMP_SLOW)


@pytest.mark.parametrize("age", [0.0, 1.4])
def test_a_bump_counts_while_it_is_fresh(age):
    assert felt(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0), age=age).decision.mode == Mode.TRACKS


@pytest.mark.parametrize(("age", "trust"), [(1.6, 0.9), (0.0, 0.3), (-0.8, 0.9)])
def test_a_stale_untrusted_or_future_bump_is_no_vote(age, trust):
    d = felt(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0), age=age, trust=trust).decision
    assert d.mode == Mode.WHEELS


# a bump never confirms a drop or stairs down, never releases a stop, never moves the chair alone


def test_a_bump_with_a_drop_still_stops_and_never_changes_to_tracks():
    d = felt(ground(CAM, Ground.CURB), ground(DEPTH, Ground.DROP, 0.3)).decision
    assert (d.stop, d.mode, d.reason) == (True, Mode.WHEELS, "Drop ahead, stopping")


def test_a_bump_with_a_drop_further_on_only_slows_down():
    d = felt(ground(CAM, Ground.CURB), ground(DEPTH, Ground.DROP, 1.0)).decision
    assert (d.stop, d.mode, d.reason) == (False, Mode.WHEELS, "Drop ahead, slowing down")


def test_a_bump_does_not_confirm_stairs_down_one_sensor_sees():
    d = felt(DARK_CAM, ground(DEPTH, Ground.STAIRS_DOWN, 1.0)).decision
    assert (d.stop, d.mode, d.reason) == (False, Mode.WHEELS, "Possible step ahead, slowing down")
    at_the_edge = felt(DARK_CAM, ground(DEPTH, Ground.STAIRS_DOWN, 0.3)).decision
    assert (at_the_edge.stop, at_the_edge.reason) == (True, "Stairs down ahead, stopping")


def test_a_bump_leaves_stairs_down_that_two_sensors_see_asking():
    both = (ground(CAM, Ground.STAIRS_DOWN), ground(DEPTH, Ground.STAIRS_DOWN, 1.0))
    assert felt(*both).decision == felt(*both, bump=False).decision
    assert felt(*both).decision.reason == ASK_DOWN


def test_a_bump_does_not_turn_a_curb_up_and_stairs_down_into_a_climb():
    d = felt(ground(CAM, Ground.CURB), ground(DEPTH, Ground.STAIRS_DOWN, 1.0)).decision
    assert d.reason == ASK_DOWN  # as in test_mixed_step_labels_with_stairs_down_still_ask


def test_a_bump_does_not_release_the_stop_at_a_lone_step():
    lone = (DARK_CAM, ground(DEPTH, Ground.CURB, 0.4))
    c = felt(*lone, bump=False)
    assert c.decision.reason == STEP_STOP
    c.proprio.vote = BumpVote(NOW, 0.9, 0.19, "jump")
    for r in lone:  # fresh reports a moment later, and the bump with them
        c.on_ground(GroundReport(NOW + 0.1, r.trust, r.source, r.ground, r.distance_m))
    c.on_motion(MotionReport(NOW + 0.1, 0.9))
    d = c.tick(NOW + 0.1)
    assert (d.stop, d.mode, d.reason) == (True, Mode.WHEELS, STEP_STOP)


def test_a_bump_does_not_release_an_obstacle_stop_or_the_users():
    reports = (DARK_CAM, ground(DEPTH, Ground.CURB, 1.0), obstacle(0.5))
    assert felt(*reports).decision.reason == "Obstacle ahead, stopping"
    c = felt(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0))
    c.on_command(Command.STOP, 0.9)
    assert c.tick(NOW).reason == "Stopped by you"


def test_a_bump_does_not_change_manual_mode():
    c = felt(DARK_CAM, ground(DEPTH, Ground.CURB, 1.0), bump=False)
    c.on_command(Command.MANUAL, 0.9)
    c.proprio.vote = BumpVote(NOW, 0.9, 0.19, "jump")
    d = c.tick(NOW)
    assert (d.mode, d.reason) == (Mode.WHEELS, "Manual mode")


def test_a_bump_alone_never_starts_the_chair_or_leaves_the_stop_of_a_hazard():
    c = felt(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), obstacle(0.5))
    assert c.decision.stop
    c.on_motion(MotionReport(NOW + 0.1, 0.9))
    c.proprio.vote = BumpVote(NOW + 0.1, 0.9, 0.19, "jump")
    c.on_obstacle(ObstacleReport(NOW + 0.1, 0.9, LIDAR, 0.5))
    for r in (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)):
        c.on_ground(GroundReport(NOW + 0.1, 0.9, r.source, r.ground))
    assert c.tick(NOW + 0.1).stop


def test_a_bump_no_sensor_saw_only_slows_down_below_every_stop():
    d = felt(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)).decision
    assert (d.stop, d.mode, d.speed_limit, d.reason) == (False, Mode.WHEELS, LIM.slow, BUMP_SLOW)
    assert d.priority == Priority.WARNING
    quiet = felt(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT), bump=False).decision
    assert (quiet.speed_limit, quiet.reason) == (1.0, "Level ground")


def test_the_slow_down_for_a_bump_comes_after_the_other_reasons_to_slow():
    d = felt(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.RAMP, 1.0)).decision
    assert d.reason == "Ramp ahead, slowing down"


# the whole way: the chair meets a curb, the IMU pitch jumps, the core changes to tracks


def drive_at_a_curb(mount, grounds, hit=True, seconds=3.0):
    """Tick a core every 0.05 s for as long as the chair is driven: its pitch follows the front
    wheel meeting a 12 cm curb at 1 s (when hit), after as far as the chair has gone since."""
    c = DecisionCore(mount=mount)
    decisions, since = [], None
    for i in range(int(seconds * 100)):
        t = NOW + i / 100
        if hit and since is None and t >= NOW + 1.0:
            since = 0.0
        pitch = riser_pitch(since or 0.0)
        if since is not None:
            since += c._own_mps() * 0.01
        c.on_motion(MotionReport(t, 0.9, pitch_rad=pitch))
        if i % 5 == 0:
            for source, kind, distance, trust in grounds:
                c.on_ground(GroundReport(t, trust, source, kind, distance))
            decisions.append((t - NOW, c.tick(t)))
    return decisions


CHAIR_TOP = Mount(top_mps=1.2, proprio_vote=True)
DARK_CURB = ((CAM, Ground.FLAT, math.nan, 0.2), (DEPTH, Ground.CURB, 1.0, 0.9))


def test_a_curb_with_the_camera_dark_is_climbed_on_tracks_once_the_front_meets_it():
    got = drive_at_a_curb(CHAIR_TOP, DARK_CURB)
    before = [d for t, d in got if t < 1.0]
    assert {d.reason for d in before} == {"Possible step ahead, slowing down"}  # one sensor
    assert {d.mode for d in before} == {Mode.WHEELS}
    first = next(t for t, d in got if d.mode == Mode.TRACKS)
    assert 1.0 <= first <= 1.3  # the bump, and the tracks with it
    assert not any(d.stop for _, d in got)


def test_the_same_run_without_the_vote_never_leaves_the_wheels():
    novote = Mount(top_mps=1.2)
    got = drive_at_a_curb(novote, DARK_CURB)
    assert {d.mode for _, d in got} == {Mode.WHEELS}


def test_the_same_run_without_the_front_meeting_the_curb_never_leaves_the_wheels():
    got = drive_at_a_curb(CHAIR_TOP, DARK_CURB, hit=False)
    assert {d.mode for _, d in got} == {Mode.WHEELS}


def test_going_down_a_curb_with_one_sensor_seeing_another_ahead_never_leaves_the_wheels():
    """Down a curb, the 3D camera alone seeing a curb ahead (the far side of the street) with the
    camera dark. The rear wheels coming down brought the nose up to level in a jerk; that was a
    bump, the second sensor, and the chair changed to tracks on one sensor's word (#494)."""
    c = DecisionCore(mount=CHAIR_TOP)
    since, got = None, []
    for i in range(500):
        t = NOW + i / 100
        if since is None and t >= NOW + 1.0:
            since = 0.0
        pitch = curb_down_pitch(since or 0.0)
        if since is not None:
            since += c._own_mps() * 0.01
        c.on_motion(MotionReport(t, 0.9, pitch_rad=pitch))
        if i % 5 == 0:
            for source, kind, distance, trust in DARK_CURB:
                c.on_ground(GroundReport(t, trust, source, kind, distance))
            got.append(c.tick(t))
    assert since > 1.0  # the rear wheels came down too
    assert {d.mode for d in got} == {Mode.WHEELS}
    assert c.proprio.vote is None


@pytest.mark.parametrize("odometry", [False, True])
@pytest.mark.parametrize("pause_s", [6.0, 8.0])
def test_a_pause_halfway_down_a_curb_never_leaves_the_wheels(pause_s, odometry):
    """4 m of floor, then down a curb with the 3D camera alone seeing a curb ahead, and the user
    lets go for pause_s with the front wheels 0.3 m past the edge. The core still allowed its
    0.36 m/s, the floor's level learnt that as travel nose down, the rear wheels landing were a
    jump from there, and the chair changed to tracks on one sensor's word (#494, #520). The level
    is learnt only from the speed odometry measures, and without odometry there is none."""
    c = DecisionCore(mount=CHAIR_TOP)
    s, paused, got = -4.0, 0.0, []
    for i in range(6000):
        t = NOW + i / 100
        c.on_motion(MotionReport(t, 0.9, pitch_rad=curb_down_pitch(max(s, 0.0))))
        stands = s >= 0.3 and paused < pause_s
        moving = 0.0 if stands else c._own_mps()
        if odometry:
            c.on_odometry(t, moving)
        paused += 0.01 if stands else 0.0
        s += moving * 0.01
        if i % 5 == 0:
            for source, kind, distance, trust in DARK_CURB:
                c.on_ground(GroundReport(t, trust, source, kind, distance))
            got.append(c.tick(t))
        if s > 1.5:
            break
    assert s > 1.5 and paused >= pause_s  # the rear wheels came down after the pause
    assert {d.mode for d in got} == {Mode.WHEELS}
    assert c.proprio.vote is None
    assert (c.proprio.level is not None) == odometry


# the scripted scenarios play the same with and without the vote


class NoseUpIsNegative(World):
    """The scripted world with the pitch of REP 103 and of the Gazebo IMU (nose up is negative),
    where the world's own pitch_rad is positive on a way up (and only the tilt counts for the
    core). The vote reads the sign: left as it is, the end of a ramp is a jump of the nose."""

    def sense(self, t):
        return [
            replace(r, pitch_rad=-r.pitch_rad) if isinstance(r, MotionReport) else r
            for r in super().sense(t)
        ]


@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize(("top_mps", "world"), [(0.0, World), (1.2, NoseUpIsNegative)])
def test_the_scripted_scenarios_decide_the_same_with_the_proprio_vote(name, top_mps, world):
    def play(vote):
        trace = run(
            SCENARIOS[name],
            controller=lambda lim: DecisionCore(lim, Mount(top_mps=top_mps, proprio_vote=vote)),
            world=world(SCENARIOS[name].route),
        )
        return [(s.t, s.x_m, s.mode, s.stop, s.speed_limit, s.reason) for s in trace.samples]

    assert play(True) == play(False)


# ---- no flap on the street after the curb: the tracks' own slide is not wheel slip


def _after_the_curb(c):
    """On tracks past a curb, level for seconds; returns the time the chair goes back to wheels."""
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    both = (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5))
    fed(c, both, NOW)
    assert c.mode == Mode.TRACKS
    for i in range(1, 60):
        d = fed(c, flat, NOW + i * 0.1)
        if d.mode == Mode.WHEELS:
            return NOW + i * 0.1
    raise AssertionError("never went back to wheels")


def _slip(c, at):
    c.on_ground(GroundReport(at, 0.9, CAM, Ground.FLAT))
    c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.FLAT))
    c.on_motion(MotionReport(at, 0.9, wheel_slip=True))
    return c.tick(at)


def test_the_slides_moving_after_a_change_to_wheels_are_not_wheel_slip():
    """The Gazebo street flap: the tracks retract, the wheels and the odometry disagree for a
    moment, "Wheel slip, changing to tracks" sent them down again, and each change started the
    slides' time over."""
    c = DecisionCore()
    t = _after_the_curb(c)
    for dt in (0.1, 0.5, 2.0):
        d = _slip(c, t + dt)
        assert (d.mode, d.reason) == (Mode.WHEELS, "Level ground")


def test_real_wheel_slip_after_the_slides_have_stopped_still_changes_to_tracks():
    c = DecisionCore()
    t = _after_the_curb(c)
    d = _slip(c, t + c.mount.switch_s + 0.1)
    assert (d.mode, d.reason) == (Mode.TRACKS, "Wheel slip, changing to tracks")


def test_a_real_step_just_after_going_back_to_wheels_still_changes_to_tracks_or_stops():
    c = DecisionCore()
    t = _after_the_curb(c)
    d = fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 0.8)), t + 0.2)
    assert (d.mode, d.reason) == (Mode.TRACKS, "Curb ahead, changing to tracks")
    c = DecisionCore()
    t = _after_the_curb(c)
    d = fed(c, (ground(DEPTH, Ground.CURB, 0.2),), t + 0.2)  # one sensor only: a stop
    assert d.stop and d.reason == STEP_STOP


def _tracks_after_slip(c, until=20.0):
    """Wheel slip at NOW, then level ground and no slip (no wheel turns on tracks, so none can
    be seen there): the seconds after NOW the chair is still on tracks."""
    _slip(c, NOW)
    assert c.mode == Mode.TRACKS
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for i in range(1, int(until * 10)):
        if fed(c, flat, NOW + i * 0.1).mode == Mode.WHEELS:
            return i * 0.1
    return until


def test_the_tracks_are_kept_slip_tracks_s_after_wheel_slip():
    """Gazebo, the wet patch (mu 0.1): the slides take switch_s, so tracks_min_s left half a
    second of driving, the wheels went down on the same wet floor, slipped, and it began again."""
    kept = _tracks_after_slip(DecisionCore())
    assert kept >= LIM.slip_tracks_s - 0.1
    assert kept > LIM.tracks_min_s + DecisionCore().mount.switch_s


def test_slip_seen_again_on_tracks_keeps_them_longer():
    c = DecisionCore()
    _slip(c, NOW)
    d = _slip(c, NOW + LIM.slip_tracks_s - 1.0)
    assert d.mode == Mode.TRACKS
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    assert fed(c, flat, NOW + LIM.slip_tracks_s + 1.0).mode == Mode.TRACKS


def test_a_stop_still_stops_while_the_tracks_are_kept_after_slip():
    c = DecisionCore()
    _slip(c, NOW)
    drop = (ground(CAM, Ground.DROP, 0.3), ground(DEPTH, Ground.DROP, 0.3))
    d = fed(c, drop, NOW + 5.0)
    assert d.stop and d.mode == Mode.TRACKS


# ---- on tracks for a step, the chair stays on them for tracks_min_s after the last one seen


def _obstacle_at(c, d, at):
    c.on_obstacle(ObstacleReport(at, 0.9, LIDAR, d))


def _at_the_curb_then_flicker(c):
    """On tracks at a curb, then the curb confirmation lapses every 0.4 s (an oblique view) while
    an obstacle that only slows persists, on level ground. Returns the decisions after the curb."""
    both = (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5))
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    slow_m = (LIM.obstacle_slow_m + LIM.obstacle_stop_m) / 2
    out = []
    for i in range(30):
        t = NOW + i * 0.1
        _obstacle_at(c, slow_m, t)
        out.append(fed(c, both if i % 4 == 0 else flat, t))
    return out


def test_a_flickering_curb_keeps_the_tracks_and_the_slow_down():
    out = _at_the_curb_then_flicker(DecisionCore())
    for d in out:
        assert d.mode == Mode.TRACKS and not d.stop
    flicker = out[5:]  # the curb lapsed: tracks, still slow, with the slowing reason
    assert all(d.speed_limit == LIM.slow for d in out)
    assert any(d.reason == "Obstacle ahead, slowing down" for d in flicker)


def test_the_tracks_go_back_to_wheels_tracks_min_s_after_the_last_step_read():
    c = DecisionCore()
    both = (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5))
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    fed(c, both, NOW)
    last = NOW
    for i in range(1, 80):
        t = NOW + i * 0.1
        d = fed(c, flat, t)
        _obstacle_at(c, (LIM.obstacle_slow_m + LIM.obstacle_stop_m) / 2, t)
        if d.mode == Mode.WHEELS:
            break
    assert t - last >= LIM.tracks_min_s - 0.1
    assert (d.mode, d.reason) == (Mode.WHEELS, "Obstacle ahead, slowing down")
    assert d.speed_limit == LIM.slow


def test_a_stop_still_stops_while_the_tracks_are_kept():
    c = DecisionCore()
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5)), NOW)
    _obstacle_at(c, LIM.obstacle_stop_m / 2, NOW + 0.5)
    d = fed(c, flat, NOW + 0.5)
    assert d.stop and d.mode == Mode.TRACKS and d.reason == "Obstacle ahead, stopping"


@pytest.mark.parametrize(
    "battery, reason",
    [(0.05, "Battery very low, slowing down"), (0.15, "Battery low, charge soon")],
)
def test_the_tracks_are_kept_after_a_curb_with_the_battery_low(battery, reason):
    """The health branches came in from main below "hold tracks": they keep the tracks for
    tracks_min_s too, slowly, or a low battery would bring back the flap."""
    c = DecisionCore()
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5)), NOW)
    out = []
    for i in range(1, 60):
        t = NOW + i * 0.1
        c.on_health(HealthReport(t, 0.9, battery))
        out.append((t, fed(c, flat, t)))
    kept = [d for t, d in out if t - NOW < LIM.tracks_min_s - 0.05]
    assert any(d.reason == reason for d in kept)
    assert all(d.mode == Mode.TRACKS and d.speed_limit <= LIM.slow for d in kept)
    assert out[-1][1].mode == Mode.WHEELS and out[-1][1].reason == reason


def test_wheels_to_tracks_is_immediate():
    c = DecisionCore()
    fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW)
    assert c.mode == Mode.WHEELS
    d = fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5)), NOW + 0.1)
    assert d.mode == Mode.TRACKS


# ---- the slides' own read while they move (Gazebo, 30 November)


def test_the_slides_own_curb_at_0_m_while_they_move_does_not_start_a_loop():
    """Recorded: wheels at t, the 3D camera reads a curb at 0 m at t+0.33, the classifier stairs
    up at t+0.35, then both flat, over and over. It stays on wheels, never back to tracks: it
    may stop (the safe side), and goes on once the slides have stopped and the read cleared."""
    c = DecisionCore()
    t = _after_the_curb(c)
    reports = [(0.33, DEPTH, Ground.CURB, 0.0), (0.35, CAM, Ground.STAIRS_UP, math.nan)]
    reports += [(0.55, DEPTH, Ground.CURB, 0.0), (0.57, CAM, Ground.STAIRS_UP, math.nan)]
    reports += [(0.85, DEPTH, Ground.FLAT, math.nan), (0.87, CAM, Ground.FLAT, math.nan)]
    reports += [(1.15, DEPTH, Ground.CURB, 0.0), (1.2, CAM, Ground.STAIRS_UP, math.nan)]
    reports += [
        (1.25 + i * 0.1, src, Ground.FLAT, math.nan) for i in range(30) for src in (CAM, DEPTH)
    ]
    for dt, src, kind, dist in reports:
        d = fed(c, (ground(src, kind, dist),), t + dt)
        assert d.mode == Mode.WHEELS
    assert c.mode_changed_at == t and not d.stop


def test_the_slides_own_curb_alone_stops_only_until_it_clears():
    c = DecisionCore()
    t = _after_the_curb(c)
    d = fed(c, (ground(DEPTH, Ground.CURB, 0.0),), t + 0.3)
    assert (d.mode, d.stop, d.reason) == (Mode.WHEELS, True, STEP_STOP)
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    d = fed(c, flat, t + c.mount.switch_s + 0.1)
    assert (d.mode, d.stop) == (Mode.WHEELS, False)


DIP_MOUNT = Mount(ride_dip_m=0.15, top_mps=1.2, proprio_vote=True)


def _dip_read(c, t, height, dist=0.0):
    c.on_ground(GroundReport(t, 0.9, DEPTH, Ground.CURB, dist, height))
    c.on_motion(MotionReport(t, 0.9))
    return c.tick(t)


def test_the_chairs_own_ride_height_change_is_not_a_step_after_going_back_to_wheels():
    """Recorded, wet floor in Gazebo: the 3D camera, carried 0.11 m lower while the slides move,
    read a curb at 0 m, 0.06 to 0.13 m tall, 0.5 s after every change to wheels, and the chair
    stopped each time ("Step ahead, stopping"), then slipped again."""
    c = DecisionCore(mount=DIP_MOUNT)
    t = _after_the_curb(c)
    for dt, h in ((0.5, 0.06), (0.6, 0.10), (0.7, 0.13), (0.8, 0.13), (0.9, 0.07)):
        d = _dip_read(c, t + dt, h)
        assert (d.mode, d.stop) == (Mode.WHEELS, False)


def test_the_same_reads_still_stop_without_a_known_ride_height_change():
    c = DecisionCore()
    t = _after_the_curb(c)
    d = _dip_read(c, t + 0.5, 0.10)
    assert d.stop and d.reason == STEP_STOP


def test_a_step_taller_than_the_ride_height_change_or_of_unknown_height_still_stops():
    for height in (0.2, math.nan):
        c = DecisionCore(mount=DIP_MOUNT)
        t = _after_the_curb(c)
        d = _dip_read(c, t + 0.5, height)
        assert d.stop and d.reason == STEP_STOP


def test_a_small_step_the_chair_bumped_into_still_stops():
    c = DecisionCore(mount=DIP_MOUNT)
    t = _after_the_curb(c)
    c.proprio.vote = BumpVote(t + 0.5, 0.9, 0.19, "jump")
    d = _dip_read(c, t + 0.5, 0.10)
    assert d.stop and d.reason == STEP_STOP


def test_a_small_step_after_the_slides_stopped_still_stops():
    c = DecisionCore(mount=DIP_MOUNT)
    t = _after_the_curb(c)
    d = _dip_read(c, t + c.mount.switch_s + 0.3, 0.10)
    assert d.stop and d.reason == STEP_STOP


def test_a_small_step_seen_come_in_from_further_out_still_stops():
    c = DecisionCore(mount=DIP_MOUNT)
    t = _after_the_curb(c)
    for dt, dist in ((0.2, 0.9), (0.3, 0.6), (0.4, 0.3), (0.5, 0.0)):
        d = _dip_read(c, t + dt, 0.10, dist)
    assert d.stop and d.reason == STEP_STOP


def test_a_real_curb_seen_further_on_while_the_slides_move_still_counts():
    c = DecisionCore()
    t = _after_the_curb(c)
    d = fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 0.6)), t + 0.3)
    assert d.mode == Mode.TRACKS


def test_a_drop_at_0_m_while_the_slides_move_still_stops():
    c = DecisionCore()
    t = _after_the_curb(c)
    d = fed(c, (ground(DEPTH, Ground.DROP, 0.0),), t + 0.3)
    assert d.stop and d.reason == "Drop ahead, stopping"


def test_a_curb_at_0_m_after_the_slides_stopped_still_changes_to_tracks_or_stops():
    c = DecisionCore()
    t = _after_the_curb(c)
    later = t + c.mount.switch_s + 0.5
    d = fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 0.0)), later)
    assert d.mode == Mode.TRACKS
    d = fed(DecisionCore(), (ground(DEPTH, Ground.CURB, 0.0),), NOW)
    assert d.stop and d.reason == STEP_STOP


def test_real_wheel_slip_held_for_seconds_stays_on_tracks_at_slow_speed():
    """Review of #312: slip was ignored while the slides moved after the change to tracks that
    the slip itself caused, so level ground sent the chair back to wheels at full speed and the
    flap went on (67 of 70 ticks at full speed)."""
    c = DecisionCore()
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for i in range(30):
        fed(c, flat, 100.0 + i * 0.1)
    assert c.mode == Mode.WHEELS
    full = 0
    for i in range(70):
        d = _slip(c, 103.0 + i * 0.1)
        assert d.mode == Mode.TRACKS and d.speed_limit <= c.limits.slow
        full += d.speed_limit == 1.0
    assert full == 0


# ---- #328 review: a real curb just after going back to wheels still stops the chair

SEAT = Mount(
    front_wheels_m=0.45,
    front_tracks_m=1.1,
    camera_m=0.35,
    depth_camera_m=0.35,
    top_mps=1.2,
    reaction_s=0.4,
    decel_mps2=3.0,
)


def _second_curb(first_m, cam_sees=False, manual=False):
    """The review's run: on tracks for a curb, level until back on wheels at t, then a second,
    real curb first seen at t+0.3 s first_m from the tracks' tip, by the 3D camera (and the
    camera if cam_sees). The chair moves by each decision (Mount.speed_mps, braking after a
    stop), a report every 0.05 s. Returns the decisions and how far short the wheels are at
    the end (below 0: they reached the curb)."""
    c = DecisionCore(mount=SEAT)
    flat = (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    t = NOW
    fed(c, (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 1.5)), t)
    while c.mode == Mode.TRACKS:
        t += 0.05
        fed(c, flat, t)
    back, x, curb, out = t, 0.0, None, []
    if manual:
        c.on_command(Command.WHEELS, 0.9)
    while t < back + 6.0:
        t += 0.05
        x += c._own_mps() * 0.05
        if curb is None and t >= back + 0.3 - 1e-9:
            curb = x + SEAT.front_tracks_m + first_m
        if curb is not None and x + SEAT.front_wheels_m >= curb:
            return out, curb - x - SEAT.front_wheels_m
        if curb is None:
            fed(c, flat, t)
            continue
        cam = ground(CAM, Ground.CURB if cam_sees else Ground.FLAT)
        out.append(fed(c, (cam, ground(DEPTH, Ground.CURB, curb - x - SEAT.depth_camera_m)), t))
    return out, curb - x - SEAT.front_wheels_m


@pytest.mark.parametrize("first_m", [0.4, 0.6, 0.8, 1.0])
def test_a_curb_seen_coming_in_after_going_back_to_wheels_stops_short(first_m):
    """The review's table: the read drops under SELF_READ_M while the stop holds, and the stop
    let go at full speed into the curb."""
    out, short_m = _second_curb(first_m)
    assert short_m > 0.2 and out[-1].stop and out[-1].reason == STEP_STOP
    first = next(i for i, d in enumerate(out) if d.stop)
    assert all(d.stop and d.reason == STEP_STOP for d in out[first:])


@pytest.mark.parametrize("first_m", [0.1, 0.2, 0.3])
def test_a_curb_first_seen_near_the_tip_after_going_back_to_wheels_stops(first_m):
    """Seen first within SELF_READ_M out of flat ground: it may be the slides, so it does not
    change to tracks, but it stops, and the stop holds as the read comes down to 0 m."""
    out, short_m = _second_curb(first_m)
    assert out[0].stop and out[0].reason == STEP_STOP
    assert all(d.stop and d.reason == STEP_STOP for d in out)
    assert short_m >= -1e-9


@pytest.mark.parametrize("first_m", [0.1, 0.2])
def test_a_curb_near_the_tip_both_sensors_see_stops_or_changes_to_tracks_at_once(first_m):
    """The 3D camera's read may be the slides, so it is no confirmation: a stop, never wheels
    going on (the camera alone only slows down)."""
    out, _ = _second_curb(first_m, cam_sees=True)
    assert out[0].stop or out[0].mode == Mode.TRACKS
    assert all(d.stop or d.mode == Mode.TRACKS for d in out)


@pytest.mark.parametrize("first_m", [0.1, 0.25])
def test_manual_wheels_do_not_roll_onto_a_curb_near_the_tip_after_a_change(first_m):
    out, short_m = _second_curb(first_m, manual=True)
    assert all(d.stop and d.reason == STEP_STOP for d in out)
    assert short_m >= -1e-9


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual wheels"])
def test_a_real_curb_first_seen_at_0_m_after_going_back_to_wheels_stops(manual):
    """Where the recorded self-read was: it cannot be told from the slides, so it stops."""
    out, _ = _second_curb(0.0, manual=manual)
    assert all(d.stop and d.reason == STEP_STOP and d.mode == Mode.WHEELS for d in out)


# ---- the second review of #262: nothing the camera classifier sees vouches for a drop, and a yes
# that was never used ends

SIM = Mount(  # the simulated chair, as mana_sim's core.yaml has it
    front_wheels_m=0.47,
    front_tracks_m=1.1,
    camera_m=0.35,
    depth_camera_m=0.35,
    lidar_m=0.4,
    lidar_height_m=0.63,
    top_mps=1.2,
    reaction_s=0.5,
    decel_mps2=3.0,
    ground_sensors=2,
    depth_required=True,
)


def yes_at(distance, mount=None):
    """A core that was asked at the top of stairs down and said yes; the 3D camera sees them
    `distance` from its front."""
    c = DecisionCore(mount=mount) if mount else DecisionCore()
    for r in stairs_down():
        c.on_ground(r)
    c.on_motion(level())
    c.tick(NOW)
    c.on_command(Command.YES, 0.9)
    assert fed(c, stairs_down(distance), NOW + 0.1).mode == Mode.TRACKS
    return c


def slides_moved(c, distance):
    """After yes_at: the slides move for switch_s with the chair still and the stairs in view.
    The time they are done."""
    for k in range(1, 26):
        fed(c, stairs_down(distance), NOW + 0.1 + k / 10)
    assert not c._switching()
    return NOW + 2.6


def drop(at, metres, height):
    return GroundReport(at, 0.9, DEPTH, Ground.DROP, metres, height)


@pytest.mark.parametrize("metres", [0.1, 0.2])
@pytest.mark.parametrize("height", [0.5, 0.75])
def test_a_drop_just_after_the_stairs_are_seen_stops_whatever_the_classifier_says(height, metres):
    """The classifier's direction-less stairs, the camera flat, the stairs seen 0.1 s before at
    the drop's own place: the drop relabelled as the stairs is no second sensor's stairs down, so
    it stops on the first tick (second review of #262)."""
    c = yes_at(0.2)
    reports = (
        ground(CLS, Ground.STAIRS_UP),
        ground(CAM, Ground.FLAT),
        drop(NOW + 0.2, metres, height),
    )
    d = fed(c, reports, NOW + 0.2)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_a_drop_beside_another_sensors_own_stairs_down_is_still_the_stairs():
    """Only another sensor's own stairs down confirm a relabelled drop (the floor at the foot)."""
    c = yes_at(0.2)
    reports = (ground(CAM, Ground.STAIRS_DOWN), drop(NOW + 0.2, 0.0, 0.52))
    d = fed(c, reports, NOW + 0.2)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")


def test_pitched_on_the_flight_a_drop_where_the_stairs_begin_is_them():
    """Nose down at the edge, the hidden risers read as a 0.69 m drop where the 3D camera saw
    the stairs begin: still the stairs, so the descent goes on."""
    c = yes_at(0.0)
    reports = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), drop(NOW + 0.2, 0.0, 0.69))
    d = fed(c, reports, NOW + 0.2, motion=0.3)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")


def test_pitched_a_drop_further_back_than_where_the_stairs_begin_stops_at_once():
    """Pitched 0.3 rad, the 3D camera's stairs down 0.5 m ahead, 0.1 s later a 0.75 m drop 0.1 m
    ahead: the chair has gone 0.04 m, so that drop is not where the stairs begin (second review
    of #262). Time alone ran out only after 1.5 s, half a metre on."""
    c = yes_at(0.5)
    fed(c, stairs_down(0.5), NOW + 0.15, motion=0.3)
    d = fed(c, (ground(CAM, Ground.FLAT), drop(NOW + 0.25, 0.1, 0.75)), NOW + 0.25, motion=0.3)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_on_the_chair_a_drop_at_the_start_of_the_stairs_reached_on_the_way_goes_on():
    """With the simulated chair's mount, slowly on to the 3D camera's stairs, the drop the hidden
    risers make where they begin is them; none of it stops the chair."""
    c = yes_at(0.0, SIM)
    for k in range(1, 6):
        d = fed(c, stairs_down(0.0), NOW + 0.1 + k / 10, motion=0.3)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")
    reports = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), drop(NOW + 0.7, 0.0, 0.69))
    d = fed(c, reports, NOW + 0.7, motion=0.3)
    assert (d.stop, d.reason) == (False, "Going down the stairs on tracks")


@pytest.mark.parametrize("pitch", [0.0, 0.3], ids=["level", "pitched"])
def test_on_the_chair_a_drop_seen_just_after_the_stairs_stops_at_once(pitch):
    """The same with the simulated chair's mount and speed: 14 ticks of going down in the review."""
    c = yes_at(0.5, SIM)
    reports = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), drop(NOW + 0.2, 0.1, 0.75))
    d = fed(c, reports, NOW + 0.2, motion=pitch)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


@pytest.mark.parametrize("classifier", [False, True], ids=["camera", "classifier"])
def test_on_the_chair_pitched_a_drop_nearer_than_where_the_stairs_begin_stops_at_once(classifier):
    """Third review of #262, with the simulated chair's mount: pitched 0.3 rad, the 3D camera's
    stairs down 0.5 m ahead, then a 0.75 m drop 0.1 m ahead. From the tracks' front, 0.75 m past
    the 3D camera, both are at 0 m, so they looked like one place and the chair went on 0.29 m.
    From the sensor's own distance the drop is 0.4 m nearer: it stops on the first tick."""
    c = yes_at(0.5, SIM)
    fed(c, stairs_down(0.5), NOW + 0.15, motion=0.3)
    cls = (ground(CLS, Ground.STAIRS_UP),) if classifier else ()
    for k in range(10):
        at = NOW + 0.25 + k / 10
        d = fed(c, (*cls, ground(CAM, Ground.FLAT), drop(at, 0.1, 0.75)), at, motion=0.3)
        assert (d.stop, d.reason) == (True, "Drop ahead, stopping"), k


def test_a_yes_never_used_ends_when_the_classifier_alone_still_sees_stairs():
    """Yes at the top, then 10 s level with the classifier's stairs and both cameras flat, then a
    flight: the yes was for the stairs it was given for, so it is asked again (second review)."""
    c = yes_at(1.0)
    flat = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for k in range(100):
        fed(c, flat, NOW + 0.2 + k / 10)
    assert not c.down_ok
    d = fed(c, (*stairs_down(), ground(CLS, Ground.STAIRS_UP)), NOW + 10.3)
    assert (d.stop, d.reason) == (True, ASK_DOWN)


def test_a_yes_ends_when_the_classifier_alone_keeps_it_further_on_than_down_recent_m():
    c = yes_at(1.0, SIM)
    flat = (ground(CLS, Ground.STAIRS_UP), ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT))
    for k in range(100):
        fed(c, flat, NOW + 0.2 + k / 10)
    assert not c.down_ok


@pytest.mark.parametrize("pitch", [0.4, 0.5, 0.55])
@pytest.mark.parametrize("metres", [0.2, 0.5])
def test_going_down_a_near_lidar_obstacle_stops_with_the_simulated_chairs_mount(metres, pitch):
    """From the chair's front, 0.2 and 0.5 m: a person on the steps, not the steps. The cut at
    where the plane meets the ground left these unseen at 0.4 to 0.55 rad (second review)."""
    c = yes_at(0.0, SIM)
    c.on_obstacle(ObstacleReport(NOW + 0.2, 0.9, LIDAR, metres + 0.7))
    reports = (ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    d = fed(c, reports, NOW + 0.2, motion=pitch)
    assert (d.stop, d.reason) == (True, "Obstacle ahead, stopping")


def test_on_the_chair_the_yes_holds_while_the_slides_move_and_after():
    """Gazebo, 30 November (descend_check, run 10, and the same in each run with a yes on wheels):
    asked on wheels, yes at 46.0 s, the slides moved 2.5 s with the chair still, and at 48.8 s
    the question came again. The core had counted 0.36 m/s through the slides, so the flight in
    view looked 0.9 m further on than where the yes was given: stairs down elsewhere, the yes
    ended. With the chair still while the slides move, the yes holds on to the top edge."""
    c = DecisionCore(mount=SIM)
    flight = 1.6  # where the flight begins, from the 3D camera, when the yes is given

    def seen(at, metres):
        reports = (
            ground(CLS, Ground.STAIRS_UP),
            GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, metres, 0.17),
        )
        return fed(c, reports, at)

    for k in range(21):  # 2.1 s at the question, standing
        assert seen(NOW + k / 10, flight).reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    yes = NOW + 2.1
    out = []
    for k in range(60):  # 6 s: the slides for 2.5 s, then on at 0.36 m/s to 0.34 m from the edge
        at = yes + k / 10
        out.append(seen(at, flight - SIM.top_mps * 0.3 * max(0.0, at - yes - SIM.switch_s)))
    assert {(d.stop, d.reason) for d in out} == {(False, "Going down the stairs on tracks")}


def test_going_down_the_lidar_far_past_the_stop_distance_is_still_the_steps():
    c = yes_at(0.0, SIM)
    c.on_obstacle(ObstacleReport(NOW + 0.2, 0.9, LIDAR, 2.7))  # 2 m from the front
    reports = (ground(CLS, Ground.STAIRS_UP), ground(DEPTH, Ground.STAIRS_DOWN, 0.0))
    assert not fed(c, reports, NOW + 0.2, motion=0.5).stop


# ---- a held drop stop releases only on a fresh report that shows clear ground


def _stopped_at_a_drop():
    c = core(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.DROP, 0.4))
    assert c.decision.stop and c.decision.reason == "Drop ahead, stopping"
    return c


def _silence(c, from_s, seconds, trust=None):
    """Only the motion report arrives (or, with trust, an untrusted depth report)."""
    out = []
    for i in range(round(seconds * 10)):
        t = NOW + from_s + i / 10
        if trust is not None:
            c.on_ground(GroundReport(t, trust, DEPTH, Ground.UNKNOWN, math.nan))
        c.on_motion(MotionReport(t, 0.9))
        out.append(c.tick(t))
    return out


def test_a_drop_stop_holds_when_the_reports_stop_arriving():
    c = _stopped_at_a_drop()
    out = _silence(c, 0.1, 6.0)
    assert all(d.stop for d in out)
    assert out[-1].reason == "Drop ahead, stopping: ground sensors not available"


def test_a_drop_stop_holds_when_the_reports_become_untrusted():
    c = _stopped_at_a_drop()
    assert all(d.stop for d in _silence(c, 0.1, 6.0, trust=0.1))


def test_a_fresh_clear_report_from_the_sensor_that_saw_the_drop_releases_the_stop():
    c = _stopped_at_a_drop()
    assert all(d.stop for d in _silence(c, 0.1, 3.0))
    d = fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + 3.2)
    assert not d.stop


def test_a_sensor_that_saw_the_drop_and_went_quiet_still_holds_the_stop():
    """The 3D camera sees the drop and goes quiet while the camera still sees the edge: the
    camera's clear report alone must not release the stop the 3D camera is part of."""
    c = core(ground(CAM, Ground.STAIRS_DOWN, 0.3), ground(DEPTH, Ground.DROP, 0.3))
    assert c.decision.stop
    for i in range(1, 8):  # the 3D camera is silent, the camera still sees the edge
        assert fed(c, (ground(CAM, Ground.STAIRS_DOWN, 0.3),), NOW + i / 10).stop
    out = [fed(c, (ground(CAM, Ground.FLAT),), NOW + 0.8 + i / 10) for i in range(40)]
    assert all(d.stop for d in out)
    assert out[-1].reason == "Drop ahead, stopping: ground sensors not available"
    assert not fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + 5.0).stop


def test_with_the_depth_camera_never_up_the_chair_does_not_drive_forward():
    # it only slowed down before D20, and in Gazebo (g3, the 3D camera's node out of GPU memory at
    # start) the chair rolled at the slow speed 0.24 m past a kerb's edge
    c = DecisionCore(mount=Mount(ground_sensors=2, depth_required=True))
    c.on_ground(ground(CAM, Ground.FLAT))
    d = c.tick(NOW)
    assert d.stop and d.reason.startswith(WAITING) and d.reason.endswith("stopping")
    assert all(d.stop for d in _silence(c, 0.1, 5.0))


def test_the_users_stop_and_go_are_unchanged_by_a_held_drop_stop():
    c = _stopped_at_a_drop()
    c.on_command(Command.STOP, 0.9)
    assert c.tick(NOW + 0.1).reason == "Stopped by you"
    c.on_command(Command.GO, 0.9)
    assert c.tick(NOW + 0.2).stop  # a go does not drive past a drop still held
    assert not fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + 1.0).stop


def test_a_lone_step_stop_and_the_stairs_question_hold_without_reports():
    c = core(ground(CAM, Ground.FLAT, trust=0.2), ground(DEPTH, Ground.CURB, 0.4))
    assert c.decision.reason == STEP_STOP
    assert all(d.stop for d in _silence(c, 0.1, 5.0))
    c = core(*stairs_down())
    assert c.decision.reason == ASK_DOWN
    assert all(d.reason == ASK_DOWN for d in _silence(c, 0.1, 5.0))


# ---- an edge stop also holds where its edge is, while the camera cannot see near it


def _seen(source, kind, distance=math.nan, seen_to=math.nan, trust=0.9):
    return GroundReport(NOW, trust, source, kind, distance, seen_to_m=seen_to)


def _stopped_at_an_edge(kind=Ground.DROP, distance=0.9, mount=BRAKES):
    c = DecisionCore(mount=mount)
    c.on_ground(ground(CAM, Ground.FLAT))
    c.on_ground(ground(DEPTH, kind, distance))
    c.on_motion(level())
    assert c.tick(NOW).stop
    return c


def _blind(c, at, distance=0.5, kind=Ground.FLAT, seen_to=math.nan, source=DEPTH):
    return fed(c, (ground(CAM, Ground.FLAT), _seen(source, kind, distance, seen_to)), at)


def test_a_drop_stop_holds_while_fresh_reports_show_ground_in_the_blind_zone():
    c = _stopped_at_an_edge()
    assert all(_blind(c, NOW + 0.1 + i / 10).stop for i in range(60))
    assert all(_blind(c, NOW + 7.0 + i / 10, math.nan, seen_to=1.5).stop for i in range(5))


def test_the_edge_stop_lets_go_when_the_3d_camera_measures_ground_past_the_edge():
    c = _stopped_at_an_edge()  # the edge is 0.9 m ahead: ground must be measured to 1.9 m
    assert _blind(c, NOW + 1.0, math.nan, seen_to=1.8).stop  # not far enough
    assert _blind(c, NOW + 1.1, math.nan, seen_to=2.5, kind=Ground.UNKNOWN).stop  # not ground
    assert _blind(c, NOW + 1.2, 2.0).stop  # a distance alone does not say how far ground was seen
    c.on_ground(GroundReport(NOW + 1.3, 0.2, DEPTH, Ground.FLAT, math.nan, seen_to_m=2.5))
    c.on_motion(level(age=-1.3))
    assert c.tick(NOW + 1.3).stop  # untrusted
    assert not _blind(c, NOW + 1.4, math.nan, seen_to=2.5).stop


def test_a_ramp_measured_past_the_edge_lets_the_stop_go_by_its_distance_too():
    c = _stopped_at_an_edge()
    assert not _blind(c, NOW + 1.0, 2.0, kind=Ground.RAMP).stop


def test_only_the_3d_camera_lets_an_edge_stop_go():
    c = _stopped_at_an_edge()
    d = _blind(c, NOW + 1.0, math.nan, seen_to=2.5, source=CAM)
    assert d.stop


def test_a_drop_never_seen_is_not_held_by_the_edge_latch():
    c = DecisionCore(mount=BRAKES)
    for i in range(20):
        d = fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT, 0.5)), NOW + i / 10)
        assert not d.stop


def test_the_edge_latch_does_not_stop_the_start():
    assert not mounted(ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)).decision.stop


def test_a_yes_still_takes_the_chair_down_stairs_held_by_the_edge_latch():
    c = DecisionCore(mount=BRAKES)
    for r in stairs_down():
        c.on_ground(GroundReport(NOW, 0.9, r.source, r.ground, r.distance_m, r.step_height_m))
    c.on_motion(level())
    assert c.tick(NOW).reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    assert c.tick(NOW + 0.1).reason != ASK_DOWN


def test_the_phones_core_has_no_edge_latch_so_its_false_drops_do_not_stick():
    """The phone runs DecisionCore with the default Mount (top_mps 0): it has no travel to place
    an edge by, so a drop that goes away is released as before (#317)."""
    from demo.middleware import Middleware

    c = Middleware().core
    assert c.mount.top_mps == 0
    c.on_ground(ground(DEPTH, Ground.DROP, 0.4))
    assert c.tick(NOW).stop
    assert not fed(c, (ground(DEPTH, Ground.FLAT),), NOW + 1.0).stop


# ---- Gazebo stairs and curb (1 Dec, recorded reports.csv): as the chair tipped level over the top
# step on tracks (pitch -0.3 rad and rising about 1.5 rad/s) the 3D camera read one drop at 0 m
# (0.33 to 0.43 m), then level ground up to the next drop or curb further on, and the edge stop
# held for good on level ground


def _over_the_top(after, frames=25):
    """Climbing on tracks (the 3D camera unsure while pitched), one drop at 0 m read as the chair
    tips level, a curb at 0 m, then `after` (kind, distance, seen_to from the camera) each 0.2 s
    with the chair level. The decisions from the drop on."""
    c = DecisionCore(mount=SIM)
    c.mode = Mode.TRACKS
    out = []
    reads = [(-0.45, (Ground.UNKNOWN, math.nan, math.nan, 2.97, 0.0))] * 10
    reads += [
        (-0.27, (Ground.DROP, 0.0, 0.42, 2.97, 0.9)),
        (-0.1, (Ground.CURB, 0.0, 0.18, 2.83, 0.9)),
    ]
    reads += [(0.0, (after[0], after[1], math.nan, after[2], 0.9))] * frames
    for i, (pitch, (kind, distance, step, seen_to, trust)) in enumerate(reads):
        at = NOW + i / 5
        for k in (0.0, 0.1):
            c.on_ground(GroundReport(at + k, 0.9, CAM, Ground.FLAT))
            if k == 0.0:
                c.on_ground(GroundReport(at, trust, DEPTH, kind, distance, step, seen_to))
            c.on_motion(MotionReport(at + k, 0.9, pitch_rad=pitch))
            d = c.tick(at + k)
            if i >= 10:
                out.append(d)
    return out


@pytest.mark.parametrize(
    "after", [(Ground.DROP, 2.70, 2.67), (Ground.CURB, 2.35, 2.33)], ids=["stairs", "curb"]
)
def test_a_drop_read_once_as_the_chair_tips_level_does_not_hold_it_on_level_ground(after):
    out = _over_the_top(after)
    assert out[0].stop and out[0].reason == "Drop ahead, stopping"  # a drop at 0 m still stops
    assert not any(d.stop for d in out[-30:]), [d.reason for d in out[-30:]]


def test_a_drop_at_0_m_that_stays_after_the_chair_levels_out_holds_the_stop():
    """A real ledge at the top of the steps: the 3D camera keeps reading it at 0 m once level."""
    out = _over_the_top((Ground.DROP, 0.0, 2.97))
    assert all(d.stop for d in out), [d.reason for d in out]


@pytest.mark.parametrize(
    "kind, distance, seen_to",
    [
        (Ground.DROP, 0.9, 2.97),  # the drop itself, still in view
        (Ground.DROP, 0.0, 2.97),  # the floor below, read from the blind zone
        (Ground.STAIRS_DOWN, 0.0, 2.8),
        (Ground.DROP, 1.8, 1.8),  # a change less than EDGE_CLEAR_M past the edge
        (Ground.CURB, 2.5, math.nan),  # no measured ground
        (Ground.DROP, 2.5, 1.5),  # ground measured only to 1.5 m, then a hole
        (Ground.UNKNOWN, 2.5, 2.5),
    ],
)
def test_an_edge_stop_holds_while_the_3d_camera_reads_no_level_ground_past_it(
    kind, distance, seen_to
):
    c = _stopped_at_an_edge()  # the edge is 0.9 m ahead: ground must be measured to 1.9 m
    assert all(_blind(c, NOW + 0.1 + i / 10, distance, kind, seen_to).stop for i in range(60))


@pytest.mark.parametrize("kind", [Ground.DROP, Ground.CURB, Ground.STAIRS_UP, Ground.STAIRS_DOWN])
def test_level_ground_measured_up_to_a_change_past_the_edge_lets_the_stop_go(kind):
    c = _stopped_at_an_edge()
    assert not _blind(c, NOW + 1.0, 2.5, kind, seen_to=2.4).stop  # as a flat read to 2.4 m


# ---- an edge stop lets go once its own branch handles the hazard (#323 review)


def _run(c, reports, start, seconds):
    return [fed(c, reports, start + i / 10) for i in range(round(seconds * 10))]


def test_a_lone_stairs_down_at_the_edge_still_asks_once_both_sensors_see_them():
    c = DecisionCore(mount=BRAKES)
    first = fed(c, (ground(DEPTH, Ground.STAIRS_DOWN, 0.4),), NOW)  # the camera's report is late
    assert (first.stop, first.reason) == (True, "Stairs down ahead, stopping")
    out = _run(c, stairs_down(0.4), NOW + 0.1, 9.9)
    assert all(d.stop for d in out)
    asked = [NOW + 0.1 + i / 10 for i, d in enumerate(out) if d.reason == ASK_DOWN]
    assert asked and asked[0] <= NOW + 0.6 and out[-1].reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    d = fed(c, stairs_down(0.4), NOW + 10.1)
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Going down the stairs on tracks")


def test_a_lone_curb_at_the_edge_goes_onto_tracks_once_both_sensors_see_it():
    c = DecisionCore(mount=BRAKES)
    first = fed(c, (ground(DEPTH, Ground.CURB, 0.4),), NOW)
    assert (first.stop, first.reason) == (True, STEP_STOP)
    curb = (ground(CAM, Ground.CURB), ground(DEPTH, Ground.CURB, 0.4))
    d = _run(c, curb, NOW + 0.1, 9.9)[-1]
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Curb ahead, changing to tracks")


def test_after_a_yes_a_short_camera_lapse_at_the_edge_does_not_end_the_descent():
    c = DecisionCore(mount=BRAKES)
    assert fed(c, stairs_down(0.4), NOW).reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    assert _run(c, stairs_down(0.4), NOW + 0.1, 0.5)[-1].reason == "Going down the stairs on tracks"
    unknown = GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.4)  # no step: no riser known
    lapse = _run(c, (unknown,), NOW + 0.6, 0.6)
    assert lapse[-1].stop and lapse[-1].reason == "Stairs down ahead, stopping"
    # within a second: these stairs stay 0.4 m ahead while the chair drives on, and level more
    # than FLIGHT_RUN_M on from the yes they are another place, which is asked again (#318)
    d = _run(c, stairs_down(0.4), NOW + 1.2, 1.0)[-1]
    assert (d.mode, d.stop, d.reason) == (Mode.TRACKS, False, "Going down the stairs on tracks")


@pytest.mark.parametrize("misread", [Ground.CURB, Ground.STAIRS_UP])
def test_a_measured_drop_at_the_edge_is_not_turned_into_stairs_by_the_classifier(misread):
    """#323 re-review: a 3D camera DROP held at the edge, then the same edge misread as a step while
    the classifier says stairs down. The classifier is not the second sensor for a drop: the stop
    holds and a yes does not take the chair down."""
    c = DecisionCore(mount=BRAKES)
    drop = GroundReport(NOW, 0.9, DEPTH, Ground.DROP, 0.4, 0.75)
    for d in _run(c, (drop, ground(CAM, Ground.STAIRS_DOWN)), NOW, 0.5):
        assert (d.stop, d.reason) == (True, "Drop ahead, stopping")
    later = (ground(DEPTH, misread, 0.3), ground(CAM, Ground.STAIRS_DOWN))
    out = _run(c, later, NOW + 0.5, 3.0)
    assert all(d.stop for d in out) and all(d.reason != ASK_DOWN for d in out)
    c.on_command(Command.YES, 0.9)
    d = fed(c, later, NOW + 3.6)
    assert d.stop and d.reason != "Going down the stairs on tracks"


# ---- the Gazebo stairs-down check on main (30 Nov): stops at the top edge after the yes, and a pit
# asked about as stairs. Built from the runs' report logs (reports.csv), on the simulated chair


def _top_edge(c, start, seconds, classifier=Ground.STAIRS_UP, quiet_from=math.inf):
    """After the yes, on the way over the top edge as in run 6: the 3D camera's stairs down (0.17 m
    risers) 1.65 m ahead of it where the yes was given, nearer as the chair goes on, at 0 m once the
    edge is in its blind zone (0.8 m), with a curb at 0 m for 0.6 s on the way; the classifier's
    report every 0.27 s, stamped 0.35 s before it arrives (0.55 s old at times), until
    quiet_from."""
    t0, out = c.travelled_m, []
    for i in range(round(seconds * 10)):
        at = start + i / 10
        if (i * 10) % 27 < 10 and at < quiet_from:  # one every 0.27 s
            c.on_ground(GroundReport(at - 0.35, 0.63, CLS, classifier))
        moved = c.travelled_m - t0
        ahead = 1.65 - moved
        if 0.6 <= moved < 0.8:
            depth = GroundReport(at - 0.05, 0.9, DEPTH, Ground.CURB, 0.0, 0.18, 2.97)
        else:
            near = ahead if ahead >= 0.8 else 0.0
            depth = GroundReport(at - 0.05, 0.9, DEPTH, Ground.STAIRS_DOWN, near, 0.17, 2.8)
        c.on_ground(depth)
        c.on_motion(MotionReport(at, 0.9))
        out.append(c.tick(at))
    return out


def _yes_at_the_flight(c):
    """Asked 1.65 m before the flight, the yes, and the slides down: the time after."""
    for k in range(3):
        c.on_ground(GroundReport(NOW + k / 10, 0.63, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(NOW + k / 10, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.65, 0.17, 2.62))
        c.on_motion(MotionReport(NOW + k / 10, 0.9))
        d = c.tick(NOW + k / 10)
    assert d.reason == ASK_DOWN
    c.on_command(Command.YES, 0.9)
    for k in range(3, 30):  # the slides, 2.5 s, the chair still
        c.on_ground(GroundReport(NOW + k / 10, 0.63, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(NOW + k / 10, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.65, 0.17, 2.62))
        c.on_motion(MotionReport(NOW + k / 10, 0.9))
        assert not c.tick(NOW + k / 10).stop
    return NOW + 3.0


def test_at_the_top_edge_after_a_yes_a_late_classifier_report_does_not_stop_the_chair():
    """Runs 2, 6 and 10: each "Stairs down ahead, stopping" at the top edge came 0.20 to 0.39 s
    after the classifier's last report, with the 3D camera alone reading the flight 0 to 0.2 m from
    the tracks' front. The restarts counted travel the chair never made, the yes ended, and the
    drop held by the next such stop kept the hidden risers, read as a drop as the chair tipped,
    from being the stairs: the chair stopped pitched on the flight."""
    c = DecisionCore(mount=SIM)
    out = _top_edge(c, _yes_at_the_flight(c), 5.0)
    assert c.travelled_m > 1.5  # over the edge, short of tipping (about 2 m in Gazebo)
    assert all(not d.stop and d.mode == Mode.TRACKS for d in out), [d.reason for d in out]
    assert c.down_ok and out[-1].reason == "Going down the stairs on tracks"


def test_at_the_top_edge_after_a_yes_a_classifier_gone_quiet_or_saying_level_still_stops():
    """Late is not gone: with no classifier report for longer than max_age_s + hold_s the 3D
    camera's stairs down alone at the edge stop the chair, as before; one that says level ground
    stops it as soon as it is used (review of #318)."""
    c = DecisionCore(mount=SIM)
    start = _yes_at_the_flight(c)
    out = _top_edge(c, start, 6.0, quiet_from=start + 4.0)
    assert not any(d.stop for d in out[:40])
    assert any(d.stop and d.reason == "Stairs down ahead, stopping" for d in out[40:52])
    c = DecisionCore(mount=SIM)
    out = _top_edge(c, _yes_at_the_flight(c), 6.0, classifier=Ground.FLAT)
    assert any(d.stop and d.reason == "Stairs down ahead, stopping" for d in out)


def _pit(at, kind, metres, height, seen):
    return GroundReport(at, 0.9, DEPTH, kind, metres, height, seen)


def test_a_pit_read_past_where_the_ground_seen_ends_is_a_drop_there_not_stairs_to_ask_about():
    """Runs 4 and 8: on tracks, 2.5 m from a 0.65 m pit, the 3D camera saw the floor end 1.62 to
    1.67 m ahead and read the pit's far side 1 m further on, now as stairs down (0.16 to 0.21 m),
    now as a curb or a drop. With the classifier's stairs (it sees the flight beside) that was
    stairs down two sensors agree on: "Stairs down ahead. Say yes to go down on tracks", held for
    good by the edge latch. Read past where the ground ends, the change is a drop there."""
    c = DecisionCore(mount=SIM)
    seq = [  # run 4, 60.1 to 61.4 s, every 0.2 s: what the 3D camera said
        (Ground.CURB, 2.05, 0.08, 2.97),
        (Ground.FLAT, math.nan, math.nan, 1.67),
        (Ground.STAIRS_DOWN, 2.70, 0.21, 1.67),
        (Ground.CURB, 1.70, 0.16, 1.67),
        (Ground.CURB, 2.80, 0.19, 1.67),
        (Ground.STAIRS_DOWN, 2.70, 0.21, 1.67),
        (Ground.CURB, 2.75, 0.19, 1.67),
        (Ground.DROP, 2.70, 0.65, 1.62),
    ]
    for k, (kind, metres, height, seen) in enumerate(seq * 2):
        at = NOW + k / 5
        c.on_ground(GroundReport(at - 0.3, 0.62, CLS, Ground.STAIRS_UP))
        c.on_ground(_pit(at, kind, metres, height, seen))
        c.on_motion(MotionReport(at, 0.9))
        d = c.tick(at)
        assert d.reason != ASK_DOWN, k
        if metres >= seen + 0.3:
            own = c.ground_own[DEPTH]
            assert (own.ground, own.distance_m) == (Ground.DROP, seen)
    at = NOW + len(seq) * 2 / 5
    c.on_ground(GroundReport(at - 0.3, 0.62, CLS, Ground.STAIRS_UP))
    c.on_ground(_pit(at, Ground.STAIRS_DOWN, 1.7, 0.21, 0.6))  # nearer: the edge within the stop
    c.on_motion(MotionReport(at, 0.9))
    d = c.tick(at)
    assert (d.stop, d.reason) == (True, "Drop ahead, stopping")
    c.on_command(Command.YES, 0.9)  # no question was asked: a yes does nothing
    for k in range(1, 11):
        pit = _pit(0, Ground.DROP, 1.6, 0.65, 0.6)
        d = fed(c, (ground(CLS, Ground.STAIRS_UP), pit), at + k / 10)
        assert (d.stop, d.reason) == (True, "Drop ahead, stopping")


def test_a_flight_read_up_to_where_the_ground_seen_ends_is_still_stairs_down():
    """Of 1,285 stairs down the 3D camera read in the twelve runs, none were past where the ground
    it saw ended: on the way to the flight (1.65 m, ground seen to 2.62 m) it is still asked
    about."""
    c = DecisionCore(mount=SIM)
    c.on_ground(GroundReport(NOW, 0.63, CLS, Ground.STAIRS_UP))
    c.on_ground(_pit(NOW, Ground.STAIRS_DOWN, 1.65, 0.17, 2.62))
    c.on_motion(MotionReport(NOW, 0.9))
    assert c.tick(NOW).reason == ASK_DOWN


# ---- review of #336: the two guards no test held


@pytest.mark.parametrize(
    "said, late",
    [
        (Ground.STAIRS_UP, True),  # 0.7 s old: past max_age_s, within max_age_s + hold_s
        (Ground.CURB, True),
        (Ground.FLAT, False),  # level ground is a disagreement however late it came
        (Ground.UNKNOWN, False),
    ],
)
def test_only_a_late_step_from_the_other_sensor_counts_as_late(said, late):
    c = DecisionCore(mount=SIM)
    c.on_ground(GroundReport(NOW - 0.7, 0.63, CLS, said))
    c.on_motion(MotionReport(NOW, 0.9))
    c.tick(NOW)
    alone = GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.0, 0.17, 2.8)
    assert c._other_sensor_late(alone) is late
    c.on_ground(GroundReport(NOW + 0.1, 0.63, CLS, said))  # fresh: not late, whatever it says
    c.tick(NOW + 0.1)
    assert not c._other_sensor_late(alone)


def test_a_change_past_the_ground_seen_becomes_a_drop_of_unknown_depth():
    """The reported step belongs to whatever was read past the hole, not to the edge where the
    ground ends: kept, a 0.21 m stairs-down step would let the drop pass for a flight's riser
    (step_height_m <= down_drop_m, riser_max_m) after a yes."""
    c = DecisionCore(mount=SIM)
    c.on_ground(GroundReport(NOW, 0.9, DEPTH, Ground.STAIRS_DOWN, 2.7, 0.21, 1.67))
    own = c.ground_own[DEPTH]
    assert (own.ground, own.distance_m) == (Ground.DROP, 1.67)
    assert math.isnan(own.step_height_m) and math.isnan(c.ground[DEPTH].step_height_m)


# ---- #342: deep or unknown stairs down confirmed by the classifier after a yes


@pytest.mark.parametrize("gap_s", [0.3, 0.8, 1.2])
@pytest.mark.parametrize("step", [0.3, 0.6, 0.8])
def test_after_a_yes_the_classifier_never_makes_a_deep_stairs_down_a_flight(gap_s, step):
    """After the yes at a flight 1.65 m ahead, the 3D camera reads a 0.5 m drop 2 m ahead for
    gap_s, then the same place as stairs down with a step deeper than a riser; the classifier says
    stairs throughout. With it as the second sensor the report was never a drop, and the chair
    drove over the place (review of #340). It must stop short of it."""
    c = DecisionCore(mount=SIM)
    for k in range(30):
        t = NOW + k / 10
        c.on_ground(GroundReport(t, 0.63, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(t, 0.9, DEPTH, Ground.STAIRS_DOWN, 1.65, 0.17, 2.62))
        c.on_motion(MotionReport(t, 0.9))
        d = c.tick(t)
        if k == 2:
            assert d.reason == ASK_DOWN
            c.on_command(Command.YES, 0.9)
    at0, stopped_at = c.travelled_m, None
    for k in range(1, 80):
        t = NOW + 2.9 + k / 10
        left = 2.0 - (c.travelled_m - at0)
        assert left > 0.0, f"drove over the place ({gap_s} s, step {step})"
        c.on_ground(GroundReport(t, 0.63, CLS, Ground.STAIRS_UP))
        if k / 10 > gap_s:
            c.on_ground(GroundReport(t, 0.9, DEPTH, Ground.STAIRS_DOWN, left, step))
        else:
            c.on_ground(GroundReport(t, 0.9, DEPTH, Ground.DROP, left, 0.5))
        c.on_motion(MotionReport(t, 0.9))
        d = c.tick(t)
        if d.stop and stopped_at is None:
            stopped_at = left
    assert stopped_at is not None and stopped_at > 0.3, stopped_at
    assert d.stop and d.reason != "Going down the stairs on tracks"


# ---- a stop the node's monitor put in place of the decision (core_node), told to the core


def test_while_the_monitor_holds_the_chair_the_travel_is_only_its_braking():
    """The decision goes on, the host is sent a stop (on_override): the travel counted is the
    braking from the speed it went at, not 0.36 m/s for as long as the hold lasts. The decision
    itself is left as the tree chose it; a lower speed limit counts at that speed."""
    c, out = DecisionCore(mount=BRAKES), []
    for k in range(50):
        out.append(fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + k / 10))
        if k >= 10:
            c.on_override(True, 0.0)
    assert all(not d.stop and d.speed_limit == 1.0 for d in out)
    braking = BRAKES.travel_m(1.0)  # 0.72 m from 1.2 m/s, a little more in steps of 0.1 s
    assert c.travelled_m == pytest.approx(1.2 * 1.0 + braking, abs=0.07)
    at = c.travelled_m
    for k in range(50, 60):  # the hold ends: on at the decision's speed
        fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + k / 10)
    assert c.travelled_m - at == pytest.approx(1.2 * 0.9, abs=0.02)
    at = c.travelled_m
    for k in range(60, 70):  # slowed to 0.3 instead: 0.36 m/s
        fed(c, (ground(CAM, Ground.FLAT), ground(DEPTH, Ground.FLAT)), NOW + k / 10)
        c.on_override(False, 0.3)
    assert c.travelled_m - at == pytest.approx(0.1 * 1.2 + 0.9 * 0.36, abs=0.02)


@pytest.mark.parametrize("told", [True, False])
def test_at_the_top_edge_a_monitor_hold_does_not_end_the_yes_once_the_core_is_told(told):
    """Gazebo, 30 Nov (out_descend_main, run 10): after the yes the monitor stopped the chair at
    the top edge, with the flight 0.80 m from the 3D camera ("Monitor override, stairs down within
    the stop distance", 59.0 s). The core, not told, counted 1.6 m in the 4.4 s the chair was held
    (it moved about 0.2 m): the flight, still 0.8 m ahead, looked another place, the yes ended and
    the question came again. Told, the travel is the braking, and the yes holds."""
    c = DecisionCore(mount=SIM)
    start = _yes_at_the_flight(c)
    for k in range(24):  # on towards the edge until the flight is 0.80 m from the 3D camera
        at = start + k / 10
        ahead = max(0.8, 1.65 - c.travelled_m + c.down_yes_m)
        c.on_ground(GroundReport(at, 0.63, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, ahead, 0.17, 2.8))
        c.on_motion(MotionReport(at, 0.9))
        assert not c.tick(at).stop
    held_at = c.travelled_m
    for k in range(24, 68):  # held 4.4 s, the flight 0.80 m ahead all the while
        at = start + k / 10
        c.on_ground(GroundReport(at, 0.63, CLS, Ground.STAIRS_UP))
        c.on_ground(GroundReport(at, 0.9, DEPTH, Ground.STAIRS_DOWN, 0.8, 0.17, 2.8))
        c.on_motion(MotionReport(at, 0.9))
        c.tick(at)
        if told:
            c.on_override(True, 0.0)
    if told:
        assert c.travelled_m - held_at < 0.3  # 0.20 m of braking, in steps of 0.1 s
        assert c.down_ok and c.decision.reason == "Going down the stairs on tracks"
    else:  # as on main before: the travel the chair never made ends the yes
        assert c.travelled_m - held_at > 0.5
        assert not c.down_ok


@pytest.mark.parametrize("command", ["GO", "MANUAL", "TRACKS", "SPEED_UP"])
def test_a_command_with_nan_trust_is_not_taken(command):
    """#472: `trust < min_trust` is False for NaN, so a GO at NaN trust cleared a user stop, and a
    MANUAL handed control over, though every report with NaN trust is dropped (_ok)."""
    from mana_core.decision import Command, DecisionCore, Ground, GroundReport, Source

    c = DecisionCore()
    c.on_ground(GroundReport(0.0, 0.9, Source.DEPTH_CAMERA, Ground.FLAT))
    c.on_command(Command.STOP, 1.0)
    before = (c.stopped_by_user, c.automatic, c.user_mode, c.user_speed)
    c.on_command(Command[command], math.nan)
    assert (c.stopped_by_user, c.automatic, c.user_mode, c.user_speed) == before
    d = c.tick(0.1)
    assert d.stop and d.reason == "Stopped by you"


@pytest.mark.parametrize("pitch, roll", [(0.0, math.nan), (math.nan, 0.0), (math.nan, math.nan)])
def test_an_imu_reading_of_nan_does_not_let_a_tip_stop_go(pitch, roll):
    """#473: a NaN angle gave a tip margin of inf (min(inf, nan) is inf), and a tip-over stop was
    let go at once, at full speed. A NaN reading is no reading: the stop holds, as when the IMU
    goes silent."""
    from mana_core.decision import (
        TIP_STOP,
        DecisionCore,
        Ground,
        GroundReport,
        MotionReport,
        Mount,
        Source,
    )

    c = DecisionCore(mount=Mount(com_height_m=0.8, wheel_base_m=0.6, wheel_track_m=0.55))
    t = 0.0
    for _ in range(5):  # rolled 0.45 rad: tipping
        t += 0.1
        c.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
        c.on_motion(MotionReport(t, 1.0, 0.0, 0.45))
        d = c.tick(t)
    assert d.stop and d.reason == TIP_STOP
    for _ in range(10):
        t += 0.1
        c.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
        c.on_motion(MotionReport(t, 1.0, pitch, roll))
        d = c.tick(t)
        assert d.stop and d.reason == TIP_STOP, (round(t, 1), d)
    # and a real level reading lets it go
    for _ in range(3):
        t += 0.1
        c.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
        c.on_motion(MotionReport(t, 1.0, 0.0, 0.0))
        d = c.tick(t)
    assert not d.stop, d


def _stopped_then_clock_back(stop_at):
    """A run that drove on level ground to t=100 and was stopped by the user at stop_at, then the
    clock goes back to 0 (a world reset) and the 3D camera sees a drop 0.3 m ahead for 5 s."""
    from mana_core.decision import Command, DecisionCore, Ground, GroundReport, Mount, Source

    c = DecisionCore(mount=Mount(top_mps=1.0, reaction_s=0.2, decel_mps2=1.0))
    for i in range(1, 11):
        t = 90.0 + i
        if t == stop_at:
            c.on_command(Command.STOP, 1.0)
        c.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
        c.tick(t)
    base, t = c.travelled_m, 0.0
    for _ in range(50):
        t = round(t + 0.1, 1)
        c.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.DROP, 0.3, 0.5, 0.3))
        c.tick(t)
    return c, c.travelled_m - base, t


def test_a_clock_going_back_while_stopped_counts_no_travel():
    """#475: stopped_at stayed at the old run's time, ahead of the clock, and the negative time
    since the stop read as no stop: 5 s standing at a drop counted 4.9 m of travel, enough to pass
    a held edge. Stopped 5 s before the reset, it counts none; stopped at the reset itself, only
    the braking it was still doing (0.2 s reaction and 0.5 s at 1 m/s/s from 1 m/s: 0.7 m)."""
    _, went, _ = _stopped_then_clock_back(95.0)
    assert went == pytest.approx(0.0, abs=1e-9)
    _, went, _ = _stopped_then_clock_back(100.0)
    assert went <= 0.8


def test_a_clock_going_back_while_stopped_does_not_let_a_drop_stop_go():
    """#475: with the travel counted, the drop's held edge was passed on the level read at the
    edge, and the device drove on at 1.5 s."""
    from mana_core.decision import Ground, GroundReport, Source

    c, _, t = _stopped_then_clock_back(95.0)
    for _ in range(20):  # at the edge the 3D camera reads level to 1 m: its near view is blind
        t = round(t + 0.1, 1)
        c.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=1.0))
        d = c.tick(t)
        assert d.stop, (t, d)
