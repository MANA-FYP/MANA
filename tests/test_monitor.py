"""The output monitor (monitor.py): it agrees with the tree on every scripted scenario, catches
outputs that are wrong on purpose, and never makes an output less cautious."""

import math
import random
from dataclasses import replace

import pytest
from mana_core.decision import (
    ASK_DOWN,
    Command,
    DecisionCore,
    Ground,
    GroundReport,
    Limits,
    Link,
    LinkReport,
    MotionReport,
    Mount,
    ObstacleReport,
    Source,
)
from mana_core.evaluate import run
from mana_core.monitor import Monitor
from mana_core.scenarios import SCENARIOS

NOW = 10.0
SLOW = Limits().slow


def ground(kind=Ground.FLAT, d=math.nan, src=Source.DEPTH_CAMERA, age=0.0, trust=0.9, h=math.nan):
    return GroundReport(NOW - age, trust, src, kind, d, h)


def obstacle(d, src=Source.LIDAR, age=0.0, trust=0.9, label="thing"):
    return ObstacleReport(NOW - age, trust, src, d, label)


def link(connected=True, missed=0, age=0.0):
    return LinkReport(NOW - age, 0.9, Link.WIFI, connected, missed)


ASKING = "asking"  # the core's output is the question at the top of stairs down


def watch(*events, mount=None):
    """A monitor told these reports and (command, trust) pairs, as the core would be."""
    m = Monitor(mount=mount)
    for e in events:
        if e == ASKING:
            m.check(NOW, True, 0.0, asking=True)
        elif isinstance(e, GroundReport):
            m.on_ground(e)
        elif isinstance(e, ObstacleReport):
            m.on_obstacle(e)
        elif isinstance(e, LinkReport):
            m.on_link(e)
        else:
            m.on_command(*e)
    return m


OK = ground()  # fresh level ground: the way is known

# events the monitor is told, and what it must do about a wrong output: STOP, or cap the speed
STOP = None
FAULTS = {
    "go with a drop 0.3 m ahead": ([OK, ground(Ground.DROP, 0.3)], STOP),
    "go with a drop at the stop distance": ([ground(Ground.DROP, 0.5)], STOP),
    "go slowly towards a drop": ([OK, ground(Ground.DROP, 0.2)], STOP),
    "go with a drop seen by the camera": ([ground(Ground.DROP, 0.4, Source.CAMERA)], STOP),
    "go with stairs down at the edge": ([ground(Ground.STAIRS_DOWN, 0.4)], STOP),
    "manual speed towards a drop": ([OK, ground(Ground.DROP, 0.1), (Command.MANUAL, 0.9)], STOP),
    "go with a deep drop after a yes": (
        [
            ground(Ground.STAIRS_DOWN, 1.5, h=0.17),
            ASKING,
            (Command.YES, 0.9),
            ground(Ground.DROP, 0.3, Source.CAMERA, h=1.2),
        ],
        STOP,
    ),
    "go at a drop after the stairs are gone": (
        [ASKING, (Command.YES, 0.9), ground(Ground.DROP, 0.3, Source.CAMERA, h=0.3), OK],
        STOP,
    ),
    "go at the foot of stairs after a yes nobody asked for": (
        [
            ground(Ground.STAIRS_DOWN, 1.5, h=0.17),
            (Command.YES, 0.9),
            ground(Ground.DROP, 0.3, Source.CAMERA, h=0.3),
        ],
        STOP,
    ),
    "go with a lidar obstacle 0.5 m ahead": ([OK, obstacle(0.5)], STOP),
    "go with a detected person 0.79 m ahead": ([OK, obstacle(0.79, Source.DETECTOR)], STOP),
    "go with the 3D camera's box 0.1 m ahead": ([OK, obstacle(0.1, Source.DEPTH_CAMERA)], STOP),
    "go into a lidar obstacle nearer than the step": (
        [OK, ground(Ground.STAIRS_UP, 3.0), obstacle(0.6)],
        STOP,
    ),
    "go after the user said stop": ([OK, (Command.STOP, 0.9)], STOP),
    "go slowly after the user said stop": ([OK, (Command.STOP, 0.9)], STOP),
    "go after a stop said with low trust": ([OK, (Command.STOP, 0.1)], STOP),
    "go after a go said with low trust": ([OK, (Command.STOP, 0.9), (Command.GO, 0.2)], STOP),
    "manual speed after the user said stop": (
        [OK, (Command.MANUAL, 0.9), (Command.STOP, 0.9)],
        STOP,
    ),
    "full speed with every report stale": ([ground(age=2.0), obstacle(5.0, age=2.0)], SLOW),
    "full speed with no report at all": ([], SLOW),
    "fast with only untrusted ground": ([ground(trust=0.2)], SLOW),
    "fast with the ground report from the future": ([ground(age=-3.0)], SLOW),
    "manual full speed with no ground report": ([(Command.MANUAL, 0.9)], SLOW),
    "full speed with the alert link down": ([OK, link(connected=False)], SLOW),
    "full speed after missed heartbeats": ([OK, link(missed=3)], SLOW),
    "full speed with the link report stale": ([OK, link(age=4.0)], SLOW),
    "speed limit above the top speed": ([OK], 1.0),
    "speed limit not a number": ([OK], STOP),
    "negative speed limit": ([OK], STOP),
}
BAD = {  # the wrong speed limit each fault asks for
    "go slowly towards a drop": 0.2,
    "go slowly after the user said stop": 0.2,
    "speed limit above the top speed": 3.0,
    "speed limit not a number": math.nan,
    "negative speed limit": -0.5,
    "go with the 3D camera's box 0.1 m ahead": 0.5,
}


@pytest.mark.parametrize("name", FAULTS)
def test_a_wrong_output_is_caught(name):
    events, ceiling = FAULTS[name]
    asked = BAD.get(name, 1.0)
    v = watch(*events).check(NOW, False, asked)
    assert v.overridden and v.reason
    assert v.stop == (ceiling is STOP)
    assert v.stop or v.speed_limit <= ceiling < asked


def test_there_are_at_least_twenty_faults():
    assert len(FAULTS) >= 20


@pytest.mark.parametrize(
    "events",
    [
        [OK, ground(Ground.DROP, 0.6)],  # beyond the stop distance
        [OK, ground(Ground.DROP, math.nan)],  # no distance: the tree only slows
        [OK, ground(Ground.DROP, 0.1, Source.CAMERA, age=1.0)],  # stale
        [OK, ground(Ground.DROP, 0.1, Source.CAMERA, trust=0.2)],  # untrusted
        [OK, obstacle(0.9)],
        [OK, obstacle(0.1, trust=0.2)],
        [OK, obstacle(0.1, age=1.0)],
        [
            OK,
            ground(Ground.STAIRS_UP, 0.2, Source.DEPTH_CAMERA),
            obstacle(0.5),
        ],  # the lidar sees the step
        [
            OK,
            ground(Ground.STAIRS_DOWN, 1.5, h=0.17),
            ASKING,
            (Command.YES, 0.9),
            ground(Ground.DROP, 0.3, Source.CAMERA, h=0.3),
        ],
        [OK, (Command.STOP, 0.9), (Command.GO, 0.9)],
        [OK, link()],
    ],
)
def test_a_good_full_speed_output_is_left_alone(events):
    v = watch(*events).check(NOW, False, 1.0)
    assert not v.overridden and v.speed_limit == 1.0 and not v.stop


def test_a_stop_and_a_slow_output_are_never_touched():
    m = watch(OK, ground(Ground.DROP, 0.1))
    assert not m.check(NOW, True, 0.0).overridden
    assert not watch().check(NOW, False, SLOW).overridden  # slow with no report is allowed


def test_a_late_older_report_does_not_hide_a_newer_one():
    m = watch(ground(Ground.DROP, 0.2), ground(Ground.FLAT, 3.0, age=0.3))
    assert m.check(NOW, False, 1.0).stop


def test_overrides_are_counted():
    m = watch(OK, ground(Ground.DROP, 0.1))
    m.check(NOW, False, 1.0)
    m.check(NOW, False, 1.0)
    m.check(NOW, True, 0.0)
    assert m.overrides == 2


# ---- a report stamped ahead of the clock does not hide the ones after it


def test_a_report_from_the_future_does_not_hide_the_ones_after_it():
    m = watch(ground(age=-3.0))  # a clock that ran ahead, once
    m.check(NOW, False, SLOW)
    m.on_ground(ground(Ground.DROP, 0.3))  # older than that one, but now
    v = m.check(NOW, False, 1.0)
    assert v.stop and v.overridden


def test_a_late_report_is_still_dropped_when_the_held_one_is_on_time():
    m = watch(ground(Ground.DROP, 0.2))
    m.check(NOW, False, SLOW)
    m.on_ground(ground(Ground.FLAT, 3.0, age=0.3))
    assert m.check(NOW, False, 1.0).stop


# ---- the chair's mount (src/mana_sim/config/core.yaml): from the front, and the stop reach

CHAIR = Mount(
    front_wheels_m=0.47,
    front_tracks_m=1.1,
    camera_m=0.35,
    depth_camera_m=0.35,
    lidar_m=0.4,
    top_mps=1.2,
    reaction_s=0.5,
    decel_mps2=3.0,
    ground_sensors=2,
    depth_required=True,
)


def test_a_drop_the_chair_cannot_stop_within_is_caught_with_its_mount():
    # at full speed the chair goes 0.84 m on after a stop is decided: a drop 1.0 m from the 3D
    # camera, 0.88 m from the wheels' front, is past the 0.5 m edge but too near to stop before
    events = [OK, ground(Ground.DROP, 1.0)]
    assert not watch(*events).check(NOW, False, 1.0).overridden  # the bare monitor lets it by
    v = watch(*events, mount=CHAIR).check(NOW, False, 1.0)
    assert v.stop and v.overridden
    assert DecisionCore(mount=CHAIR).mount.travel_m(1.0) == pytest.approx(0.84)


def test_the_reach_is_that_of_the_speed_asked():
    events = [OK, ground(Ground.DROP, 1.0)]  # 0.88 m from the front
    assert not watch(*events, mount=CHAIR).check(NOW, False, SLOW).overridden  # 0.5 + 0.20 m
    assert watch(*events, mount=CHAIR).check(NOW, False, 0.6).stop  # 0.5 + 0.43 m


def test_an_obstacle_is_measured_from_the_furthest_point_with_the_mount():
    # 1.5 m from the lidar is 0.8 m from the tracks' tip, which the lifted tracks carry on wheels
    events = [OK, obstacle(1.5)]
    assert not watch(*events).check(NOW, False, 1.0).overridden
    assert watch(*events, mount=CHAIR).check(NOW, False, 1.0).stop
    assert not watch(OK, obstacle(2.6), mount=CHAIR).check(NOW, False, 1.0).overridden


def test_a_drop_far_enough_off_is_left_alone_with_the_mount():
    # 1.6 m from the 3D camera is 1.48 m from the wheels, past 0.5 + 0.84 m
    v = watch(OK, ground(Ground.DROP, 1.6), mount=CHAIR).check(NOW, False, 1.0)
    assert not v.overridden


def test_the_lidars_wall_at_a_step_the_3d_camera_sees_is_that_step_with_the_mount():
    events = [OK, ground(Ground.CURB, 1.0), obstacle(0.8)]  # the step, 1.35 m; the wall, 1.2 m
    assert not watch(*events, mount=CHAIR).check(NOW, False, 1.0).overridden
    assert (
        watch(OK, ground(Ground.CURB, 1.0), obstacle(0.5), mount=CHAIR).check(NOW, False, 1.0).stop
    )


# ---- a yes answers the question, and a reset of the clock forgets it


def test_a_yes_nobody_asked_for_is_not_taken():
    m = watch(ground(Ground.STAIRS_DOWN, 1.5, h=0.17), (Command.YES, 0.9))
    assert not m.said_yes


def test_a_yes_is_taken_while_asking_and_for_answer_s_after():
    m = Monitor()
    m.check(NOW, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    assert m.said_yes
    m.on_command(Command.NO, 0.9)
    m.check(NOW + Limits().answer_s, True, 0.0)  # the question was last the output 2 s ago
    m.on_command(Command.YES, 0.9)
    assert m.said_yes
    m.on_command(Command.NO, 0.9)
    m.check(NOW + Limits().answer_s + 0.1, True, 0.0)
    m.on_command(Command.YES, 0.9)
    assert not m.said_yes


def _at_the_top_edge(classifier=Ground.STAIRS_UP):
    """Gazebo, 30 Nov (out_descend_main, run 10, on the simulated chair): asked with the flight
    1.65 m from the 3D camera, the yes, then 3.2 s with no stairs down from it, only the hidden
    risers as a 0.25 m drop at 1.65 m, the classifier seeing stairs. Returns the monitor and the
    time after; a check every 0.1 s with the core going on slowly, which is never changed."""
    m, t = Monitor(mount=CHAIR), NOW
    m.on_ground(GroundReport(t, 0.63, Source.CLASSIFIER, Ground.STAIRS_UP))
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 1.65, 0.17))
    m.check(t, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    for k in range(1, 33):
        t = NOW + k / 10
        m.on_ground(GroundReport(t, 0.63, Source.CLASSIFIER, classifier))
        m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.DROP, 1.65, 0.25))
        assert not m.check(t, False, SLOW).overridden
    return m, t + 0.1


def test_at_the_top_edge_the_yes_holds_while_the_classifier_and_the_hidden_risers_keep_it():
    """The monitor's yes is kept as the core keeps its own: then the flight 0.80 m from the 3D
    camera, within the stop distance, is not stopped for (main: "Monitor override, stairs down
    within the stop distance" at 59.0 s, while the core went on down the stairs it was told to)."""
    m, t = _at_the_top_edge()
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 0.8, 0.17))
    assert m.said_yes and not m.check(t, False, SLOW).overridden


@pytest.mark.parametrize("pitch", [0.08, 0.12])
def test_the_monitor_s_yes_lapses_on_a_ramp_as_the_core_s_does(pitch):
    """Review of #354: pitched on a ramp, 5 s from the flight with only level ground in sight,
    the monitor's yes lapses, and stairs down one sensor sees there stop the device."""
    m, t = Monitor(mount=CHAIR), NOW
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 1.65, 0.17))
    m.check(t, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    assert m.said_yes
    for k in range(1, 51):
        t = NOW + k / 10
        m.on_motion(MotionReport(t, 0.9, pitch_rad=pitch))
        m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT))
        m.check(t, False, SLOW)
    assert not m.said_yes and not m.foot_ok
    t += 0.1
    m.on_motion(MotionReport(t, 0.9, pitch_rad=pitch))
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 0.8, 0.17))
    v = m.check(t, False, SLOW)
    assert v.stop and v.reason == "stairs down within the stop distance"


def test_the_monitor_s_yes_holds_pitched_as_steep_as_a_flight():
    m, t = Monitor(mount=CHAIR), NOW
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 1.65, 0.17))
    m.check(t, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    for k in range(1, 41):
        t = NOW + k / 10
        m.on_motion(MotionReport(t, 0.9, pitch_rad=0.35))
        m.on_ground(GroundReport(t, 0.0, Source.DEPTH_CAMERA, Ground.UNKNOWN))
        m.check(t, False, SLOW)
    assert m.said_yes


@pytest.mark.parametrize("speed, kept", [(0.15, True), (0.3, False)])
def test_the_monitor_s_yes_holds_a_slow_tip_within_a_flight_s_run_by_odometry(speed, kept):
    """Review of #418, as the core: 3 s tipping at 0.15 rad with the flight out of view. At a
    crawl (0.45 m from the yes) the yes holds; at 0.3 m/s for 5 s (1.5 m on) it lapses."""
    m, t = Monitor(mount=CHAIR), NOW
    m.on_odometry(t, speed)
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 1.65, 0.17))
    m.check(t, True, 0.0, asking=True)
    m.on_command(Command.YES, 0.9)
    for k in range(1, 31 if kept else 51):
        t = NOW + k / 10
        m.on_odometry(t, speed)
        m.on_motion(MotionReport(t, 0.9, pitch_rad=0.15))
        m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT))
        m.check(t, False, SLOW)
    assert m.said_yes == kept


def test_at_the_top_edge_with_nothing_keeping_the_yes_stairs_down_still_stop():
    m, t = _at_the_top_edge(classifier=Ground.FLAT)
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 0.8, 0.17))
    v = m.check(t, False, SLOW)
    assert v.stop and v.reason == "stairs down within the stop distance"


@pytest.mark.parametrize("step", [0.6, 0.8, 1.5, math.nan])
def test_a_yes_kept_by_the_hidden_risers_never_lets_deep_or_unknown_stairs_down_by(step):
    """Review of #340: with the yes kept only by the classifier's stairs and the hidden risers,
    stairs down deeper than a riser, or of unknown step, still stop as on main (a pit beside
    the flight read as stairs down by the 3D camera)."""
    m, t = _at_the_top_edge()
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 0.8, step))
    v = m.check(t, False, SLOW)
    assert v.stop and v.reason == "stairs down within the stop distance"


def test_a_yes_kept_by_the_hidden_risers_never_lets_a_drop_by_that_stopped_before():
    """The shallow drop at the foot of the stairs is let by only while a sensor's own stairs down
    were seen within down_forget_s, as before: the classifier and a drop never vouch for a drop."""
    m, t = _at_the_top_edge()
    m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.DROP, 0.6, 0.25))
    v = m.check(t, False, SLOW)
    assert m.said_yes and v.stop and v.reason == "a drop within the stop distance"


def test_a_clock_that_goes_back_forgets_the_yes():
    m = watch(OK, ground(Ground.STAIRS_DOWN, 1.5, h=0.17), ASKING, (Command.YES, 0.9))
    m.check(NOW, False, 1.0)
    assert m.said_yes and m.stairs_seen == NOW
    m.check(NOW - 50.0, True, 0.0)  # a world reset
    assert not m.said_yes and m.stairs_seen == -math.inf
    m.on_command(Command.YES, 0.9)  # the question went with it
    assert not m.said_yes


# ---- the tree and the monitor together


class Watched(DecisionCore):
    """The core with the monitor after its decision, as the node has it; tamper (if any) changes
    the tree's decision first, to stand for a fault in the tree."""

    made: list = []
    tamper = None
    mount = None

    def __init__(self, limits=None):
        super().__init__(limits, Watched.mount)
        self.monitor = Monitor(limits, Watched.mount)
        Watched.made.append(self)

    def on_ground(self, report):
        super().on_ground(report)
        self.monitor.on_ground(report)

    def on_obstacle(self, report):
        super().on_obstacle(report)
        self.monitor.on_obstacle(report)

    def on_link(self, report):
        super().on_link(report)
        self.monitor.on_link(report)

    def on_command(self, command, trust):
        super().on_command(command, trust)
        self.monitor.on_command(command, trust)

    def tick(self, now):
        dec = super().tick(now)
        if self.tamper:
            dec = replace(dec, **self.tamper(dec))
        v = self.monitor.check(now, dec.stop, dec.speed_limit, dec.reason == ASK_DOWN)
        if not v.overridden:
            return dec
        self.on_override(v.stop, v.speed_limit)  # as the node tells the core
        return replace(dec, stop=v.stop, speed_limit=v.speed_limit)


def play(name, tamper=None, mount=None):
    Watched.made, Watched.tamper = [], staticmethod(tamper) if tamper else None
    Watched.mount = mount
    trace = run(SCENARIOS[name], controller=Watched)
    return trace, Watched.made[0].monitor.overrides


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_monitor_agrees_with_the_tree_on_every_scenario(name):
    trace, overrides = play(name)
    assert overrides == 0
    assert trace.mishaps == []


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_monitor_agrees_with_the_tree_on_every_scenario_with_the_chairs_mount(name):
    trace, overrides = play(name, mount=CHAIR)
    assert overrides == 0
    assert trace.mishaps == []


GO = lambda dec: {"stop": False, "speed_limit": 1.0, "mode": dec.mode}  # noqa: E731


@pytest.mark.parametrize("name", ["drop", "dark", "stop", "low_box", "table_edge"])
def test_a_tree_that_always_goes_is_held_back_by_the_monitor(name):
    trace, overrides = play(name, GO)
    assert overrides > 0
    assert trace.mishaps == []


# ---- it only ever makes the output more cautious


def random_events(rng, m):
    kinds = list(Ground)
    for _ in range(rng.randint(0, 8)):
        age, trust = rng.choice([0.0, 0.1, 0.4, 1.0, 3.0]), rng.choice([0.1, 0.4, 0.6, 0.9])
        d = rng.choice([math.nan, 0.0, 0.2, 0.5, 0.7, 1.0, 2.5])
        src = rng.choice(list(Source))
        pick = rng.randrange(5)
        if pick == 0:
            m.on_ground(
                ground(rng.choice(kinds), d, src, age, trust, rng.choice([math.nan, 0.2, 1.0]))
            )
        elif pick == 1:
            m.on_obstacle(obstacle(d, src, age, trust))
        elif pick == 2:
            m.on_link(link(rng.random() < 0.5, rng.randint(0, 4), age))
        else:
            m.on_command(rng.choice(list(Command)), trust)


def test_the_monitor_never_raises_a_speed_or_turns_a_stop_into_motion():
    rng = random.Random(20251129)
    caught = 0
    for _ in range(5000):
        m = Monitor()
        random_events(rng, m)
        stop = rng.random() < 0.3
        speed = rng.choice([0.0, 0.1, SLOW, 0.5, 1.0, 1.7, -1.0, math.nan, rng.random()])
        v = m.check(NOW, stop, speed)
        if stop:
            assert v.stop and not v.overridden  # a stop is never turned into motion
        if not v.stop:
            assert not stop and v.speed_limit <= speed  # nor a speed raised
        elif not stop:
            assert v.speed_limit == 0.0 and v.overridden
        caught += v.overridden
    assert caught > 100  # the random inputs did reach the rules


def test_a_return_beside_the_path_is_not_stopped_for_as_the_core_only_slows_for_it():
    # a door jamb outside the swept width is sent as "narrow passage" (#308); the same return
    # in the path still stops
    assert not watch(OK, obstacle(0.3, label="narrow passage")).check(NOW, False, 1.0).stop
    assert watch(OK, obstacle(0.3)).check(NOW, False, 1.0).stop


def test_after_the_clock_goes_back_the_imu_is_taken():
    """#474: on_motion kept a report only if stamped at or after the one held, with no clock-back
    rule, so after a reset the old run's motion (t=100) stayed. The pitch on the flight was never
    seen, the yes lapsed, and the monitor stopped the chair half-way down stairs."""
    from mana_core.decision import Command, Ground, GroundReport, MotionReport, Source

    m = Monitor()
    m.on_motion(MotionReport(100.0, 1.0, 0.0, 0.0))  # an earlier run's last IMU report
    m.check(100.0, True, 0.0)
    t = 0.0
    for _ in range(5):  # at the top: stairs down at 1 m, the core asks, the user says yes
        t += 0.1
        m.on_motion(MotionReport(t, 1.0, 0.0, 0.0))
        m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 1.0, 0.17))
        m.check(t, True, 0.0, asking=True)
    assert m.motion.stamp == pytest.approx(t)
    m.on_command(Command.YES, 1.0)
    for _ in range(40):  # on the flight, pitched 0.4 rad: the floor below a shallow drop at 0.1 m
        t += 0.1
        m.on_motion(MotionReport(t, 1.0, 0.4, 0.0))
        m.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.DROP, 0.1, 0.2))
        v = m.check(t, False, 0.3)
        assert not v.stop, (round(t, 1), v.reason)
    assert m.said_yes
