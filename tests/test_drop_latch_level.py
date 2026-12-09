"""A held drop stop lets go when two sensors of their own read level ground at its edge (#525).

Gazebo, 9 Dec (g7's candidate B, reports.csv sim 48.8 to 64): after a new start the SAHARA chair
stood on its tracks while its arms came up, and its cliff line, leaning with the chassis, read a
drop 0.37 m ahead for 3 s. On its wheels every report was level: the cliff line FLAT, the 3D
camera STAIRS_UP 1.10 m on (the flight up), the classifier STAIRS_UP. "Drop ahead, stopping" held
for good: the drop's edge (DecisionCore._edge) lets go only when the 3D camera measures ground
EDGE_CLEAR_M past it, and past a flight up it never does."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mana_core.decision import Ground, GroundReport, MotionReport, Source  # noqa: E402
from mana_core.two_way import TwoWayCore  # noqa: E402
from test_close_approach import sahara_limits, sahara_mount  # noqa: E402

DROP = "Drop ahead, stopping"
DT = 0.1


def g(source, kind, dist=math.nan, trust=0.9, step=math.nan, seen=math.nan):
    return (source, kind, dist, trust, step, seen)


# B's reports, ahead, at 10 Hz
LEANING = [
    g(Source.CLIFF, Ground.DROP, 0.37),
    g(Source.DEPTH_CAMERA, Ground.UNKNOWN, trust=0.0),
    g(Source.CLASSIFIER, Ground.STAIRS_UP, trust=0.62),
]
ON_WHEELS = [
    g(Source.CLIFF, Ground.FLAT),
    g(Source.DEPTH_CAMERA, Ground.STAIRS_UP, 1.10, step=0.18, seen=1.10),
    g(Source.CLASSIFIER, Ground.STAIRS_UP, trust=0.62),
]


def replay(first, then, first_s=3.1, then_s=30.0):
    """SAHARA's core, standing level, fed first for first_s and then for then_s: the reasons."""
    mount = sahara_mount(ground_sensors=3)
    core = TwoWayCore(sahara_limits(), mount, mount)
    t, reasons = 100.0, []
    for k in range(round((first_s + then_s) / DT)):
        t += DT
        core.on_motion(MotionReport(t, 1.0, 0.0, 0.0))
        for source, kind, dist, trust, step, seen in first if k * DT < first_s else then:
            core.on_ground(GroundReport(t, trust, source, kind, dist, step, seen))
        for source in (Source.CLIFF, Source.DEPTH_CAMERA, Source.CLASSIFIER):
            core.on_ground(GroundReport(t, 0.9, source, Ground.FLAT), True)
        reasons.append(core.tick(t).reason)
    return reasons


def held_at_end(reasons, last_s=5.0) -> bool:
    return all(r == DROP for r in reasons[-round(last_s / DT) :])


def test_bs_false_drop_lets_go_once_the_cliff_line_and_the_3d_camera_read_level():
    reasons = replay(LEANING, ON_WHEELS)
    assert reasons[30] == DROP  # the drop itself stops the chair
    after = reasons[31:]
    let_go = next(i for i, r in enumerate(after) if r != DROP)
    assert let_go * DT <= 2.0  # within hold_s of the last drop report
    assert DROP not in after[let_go:]


def test_one_sensor_reading_level_keeps_the_drop():
    # the classifier gives no place: the cliff line and the classifier alone are not two
    no_depth = [ON_WHEELS[0], g(Source.DEPTH_CAMERA, Ground.UNKNOWN, trust=0.0), ON_WHEELS[2]]
    assert held_at_end(replay(LEANING, no_depth))
    # the 3D camera reads level ground to the flight, the cliff line still a drop: a real drop
    still_drop = [LEANING[0], ON_WHEELS[1], ON_WHEELS[2]]
    assert held_at_end(replay(LEANING, still_drop))
    # stairs down at the edge to the 3D camera, the cliff line flat
    down = [ON_WHEELS[0], g(Source.DEPTH_CAMERA, Ground.STAIRS_DOWN, 0.6, step=0.18, seen=0.6)]
    assert held_at_end(replay(LEANING, down))


def test_the_3d_camera_must_have_measured_level_ground_past_the_edge():
    # a step up read just at the edge: no level ground measured past it
    short = [ON_WHEELS[0], g(Source.DEPTH_CAMERA, Ground.STAIRS_UP, 0.45, step=0.18, seen=0.45)]
    assert held_at_end(replay(LEANING, short))
    # untrusted, or its report stale
    untrusted = [ON_WHEELS[0], g(Source.DEPTH_CAMERA, Ground.STAIRS_UP, 1.10, trust=0.2, seen=1.1)]
    assert held_at_end(replay(LEANING, untrusted))
    stale = [ON_WHEELS[0]]  # no 3D camera report after the drop
    assert held_at_end(replay(LEANING, stale))


def test_a_kerb_the_3d_camera_read_keeps_its_own_rule():
    """An edge the 3D camera put there (a kerb 0.8 m on) is not one the cliff line looks at: the
    cliff line's flat floor under the chair says nothing of it, and only ground measured
    EDGE_CLEAR_M past it lets go, as before."""
    kerb = [g(Source.DEPTH_CAMERA, Ground.DROP, 0.8, step=0.15, seen=0.8), ON_WHEELS[0]]
    level_short = [ON_WHEELS[0], g(Source.DEPTH_CAMERA, Ground.FLAT, seen=1.2)]
    assert held_at_end(replay(kerb, level_short))
    level_far = [ON_WHEELS[0], g(Source.DEPTH_CAMERA, Ground.FLAT, seen=3.0)]
    assert not held_at_end(replay(kerb, level_far))  # the old rule still lets it go
