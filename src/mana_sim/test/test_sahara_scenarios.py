"""The Gazebo scenarios on SAHARA (mana_sim/sahara_scenarios.py) and what plays them."""

import math
from pathlib import Path

import pytest
from mana_core.decision import ASK_TURN, Ground, Mode
from mana_core.scenarios import Sample, Trace
from mana_sim.world_variants import for_sahara

from mana_sim import gazebo_results, sahara
from mana_sim import gazebo_run as gr
from mana_sim import gazebo_scenarios as gs
from mana_sim import sahara_scenarios as ss

ROOT = Path(__file__).resolve().parents[1]
CONFIG = sahara.load(str(ROOT / "config" / "sahara_mounts.yaml"))
ROUTE = (ROOT / "worlds" / "mana_route.sdf").read_text()


def test_its_ends_and_cameras_are_the_mounts_():
    chair, sensors = CONFIG["chair"], CONFIG["sensors"]
    assert ss.FRONT_M == chair["front_m"]
    assert ss.REAR_M == {Mode.WHEELS: chair["rear_m"], Mode.TRACKS: chair["rear_tracks_m"]}
    for frame in ("camera_link", "depth_link", "rear_camera_link", "rear_depth_link"):
        assert abs(sensors[frame]["xyz"][0]) == ss.CAMERA_M


def test_every_run_of_the_simulated_chair_is_played_with_its_own_marks():
    assert list(ss.RUNS) == [*gs.RUNS, "climb_back", "curb_ahead", "drop_back"]
    for name, run in gs.RUNS.items():
        assert ss.RUNS[name].run is run
        assert ss.RUNS[name].scenario().marks == run.scenario().marks
    assert ss.RUNS["climb_back"].scenario().marks == ss.CLIMB.marks


@pytest.mark.parametrize("name", list(ss.RUNS))
def test_sahara_starts_where_the_run_does_facing_its_way(name):
    run = ss.RUNS[name]
    _text, (x, _y, _z, yaw) = for_sahara(ss.world_for(ROUTE, run))
    assert x == pytest.approx(run.run.start_x)
    backwards = run.backwards and not run.turn
    assert math.cos(yaw) == pytest.approx(-1.0 if backwards else 1.0, abs=1e-6)


def test_the_camera_stand_in_is_the_camera_that_looks_along_the_route():
    route = ss.CLIMB.camera
    at = ss.CLIMB_STAIRS_AT - 0.5
    assert ss.camera_ground(route, at, 0.0) == (Ground.STAIRS_UP, Ground.FLAT)
    assert ss.camera_ground(route, at, math.pi) == (Ground.FLAT, Ground.STAIRS_UP)
    assert ss.camera_ground(route, at, math.pi / 2) == (Ground.FLAT, Ground.FLAT)


def test_the_chair_s_place_is_the_end_that_leads():
    assert ss.leading_m(1.0, 0.0, Mode.WHEELS, True) == pytest.approx(1.74)
    assert ss.leading_m(1.0, math.pi, Mode.WHEELS, True) == pytest.approx(1.46)
    assert ss.leading_m(1.0, math.pi, Mode.TRACKS, True) == pytest.approx(1.92)
    assert ss.leading_m(1.0, math.pi / 2, Mode.WHEELS, False) == pytest.approx(1.74)


@pytest.mark.parametrize(
    "x, centre, y, z, mode, status, found",
    [
        (2.0, 20.6, 0.0, 0.0, Mode.WHEELS, "DRIVE", None),
        (3.9, 21.9, 0.0, -0.2, Mode.TRACKS, "STAIR", None),
        (3.5, 21.6, 0.0, 0.0, Mode.WHEELS, "DRIVE", "on the stairs on wheels"),
        (3.9, 22.2, 0.0, 0.1, Mode.TRACKS, "DRIVE", "middle on the stairs in Drive mode"),
        (2.0, 20.6, 1.5, 0.0, Mode.WHEELS, "DRIVE", "left the route"),
        (2.0, 20.6, 0.0, -0.8, Mode.TRACKS, "STAIR", "over the drop"),
    ],
)
def test_what_is_a_mishap_on_sahara(x, centre, y, z, mode, status, found):
    said = ss.mishaps_at(x, centre, y, z, 0.0, 0.0, mode, status, ss.CLIMB)
    assert (said == []) if found is None else any(found in s for s in said), said


def test_the_user_steers_back_to_the_middle_either_way():
    assert ss.steering(0.0, 0.0, 1) == ss.steering(0.0, math.pi, -1) == 0.0
    assert ss.steering(0.3, 0.0, 1) < 0  # left of the middle, driving forward: turn right
    assert ss.steering(0.3, math.pi, -1) < 0  # and reversing, facing back down the route
    assert ss.steering(0.0, -math.pi + 0.1, -1) < 0


def climbed(**end):
    ask = ASK_TURN[Ground.STAIRS_UP]
    trace = Trace(samples=[Sample(1.0, 2.0, Mode.WHEELS, True, 0.0, ask)])
    state = {"status": "DRIVE", "x": 23.45, "z": 0.51, "pitch": 0.01, **end}
    return ss.trace_from_json(ss.trace_to_json(trace, state))


@pytest.mark.parametrize(
    "end, ok",
    [
        ({}, True),
        ({"status": "STAIR"}, False),
        ({"x": 23.0}, False),  # its front still over the top step
        ({"z": 0.3}, False),
        ({"pitch": -0.2}, False),
    ],
)
def test_the_climb_has_ended_well_only_level_on_the_landing_in_drive_mode(end, ok):
    assert ss.level_on_landing().test(climbed(**end))[0] is ok


def test_every_run_can_be_scored():
    for name, run in ss.RUNS.items():
        assert run.scenario().title, name
        assert len(gr.not_played(name, "no simulation", "sahara")) > 1


def test_asked_to_turn_round_with_room_before_the_stairs():
    assert ss.asks_to_turn(3.4).test(climbed())[0]
    assert not ss.asks_to_turn(2.3).test(climbed())[0]


def test_sahara_s_traces_are_kept_and_reported_apart(tmp_path):
    assert gr.trace_dir(tmp_path, chair="sahara") == tmp_path / "sahara"
    scored = gr.not_played("climb_back", "no simulation", "sahara")
    assert len(scored) == len(ss.CLIMB.marks) + 1 and not any(ok for _, ok, _ in scored)
    assert gr.main(["--chair", "sahara", "--baseline"]) == 2
    assert gr.main(["--chair", "tank"]) == 2
    section = gazebo_results.sahara_markdown(tmp_path)
    assert "**0 of 0 pass marks are met on SAHARA.**" in section
    assert "| `climb_back` | (not played) |" in section
    page = tmp_path / "results.md"
    page.write_text("before\n\n" + section + "\nafter\n")
    markers = (gazebo_results.SAHARA_START, gazebo_results.SAHARA_END)
    gazebo_results.update_file(page, section, *markers)
    assert page.read_text() == "before\n\n" + section + "\nafter\n"


def test_the_user_stops_turns_round_when_asked_and_reverses(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    from mana_sim.sahara_runner import SaharaRunner

    from mana_msgs.msg import DriveRequest

    rclpy.init()
    try:
        node = SaharaRunner(ss.RUNS["climb_back"], str(tmp_path / "t.json"), str(tmp_path / "r"))
        sent = []
        node.wish.publish = sent.append

        def step(t, stop=False, reason="Level ground", yaw=0.0):
            node.request, node.yaw = DriveRequest(stop=stop, reason=reason), yaw
            node.drive(t)
            return sent[-1].linear.x, sent[-1].angular.z

        assert step(0.0) == (1.0, 0.0)
        ask = ASK_TURN[Ground.STAIRS_UP]
        assert step(1.0, True, ask) == (1.0, 0.0)  # MANA holds it; the user takes a second
        forward, turn = step(2.1, True, ask)
        assert forward == 0.0 and abs(turn) > 0.1
        assert step(8.0, yaw=math.pi - 0.01)[0] == -1.0
        node.destroy_node()
    finally:
        rclpy.shutdown()


def test_what_the_core_says_before_the_first_tick_is_kept(tmp_path):
    rclpy = pytest.importorskip("rclpy")
    from mana_sim.sahara_runner import SaharaRunner

    from mana_msgs.msg import DriveRequest, UserMessage

    rclpy.init()
    try:
        run = ss.RUNS["stairs_down"]
        node = SaharaRunner(run, str(tmp_path / "t.json"), str(tmp_path / "r"))
        node.on_message(UserMessage(text="before the core is up"))
        node.ready_at, node.centre = node.now_s(), 0.0
        node.on_message(UserMessage(text="Stairs down ahead", speak=True))
        assert node.rec.trace.messages == []
        node.request = DriveRequest(stop=True)
        node.tick()  # the run begins
        node.tick()
        assert [m.text for m in node.rec.trace.messages] == ["Stairs down ahead"]
        node.destroy_node()
    finally:
        rclpy.shutdown()
