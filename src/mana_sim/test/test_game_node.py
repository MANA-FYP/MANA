"""The game node (mana_sim.game_node) with ROS, Gazebo and the web server stubbed out: the MANA
switch, "go to" and its stops, the websocket loop, bad input from the page; and the launch file's
isolation from other robots and simulations."""

import asyncio
import importlib
import importlib.util
import io
import json
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import yaml
from mana_sim.floor_graph import FloorGraph

from mana_sim import game as g
from mana_sim import game_map as gm

MAPS = Path(__file__).resolve().parents[1] / "config" / "campus5"
GRAPH = FloorGraph.load(MAPS)
DEST = yaml.safe_load((MAPS / "destinations.yaml").read_text())
LEVELS = {int(k): v for k, v in DEST["levels"].items()}

STUBBED = [
    "rclpy", "rclpy.executors", "rclpy.node", "rclpy.qos",
    "geometry_msgs", "geometry_msgs.msg", "std_msgs", "std_msgs.msg", "mana_msgs", "mana_msgs.msg",
    "gz", "gz.msgs10", "gz.msgs10.boolean_pb2", "gz.msgs10.entity_factory_pb2",
    "gz.msgs10.entity_pb2", "gz.msgs10.image_pb2", "gz.msgs10.odometry_pb2", "gz.msgs10.pose_pb2",
    "gz.transport13", "aiohttp", "cv2", "nav_msgs", "nav_msgs.msg",
]  # fmt: skip


class FakeNode:
    log = mock.MagicMock()

    def get_logger(self):
        return self.log

    def get_clock(self):
        return mock.MagicMock()


class Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)

    def last(self) -> tuple:
        return self.msgs[-1].linear.x, self.msgs[-1].angular.z


class FakeWS:
    """A websocket that delivers msgs (JSON objects) and closes; then() runs before it closes."""

    def __init__(self, msgs, then=None):
        self.msgs, self.then, self.closed = msgs, then, False

    async def prepare(self, request):
        pass

    async def _read(self):
        for m in self.msgs:
            yield NS(type="text", data=json.dumps(m))
            await asyncio.sleep(0)
        if self.then:
            self.then()
        self.closed = True

    def __aiter__(self):
        return self._read()

    async def send_str(self, s):
        pass


@pytest.fixture
def gn(monkeypatch):
    for name in STUBBED:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock())
    sys.modules["rclpy.node"].Node = FakeNode
    msg = sys.modules["geometry_msgs.msg"]
    msg.Twist = lambda linear=None, angular=None: NS(linear=linear, angular=angular)
    msg.Vector3 = lambda x=0.0, y=0.0, z=0.0: NS(x=x, y=y, z=z)
    sys.modules["std_msgs.msg"].String = lambda data="": NS(data=data)
    sys.modules["aiohttp"].WSMsgType = NS(TEXT="text")
    monkeypatch.delitem(sys.modules, "mana_sim.game_node", raising=False)
    mod = importlib.import_module("mana_sim.game_node")
    yield mod
    sys.modules.pop("mana_sim.game_node", None)


def make_game(gn, mana_on=True):
    """A Game with only the state the switch, "go to" and the page's input use."""
    game = gn.Game.__new__(gn.Game)
    game.mana_on = mana_on
    game.keys = (0.0, 0.0, False, time.time())
    game.path, game.goal, game.pose = [], None, (0.0, 0.0, 0.0, 0.0, 0.0)
    game.nav = threading.RLock()
    game.gate_out, game.gate_at = None, 0.0
    game.sent, game.drv = (0.0, 0.0), (0.0, 0.0)
    game.speed, game._key_wait = 0.0, None
    game.notes, game.latency_ms = [], []
    game.request, game.request_at, game.sim_t, game.drive_log = None, 0.0, 0.0, None
    game.log_lock = threading.Lock()
    game.counters, game.score_from, game.mission = g.Counters(), 0.0, None
    game.orbit, game.shared = g.Orbit(), [0.0] * 8
    game.driver_pub, game.chair_pub = Pub(), Pub()
    game.mode_pub, game.goto_pub, game.user_pub = Pub(), Pub(), Pub()
    game.reset_pub, game.core_reset_pub = Pub(), Pub()
    game.chair_mode = "DRIVE  forward=+0.0 side=+0.0"
    game.auto, game.auto_cmd, game.auto_at = False, (0.0, 0.0), 0.0
    game.goto_status, game.goto_at, game.trip_from, game.last_goal = None, 0.0, 0, None
    game.plan_pts, game.flight, game.mana_mode, game.posture = [], "drive", "drive", None
    game.score = lambda: None
    game.levels, game.graph = LEVELS, GRAPH
    places = gm.places(DEST["destinations"], LEVELS)
    game.navi = gm.Navigator(GRAPH, lambda lv, a, b: [a, b], places, LEVELS,
                             note=lambda text: game.notes.append((time.time(), text)))  # fmt: skip
    return game


def going_to(game):
    game.path = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    game.goal = ("lobby", 0, 3.0, 0.0)


def run_page(gn, game, msgs, then=None):
    """The websocket handler for one page that sends msgs and closes; the Web's executor."""
    web = gn.Web(game)
    gn.web.WebSocketResponse = lambda **kw: FakeWS(msgs, then)

    async def no_video(self, ws):
        pass

    with mock.patch.object(gn.Web, "send_loop", no_video):
        asyncio.run(web.ws(None))
    return web


def test_mana_on_with_the_gate_silent_sends_zero(gn):
    game = make_game(gn, mana_on=True)
    game.keys = (1.0, 0.0, False, time.time())
    game.gate_out, game.gate_at = (0.5, 0.1), time.time() - 1.0  # last heard 1 s ago
    game.tick()
    assert game.driver_pub.last() == (g.WALK_MPS, 0.0)  # the driver's command goes to MANA
    assert game.chair_pub.last() == (0.0, 0.0)
    game.on_gate(NS(linear=NS(x=0.3), angular=NS(z=0.1)))
    assert game.chair_pub.last() == (0.3, 0.1)
    game.tick()
    assert game.chair_pub.last() == (0.3, 0.1)
    game.mana_on = False
    game.tick()
    assert game.chair_pub.last() == (g.WALK_MPS, 0.0)


def test_space_stops_go_to(gn):
    game = make_game(gn, mana_on=False)
    going_to(game)
    game.tick()
    assert game.chair_pub.last()[0] > 0  # driving the path
    game.on_page({"t": "stop"})
    game.tick()
    assert game.chair_pub.last() == (0.0, 0.0)
    assert game.path == [] and game.goal is None


def test_a_closed_page_stops_go_to(gn):
    game = make_game(gn, mana_on=False)
    going_to(game)
    run_page(gn, game, [{"t": "keys", "fwd": 0, "turn": 0}])
    game.tick()
    assert game.chair_pub.last() == (0.0, 0.0)
    assert game.path == [] and game.goal is None


def test_a_quiet_page_stops_go_to(gn):
    game = make_game(gn, mana_on=False)
    going_to(game)
    game.keys = (0.0, 0.0, False, time.time() - 1.0)  # no keys for 1 s
    game.tick()
    assert game.chair_pub.last() == (0.0, 0.0) and game.path == []


def test_a_slow_gazebo_call_does_not_hold_up_the_keys_and_calls_keep_their_order(gn):
    game = make_game(gn)
    release, order, seen = threading.Event(), [], {}

    def slow_drop(kind):
        release.wait(3.0)
        order.append("drop")

    game.drop = slow_drop
    game.teleport = lambda where: order.append("start")
    msgs = [{"t": "drop", "what": "box"}, {"t": "start", "where": "lobby"},
            {"t": "keys", "fwd": 1, "turn": 0}, {"t": "mana", "on": False}]  # fmt: skip
    t0 = time.time()
    web = run_page(gn, game, msgs, then=lambda: seen.update(keys=game.keys, mana=game.mana_on))
    assert time.time() - t0 < 1.0
    assert seen["keys"][0] == 1.0 and seen["mana"] is False
    assert order == []  # the drop still waiting
    release.set()
    web.pool.shutdown(wait=True)
    assert order == ["drop", "start"]


def test_a_failed_call_is_logged(gn):
    game = make_game(gn)
    game.clear_drops = mock.Mock(side_effect=RuntimeError("gazebo gone"))
    FakeNode.log.reset_mock()
    web = run_page(gn, game, [{"t": "clear"}])
    web.pool.shutdown(wait=True)
    assert "gazebo gone" in str(FakeNode.log.error.call_args)


def test_bad_input_from_the_page_is_ignored(gn):
    game = make_game(gn)
    for m in [
        {"t": "cam", "dyaw": float("nan"), "dpitch": float("inf"), "zoom": float("nan")},
        {"t": "keys", "fwd": float("nan"), "turn": "x"},
        {"t": "latency", "ms": float("inf")},
        {"t": "latency", "ms": "x"},
    ]:
        game.on_page(m)
    o = game.orbit
    assert all(math.isfinite(v) for v in (o.yaw, o.pitch, o.dist))
    assert game.keys[:2] == (0.0, 0.0) and game.latency_ms == []
    for m in [{"t": "mana"}, {"t": "mana", "on": 0}, {"t": "mana", "on": "false"}]:
        game.on_page(m)
        assert game.mana_on is True
    game.on_page({"t": "mana", "on": False})
    assert game.mana_on is False


LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "game.launch.py"


@pytest.mark.skipif(importlib.util.find_spec("launch_ros") is None, reason="needs ROS 2 launch")
def test_the_launch_keeps_ros_and_gazebo_to_this_machine(monkeypatch):
    from launch import LaunchContext

    spec = importlib.util.spec_from_file_location("game_launch", LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delenv("GZ_PARTITION", raising=False)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET")
    ctx = LaunchContext()
    for action in mod.isolation():
        action.execute(ctx)
    env = ctx.environment
    assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
    assert env["GZ_PARTITION"].startswith("mana_game_")


def test_x_takes_the_dropped_things_away_but_not_a_person_and_a_start_point_begins_a_new_drive(gn):
    game = make_game(gn)
    game.world, calls = "campus5", []
    game.call = lambda service, req, timeout_ms=3000: calls.append(req.name) or True
    game.drops = {"game_person_1": ("person", 2.5, 0.0, 0), "game_box_2": ("box", 2.0, 0.0, 0)}
    game.clear_drops()
    # Gazebo refuses to remove an actor: the person stays and is still tracked for contacts
    assert calls == ["game_box_2"] and list(game.drops) == ["game_person_1"]
    assert "a dropped person stays" in game.notes[-1][1]
    game.counters = g.Counters(people_hit=2, stops=3)
    game.teleport = lambda where: True
    game.on_page({"t": "start", "where": "plaza"})
    assert game.counters == g.Counters()
    # nothing is counted for a second: the odometry may still give the pose from before the move
    assert game.score_from > time.time() + 0.5


def test_a_scene_starts_counting_only_once_the_chair_is_there(gn):
    # review #396, 3: a slow move must not leave the new counters scoring the old place
    game = make_game(gn)

    def slow_move(where):
        time.sleep(1.2)
        return True

    game.teleport = slow_move
    game.on_page({"t": "start", "where": "plaza"})
    assert game.score_from > time.time() + 0.5
    # a move that fails (or a start point that does not exist) keeps the scene as it was
    game.note("Dropped a bottle 1.6 m ahead")
    game.counters = g.Counters(stops=2)
    game.teleport = lambda where: False
    for m in ({"t": "start", "where": "nowhere"}, {"t": "mission", "id": "stairs"}):
        game.on_page(m)
        assert game.counters.stops == 2 and "Dropped a bottle 1.6 m ahead" in game.shown_notes()


def test_a_start_point_or_a_mission_begins_a_clean_scene(gn):
    game = make_game(gn)
    for where in ("start", "mission"):
        game.note("Dropped a bottle 1.6 m ahead")  # the set-up, before the scene
        game.counters = g.Counters(stops=1, people_avoided=1, people_hit=1, things_hit=1)
        game.teleport = lambda w: True
        game.on_page({"t": "start", "where": "plaza"} if where == "start"
                     else {"t": "mission", "id": "stairs"})  # fmt: skip
        assert game.counters == g.Counters(), where
        assert not any("Dropped" in n for n in game.shown_notes()), where
        assert game.score_from > time.time() + 0.5, where


def test_notes_go_off_the_screen_after_a_while(gn):
    game = make_game(gn)
    game.note("Cleared the dropped things")
    assert game.shown_notes() == ["Cleared the dropped things"]
    game.notes = [(t - gn.NOTE_S - 1, n) for t, n in game.notes]
    assert game.shown_notes() == []


def test_each_tick_logs_the_keys_the_asked_command_and_what_mana_let_through(gn):
    game = make_game(gn, mana_on=True)
    game.drive_log = io.StringIO()
    game.keys = (1.0, 0.0, False, time.time())  # W held
    game.request, game.request_at = (True, 0.0, "Obstacle ahead, stopping", 0), time.time()
    game.gate_out, game.gate_at = (0.0, 0.0), time.time()  # the gate holds the chair
    game.tick()
    rec = json.loads(game.drive_log.getvalue().splitlines()[-1])
    assert rec["keys"] == "W" and rec["asked"] == [g.WALK_MPS, 0.0]
    assert rec["gate"] == [0.0, 0.0] and rec["sent"] == [0.0, 0.0]
    assert rec["mana"] is True and rec["decision"] == "STOP" and rec["holds"] is True
    assert "t" in rec and "sim" in rec
    st = game.drive_state()
    assert st["text"] == "You: forward 0.60 m/s · MANA lets: 0.00 m/s" and st["holds"]
    game.gate_at = time.time() - 1.0  # the gate went silent
    game.tick()
    assert json.loads(game.drive_log.getvalue().splitlines()[-1])["gate"] is None


def test_set_up_actions_are_logged_with_their_times(gn):
    game = make_game(gn)
    game.drive_log = io.StringIO()
    game.world, game.drops, game.drop_n, game.levels = "campus5", {}, 0, {0: {"z": 0.0}}
    game.call = lambda service, req, timeout_ms=3000: True
    game.drop("bottle")
    game.clear_drops()
    recs = [json.loads(line) for line in game.drive_log.getvalue().splitlines()]
    events = [r["event"] for r in recs]
    assert events == ["Dropped a bottle 1.6 m ahead", "Cleared the dropped things"]
    assert recs[0]["at"] == [1.6, 0.0] and all("t" in r and "sim" in r for r in recs)


def test_a_new_start_resets_the_gates_flight_and_places_the_chair_for_go_to(gn):
    game = make_game(gn)
    game.world, game.robot = "campus5", "sahara"
    game.call = lambda service, req, timeout_ms=3000: True
    lvl, x, y, _z, yaw = g.STARTS["stairs_up"]
    game.pose = (x, y, 4.0, yaw, 0.0)
    order = []  # what went out, in order, and whether the odometry had the chair there then
    for name in ("reset_pub", "core_reset_pub", "goto_pub"):
        pub = getattr(game, name)
        pub.publish = lambda m, n=name, p=pub: (order.append((n, game.pose[:2])), p.msgs.append(m))
    assert game.teleport("stairs_up")
    assert [m.data for m in game.reset_pub.msgs] == ["stairs_up"]
    assert game.goto_pub.msgs[-1].data.startswith(f"here {lvl} ")
    # MANA's core afresh (core_node allow_reset) once, with the chair at the start, before
    # go_to is told where it is
    names = [n for n, _ in order]
    assert names.count("core_reset_pub") == 1
    assert names.index("reset_pub") < names.index("core_reset_pub") < len(names) - 1
    assert names[-1] == "goto_pub"
    at = dict(order)["core_reset_pub"]
    assert math.hypot(at[0] - x, at[1] - y) < 0.5


def new_start_from_stair_mode(gn, monkeypatch, wheels_after_s):
    """A new start with the chair on its tracks (part way up a flight): sahara_controller's status
    turns DRIVE wheels_after_s after the game asks for drive (None: never). What went out, in
    order, with the chair's status then."""
    game = make_game(gn)
    game.world, game.robot = "campus5", "sahara"
    game.call = lambda service, req, timeout_ms=3000: True
    _lvl, x, y, _z, yaw = g.STARTS["stairs_up"]
    game.pose = (x, y, 4.0, yaw, 0.0)
    game.chair_mode = "STAIR  forward=+0.0 side=+0.0"
    monkeypatch.setattr(gn, "WHEELS_WAIT_S", 1.0)
    order = []

    def drive(m):
        order.append(("chair_mode", m.data))
        if m.data == "drive" and wheels_after_s is not None:
            threading.Timer(wheels_after_s, lambda: setattr(game, "chair_mode", "DRIVE")).start()

    game.mode_pub.publish = drive
    for name in ("core_reset_pub", "goto_pub"):
        pub = getattr(game, name)
        pub.publish = lambda m, n=name: order.append((n, game.chair_mode.split()[0]))
    assert game.teleport("stairs_up")
    return order


def test_a_new_start_puts_the_chair_on_its_wheels_before_the_core_starts_afresh(gn, monkeypatch):
    """g7, 9 Dec (climb_restart on a9f36c3): after a new start from part way up a flight the chair
    stood on its tracks while the arms came up, its leaning cameras read "Drop ahead", and the
    core, started afresh then, held it. The game asks for the wheels, and the core starts afresh
    once the chair is on them, before go_to is told where it is."""
    order = new_start_from_stair_mode(gn, monkeypatch, 0.3)
    assert order[0] == ("chair_mode", "drive")
    assert ("core_reset_pub", "DRIVE") in order
    assert [n for n, _ in order][-2:] == ["core_reset_pub", "goto_pub"]


def test_a_new_start_does_not_wait_for_ever_for_the_wheels(gn, monkeypatch):
    t0 = time.time()
    order = new_start_from_stair_mode(gn, monkeypatch, None)
    assert ("core_reset_pub", "STAIR") in order and order[-1][0] == "goto_pub"
    assert time.time() - t0 < 3.0  # WHEELS_WAIT_S (1 s here), then on


def goto_running(game, trip=3, state="running"):
    game.goto_status = {"state": state, "trip": trip, "leg": 0, "legs": [], "route": [], "text": ""}
    game.goto_at = time.time()


def test_the_autopilot_drives_through_go_to_and_a_drive_key_takes_over(gn):
    game = make_game(gn, mana_on=True)
    goto_running(game, trip=3, state="arrived")
    game.on_page({"goto": {"place": "room 305", "auto": True}})  # as the map page sends it
    assert game.auto and game.goto_pub.msgs[-1].data == "room 305" and game.trip_from == 4
    game.on_auto_cmd(NS(linear=NS(x=0.4), angular=NS(z=0.2)))
    game.tick()
    assert game.driver_pub.last() == (0.4, 0.2)  # go_to's command is the driver's, to MANA
    # the last trip's end does not stop this one
    game.on_goto_status(NS(data=json.dumps({"state": "arrived", "trip": 3})))
    assert game.auto
    game.keys = (0.0, 1.0, False, time.time())  # A: the player takes over
    game.tick()
    assert not game.auto and game.goto_pub.msgs[-1].data == "cancel"
    assert game.driver_pub.last() == (0.0, g.TURN_RPS)
    game.keys = (0.0, 0.0, False, time.time())
    game.on_page({"t": "auto", "auto": True})  # resume (P): the same goal again
    assert game.auto and game.goto_pub.msgs[-1].data == "room 305"
    game.on_page({"t": "stop"})
    assert not game.auto and game.goto_pub.msgs[-1].data == "cancel"


def test_a_held_stand_ends_when_the_autopilot_starts_the_gate_takes_the_tracks_or_it_moves(gn):
    game = make_game(gn, mana_on=True)
    goto_running(game, state="arrived")
    game.posture = "stand"  # S, let by MANA at a standstill
    game.on_mana_mode(NS(data="drive"))
    assert game.mode_pub.msgs == []  # held while the chair stands still
    game.on_page({"goto": {"place": "room 305", "auto": True}})
    assert game.auto and game.posture is None and game.mode_pub.msgs[-1].data == "drive"
    game.posture = "recline"
    game.on_mana_mode(NS(data="stair"))  # MANA's gate goes to the tracks for a flight
    assert game.posture is None and game.mode_pub.msgs[-1].data == "stair"
    game.posture = "stand"
    game.on_auto_cmd(NS(linear=NS(x=0.5), angular=NS(z=0.0)))
    game.tick()  # asked to move: the stand ends
    assert game.posture is None and game.mode_pub.msgs[-1].data == "stair"


def test_mana_off_ends_the_autopilot_and_it_does_not_start_without_mana(gn):
    game = make_game(gn, mana_on=True)
    goto_running(game, state="arrived")
    game.on_page({"goto": {"place": "room 305", "auto": True}})
    game.on_auto_cmd(NS(linear=NS(x=0.8), angular=NS(z=0.0)))
    game.on_page({"t": "mana", "on": False})
    assert not game.auto and game.goto_pub.msgs[-1].data == "cancel"
    game.tick()
    assert game.chair_pub.last() == (0.0, 0.0)  # go_to's 0.8 m/s does not reach the chair
    n = len(game.goto_pub.msgs)
    game.on_page({"goto": {"place": "room 305", "auto": True}})
    game.on_page({"t": "auto", "auto": True})
    assert not game.auto and len(game.goto_pub.msgs) == n and not game.navi.auto
    assert "The autopilot needs MANA on" in game.notes[-1][1]


def test_go_tos_silence_stands_the_chair_and_its_end_turns_the_autopilot_off(gn):
    game = make_game(gn, mana_on=True)
    goto_running(game)
    game.on_page({"t": "goto", "level": 2, "x": 30.0, "y": 16.5})
    assert game.goto_pub.msgs[-1].data == "point 2 30.00 16.50"
    game.auto_cmd, game.auto_at = (0.5, 0.0), time.time() - 1.0
    game.tick()
    assert game.driver_pub.last() == (0.0, 0.0)
    game.on_goto_status(NS(data=json.dumps({"state": "arrived", "trip": 4, "text": "There"})))
    assert not game.auto and "There" in game.notes[-1][1]
    for bad in ({"t": "goto", "level": 9, "x": 1, "y": 1}, {"t": "goto", "level": 2, "x": "a"}):
        game.on_page(bad)
        assert game.goto_pub.msgs[-1].data == "point 2 30.00 16.50"


def test_yes_goes_to_go_to_when_it_asks_and_to_mana_otherwise(gn):
    game = make_game(gn, mana_on=True)
    sys.modules["mana_msgs.msg"].UserCommand = mock.MagicMock(YES=6, NO=7, TOUCH=1)
    goto_running(game, state="asking")
    assert game.question() == "Go on?"
    game.on_page({"answer": "yes"})
    assert game.goto_pub.msgs[-1].data == "yes" and not game.user_pub.msgs
    goto_running(game, state="running")
    game.request, game.request_at = (
        (True, 0.0, "Stairs down ahead. Say yes to go down", 0),
        time.time(),
    )
    assert "Say yes" in game.question()
    game.on_page({"t": "answer", "yes": True})
    assert len(game.user_pub.msgs) == 1


def test_with_mana_on_the_chair_takes_manas_mode_and_with_it_off_the_players(gn):
    game = make_game(gn, mana_on=True)
    game.on_mana_mode(NS(data="stair"))
    assert game.mode_pub.msgs[-1].data == "stair"
    game.mana_on = False
    game.on_mana_mode(NS(data="drive"))
    assert game.mode_pub.msgs[-1].data == "stair"  # MANA off: its mode is not passed on
    game.on_page({"t": "mana", "on": True})
    assert game.mode_pub.msgs[-1].data == "drive"


def wait_for(cond, s=5.0):
    t = time.time()
    while time.time() - t < s and not cond():
        time.sleep(0.02)
    return cond()


def test_the_map_sets_a_goal_on_another_floor_and_keys_take_over_from_the_autopilot(gn):
    game = make_game(gn, mana_on=True)  # the autopilot only with MANA on
    game.pose = (8.0, 16.5, 7.65, 0.0, 0.0)  # floor 3's corridor, facing east
    game.on_page({"t": "goto", "goto": {"place": "room_305", "auto": True}})
    assert wait_for(lambda: game.navi.state == "driving")
    game.tick()
    assert game.driver_pub.last()[0] > 0  # the autopilot drives the route, through MANA
    st = game.navi.state_fields()
    assert st["nav"]["goal"] == "Room 305" and st["route"][0]["level"] == 2
    assert "_follow" not in st["route"][0]
    game.keys = (0.0, 1.0, False, time.time())  # A: the player turns
    game.tick()
    assert game.navi.auto is False and game.navi.route  # the route stays on the map
    game.keys = (0.0, 0.0, False, time.time())
    game.on_page({"auto": True})
    game.tick()
    assert game.navi.auto and game.driver_pub.last()[0] > 0
    game.on_page({"t": "stop"})
    assert game.navi.auto is False
    game.on_page({"goto": {"level": 0, "x": 20.5, "y": 9.0}})  # a click on floor 1's lobby
    assert wait_for(lambda: game.navi.state == "driving")
    assert [leg["kind"] for leg in game.navi.route] == ["drive", "lift", "drive"]
    game.on_page({"t": "goto", "goto": "cancel"})
    assert game.navi.goal is None and game.navi.route == []


def test_the_state_has_the_route_nav_and_everyones_place_on_every_floor(gn):
    game = make_game(gn)
    game.walkers = [NS(level=3, where=lambda t: (1.234, 2.0))]
    game.drops = {"game_box_1": ("box", 2.0, 0.0, 0), "game_person_2": ("person", 3.0, 1.0, 2)}
    things = game.map_things()
    assert things["map_people"] == [[3, 1.23, 2.0], [2, 3.0, 1.0]]
    assert things["map_drops"] == [[0, "box", 2.0, 0.0], [2, "person", 3.0, 1.0]]


def test_go_tos_legs_from_its_status(gn):
    status = {
        "trip": 2,
        "state": "running",
        "goal": "room_305",
        "legs": ["drive 0>0 lift@0", "lift 0>2 lift@2", "drive 2>2 room_305"],
        "route": [
            {
                "kind": "drive",
                "level": 0,
                "to": 0,
                "pts": [[20.5, 9.0], [21.2, 16.5], [10.0, 16.1]],
            },
            {"kind": "lift", "level": 0, "to": 2, "pts": [[10.0, 16.1], [10.0, 16.1]]},
            {"kind": "drive", "level": 2, "to": 2, "pts": [[10.0, 16.1], [37.2, 13.4]]},
        ],
    }
    legs = gn.trip_legs(status, GRAPH)
    assert [(lg.kind, lg.level, lg.to_level) for lg in legs] == [
        ("drive", 0, 0), ("lift", 0, 2), ("drive", 2, 2)]  # fmt: skip
    assert legs[0].start.x == 20.5 and legs[0].goal.name == "lift@0"
    assert legs[2].goal.name == "room_305" and legs[2].goal.kind == "classroom"
    route = gm.route_from_legs(legs, lambda *a: [], (20.5, 9.0), LEVELS)
    assert [r["kind"] for r in route] == ["drive", "lift", "drive"] and route[1]["to"] == "floor 3"
    trip = gn.GoToTrip()
    trip.set(status, GRAPH)
    first = trip.legs
    trip.set({**status, "leg": 1}, GRAPH)
    assert trip.legs is first  # the same plan: the map does not plan it again
