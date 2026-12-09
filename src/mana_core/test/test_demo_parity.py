"""One brain (--source sim, #380): the demo server's reports through its own core and through
core_node, and the server's link to core_node over ROS.

The trace in fixtures/ was recorded in Gazebo: what a server with --source sim sent to ROS, in
simulation seconds (when it was sent and the stamp it carries). It is replayed tick by tick through
the middleware's own core, and as ROS messages through core_node, both with the same limits and
mount. Mode, stop, speed limit and reason must be the same at every tick. The only difference let
by is that the speed limit crosses ROS as a float32. core_node also has a Monitor and, with way
reports, steering; the server sends no way report, and on this trace the Monitor overrides nothing,
which is asserted.
"""

import json
import math
import sys
import time
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
import yaml
from mana_core.core_node import CoreNode
from rclpy.executors import SingleThreadedExecutor
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.time import Time
from rosgraph_msgs.msg import Clock

from mana_core import decision as d
from mana_msgs.msg import UserCommand

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from demo import ros_core  # noqa: E402
from demo.middleware import USER_STOP_TEXT, Middleware  # noqa: E402

TRACE = Path(__file__).parent / "fixtures" / "sim_server_trace.jsonl"
CORE_YAML = ROOT / "src" / "mana_sim" / "config" / "core.yaml"
TICK_NS = 100_000_000  # core_node's tick


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def chair_params() -> dict:
    return yaml.safe_load(CORE_YAML.read_text())["mana_core"]["ros__parameters"]


def wired(m):
    """A message as it arrives: through ROS's own serialisation."""
    return deserialize_message(serialize_message(m), type(m))


def seconds(t: float) -> float:
    """A time as it comes out of a ROS stamp, so both cores are given the very same number."""
    return round(t * 1e9) / 1e9


def feed(mw: Middleware, row: dict) -> None:
    """One recorded message as the call the server made on its core."""
    if row["topic"] == "user_command":
        source = "voice" if row["source"] == UserCommand.VOICE else "button"
        mw.on_command(d.Command(row["command"]), row["trust"], row["at"], source=source)
        return
    stamp, trust = seconds(row["stamp"]), row["trust"]
    if row["topic"] == "ground":
        mw.core.on_ground(
            d.GroundReport(
                stamp,
                trust,
                d.Source(row["source"]),
                d.Ground(row["ground"]),
                row["distance_m"],
                row["step_height_m"],
                row["seen_to_m"],
            )
        )
    elif row["topic"] == "obstacle":
        source = d.Source(row["source"])
        mw.core.on_obstacle(d.ObstacleReport(stamp, trust, source, row["distance_m"], row["label"]))
    else:
        kind = d.SoundKind(row["kind"])
        mw.core.on_sound(d.SoundReport(stamp, trust, kind, row["confidence"], row["bearing_rad"]))


@pytest.mark.parametrize("params", [{}, chair_params()], ids=["defaults", "core.yaml"])
def test_the_recorded_trace_decides_the_same_in_the_middleware_and_in_core_node(ros, params):
    rows = [json.loads(line) for line in TRACE.read_text().splitlines()]
    assert {r["topic"] for r in rows} == {"ground", "obstacle", "sound", "user_command"}
    given = {k: v for k, v in params.items() if k != "use_sim_time"}  # the clock is ours here
    node = CoreNode(parameter_overrides=[rclpy.Parameter(k, value=v) for k, v in given.items()])
    limits = {k: v for k, v in given.items() if k in d.Limits.__dataclass_fields__}
    mount = {k: v for k, v in given.items() if k in d.Mount.__dataclass_fields__}
    # the steer guide's own setting (SteerGuide quiet_under_stop), not the decision's: the
    # middleware's core decides the same without it
    node_only = {k for k in given if k == "steer_quiet_under_stop"}
    assert len(limits) + len(mount) + len(node_only) == len(given)

    def core():
        return d.DecisionCore(d.Limits(**limits), d.Mount(**mount))

    now = [0.0]
    alone = Middleware(core(), clock=lambda: now[0])  # the middleware's core, by itself
    server = Middleware(core(), clock=lambda: now[0])  # the server with --source sim
    sent, drives = [], []
    link = ros_core.CoreLink(server, lambda topic, m: sent.append((topic, m)))
    link.clock.at = lambda when: when  # in the replay the server's clock is the simulation's
    node.drive = SimpleNamespace(publish=lambda m: drives.append(wired(m)))
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(nanoseconds=tick * TICK_NS))
    callbacks = {
        "ground": node.on_ground,
        "obstacle": node.on_obstacle,
        "sound": node.on_sound,
        "user_command": node.on_command,
    }

    waiting = sorted(rows, key=lambda r: r["at"])
    first = int(waiting[0]["at"] * 1e9) // TICK_NS
    last = int(waiting[-1]["at"] * 1e9) // TICK_NS + 150  # and 15 s after, as reports go stale
    reasons, differ = set(), []
    for tick in range(first, last):
        now[0] = tick * TICK_NS / 1e9
        while waiting and waiting[0]["at"] <= now[0]:
            row = waiting.pop(0)
            feed(alone, row)
            feed(server, row)
            while sent:
                topic, m = sent.pop(0)
                callbacks[topic](wired(m))
        alone.tick(now[0])
        a = alone._last_decision
        node.tick()
        b = drives[-1]
        mine = (int(a.mode), a.stop, array("f", [a.speed_limit])[0], a.reason)
        theirs = (b.mode, b.stop, b.speed_limit, b.reason)
        if mine != theirs:
            differ.append((round(now[0], 1), mine, theirs))
        reasons.add(b.reason)
    overrides = node.monitor.overrides
    node.destroy_node()

    assert not waiting and not differ, f"{len(differ)} ticks differ, the first: {differ[:5]}"
    assert overrides == 0
    # the trace does decide something: a user's stop, something in the way, and driving
    assert "Stopped by you" in reasons and len(reasons) >= 4, reasons


def test_the_server_reports_core_node_decides_and_the_server_shows_it(ros):
    core = CoreNode(
        parameter_overrides=[
            rclpy.Parameter(k, value=v) for k, v in chair_params().items() if k != "use_sim_time"
        ]
    )
    sim = rclpy.create_node("sim")
    clock = sim.create_publisher(Clock, "clock", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(sim)
    mw = Middleware()
    link, stop = ros_core.connect(mw)

    def run_until(done, report=lambda: None, seconds_=20.0):
        end = time.monotonic() + seconds_
        while time.monotonic() < end:
            clock.publish(Clock(clock=core.get_clock().now().to_msg()))
            report()
            for _ in range(10):
                executor.spin_once(timeout_sec=0.01)
            snap = mw.tick()
            if done(snap):
                return snap
        raise AssertionError(f"not seen: {snap['decision']}")

    try:
        run_until(lambda s: s["decision"]["reason"] != ros_core.NO_CORE and link.clock.samples)
        # something right ahead, seen by the server's detector: core_node stops for it
        near = run_until(
            lambda s: (
                any(
                    h["text"] == "Obstacle ahead, stopping" and h["kind"] == "decision"
                    for h in s["heard"]
                )
                and s["decision"]["reason"] == "Obstacle ahead, stopping"
            ),
            lambda: mw.on_obstacle("person", 0.5, 0.9),
        )
        assert near["decision"]["fired"] == ""
        assert near["decision"]["sentence"].startswith("Stopped.")
        # the chair's distances reached the server: a thing 1.5 m off is not held back
        run_until(lambda s: 2.0 < mw.core.obstacle_stop_m() < math.inf)
        said = run_until(
            lambda s: s["decision"]["reason"] == "Stopped by you", lambda: mw.on_word("stop", 0.9)
        )
        assert said["decision"]["sentence"] == USER_STOP_TEXT
        # the server drives nothing: only core_node publishes drive requests
        publishers = sim.get_publishers_info_by_topic("drive_request")
        assert [p.node_name for p in publishers] == ["mana_core"]
    finally:
        stop()
        core.destroy_node()
        sim.destroy_node()


def test_a_stop_said_before_core_node_starts_reaches_it(ros):
    sim = rclpy.create_node("sim")
    executor = SingleThreadedExecutor()
    executor.add_node(sim)
    mw = Middleware()
    link, stop = ros_core.connect(mw)
    mw.on_word("stop", 0.9)  # nobody there to hear it
    core = CoreNode()
    executor.add_node(core)
    try:
        end, reason = time.monotonic() + 20.0, ""
        while reason != "Stopped by you" and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.02)
            reason = mw.tick()["decision"]["reason"]
        assert reason == "Stopped by you" and core.core.stopped_by_user
    finally:
        stop()
        core.destroy_node()
        sim.destroy_node()


class Sent:
    def __init__(self, mw):
        self.messages = []
        self.link = ros_core.CoreLink(mw, lambda topic, m: self.messages.append((topic, m)))


def test_what_the_server_core_decides_is_neither_shown_nor_said():
    now = [100.0]
    mw = Middleware(clock=lambda: now[0])
    sent = Sent(mw)
    for k in range(40):  # shaking: the server's phone rules read rough ground and want tracks
        now[0] += 0.05
        mw.on_motion(0.0, 0.0, 9.8 + 4.0 * (k % 2))
    snap = mw.tick()
    assert sent.link.own.mode == d.Mode.TRACKS
    assert snap["decision"]["reason"] == ros_core.NO_CORE and snap["decision"]["stop"]
    assert not any(h["kind"] == "decision" for h in snap["heard"])  # not said
    written = [x["text"] for x in snap["decisions"] if x["kind"] == "decision"]
    assert written == [f"Stopped. {ros_core.NO_CORE}."]  # nor written down
    assert sent.messages == []  # motion is not sent: core_node takes it from the simulation


def test_a_report_is_stamped_with_the_simulations_time_when_the_server_stamped_it():
    mw = Middleware(clock=lambda: 52.0)
    sent = Sent(mw)
    mw.on_obstacle("person", 1.0, 0.9, now=51.0)
    assert sent.messages == []  # no simulation clock yet: nothing it could be stamped with
    for at, sim in ((50.0, 7.0), (50.5, 7.1), (51.5, 7.4)):
        sent.link.clock.add(at, sim)
    mw.on_obstacle("person", 1.0, 0.9, now=51.0)
    topic, m = sent.messages[-1]
    assert topic == "obstacle" and m.label == "person" and m.source == d.Source.DETECTOR
    assert Time.from_msg(m.header.stamp).nanoseconds == 7_100_000_000
    sent.link.clock.add(60.0, 0.2)  # the simulation started again
    assert sent.link.clock.at(61.0) == 0.2


def test_nothing_is_held_back_until_core_nodes_limits_are_known():
    mw = Middleware()
    link = Sent(mw).link
    assert mw.core.obstacle_stop_m() == math.inf  # not the server core's own, a phone's
    assert mw.core.drop_stop_m(d.Source.CAMERA) == math.inf
    link.core_params(chair_params())
    assert round(mw.core.obstacle_stop_m(), 2) == 2.49
    assert round(mw.core.drop_stop_m(d.Source.CAMERA), 2) == 2.19


def test_a_command_is_sent_even_before_the_simulation_clock_is_heard():
    mw = Middleware()
    sent = Sent(mw)
    mw.on_word("stop", 0.4)
    topic, m = sent.messages[-1]
    assert (topic, m.command, m.source) == ("user_command", UserCommand.STOP, UserCommand.VOICE)
    mw.on_command(d.Command.GO, source="dashboard")
    assert sent.messages[-1][1].source == UserCommand.BUTTON


def test_a_stop_said_while_core_node_was_away_is_sent_again_when_it_comes():
    now = [10.0]
    mw = Middleware(clock=lambda: now[0])
    sent = Sent(mw)
    from mana_msgs.msg import DriveRequest

    mw.on_word("stop", 0.9)  # no core_node yet to hear it
    sent.messages.clear()
    sent.link.on_drive(DriveRequest(reason="Level ground"))
    assert [(topic, m.command) for topic, m in sent.messages] == [
        ("user_command", UserCommand.STOP)
    ]
    sent.messages.clear()
    for _ in range(50):  # there all along from then: a GO given to it elsewhere is left alone
        now[0] += 0.1
        sent.link.on_drive(DriveRequest(reason="Stopped by you", stop=True))
    sent.link.on_drive(DriveRequest(reason="Level ground"))
    assert sent.messages == []
    mw.on_word("go", 0.9)
    sent.messages.clear()
    now[0] += ros_core.NO_WORD_S + 0.1
    sent.link.on_drive(DriveRequest(reason="Level ground"))  # back, and nothing to say again
    assert sent.messages == []


def test_core_nodes_silence_is_shown_as_such():
    now = [10.0]
    mw = Middleware(clock=lambda: now[0])
    sent = Sent(mw)
    from mana_msgs.msg import DriveRequest

    sent.link.on_drive(DriveRequest(stop=False, speed_limit=0.6, reason="Path clear"))
    shown = mw.tick()["decision"]
    assert (shown["reason"], shown["speed"], shown["stop"]) == ("Path clear", 0.6, False)
    now[0] += ros_core.NO_WORD_S + 0.1
    shown = mw.tick()["decision"]
    assert (shown["reason"], shown["stop"]) == (ros_core.NO_CORE, True)
