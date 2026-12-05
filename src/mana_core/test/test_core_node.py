"""End to end: a spoken stop reaches the host as a stop request and the user as a message, a
lost alert link reaches the user as a warning, and a person sensed by Wi-Fi slows it down."""

import time

import pytest
import rclpy
from mana_core.core_node import CoreNode
from rclpy.executors import SingleThreadedExecutor

from mana_msgs.msg import (
    DriveRequest,
    GroundReport,
    LinkReport,
    ObstacleReport,
    PresenceReport,
    SoundReport,
    UserCommand,
    UserMessage,
)


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def test_spoken_stop_reaches_the_host_and_the_user(ros):
    core, probe = CoreNode(), rclpy.create_node("probe")
    drives, messages = [], []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    say = probe.create_publisher(UserCommand, "user_command", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)

    def spin_until(done, seconds=5.0):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.05)
        return done()

    assert spin_until(lambda: say.get_subscription_count() > 0 and drives)
    say.publish(UserCommand(command=UserCommand.STOP, source=UserCommand.VOICE, trust=0.9))
    stopped = spin_until(
        lambda: drives[-1].stop and any(m.text == "Stopped by you" for m in messages)
    )
    for node in (core, probe):
        node.destroy_node()

    assert stopped
    spoken = next(m for m in messages if m.text == "Stopped by you")
    assert spoken.speak and spoken.priority == UserMessage.URGENT


def test_a_lost_alert_link_slows_down_and_warns_the_user(ros):
    core, probe = CoreNode(), rclpy.create_node("probe")
    drives, messages = [], []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    link = probe.create_publisher(LinkReport, "link", 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not any(
        m.text == "No alert link, slowing down" for m in messages
    ):
        stamp = core.get_clock().now().to_msg()
        for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):  # level ground ahead
            flat = GroundReport(source=source, ground=GroundReport.FLAT, trust=0.9)
            flat.header.stamp = stamp
            ground.publish(flat)
        report = LinkReport(link=LinkReport.WIFI, connected=False, trust=0.9)
        report.header.stamp = stamp
        link.publish(report)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()

    warned = [m for m in messages if m.text == "No alert link, slowing down"]
    assert warned and warned[0].speak and warned[0].priority == UserMessage.WARNING
    slowed = [d for d in drives if d.reason == "No alert link, slowing down"]
    assert slowed and all(d.speed_limit == pytest.approx(0.3) and not d.stop for d in slowed)


def test_a_person_sensed_by_wifi_slows_down_and_never_stops(ros):
    core, probe = CoreNode(), rclpy.create_node("probe")
    drives, messages = [], []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    presence = probe.create_publisher(PresenceReport, "presence", 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    said = "Someone may be near (zone 2), slowing down"
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not any(m.text == said for m in messages):
        stamp = core.get_clock().now().to_msg()
        for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):  # level ground ahead
            flat = GroundReport(source=source, ground=GroundReport.FLAT, trust=0.9)
            flat.header.stamp = stamp
            ground.publish(flat)
        report = PresenceReport(
            source=PresenceReport.WIFI_CSI, present=True, zone="zone 2", trust=0.9
        )
        report.header.stamp = stamp
        presence.publish(report)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()

    warned = [m for m in messages if m.text == said]
    assert warned and warned[0].priority == UserMessage.WARNING
    slowed = [d for d in drives if d.reason == said]
    assert slowed and all(d.speed_limit == pytest.approx(0.3) and not d.stop for d in slowed)


def test_a_stop_for_something_beside_tells_the_host_to_stand_still(ros):
    """DriveRequest.still: with something beside the chair (mana_sim allround.py) the host is not
    to turn on the spot or reverse either; with an obstacle ahead it may, as before."""
    core, probe = CoreNode(), rclpy.create_node("probe")
    drives = []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    obstacle = probe.create_publisher(ObstacleReport, "obstacle", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    seen = {}
    for label, reason in (
        ("beside", "Obstacle beside, stopping"),
        ("", "Obstacle ahead, stopping"),
    ):
        end = time.monotonic() + 5.0
        while time.monotonic() < end and reason not in seen:
            r = ObstacleReport(source=ObstacleReport.LIDAR, distance_m=0.1, label=label, trust=0.9)
            r.header.stamp = core.get_clock().now().to_msg()
            obstacle.publish(r)
            executor.spin_once(timeout_sec=0.05)
            seen.update({d.reason: d for d in drives if d.stop})
        time.sleep(0.6)  # past hold_s: the next label's own stop
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()

    assert seen["Obstacle beside, stopping"].still
    assert not seen["Obstacle ahead, stopping"].still


def test_beside_is_never_said_as_what_is_ahead(ros):
    """Review of #395, finding 9: "Beside ahead, move left a little." """
    from mana_core import decision as d

    node = CoreNode()
    now = node.get_clock().now().nanoseconds / 1e9
    node.core.on_obstacle(d.ObstacleReport(now, 0.9, d.Source.LIDAR, 0.5, d.BESIDE))
    node.core.on_obstacle(d.ObstacleReport(now, 0.9, d.Source.DETECTOR, 1.5, "chair"))
    named = node.ahead_name(now)
    node.destroy_node()
    assert named == "chair"


def test_a_siren_heard_slows_down_and_never_stops(ros):
    core, probe = CoreNode(), rclpy.create_node("probe")
    drives, messages = [], []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    sound = probe.create_publisher(SoundReport, "sound", 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    said = "A siren on your left, slowing down"
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not any(m.text == said for m in messages):
        stamp = core.get_clock().now().to_msg()
        for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):  # level ground ahead
            flat = GroundReport(source=source, ground=GroundReport.FLAT, trust=0.9)
            flat.header.stamp = stamp
            ground.publish(flat)
        report = SoundReport(kind=SoundReport.SIREN, confidence=0.8, bearing_rad=1.57, trust=0.9)
        report.header.stamp = stamp
        sound.publish(report)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()

    warned = [m for m in messages if m.text == said]
    assert warned and warned[0].priority == UserMessage.WARNING
    slowed = [d for d in drives if d.reason == said]
    assert slowed and all(d.speed_limit == pytest.approx(0.3) and not d.stop for d in slowed)


def steps_ahead_messages(args):
    """Run the node for a while with steps 1.5 m ahead, and return what the user was told."""
    rclpy.init(args=args)
    core, probe = CoreNode(), rclpy.create_node("probe")
    messages = []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 8.0  # the decision is said first, then the direction
    while time.monotonic() < end:
        stamp = core.get_clock().now().to_msg()
        for source, distance in (
            (GroundReport.CAMERA, float("nan")),
            (GroundReport.DEPTH_CAMERA, 1.5),
        ):
            step = GroundReport(
                source=source, ground=GroundReport.STAIRS_UP, trust=0.9, distance_m=distance
            )
            step.header.stamp = (
                stamp  # two sensors agree: the camera names it, the 3D camera measures it
            )
            ground.publish(step)
        for _ in range(6):  # one call handles one message: let the node take both reports
            executor.spin_once(timeout_sec=0.01)
    for node in (core, probe):
        node.destroy_node()
    rclpy.shutdown()
    return [m.text for m in messages]


def test_a_cane_host_is_told_what_is_ahead():
    told = steps_ahead_messages(["--ros-args", "-p", "directions:=true"])
    assert "Steps up ahead, 1 metre." in told


def test_a_chair_host_gets_no_step_directions_by_default():
    told = steps_ahead_messages([])
    assert told and not any(text.startswith("Steps up ahead") for text in told)


def mode_after_one_source_sees_stairs(args):
    """Run the node a while with only the camera reporting stairs 1.5 m ahead; its last mode."""
    rclpy.init()
    core, probe = CoreNode(parameter_overrides=args), rclpy.create_node("probe")
    drives = []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        step = GroundReport(
            source=GroundReport.CAMERA, ground=GroundReport.STAIRS_UP, trust=0.9, distance_m=1.5
        )
        step.header.stamp = core.get_clock().now().to_msg()
        ground.publish(step)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()
    rclpy.shutdown()
    return drives[-1].mode


def test_the_baseline_takes_one_source_for_tracks_and_the_core_wants_two():
    from mana_core.decision import Mode
    from rclpy.parameter import Parameter

    baseline = [Parameter("controller", value="baseline")]
    assert mode_after_one_source_sees_stairs(baseline) == int(Mode.TRACKS)
    assert mode_after_one_source_sees_stairs([]) == int(Mode.WHEELS)


def test_an_unknown_controller_is_refused():
    from rclpy.parameter import Parameter

    rclpy.init()
    try:
        with pytest.raises(ValueError, match="mana or baseline"):
            CoreNode(parameter_overrides=[Parameter("controller", value="magic")])
    finally:
        rclpy.shutdown()


def test_with_the_way_ahead_blocked_the_user_is_told_which_side_to_move_to(ros):
    """The 3D camera's three corridors (WayReport): blocked ahead, open to the right only. The
    user hears "move right a little" once (three reports in a row, not again within 7 s),
    not the "Way ahead blocked" line as well, and the host gets the same side; a stale report is
    ignored."""
    from mana_msgs.msg import DriveRequest, WayReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    messages, drives = [], []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    way = probe.create_publisher(WayReport, "way", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    text = "Obstacle ahead, move right a little."
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not any(m.text == text for m in messages):
        r = WayReport(trust=0.9, left_m=1.0, ahead_m=1.2, right_m=float("inf"))
        r.header.stamp = core.get_clock().now().to_msg()
        way.publish(r)
        executor.spin_once(timeout_sec=0.05)
    end = time.monotonic() + 1.0  # more of the same: not said again
    while time.monotonic() < end:
        r = WayReport(trust=0.9, left_m=1.0, ahead_m=1.2, right_m=float("inf"))
        r.header.stamp = core.get_clock().now().to_msg()
        way.publish(r)
        executor.spin_once(timeout_sec=0.05)
    steer_seen = {d.steer for d in drives[-5:]}
    stale = WayReport(trust=0.9, left_m=float("inf"), ahead_m=1.0, right_m=1.0)  # stamped 0
    for _ in range(20):
        way.publish(stale)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()

    told = [m for m in messages if "a little" in m.text or m.text.startswith("Way")]
    assert [m.text for m in told] == [text]
    assert told[0].speak and told[0].priority == UserMessage.WARNING
    assert steer_seen == {DriveRequest.STEER_RIGHT}


def test_no_move_is_told_to_the_side_where_the_all_round_view_sees_the_thing(ros):
    """The 3D camera's corridors open to the left only (with a move that clears what it sees),
    while the all-round view has something 0.9 m ahead and 0.25 rad to the left: "move left a
    little" is never told (steer.close_side)."""
    from mana_core import steer
    from mana_msgs.msg import ObstacleReport, WayReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    messages = []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    way = probe.create_publisher(WayReport, "way", 10)
    seen = probe.create_publisher(ObstacleReport, "obstacle", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    sides = set()
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        now = core.get_clock().now().to_msg()
        o = ObstacleReport(source=ObstacleReport.SURROUND, distance_m=0.9, bearing_rad=0.25)
        o.trust, o.header.stamp = 0.9, now
        seen.publish(o)
        r = WayReport(trust=0.9, left_m=float("inf"), ahead_m=1.2, right_m=2.4, left_shift_m=0.79)
        r.header.stamp = now
        way.publish(r)
        executor.spin_once(timeout_sec=0.05)
        sides.add(core.steer.side)
    for node in (core, probe):
        node.destroy_node()
    assert core.surround_seen is not None
    assert steer.LEFT not in sides and not any("move left" in m.text for m in messages)


def test_a_person_the_lidar_also_has_is_named_in_the_reason_sent_and_said(ros):
    """The detector names a person and the lidar has an obstacle where they are: the host's reason
    and the spoken line say "Person ahead, stopping" (messages.named_reason), as on the game's a1
    the HUD and the speech said "Obstacle ahead" for a person, a cable and a bottle alike."""
    from mana_msgs.msg import DriveRequest, GroundReport, ObstacleReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    messages, drives = [], []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    seen = probe.create_publisher(ObstacleReport, "obstacle", 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not (
        any(m.text == "Person ahead, stopping" for m in messages) and any(x.stop for x in drives)
    ):
        now = core.get_clock().now().to_msg()
        for source, label in ((ObstacleReport.DETECTOR, "person"), (ObstacleReport.LIDAR, "")):
            o = ObstacleReport(source=source, distance_m=0.6, label=label, trust=0.9)
            o.header.stamp = now
            seen.publish(o)
        g = GroundReport(source=GroundReport.DEPTH_CAMERA, ground=GroundReport.FLAT, trust=0.9)
        g.seen_to_m, g.header.stamp = 3.0, now
        ground.publish(g)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()
    stops = [x for x in drives if x.stop]
    assert stops and stops[-1].reason == "Person ahead, stopping"
    assert any(m.text == "Person ahead, stopping" for m in messages)
    assert not any(m.text == "Obstacle ahead, stopping" for m in messages)


def test_a_move_of_less_than_a_corridor_is_told_and_given_to_the_host(ros):
    """Both side corridors blocked, but the 3D camera found that 0.5 m to the right frees the
    way (WayReport.right_shift_m): the side is told, the host gets it and how far over."""
    from mana_msgs.msg import DriveRequest, WayReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    messages, drives = [], []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    way = probe.create_publisher(WayReport, "way", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    text = "Obstacle ahead, move right a little."
    end = time.monotonic() + 10.0  # the start-up line is said first
    while time.monotonic() < end and not any(m.text == text for m in messages):
        r = WayReport(trust=0.9, left_m=1.0, ahead_m=1.2, right_m=1.1, right_shift_m=0.5)
        r.header.stamp = core.get_clock().now().to_msg()
        way.publish(r)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()
    assert drives[-1].steer == DriveRequest.STEER_RIGHT
    assert drives[-1].steer_m == pytest.approx(0.5)
    assert text in [m.text for m in messages]
    assert not any(m.text.startswith("Way ahead blocked") for m in messages)


def test_a_cable_across_the_whole_path_is_said_as_such_and_no_side_is_told(ros):
    """The 3D camera's low thing across the path with no move round it: the core stops (its
    obstacle stop, unchanged) and says what it is in place of "Way ahead blocked, ..."."""
    from mana_core import steer
    from mana_msgs.msg import DriveRequest, ObstacleReport, WayReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    messages, drives = [], []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    way = probe.create_publisher(WayReport, "way", 10)
    obstacle = probe.create_publisher(ObstacleReport, "obstacle", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 6.0
    while time.monotonic() < end and not any(m.text == steer.ACROSS_TEXT for m in messages):
        stamp = core.get_clock().now().to_msg()
        o = ObstacleReport(
            source=ObstacleReport.DEPTH_CAMERA, label=steer.ACROSS, distance_m=0.7, trust=0.9
        )
        r = WayReport(trust=0.9, left_m=0.75, ahead_m=0.7, right_m=0.75)
        o.header.stamp = r.header.stamp = stamp
        obstacle.publish(o)
        way.publish(r)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()
    said = [m.text for m in messages]
    assert steer.ACROSS_TEXT in said and not any("a little" in t for t in said)
    assert drives[-1].stop and drives[-1].steer == 0


def test_reports_are_written_to_the_report_log(ros, tmp_path):
    from rclpy.parameter import Parameter

    from mana_msgs.msg import ObstacleReport

    path = tmp_path / "reports.csv"
    core = CoreNode(parameter_overrides=[Parameter("report_log", value=str(path))])
    probe = rclpy.create_node("probe")
    obstacle = probe.create_publisher(ObstacleReport, "obstacle", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 5.0
    while time.monotonic() < end and (not path.exists() or len(path.read_text().splitlines()) < 2):
        report = ObstacleReport(
            source=ObstacleReport.DETECTOR, label="person", distance_m=2.4, trust=0.8
        )
        report.header.stamp = core.get_clock().now().to_msg()
        obstacle.publish(report)
        executor.spin_once(timeout_sec=0.05)
    core.report_log.flush()
    for node in (core, probe):
        node.destroy_node()

    header, first = path.read_text().splitlines()[:2]
    assert header == "time,topic,source,kind,distance_m,trust,step_height_m,seen_to_m,pitch_rad"
    cols = first.split(",")[1:]
    assert cols[:5] == ["obstacle", "DETECTOR", "person", "2.40", "0.80"]
    assert cols[5:] == ["nan", "nan", "nan"]  # step, seen to and pitch belong to other reports


def test_a_person_the_lidar_also_has_is_not_named_something_on_the_floor(ros):
    """Game, campus5, a1 (5 Dec): a person 2.5 m ahead; the 3D camera saw only their lower part
    and reported "something on the floor", and the side was told as "Something on the floor ahead,
    move right a little.". The lidar, whose plane passes over anything on the floor, had them as
    near: the thing stands taller than the floor, and it is not named so. A bottle only the 3D
    camera sees keeps its name."""
    from mana_msgs.msg import ObstacleReport

    core = CoreNode()

    def report(source, distance, label):
        m = ObstacleReport(source=source, distance_m=distance, label=label, trust=0.9)
        m.header.stamp = core.get_clock().now().to_msg()
        core.on_obstacle(m)

    def name():
        return core.ahead_name(core.get_clock().now().nanoseconds / 1e9)

    report(ObstacleReport.DEPTH_CAMERA, 2.2, "something on the floor")
    assert name() == "something on the floor"  # a bottle: only the 3D camera has it
    report(ObstacleReport.LIDAR, 3.6, "")
    assert name() == "something on the floor"  # something else, further on
    report(ObstacleReport.LIDAR, 2.3, "")
    assert name() == ""  # the person: "Obstacle ahead, move right a little."
    report(ObstacleReport.DETECTOR, 2.4, "person")
    assert name() == "person"
    core.destroy_node()


def test_going_round_at_the_slow_speed_says_why_not_level_ground(ros):
    """Game, campus5, 5 Dec (a_r2, c2_r2): level ground, the 3D camera's corridors blocked ahead
    and open to the right: the core sent 30 % with the reason "Level ground" (core log t=45.20,
    reason='Level ground' speed=0.30). The reason sent is the one that sets the speed."""
    from mana_msgs.msg import WayReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    drives = []
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    way = probe.create_publisher(WayReport, "way", 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not any(r.steer == DriveRequest.STEER_RIGHT for r in drives):
        stamp = core.get_clock().now().to_msg()
        for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):
            flat = GroundReport(source=source, ground=GroundReport.FLAT, trust=0.9)
            flat.header.stamp = stamp
            ground.publish(flat)
        r = WayReport(trust=0.9, left_m=1.0, ahead_m=0.85, right_m=float("inf"))
        r.header.stamp = stamp
        way.publish(r)
        executor.spin_once(timeout_sec=0.05)
    tree = core.core.decision.reason  # the tree's own decision, at full speed
    for node in (core, probe):
        node.destroy_node()
    assert tree == "Level ground"
    going_round = [r for r in drives if r.steer == DriveRequest.STEER_RIGHT]
    assert going_round and all(
        r.speed_limit == pytest.approx(0.3) and r.reason == "Obstacle ahead, slowing down"
        for r in going_round
    )


def test_the_slow_down_line_waits_for_a_side_only_a_moment(ros):
    """Game, campus5, cross_r3 (5 Dec, 375.6 s): the decision went to "Obstacle ahead, slowing
    down" and was not said in the 2.2 s it showed it. The line waits for a side about to be told
    (steer.pending, so the side is said first) only STEER_HOLD_S: here a side stays about to be
    told and is never told, as with corridors that keep changing their side."""
    from mana_msgs.msg import ObstacleReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    core.steer.pending = lambda now: True  # a side about to be told, never told
    messages, drives = [], []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    probe.create_subscription(DriveRequest, "drive_request", drives.append, 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    seen = probe.create_publisher(ObstacleReport, "obstacle", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    slow = "Obstacle ahead, slowing down"
    end, slowed_at, said_at = time.monotonic() + 4.0, None, None
    while time.monotonic() < end and said_at is None:
        stamp = core.get_clock().now().to_msg()
        for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):
            flat = GroundReport(source=source, ground=GroundReport.FLAT, trust=0.9)
            flat.header.stamp = stamp
            ground.publish(flat)
        o = ObstacleReport(source=ObstacleReport.LIDAR, distance_m=1.8, trust=0.9)
        o.header.stamp = stamp
        seen.publish(o)
        executor.spin_once(timeout_sec=0.05)
        if slowed_at is None and any(r.reason == slow for r in drives):
            slowed_at = time.monotonic()
        if said_at is None and any(m.text == slow for m in messages):
            said_at = time.monotonic()
    for node in (core, probe):
        node.destroy_node()
    assert slowed_at is not None, "the decision never slowed for the obstacle"
    assert said_at is not None and said_at - slowed_at < 1.5


def _going_round_then_clear(beside: bool) -> list:
    """The 3D camera's corridors: blocked ahead and open to the right (the side is told), then
    clear ahead; with beside, the lidar has something close beside from before it clears (a_r2:
    from 17.6 s, and the way cleared at 20.1 s)."""
    from mana_msgs.msg import ObstacleReport, WayReport

    core, probe = CoreNode(), rclpy.create_node("probe")
    messages = []
    probe.create_subscription(UserMessage, "user_message", messages.append, 10)
    way = probe.create_publisher(WayReport, "way", 10)
    ground = probe.create_publisher(GroundReport, "ground", 10)
    seen = probe.create_publisher(ObstacleReport, "obstacle", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(core)
    executor.add_node(probe)
    start = time.monotonic()
    while time.monotonic() - start < 9.0:
        stamp = core.get_clock().now().to_msg()
        for source in (GroundReport.CAMERA, GroundReport.DEPTH_CAMERA):
            flat = GroundReport(source=source, ground=GroundReport.FLAT, trust=0.9)
            flat.header.stamp = stamp
            ground.publish(flat)
        blocked = time.monotonic() - start < 3.0
        r = WayReport(
            trust=0.9, left_m=1.0, ahead_m=0.85 if blocked else float("inf"), right_m=float("inf")
        )
        r.header.stamp = stamp
        way.publish(r)
        if beside and time.monotonic() - start >= 2.0:  # a_r2: from 2.5 s before the way cleared
            o = ObstacleReport(source=ObstacleReport.LIDAR, distance_m=0.0, label="close beside")
            o.trust, o.bearing_rad, o.header.stamp = 0.9, 1.57, stamp
            seen.publish(o)
        executor.spin_once(timeout_sec=0.05)
    for node in (core, probe):
        node.destroy_node()
    return [m.text for m in messages]


def test_no_way_clear_while_passing_something_close_beside(ros):
    """Game take a_r2 (campus plaza, 5 Dec): after going round a person, "Way clear, go ahead."
    was said and the chair passed them at 0.60 m/s with 0.29 m between its side and them. With
    the lidar telling of them close beside, the slow-down is said and the go-ahead is not."""
    from mana_core import steer

    said = _going_round_then_clear(beside=False)
    assert "Obstacle ahead, move right a little." in said and steer.GO_AHEAD in said
    said = _going_round_then_clear(beside=True)
    assert "Obstacle ahead, move right a little." in said and steer.GO_AHEAD not in said
    assert "Something close beside, slowing down" in said
