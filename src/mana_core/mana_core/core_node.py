"""ROS 2 node for the decision core.

Listens to the module reports (ground, obstacle, motion, position, link, presence and health) and
the user's commands, decides at 10 Hz, and publishes a drive request for the host every tick.
Messages for the user go through a queue (messages.py): one at a time, the most urgent first.
With the parameter directions set, the node also says what is ahead, for a host with no chair such
as a smart cane. The thresholds in Limits are ROS parameters with the same names. With the
parameter controller set to baseline, the if-else baseline (baseline.py) decides instead, so a
drive can be repeated and compared (#81). The device's mobility state (mobility.py: floor
navigation, stair ascent, emergency stop, ...) goes out on mobility_state every tick, for the
host's own control.

Every change of decision is logged at INFO (time, reason, stop, speed, mode), so a run's core log
says why the chair stopped. With the parameter report_log set to a file, every obstacle and ground
report is also written to it as CSV (time, topic, source, kind, distance, trust): a run's timeline.

With the parameter rear_sensors true (default false), the host drives both ways and has sensors
that look behind it: ground and obstacle reports with behind set are read while it reverses, the
others while it drives forward (two_way.py). The way is the sign of linear.x on cmd_vel, what the
host is asked to do. The rear sensors' places are the parameters rear.front_wheels_m,
rear.front_tracks_m, rear.camera_m, rear.depth_camera_m, rear.lidar_m, rear.cliff_m and
rear.ultrasonic_m, behind the device's point. A change of way is decided at once, without waiting
for the next tick; the drive request says which way it was decided for (behind), and its reason
says "behind" while looking behind.
With rear_sensors false, reports with behind set are not used.
"""

import math
from dataclasses import fields, replace

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Empty, Int32, String

from mana_core import decision as d
from mana_core import steer, two_way
from mana_core.baseline import BaselineController
from mana_core.messages import (
    SAID_AS,
    Message,
    MessageQueue,
    WayTeller,
    direction,
    named_reason,
)
from mana_core.mobility import Supervisor
from mana_core.monitor import Monitor
from mana_msgs.msg import (
    DriveRequest,
    GroundReport,
    HealthReport,
    LinkReport,
    MotionReport,
    ObstacleReport,
    PositionReport,
    PresenceReport,
    SoundReport,
    UserCommand,
    UserMessage,
    WayReport,
)

# a decision that the steer line ("Obstacle ahead, move left a little.") already tells: said before
# it, it held the side back until the way was clear and the side was dropped (Gazebo, 1 Dec)
STEER_SAYS = frozenset({"Obstacle ahead, slowing down"})
# slowing for something beside the path, not in it: no "Way clear, go ahead." over these (on_way)
PASSING_SAYS = frozenset({d.BESIDE_SLOW, d.PASSAGE_SLOW})
# ahead_name: another sensor's report this close to a low thing's (or nearer) is the same thing,
# standing taller than the floor
FLOOR_NAME_M = 0.3
# the slow-down line waits this long at most for a side about to be told (tick's hold)
STEER_HOLD_S = 0.5
# the parts of the Mount that differ behind the device (rear_sensors)
REAR_MOUNT = (
    "front_wheels_m",
    "front_tracks_m",
    "camera_m",
    "depth_camera_m",
    "lidar_m",
    "cliff_m",
    "ultrasonic_m",
    "ring_clear_m",
)
# rear_sensors: with nothing asked after this long, say so: a wrong remap leaves the rear unread
NO_WAY_ASKED_S = 5.0
# rear_sensors: the 3D camera behind is gone while the core would only say it is on tracks, or
# that it cannot see
NOTHING_BEHIND = "Nothing watching behind, slowing down"
UNWATCHED = ("On tracks until the ground is level", d.NO_DEPTH)


class CoreNode(Node):
    def __init__(self, **node_args):  # for example parameter_overrides, in tests
        super().__init__("mana_core", **node_args)
        limits = d.Limits(
            **{f.name: self.declare_parameter(f.name, f.default).value for f in fields(d.Limits)}
        )
        # where the front and the sensors are (all 0: the reports measure from the front, #96)
        mount = d.Mount(
            **{f.name: self.declare_parameter(f.name, f.default).value for f in fields(d.Mount)}
        )
        # "baseline" puts the if-else baseline in place of the core, for the same drive (#81)
        controller = self.declare_parameter("controller", "mana").value
        self.two_way = self.declare_parameter("rear_sensors", False).value
        if limits.climb_reverse and not self.two_way:
            raise ValueError("climb_reverse needs rear_sensors: the climb is watched behind")
        rear = None
        if self.two_way:
            if controller != "mana":
                raise ValueError("rear_sensors needs controller mana")
            rear = replace(
                mount,
                **{
                    k: self.declare_parameter(f"rear.{k}", getattr(mount, k)).value
                    for k in REAR_MOUNT
                },
            )
        elif controller not in ("mana", "baseline"):
            raise ValueError(f"controller must be mana or baseline, not {controller!r}")
        self.controller = controller
        self.built = (limits, mount, rear)
        self.message_s = (
            self.declare_parameter("message_gap_s", 1.5).value,
            self.declare_parameter("message_max_age_s", 6.0).value,
        )
        self.quiet_under_stop = self.declare_parameter("steer_quiet_under_stop", False).value
        self.fresh()
        # a simulation's new start (the game puts the chair elsewhere): the core as at startup,
        # on mana/reset. Never on a device: what the core holds is what it has seen
        if self.declare_parameter("allow_reset", False).value:
            self.create_subscription(Empty, "mana/reset", self.on_reset, 1)
        path = self.declare_parameter("report_log", "").value
        self.report_log = open(path, "w", buffering=1) if path else None  # noqa: SIM115
        if self.report_log:
            self.report_log.write(
                "time,topic,source,kind,distance_m,trust,step_height_m,seen_to_m,pitch_rad\n"
            )
        # step directions ("Steps up ahead, 2 metres.") for a host with no chair, such as a cane
        self.directions = self.declare_parameter("directions", False).value
        if self.directions and controller == "baseline":
            self.get_logger().warning("the baseline does not say what is ahead: directions is off")
            self.directions = False
        self.create_subscription(GroundReport, "ground", self.on_ground, 10)
        self.create_subscription(ObstacleReport, "obstacle", self.on_obstacle, 10)
        self.create_subscription(MotionReport, "motion", self.on_motion, 10)
        self.create_subscription(PositionReport, "position", self.on_position, 10)
        self.create_subscription(LinkReport, "link", self.on_link, 10)
        self.create_subscription(PresenceReport, "presence", self.on_presence, 10)
        self.create_subscription(SoundReport, "sound", self.on_sound, 10)
        self.create_subscription(HealthReport, "health", self.on_health, 10)
        # the host's odometry: how far it really went, for the close approach (CloseApproach)
        self.create_subscription(Odometry, "odom", self.on_odometry, 10)
        # each frame the detector looked at (detector_node): also for the close approach only
        self.create_subscription(ObstacleReport, "detector_frame", self.on_detector_frame, 10)
        self.create_subscription(UserCommand, "user_command", self.on_command, 10)
        if self.two_way:
            self.way_asked = False
            self.create_subscription(Twist, "cmd_vel", self.on_way_asked, 10)
            self.way_check = self.create_timer(NO_WAY_ASKED_S, self.check_way_asked)
        self.create_subscription(WayReport, "way", self.on_way, 10)
        self.drive = self.create_publisher(DriveRequest, "drive_request", 10)
        self.message = self.create_publisher(UserMessage, "user_message", 10)
        # how many outputs the monitor has made more cautious so far (0 for a healthy tree)
        self.overrides = self.create_publisher(Int32, "monitor_overrides", 10)
        self.state = self.create_publisher(String, "mobility_state", 10)
        self.create_timer(0.1, self.tick)

    def fresh(self) -> None:
        """Everything the core holds, as at startup: the tree's memory (edges, latches, the
        mode, held stops), the monitor's, the messages waiting, the way and the side told."""
        limits, mount, rear = self.built
        if self.two_way:
            self.core = two_way.TwoWayCore(limits, mount, rear)
        elif self.controller == "mana":
            self.core = d.DecisionCore(limits, mount)
        else:
            self.core = BaselineController(limits)
        # a last check outside the tree: it can only make the output more cautious (monitor.py);
        # not on the baseline, whose drives are repeated and compared as they are (#81)
        if self.two_way:
            self.monitor = two_way.TwoWayMonitor(limits, mount, rear)
        else:
            self.monitor = Monitor(limits, mount)
        self.last_reason = None
        self.named = None  # (the core's reason, the reason with a name): tick
        self.held_since = None  # when the slow-down line began to wait for a side (tick)
        # what the user hears: one message at a time, the most urgent first (see messages.py)
        self.queue = MessageQueue(gap_s=self.message_s[0], max_age_s=self.message_s[1])
        # which way is open when the way ahead is blocked, from the 3D camera's three corridors
        self.way = WayTeller()
        # and which side to move to when something is in the way and a side is open (steer.py)
        self.steer = steer.SteerGuide(quiet_under_stop=self.quiet_under_stop)
        # the all-round view's last report ahead (stamp, from the front, bearing): steer.close_side
        self.surround_seen = None
        # the baseline has no branches or motion to read a state from
        self.supervisor = Supervisor() if self.controller == "mana" else None

    def on_reset(self, _msg: Empty) -> None:
        """allow_reset: the simulation put the device somewhere else (the game's new start). An
        edge seen on the way down a flight held "Drop ahead, stopping" at the next start on level
        floor (Gazebo, 9 Dec, g7): the gate was reset there, the core was not.

        A reset also forgets the user's own choices: STOP, SLOW_DOWN (the speed), MANUAL and
        TRACKS. The game does not send them again: a new start is a new drive, the chair put down
        on its wheels with go_to's trip cancelled (its own choices with it), and the game's own
        commands (TRACKS or AUTOMATIC on its keys, yes and no) are for the moment they are
        pressed (review of #518)."""
        self.fresh()
        self.get_logger().info("reset: the core as at startup (a new start in the simulation)")

    @staticmethod
    def measured(msg) -> float:
        return Time.from_msg(msg.header.stamp).nanoseconds / 1e9

    def ignore(self, kind, msg) -> None:
        self.get_logger().warning(f"ignored a {kind} with an unknown code: {msg}")

    def on_way_asked(self, m: Twist) -> None:
        """Which way to look: the way the host is asked to drive (two_way.way)."""
        self.way_asked = True
        behind = two_way.way(m.linear.x, self.core.behind)
        if behind != self.core.behind:
            self.core.look(behind)
            self.monitor.look(behind)
            self.get_logger().info(f"looking {'behind' if behind else 'ahead'}")
            self.tick()  # the request out there was decided for the other way

    def check_way_asked(self) -> None:
        """Once, a while after the start (rear_sensors)."""
        self.way_check.cancel()
        if not self.way_asked:
            self.get_logger().warning(
                f"rear_sensors: nothing has come on {self.resolve_topic_name('cmd_vel')} yet, "
                "so only the sensors ahead are read. Is the topic remapped?"
            )

    def take(self, kind: str, report, behind: bool) -> None:
        """A ground or obstacle report to the core and the monitor, for the way it looks."""
        for to in (self.core, self.monitor):
            if self.two_way:
                getattr(to, f"on_{kind}")(report, behind)
            elif not behind:  # a host that only looks ahead has no use for what is behind it
                getattr(to, f"on_{kind}")(report)

    def on_ground(self, m: GroundReport) -> None:
        try:
            report = d.GroundReport(
                self.measured(m),
                m.trust,
                d.Source(m.source),
                d.Ground(m.ground),
                m.distance_m,
                m.step_height_m,
                m.seen_to_m if m.seen_to_m > 0 else math.nan,  # 0 is a sender that never set it
                clear_m=m.clear_m if m.clear_m > 0 else math.nan,
            )
        except ValueError:
            return self.ignore("ground report", m)
        self.record(
            "rear ground" if m.behind else "ground",
            m,
            d.Source(m.source).name,
            d.Ground(m.ground).name,
            m.distance_m,
            step_m=report.step_height_m,
            seen_m=report.seen_to_m,
        )
        self.take("ground", report, m.behind)

    def on_obstacle(self, m: ObstacleReport) -> None:
        try:
            report = d.ObstacleReport(
                self.measured(m),
                m.trust,
                d.Source(m.source),
                m.distance_m,
                m.label,
                m.surface_m,
                m.bearing_rad,
            )
        except ValueError:
            return self.ignore("obstacle report", m)
        if (
            report.source == d.Source.SURROUND
            and not m.behind
            and m.trust >= self.core.limits.min_trust
        ):
            ahead = self.core.from_front_m(d.Source.SURROUND, m.distance_m)
            self.surround_seen = (report.stamp, ahead, m.bearing_rad)
        topic = "rear obstacle" if m.behind else "obstacle"
        if m.label not in d.STILL_LABELS or math.isfinite(m.distance_m):  # not "nothing beside"
            self.record(topic, m, d.Source(m.source).name, m.label or "obstacle", m.distance_m)
        self.take("obstacle", report, m.behind)

    def record(
        self,
        topic: str,
        m,
        source: str,
        kind: str,
        distance_m: float,
        step_m: float = math.nan,
        seen_m: float = math.nan,
        pitch_rad: float = math.nan,
    ) -> None:
        """One CSV row per report: the step height and how far ground was seen for a ground
        report, the pitch for a motion one, so a held or released stop can be read against them
        beside the core log (Gazebo, 30 Nov)."""
        if self.report_log:
            now = self.get_clock().now().nanoseconds / 1e9
            self.report_log.write(
                f"{now:.3f},{topic},{source},{kind},{distance_m:.2f},{m.trust:.2f},"
                f"{step_m:.2f},{seen_m:.2f},{pitch_rad:.3f}\n"
            )

    def on_way(self, m: WayReport) -> None:
        """Told as a notice through the same queue as the decisions; a stale or untrusted report,
        or the baseline in place of the core, says nothing."""
        now = self.get_clock().now().nanoseconds / 1e9
        if (
            self.controller != "mana"
            or (self.two_way and self.core.behind)  # the corridors are the way ahead
            or m.trust < self.core.limits.min_trust
            or now - self.measured(m) > 1.0
        ):
            return
        lanes = (m.left_m, m.ahead_m, m.right_m)
        left, ahead, right = (self.core.from_front_m(d.Source.DEPTH_CAMERA, x) for x in lanes)
        before = self.steer.side
        shifts = (m.left_shift_m, m.right_shift_m)  # sideways: the same from the front
        if self.surround_seen is not None and now - self.surround_seen[0] <= 1.0:
            left, right, shifts = steer.close_side(left, right, shifts, *self.surround_seen[1:])
        what = self.ahead_name(now)
        stopped = self.core.decision.stop
        said = self.steer.on_frame(
            left, ahead, right, now, self.queue, what, shifts, stopped=stopped
        )
        if said and said.text == steer.GO_AHEAD and self.core.decision.reason in PASSING_SAYS:
            # the way ahead is clear, but something is close beside: the slow-down says so, and
            # "Way clear, go ahead." is not said over it (it was, at full speed, 0.29 m from a
            # person the SAHARA chair was passing: Gazebo, campus plaza, game take a_r2, 5 Dec)
            said = None
        if said:
            self.queue.push(said, now)
            if self.steer.side:  # "Obstacle ahead, move left a little." says the slow-down too
                self.queue.waiting = [w for w in self.queue.waiting if w.text not in STEER_SAYS]
                # and the slow-down already being said does not hold it back to be dropped
                self.queue.cut_short(STEER_SAYS, now)
        if self.steer.side != before:
            self.get_logger().info(
                f"t={now:.2f} steer={self.steer.side} shift={self.steer.shift:.2f} "
                f"lanes={lanes} shifts={shifts}"
            )
        # "Way ahead blocked, ..." only when no side is open to steer to: with one open, the
        # steer guide's "move left a little" says it (an ahead of inf clears its line)
        sides_open = (
            bool(self.steer.side)
            or any(steer.free(x) for x in (left, right))
            or any(x > 0.0 for x in shifts)
        )
        if said := self.way.on_frame(
            left, math.inf if sides_open else ahead, right, now, self.queue
        ):
            if what == steer.ACROSS:  # a cable across the whole path: say what it is
                said = replace(said, text=steer.ACROSS_TEXT)
            self.queue.push(said, now)

    def ahead_name(self, now: float) -> str:
        """What is in the way, for "Chair ahead, move ...": the nearest fresh, trusted obstacle
        that a sensor named (a detector's label before the 3D camera's "obstacle"), else ""."""
        lim = self.core.limits
        named = [
            r
            for r in self.core.obstacles.values()
            if r.label
            and r.label not in d.PASSING
            and r.label not in d.STILL_LABELS  # where it is, not what: never "Beside ahead"
            and r.trust >= lim.min_trust
            and 0.0 <= now - r.stamp <= lim.max_age_s
        ]
        # a low thing on the floor that another sensor also has, as near or nearer, stands taller
        # than the floor: a person 2.5 m ahead was told as "Something on the floor ahead" (the
        # 3D camera saw only their lower part, the lidar had them; game, campus5, 5 Dec)
        others = [
            r.distance_m
            for r in self.core.obstacles.values()
            if r.label != steer.ON_FLOOR
            and r.label not in d.PASSING
            and r.trust >= lim.min_trust
            and 0.0 <= now - r.stamp <= lim.max_age_s
        ]
        named = [
            r
            for r in named
            if r.label != steer.ON_FLOOR
            or not any(x <= r.distance_m + FLOOR_NAME_M for x in others)
        ]
        if not named:
            return ""
        best = min(named, key=lambda r: (r.label in steer.GENERIC, r.distance_m))
        return SAID_AS.get(best.label, best.label)

    def on_motion(self, m: MotionReport) -> None:
        kind = "slip" if m.wheel_slip else "-"
        self.record("motion", m, "MOTION", kind, math.nan, pitch_rad=m.pitch_rad)
        report = d.MotionReport(self.measured(m), m.trust, m.pitch_rad, m.roll_rad, m.wheel_slip)
        self.core.on_motion(report)
        self.monitor.on_motion(report)

    def on_detector_frame(self, m: ObstacleReport) -> None:
        report = d.ObstacleReport(
            self.measured(m), m.trust, d.Source.DETECTOR, m.distance_m, m.label, 0.0, m.bearing_rad
        )
        self.core.on_detector_frame(report)
        self.monitor.on_detector_frame(report)

    def on_odometry(self, m: Odometry) -> None:
        stamp, speed, turn = self.measured(m), m.twist.twist.linear.x, m.twist.twist.angular.z
        self.core.on_odometry(stamp, speed, turn)
        self.monitor.on_odometry(stamp, speed, turn)

    def on_position(self, m: PositionReport) -> None:
        try:
            source = d.PositionSource(m.source)
        except ValueError:
            return self.ignore("position report", m)
        self.core.on_position(d.PositionReport(self.measured(m), m.trust, source, m.error_m))

    def on_presence(self, m: PresenceReport) -> None:
        try:
            source = d.PresenceSource(m.source)
        except ValueError:
            return self.ignore("presence report", m)
        self.core.on_presence(
            d.PresenceReport(self.measured(m), m.trust, source, m.present, m.zone)
        )

    def on_sound(self, m: SoundReport) -> None:
        try:
            kind = d.SoundKind(m.kind)
        except ValueError:
            return self.ignore("sound report", m)
        self.core.on_sound(
            d.SoundReport(self.measured(m), m.trust, kind, m.confidence, m.bearing_rad)
        )

    def on_health(self, m: HealthReport) -> None:
        self.core.on_health(d.HealthReport.from_msg(self.measured(m), m))

    def on_link(self, m: LinkReport) -> None:
        try:
            link = d.Link(m.link)
        except ValueError:
            return self.ignore("link report", m)
        report = d.LinkReport(self.measured(m), m.trust, link, m.connected, m.missed_heartbeats)
        self.core.on_link(report)
        self.monitor.on_link(report)

    def on_command(self, m: UserCommand) -> None:
        try:
            command = d.Command(m.command)
        except ValueError:
            return self.ignore("user command", m)
        self.core.on_command(command, m.trust)
        self.monitor.on_command(command, m.trust)

    def tick(self) -> None:
        now = self.get_clock().now()
        dec = self.core.tick(now.nanoseconds / 1e9)
        behind = self.two_way and self.core.behind
        # a side to steer to is from the corridors ahead: none while looking behind
        side = 0
        if self.controller == "mana" and not behind:
            side = self.steer.hint(now.nanoseconds / 1e9)
        # going round something: at the slow speed, in manual mode too, so that there is time to
        # move over before the obstacle stop (only ever lower: a stop stays a stop, the stop
        # distances stay the tree's, and the monitor below still checks the result)
        if side and not dec.stop and dec.speed_limit > self.core.limits.slow:
            # with the reason that sets the speed: going round what is ahead, which the steer
            # line says (not "Level ground" at 30 %: game, campus5, 5 Dec)
            dec = replace(
                dec,
                speed_limit=self.core.limits.slow,
                reason=next(iter(STEER_SAYS)),
                priority=max(dec.priority, d.Priority.WARNING),
            )
            self.core.on_override(dec.stop, dec.speed_limit)  # the travel counts from it
        if self.controller == "mana":
            asking = dec.reason == d.ASK_DOWN
            v = self.monitor.check(now.nanoseconds / 1e9, dec.stop, dec.speed_limit, asking)
            if v.overridden:  # only ever a stop or a lower speed limit
                self.get_logger().warning(f"monitor override: {v.reason}")
                # the travel it counts is from what the host is sent (Gazebo, 30 Nov, run 10)
                self.core.on_override(v.stop, v.speed_limit)
                dec = replace(
                    dec,
                    stop=v.stop,
                    speed_limit=v.speed_limit,
                    reason=f"Monitor override, {v.reason}",
                    priority=d.Priority.URGENT,
                )
                self.overrides.publish(Int32(data=self.monitor.overrides))
        # what is in the way by its name, where the detector names it and a range sensor has it
        # there (messages.named_reason): kept while the reason stays, so the name does not flicker
        # with the detector's frames. The checks below use the reason as the core gave it
        said = dec.reason
        if not behind and self.controller == "mana":
            said = named_reason(self.core, dec.reason, now.nanoseconds / 1e9)
            if said != dec.reason:
                self.named = (dec.reason, said)
            elif self.named is not None and self.named[0] == dec.reason:
                said = self.named[1]
            else:
                self.named = None
        if behind:  # the words only: the core's own decision and what it asked stay as they are
            if not dec.stop and dec.reason in UNWATCHED and self.core._depth_missing():
                dec = replace(dec, reason=NOTHING_BEHIND, priority=d.Priority.WARNING)
            dec = replace(dec, reason=two_way.said_behind(dec.reason))
        out = DriveRequest(
            mode=int(dec.mode),
            stop=dec.stop,
            speed_limit=dec.speed_limit,
            reason=said if not behind else dec.reason,
            steer=side,
            steer_m=self.steer.shift if side else 0.0,
            behind=behind,
            # something beside or behind is in the way of a turn or a reverse: no escape either
            still=dec.stop and self.controller == "mana" and self.core.still(),
            # the user's own choices, for a driver that changes them for a while (go_to)
            automatic=self.core.automatic,
            user_mode=int(getattr(self.core, "user_mode", 0)),
            user_speed=float(getattr(self.core, "user_speed", 1.0)),
        )
        out.header.stamp = now.to_msg()
        self.drive.publish(out)
        if self.supervisor is not None:
            state = self.supervisor.update(self.core)
            self.state.publish(String(data=state.value))
            if (bad := self.supervisor.illegal) and bad[-1].at_s == self.core.now:
                self.get_logger().error(f"mobility state change not allowed: {bad[-1]}")
        seconds = now.nanoseconds / 1e9
        # a side about to be told (seen, not yet confirmed): the slow-down line waits a tick or
        # two, so the side is said first and not queued behind it (2 of 15 automatic runs, #359)
        hold = dec.reason in STEER_SAYS and not side and self.steer.pending(seconds)
        # a tick or two, not more: with the corridors flickering between a side and clear, the
        # side was "about to be told" for 2 s and "Obstacle ahead, slowing down" was never said
        # while the decision showed it (game, campus5, cross_r3, 5 Dec)
        if hold and out.reason != self.last_reason:
            self.held_since = self.held_since if self.held_since is not None else seconds
            hold = seconds - self.held_since < STEER_HOLD_S
        else:
            self.held_since = None
        said = out.reason
        if said != self.last_reason and not hold:
            speak = dec.priority >= d.Priority.WARNING
            if not (side and dec.reason in STEER_SAYS):  # the steer line says it (on_way)
                self.queue.push(Message(said, dec.priority, speak, seconds), seconds)
            self.last_reason = said
            self.get_logger().info(
                f"t={seconds:.2f} reason={said!r} stop={dec.stop} "
                f"speed={dec.speed_limit:.2f} mode={dec.mode.name}"
            )
        if self.directions:
            if ahead := direction(self.core, seconds):
                if behind:
                    ahead = replace(ahead, text=two_way.said_behind(ahead.text))
                self.queue.push(ahead, seconds)
            else:
                self.queue.direction_gone()
        if said := self.queue.release(seconds):
            msg = UserMessage(priority=int(said.priority), text=said.text, speak=said.speak)
            msg.header.stamp = out.header.stamp
            self.message.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CoreNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.report_log:
            node.report_log.close()
        node.destroy_node()
        rclpy.try_shutdown()
