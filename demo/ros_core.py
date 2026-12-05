"""One brain in the simulation (--source sim): core_node decides, this server sees and shows (#380).

  server's detections --> ground, obstacle, sound and user_command --> core_node --> drive_request
                                                                                    (the host)
  dashboard <-- core_node's decision and words <-- drive_request and user_message <--+

The reports are the ones this server's own core is given, each stamped with the simulation's time
at which the server stamped it. That core still runs, but what it decides is not shown or said:
core_node's drive_request and user_message are. This server publishes no drive command.

Motion, position, link, presence and health are not sent: core_node has them from the simulation's
own nodes. Sounds are only those this server hears (the microphone or the WAV file); the world's
sound zones reach core_node from tools/sim_sounds.py.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections import deque
from dataclasses import fields

from mana_core.messages import DECISION

from mana_core import decision as d

NO_WORD_S = 3.0  # nothing from core_node for this long: there is no decision to show
NO_CORE = "No decision from core_node"
STOPPED_BY_USER = "Stopped by you"  # the core's reason for a user's stop
PARAMS_S = 5.0  # how often core_node is asked for its limits and mount


class SimClock:
    """The simulation's time at a time on the server's clock. The server stamps its reports on its
    own clock; core_node judges their age on the simulation's, which may run far slower."""

    def __init__(self, keep: int = 3000, every_s: float = 0.02):
        self.samples: deque = deque(maxlen=keep)  # (server time, simulation time)
        self.every_s = every_s
        self.lock = threading.Lock()  # added in the ROS thread, read in the server's

    def add(self, at: float, sim: float) -> None:
        with self.lock:
            if self.samples:
                last_at, last_sim = self.samples[-1]
                if sim < last_sim:
                    self.samples.clear()  # the simulation started again
                elif at - last_at < self.every_s:
                    return
            self.samples.append((at, sim))

    def at(self, when: float) -> float | None:
        """The last simulation time heard by then (never a later one, so a report never looks
        newer than it is), the oldest kept when `when` is before them all, None before any."""
        with self.lock:
            for at, sim in reversed(self.samples):
                if at <= when:
                    return sim
            return self.samples[0][1] if self.samples else None


class CoreLink:
    """Joins one Middleware to core_node. publish(topic, message) sends to ROS; on_drive and
    said.append take what comes back, from any thread."""

    def __init__(self, mw, publish):
        from mana_msgs import msg  # the built workspace: not needed by the phone source

        self.mw, self.publish, self.msg = mw, publish, msg
        self.clock = SimClock()
        self.drive = None  # (DriveRequest, when it came, on the server's clock)
        self.again_until = 0.0  # until then, a user's stop core_node does not show is sent again
        self.said: deque = deque(maxlen=50)  # core_node's user messages not yet shown
        self.own = None  # what this server's own core last decided: shown and said nowhere
        core = mw.core
        core.on_ground = self._also(core.on_ground, "ground", self._ground)
        core.on_obstacle = self._also(core.on_obstacle, "obstacle", self._obstacle)
        core.on_sound = self._also(core.on_sound, "sound", self._sound)
        self._tick, core.tick = core.tick, self.tick
        self._command, mw.on_command = mw.on_command, self.on_command
        self._decide, mw._decide = mw._decide, self.decide
        mw.fired_rule = lambda: "user stop" if core.decision.reason == STOPPED_BY_USER else ""
        # until core_node's limits come (core_params) nothing is held back: this server's own
        # stop distances are a phone's, far shorter than the chair's
        core.obstacle_stop_m = lambda: math.inf
        core.drop_stop_m = lambda source=None: math.inf

    # -- to core_node

    def _stamp(self, message, when: float) -> bool:
        sim = self.clock.at(when)
        if sim is None:
            return False
        stamp = message.header.stamp
        stamp.sec, stamp.nanosec = divmod(round(sim * 1e9), 10**9)
        return True

    def _also(self, theirs, topic: str, make):
        def both(report) -> None:
            message = make(report)
            if self._stamp(message, report.stamp):  # no simulation clock yet: nothing to send
                message.header.frame_id = "camera_link" if topic != "sound" else ""
                self.publish(topic, message)
            theirs(report)

        return both

    def _ground(self, r: d.GroundReport):
        return self.msg.GroundReport(
            trust=float(r.trust),
            source=int(r.source),
            ground=int(r.ground),
            distance_m=float(r.distance_m),
            step_height_m=float(r.step_height_m),
            seen_to_m=float(r.seen_to_m),
        )

    def _obstacle(self, r: d.ObstacleReport):
        return self.msg.ObstacleReport(
            trust=float(r.trust),
            source=int(r.source),
            label=r.label,
            distance_m=float(r.distance_m),
        )

    def _sound(self, r: d.SoundReport):
        return self.msg.SoundReport(
            trust=float(r.trust),
            kind=int(r.kind),
            confidence=float(r.confidence),
            bearing_rad=float(r.bearing_rad),
        )

    def on_command(self, command, trust=1.0, now=None, source="button"):
        """Middleware.on_command, with the command sent on first: a stop waits for nothing."""
        now = self.mw.clock() if now is None else now
        kind = self.msg.UserCommand
        out = kind(
            command=int(command),
            trust=float(trust),
            source=kind.VOICE if source == "voice" else kind.BUTTON,
        )
        self._stamp(out, now)  # sent with or without a clock: core_node does not read its age
        self.publish("user_command", out)
        return self._command(command, trust, now, source)

    # -- back from core_node

    def on_drive(self, message) -> None:
        now = self.mw.clock()
        if self.drive is None or now - self.drive[1] > NO_WORD_S:
            self.again_until = now + NO_WORD_S
        self.drive = (message, now)
        # a stop said while core_node was not there reached no one, and it would drive off: sent
        # again as it comes. Only ever a stop, and only while this server's own core holds one
        if now < self.again_until and message.reason != STOPPED_BY_USER:
            if self.mw.core.stopped_by_user:
                kind = self.msg.UserCommand
                again = kind(command=kind.STOP, trust=1.0, source=kind.BUTTON)
                self._stamp(again, now)
                self.publish("user_command", again)

    def decision(self, now: float) -> d.Decision:
        """core_node's last drive request as a decision to show."""
        if self.drive is None or now - self.drive[1] > NO_WORD_S:
            self.mw._stop_sent = None  # nothing answered a stop: no time to show for it
            return d.Decision(d.Mode.WHEELS, True, 0.0, NO_CORE, d.Priority.WARNING)
        m = self.drive[0]
        if m.reason == STOPPED_BY_USER:
            priority = d.Priority.URGENT
        elif m.stop or m.speed_limit < 1.0:
            priority = d.Priority.WARNING
        else:
            priority = d.Priority.INFO
        speed = round(float(m.speed_limit), 3)  # float32 on the wire
        return d.Decision(d.Mode(m.mode), bool(m.stop), speed, m.reason, priority)

    def tick(self, now: float) -> d.Decision:
        """In place of the server core's tick: it still runs, and core_node's decision is what
        the middleware writes down, shows and answers questions from."""
        self.own = self._tick(now)
        while self.said:
            m = self.said.popleft()
            self.mw._heard_n += 1
            self.mw.heard.append(
                {
                    "n": self.mw._heard_n,
                    "t": round(self.mw._since_start(now), 1),
                    "text": m.text,
                    "priority": d.Priority(m.priority).name,
                    "speak": bool(m.speak),
                    "kind": DECISION,
                }
            )
        self.mw.core.decision = self.decision(now)
        return self.mw.core.decision

    def decide(self, now, kind, text, priority=None, state=None, why="", say=True) -> None:
        """Middleware._decide. A decision is written down but not queued to be said: core_node
        says its own (user_message). Notices (a door's sign, a siren) are said as before."""
        self._decide(now, kind, text, priority, state, why, say and kind != "decision")

    # -- what the server holds back

    def core_params(self, params: dict) -> None:
        """core_node's limits and mount. The server holds back a far obstacle seen in too few
        frames, and a far drop on one depth image, but never one the core would stop for: with
        these, that is judged by core_node's stop distances, from the camera, on either mode."""
        chair = d.DecisionCore(
            d.Limits(**{f.name: params[f.name] for f in fields(d.Limits) if f.name in params}),
            d.Mount(**{f.name: params[f.name] for f in fields(d.Mount) if f.name in params}),
        )
        ahead = max(chair.mount.ahead_of_sensor(d.Source.CAMERA, m, False) for m in d.Mode)
        release = chair.limits.release_m  # a stop held counts a hazard this much further
        obstacle = chair.obstacle_stop_m() + release + ahead
        drop = chair.drop_stop_m() + release
        self.mw.core.obstacle_stop_m = lambda: obstacle
        self.mw.core.drop_stop_m = lambda source=None: drop + (0.0 if source is None else ahead)


def connect(mw, view=None):
    """Join mw to core_node over ROS 2, in a thread of its own. Returns (the link, what stops
    it). Its context is its own, so the sim source's can shut down while a last frame is read.
    view, when given, is kept up to date with which faults are on (the simulation's latched
    `fault_state`), for the dashboard (#381)."""
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.context import Context
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.parameter import parameter_value_to_python
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import String

    from mana_msgs import msg

    context = Context()
    rclpy.init(context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("demo_core_link", context=context)
    publishers = {
        topic: node.create_publisher(kind, topic, 10)
        for topic, kind in (
            ("ground", msg.GroundReport),
            ("obstacle", msg.ObstacleReport),
            ("sound", msg.SoundReport),
            ("user_command", msg.UserCommand),
        )
    }
    closed = threading.Event()

    def publish(topic: str, message) -> None:
        if not closed.is_set():  # a model may finish its last frame as the server stops
            publishers[topic].publish(message)

    link = CoreLink(mw, publish)
    node.create_subscription(
        Clock,
        "clock",
        lambda m: link.clock.add(mw.clock(), m.clock.sec + m.clock.nanosec * 1e-9),
        qos_profile_sensor_data,
    )
    node.create_subscription(msg.DriveRequest, "drive_request", link.on_drive, 10)
    node.create_subscription(msg.UserMessage, "user_message", lambda m: link.said.append(m), 10)
    if view is not None:  # which faults are on, as fault_node last said (latched)
        node.create_subscription(
            String,
            "fault_state",
            lambda m: view.__setitem__("faults", m.data),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
    client = node.create_client(GetParameters, "mana_core/get_parameters")
    names = [f.name for kind in (d.Limits, d.Mount) for f in fields(kind)]
    known: dict = {}

    def got(answer) -> None:
        values = [parameter_value_to_python(v) for v in answer.result().values]
        params = {n: v for n, v in zip(names, values, strict=False) if v is not None}
        if params and params != known:
            known.clear()
            known.update(params)
            link.core_params(params)

    def ask() -> None:  # again and again: core_node may start later, or again with other values
        if client.service_is_ready():
            client.call_async(GetParameters.Request(names=names)).add_done_callback(got)

    node.create_timer(PARAMS_S, ask)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)

    def spin() -> None:
        with contextlib.suppress(ExternalShutdownException):
            executor.spin()

    thread = threading.Thread(target=spin, name="core-link", daemon=True)
    thread.start()

    def stop() -> None:
        closed.set()
        executor.shutdown()
        thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown(context=context)

    return link, stop


def attach(app) -> None:
    """Join this server to core_node from its start to the end of its shutdown."""
    running: list = []
    # the dashboard's view of the simulation: the badge, and which faults are on ("none" until
    # fault_node says). The server puts it in each snapshot (server.broadcast) as "sim".
    view = {"faults": "none"}
    app["sim_view"] = view

    async def start(app) -> None:
        try:
            running.append(connect(app["mw"], view)[1])
        except ImportError as e:
            raise SystemExit(
                f"--source sim needs the built workspace: source install/setup.bash ({e})"
            ) from None

    async def end(app) -> None:
        for stop in running:
            stop()

    app.on_startup.append(start)
    app.on_cleanup.append(end)  # after the sim source's shutdown, which waits for a last frame
