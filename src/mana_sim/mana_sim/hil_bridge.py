"""ROS 2 node: puts a real ESP32 between the host and the simulated chair (docs/hil-plan.md).

    host_node --host_*_topic--> [bridge] --/hil/wheels_cmd, /hil/tracks_cmd--> board
    Gazebo <--/model/mana_chair/*_cmd_vel-- [bridge] <--/hil/wheels_fb, /hil/tracks_fb-- board

The host's output topics are remapped to host_wheels_topic and host_tracks_topic at launch (the
host's code is not changed), so the chair in Gazebo moves only as the board echoes the commands.
The bridge:
- forwards each host command with a sequence number in linear.z, as long as they come;
- sends /hil/heartbeat (UInt32) at heartbeat_hz only while host commands are fresh;
- gives Gazebo the board's echo, and zero when the echoes stop (the drive plugins keep the last
  command they get, so a silent link must not leave the chair driving);
- writes a JSON-lines log (see hil_logic.log_line) for tools/hil_link.py and tools/hil_faults.py.
A std_msgs/Empty on /hil/bridge/replay sends an old command again with its old number: the
duplicate-command fault. The bridge itself ignores echoes whose number is not new.
The logic is in hil_logic.py; this file only wires it to topics.
"""

import time

import rclpy
from geometry_msgs.msg import Twist, Vector3
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, Int32, UInt32

from mana_sim.hil_logic import STREAMS, EchoHold, Heartbeat, RoundTrip, log_line

CHAIR = "/model/mana_chair"
REPLAY_BACK = 40  # commands back (2 s at 20 Hz): old enough to be plainly stale


class HilBridge(Node):
    def __init__(self):
        super().__init__("mana_hil_bridge")
        p = self.declare_parameter
        host = {
            "wheels": p("host_wheels_topic", "/hil/host/wheels_cmd").value,
            "tracks": p("host_tracks_topic", "/hil/host/tracks_cmd").value,
        }
        board = p("board_prefix", "/hil").value
        gazebo = {
            "wheels": p("gazebo_wheels_topic", f"{CHAIR}/wheels_cmd_vel").value,
            "tracks": p("gazebo_tracks_topic", f"{CHAIR}/tracks_cmd_vel").value,
        }
        self.fresh_s = p("command_fresh_s", 0.2).value
        echo_hold_s = p("echo_hold_s", 0.3).value
        heartbeat_hz = p("heartbeat_hz", 20.0).value
        sim_hz = p("sim_rate_hz", 20.0).value
        self.log = open(p("log_path", "hil_bridge.jsonl").value, "a", buffering=1)  # noqa: SIM115
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)  # as the firmware

        self.trip = RoundTrip()
        self.beat = Heartbeat(self.fresh_s)
        self.last_command_at: float | None = None
        self.sent: dict[str, dict[int, tuple[float, float]]] = {s: {} for s in STREAMS}
        self.hold = {s: EchoHold(echo_hold_s) for s in STREAMS}
        self.status: int | None = None
        self.to_board, self.to_sim = {}, {}
        for s in STREAMS:
            self.to_board[s] = self.create_publisher(Twist, f"{board}/{s}_cmd", reliable)
            self.to_sim[s] = self.create_publisher(Twist, gazebo[s], 10)
            self.create_subscription(Twist, host[s], lambda m, s=s: self.on_command(s, m), reliable)
            self.create_subscription(
                Twist, f"{board}/{s}_fb", lambda m, s=s: self.on_echo(s, m), reliable
            )
        self.heartbeat = self.create_publisher(UInt32, f"{board}/heartbeat", reliable)
        self.create_subscription(Int32, f"{board}/status", self.on_status, reliable)
        self.create_subscription(Empty, f"{board}/bridge/replay", self.on_replay, 10)
        self.create_timer(1.0 / heartbeat_hz, self.on_beat)
        self.create_timer(1.0 / sim_hz, self.on_sim)

    def write(self, ev: str, **fields) -> None:
        self.log.write(log_line(ev, time.monotonic(), **fields) + "\n")

    def send(self, stream: str, seq: int, x: float, turn: float) -> None:
        self.to_board[stream].publish(
            Twist(linear=Vector3(x=x, z=float(seq)), angular=Vector3(z=turn))
        )

    def on_command(self, stream: str, m: Twist) -> None:
        now = time.monotonic()
        self.last_command_at = now
        seq = self.trip.stamp(stream, now)
        x, turn = float(m.linear.x), float(m.angular.z)
        self.sent[stream][seq] = (x, turn)
        self.sent[stream].pop(seq - 2 * REPLAY_BACK, None)
        self.send(stream, seq, x, turn)
        self.write("cmd", stream=stream, seq=seq, x=x)

    def on_echo(self, stream: str, m: Twist) -> None:
        now = time.monotonic()
        seq = int(m.linear.z)
        e = self.trip.echo(stream, seq, now)
        if e.status == "ok":
            self.hold[stream].update(float(m.linear.x), float(m.angular.z), now)
            self.write("echo", stream=stream, seq=seq, rtt_s=round(e.rtt_s, 6), x=m.linear.x)
        else:
            self.write("stale", stream=stream, seq=seq, why=e.status)

    def on_status(self, m: Int32) -> None:
        if m.data != self.status:
            self.status = m.data
            self.write("status", v=int(m.data))

    def on_beat(self) -> None:
        n = self.beat.next_beat(time.monotonic(), self.last_command_at)
        if n is not None:
            self.heartbeat.publish(UInt32(data=n))
            self.write("hb", n=n)

    def on_sim(self) -> None:
        now = time.monotonic()
        for s in STREAMS:
            x, turn = self.hold[s].speed(now)
            self.to_sim[s].publish(Twist(linear=Vector3(x=x), angular=Vector3(z=turn)))

    def on_replay(self, _: Empty) -> None:
        for s in STREAMS:
            seq = self.trip.old(s, REPLAY_BACK)
            if seq in self.sent[s]:
                self.send(s, seq, *self.sent[s][seq])
                self.write("replay", stream=s, seq=seq)


def main(args=None):
    rclpy.init(args=args)
    node = HilBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
