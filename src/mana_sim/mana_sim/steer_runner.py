"""ROS 2 program: plays one steer scenario on the running simulation and records it.

    ros2 run mana_sim steer_runner steer_centre manual --out run.json --ready ready \
        --ros-args -p use_sim_time:=true

As scenario_runner.py: it waits for the chair to settle, writes the --ready file (the core is
started then), stands in for the camera's ground classifier (level ground), and the run begins
with the core's first drive request. It records the chair's pose from the ground truth, the drive
requests and what the user hears, and the nearest the chair's footprint came to a box. In manual
mode it is also the person who drives (steer_scenarios.py): it says MANUAL to the core, takes the
supervisor's controls and drives by what it hears. The run ends at the end, at a contact, or at
the time limit; the trace is written as JSON.
"""

import argparse
import json
import sys

import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import Command, Ground
from mana_core.steer import GO_AHEAD
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from mana_msgs.msg import DriveRequest, GroundReport, UserCommand, UserMessage
from mana_sim import gazebo_scenarios as gs
from mana_sim import steer_scenarios as ss
from mana_sim.steer_drive import Sidestep, yaw_of

TICK_S = 0.1
READY_TIMEOUT_S = 90.0
SETTLE_AFTER_S = 5.0
SETTLED_M = 0.002
PERSON_MPS = 0.6  # the scripted person's pace; the host caps it at the core's speed limit
# how far "a little" turns them: the go-ahead reaches them only once the side has been said (about
# 2 s), and at the host's 0.5 rad they had turned onto the far chair of the gap by then (Gazebo)
PERSON_ANGLE_RAD = 0.3


class SteerRunner(Node):
    def __init__(self, run: ss.SteerRun, mode: str, out: str, ready: str) -> None:
        super().__init__("steer_runner")
        self.run_, self.manual, self.out, self.ready_file = run, mode == "manual", out, ready
        self.pose: tuple[float, float, float] | None = None
        self.settling: list[tuple[float, float]] = []
        self.ready_at: float | None = None
        self.t0: float | None = None
        self.started = self.now_s()
        self.request: DriveRequest | None = None
        self.samples: list = []
        self.heard: list = []
        self.min_clear = float("inf")
        self.finished = self.failed = False
        # the scripted person: the side last heard, and whether they were told it is blocked
        self.side, self.halted, self.sidestep = 0, False, Sidestep(max_angle_rad=PERSON_ANGLE_RAD)
        self.create_subscription(Odometry, "/model/mana_chair/ground_truth", self.on_truth, 10)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(UserMessage, "user_message", self.on_message, 10)
        self.ground = self.create_publisher(GroundReport, "ground", 10)
        self.command = self.create_publisher(UserCommand, "user_command", 10)
        self.drive = self.create_publisher(Twist, "cmd_vel/supervisor", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.control = self.create_publisher(Bool, "supervisor/control", latched)
        self.create_timer(TICK_S, self.tick)

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_truth(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = (p.x, p.y, yaw_of(q.x, q.y, q.z, q.w))
        self.settling = [s for s in self.settling if s[0] > self.now_s() - 1.0]
        self.settling.append((self.now_s(), p.x))

    def on_request(self, m: DriveRequest) -> None:
        self.request = m

    def on_message(self, m: UserMessage) -> None:
        if self.t0 is None:
            return
        self.heard.append((round(self.now_s() - self.t0, 2), m.text))
        if side := ss.side_of(m.text):
            self.side, self.halted = side, False
        elif m.text == GO_AHEAD:
            self.side, self.halted = 0, False
        elif m.text.startswith(ss.BLOCKED):
            self.halted = True

    def settled(self) -> bool:
        if self.pose is None or self.now_s() < SETTLE_AFTER_S or len(self.settling) < 5:
            return False
        xs = [x for _, x in self.settling]
        return max(xs) - min(xs) < SETTLED_M

    def tick(self) -> None:
        if self.finished:
            return
        now = self.now_s()
        g = GroundReport(trust=gs.CAMERA_TRUST, source=GroundReport.CAMERA, ground=int(Ground.FLAT))
        g.distance_m = g.step_height_m = float("nan")
        g.header.stamp = self.get_clock().now().to_msg()
        self.ground.publish(g)  # the camera's classifier: level ground
        if self.ready_at is None:
            if self.settled():
                self.ready_at = now
                open(self.ready_file, "w").write("ready\n")
            elif now - self.started > READY_TIMEOUT_S:
                self.finish("the chair did not settle", failed=True)
            return
        if self.t0 is None:
            if self.request is not None:
                self.t0 = now
                if self.manual:
                    self.command.publish(
                        UserCommand(
                            source=UserCommand.BUTTON, command=int(Command.MANUAL), trust=1.0
                        )
                    )
                    self.control.publish(Bool(data=True))
            elif now - self.ready_at > READY_TIMEOUT_S:
                self.finish("the core did not answer", failed=True)
            return
        t, (x, y, yaw), r = now - self.t0, self.pose, self.request
        if self.manual:
            forward = 0.0 if self.halted else PERSON_MPS
            turn = 0.0 if self.halted else self.sidestep.turn(self.side, x, y, yaw)
            self.drive.publish(Twist(linear=Vector3(x=forward), angular=Vector3(z=turn)))
        self.samples.append(
            [round(t, 2), round(x - self.run_.start_x, 3), round(y, 3), round(yaw, 3)]
            + [bool(r.stop), round(float(r.speed_limit), 3), int(r.steer), r.reason]
        )
        clear = min(ss.clearance_m(x, y, yaw, b) for b in self.run_.boxes)
        self.min_clear = min(self.min_clear, clear)
        if clear <= 0.0:
            self.finish(f"contact at {t:.1f} s")
        elif x >= self.run_.end_x:
            self.finish("reached the end")
        elif t >= self.run_.duration_s:
            self.finish("time limit")

    def finish(self, why: str, failed: bool = False) -> None:
        self.finished, self.failed = True, failed
        if failed:
            self.get_logger().error(gs.NOT_PLAYED + why)
        else:
            self.get_logger().info(f"run over: {why}")
            trace = {
                "mode": "manual" if self.manual else "auto",
                "end": why,
                "samples": self.samples,
                "heard": self.heard,
                "min_clear_m": round(self.min_clear, 3),
            }
            with open(self.out, "w") as f:
                json.dump(trace, f)
        raise SystemExit


def main() -> None:
    parser = argparse.ArgumentParser(prog="steer_runner")
    parser.add_argument("scenario", choices=sorted(ss.RUNS))
    parser.add_argument("mode", choices=("manual", "auto"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--ready", required=True)
    ours, ros_args = parser.parse_known_args(sys.argv[1:])
    rclpy.init(args=ros_args)
    node = SteerRunner(ss.RUNS[ours.scenario], ours.mode, ours.out, ours.ready)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(1 if node.failed else 0)
