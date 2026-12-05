"""ROS 2 program: plays one scenario of sahara_scenarios.py on SAHARA and records what happens.

    ros2 run mana_sim sahara_runner climb_back --out climb_back.json --ready ready \
        --ros-args -p use_sim_time:=true

The simulation (world.launch.py chair:=sahara driver:=true with the world of the run) must be
running. As scenario_runner.py, with what differs on SAHARA:
- it stands in for the ground classifiers of both cameras, front (ground) and rear (rear/ground),
- it is the user who drives (cmd_vel/autopilot, which MANA caps): full speed the way of the run,
  steering back to the middle of the route; in climb_back it drives at the stairs, turns round on
  the spot a second after MANA asks, and reverses,
- the chair's place is its leading end, and SAHARA's own state is part of the mishaps.
"""

import math

from geometry_msgs.msg import Twist, Vector3
from mana_core.decision import ASK_TURN, Ground, Mode
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String

from mana_msgs.msg import GroundReport, UserMessage
from mana_sim import gazebo_scenarios as gs
from mana_sim import sahara_scenarios as ss
from mana_sim import scenario_runner

USER_MPS = 1.0  # what the user asks: MANA's limit and SAHARA's speeds cap it
REACT_S = 1.0  # from MANA's question to the user starting to turn
TURNED_RAD = 0.05


class SaharaRunner(scenario_runner.ScenarioRunner):
    def __init__(self, run: ss.SaharaRun, out: str, ready: str) -> None:
        super().__init__(run.run, out, ready)
        self.sahara = run
        self.x = self.y = self.yaw = self.pitch = self.roll = 0.0
        self.status = ""
        self.rear_pixel = gs.LIT_MEAN
        self.phase = "approach" if run.turn else "reverse" if run.backwards else "forward"
        self.told_at: float | None = None  # MANA asked to turn round
        self.early: list[UserMessage] = []  # said by the core before the run's first tick
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "sahara/status", self.on_status, latched)
        self.create_subscription(Image, "rear/camera/image", self.on_rear_image, 1)
        self.rear_ground = self.create_publisher(GroundReport, "rear/ground", 10)
        self.wish = self.create_publisher(Twist, "cmd_vel/autopilot", 10)

    def on_odom(self, m: Odometry) -> None:
        """Gazebo's ground truth of base_footprint."""
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.x, self.y, self.z = p.x, p.y, p.z
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        self.roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        self.centre = p.x - self.run_.start_x
        self.settling.append((self.now_s(), self.centre, self.z))
        self.settling = [s for s in self.settling if s[0] > self.now_s() - 1.0]

    def on_status(self, m: String) -> None:
        self.status = m.data.split()[0] if m.data else ""

    def on_rear_image(self, m: Image) -> None:
        data = bytes(m.data[:: max(1, len(m.data) // 3000)])
        if data:
            self.rear_pixel = sum(data) / len(data)

    def settled(self) -> bool:
        return self.status == ss.DRIVE and super().settled()  # its controllers are up

    def on_message(self, m: UserMessage) -> None:
        """What the core says with its very first decision is part of the run too: SAHARA starts
        within step_m of the stairs down, and the question came before the first tick."""
        if self.t0 is None and self.ready_at is not None:
            self.early.append(m)
        super().on_message(m)

    def tick(self) -> None:
        super().tick()
        if self.t0 is not None and self.early:
            early, self.early = self.early, []
            for m in early:
                super().on_message(m)

    def stand_in(self) -> None:
        front, rear = ss.camera_ground(self.run_.camera, self.centre, self.yaw)
        self.report_ground(front)
        self.report_ground(rear, self.rear_ground, self.rear_pixel)

    def place(self, mode: Mode) -> float:
        return ss.leading_m(self.centre, self.yaw, mode, self.sahara.backwards)

    def mishaps(self, x: float, mode: Mode) -> list[str]:
        return ss.mishaps_at(
            x, self.x, self.y, self.z, self.pitch, self.roll, mode, self.status, self.run_
        )

    def drive(self, t: float) -> None:
        r = self.request
        forward = turn = 0.0
        if self.phase == "approach":
            if self.told_at is None and r.stop and r.reason == ASK_TURN[Ground.STAIRS_UP]:
                self.told_at = t
            if self.told_at is not None and t - self.told_at >= REACT_S:
                self.phase = "turn"
        if self.phase == "turn":
            off = math.remainder(math.pi - self.yaw, 2 * math.pi)
            if abs(off) < TURNED_RAD:
                self.phase = "reverse"
                self.get_logger().info(f"at {t:.1f} s: turned round, reversing")
            else:
                turn = math.copysign(min(0.6, max(0.15, 1.5 * abs(off))), off)
        if self.phase in ("approach", "forward", "reverse"):
            way = -1 if self.phase == "reverse" else 1
            forward = way * USER_MPS
            turn = 0.0 if r.stop else ss.steering(self.y, self.yaw, way)
        self.wish.publish(Twist(linear=Vector3(x=forward), angular=Vector3(z=turn)))

    def reached(self, x: float) -> bool:
        if not self.sahara.turn:
            return super().reached(x)
        return (
            self.status == ss.DRIVE
            and self.centre >= ss.LANDING_X
            and abs(self.pitch) < ss.LEVEL_RAD
        )

    def trace_text(self) -> str:
        end = {"status": self.status, "x": self.x, "z": self.z, "pitch": self.pitch}
        return ss.trace_to_json(self.rec.trace, end)


def main() -> None:
    scenario_runner.main(SaharaRunner, ss.RUNS, "sahara_runner")
