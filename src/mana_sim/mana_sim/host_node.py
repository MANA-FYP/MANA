"""ROS 2 node: makes the simulated chair follow the core's drive request.

Subscribes to drive_request (mana_msgs/DriveRequest) and publishes the commands of host.Host to
the simulated chair. The launch file bridges these topics to Gazebo. If no drive request arrives for
watchdog_s seconds the chair stops: a host must never keep driving on an old request.

With follow_driver true, it also follows cmd_vel (geometry_msgs/Twist: linear.x forward, angular.z
turn) from whoever drives, capped by the drive request. Without it the chair drives straight at the
speed limit, as the scripted scenarios need.

With tracker pid or mpc (default none, which changes nothing), the forward speed the host would
send is passed through a speed tracker (mana_sim.tracker) that uses the speed from odom and the
pitch from motion (REP 103, as sent). The tracker is clipped to the request's speed limit, never
reverses, and a stop bypasses it. If odom is older than odom_max_age_s the tracker is bypassed and
the host's own speed is sent, with a warning.

With steer true (default false, which changes nothing) and no driver, the host also goes round
what the core asks it to (DriveRequest.steer, mana_core.steer): it moves one corridor over to that
side, or as far as it asks (DriveRequest.steer_m), and holds that line (steer_drive.Sidestep), from
the pose in odom. Only the turn changes: the speed is the request's limit. After a stop it may
only turn on the spot, towards the side told, as any driver here may after a stop (docs/decisions.md
D3): a low thing on the floor is seen too late to go round at full speed (Gazebo, 2 Dec), and
without the turn the chair stood before it for good. With no side told a stop has no turn.
"""

import math
from dataclasses import replace

import rclpy
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64

from mana_msgs.msg import DriveRequest, MotionReport
from mana_sim.host import TOP_SPEED, TRACKS, WATCHDOG_S, WHEELS, Host, HostCommand
from mana_sim.steer_drive import Sidestep, yaw_of
from mana_sim.tracker import MpcTracker, PidTracker, track_speed

CHAIR = "/model/mana_chair"
TICK_S = 0.05


class HostNode(Node):
    def __init__(self):
        super().__init__("mana_host")
        self.watchdog_s = self.declare_parameter("watchdog_s", WATCHDOG_S).value
        self.follow_driver = self.declare_parameter("follow_driver", False).value
        self.sidestep = Sidestep() if self.declare_parameter("steer", False).value else None
        self.steer_side = 0
        self.still = False  # DriveRequest.still: with a stop, no turn and no reverse either
        self.steer_m = 0.0
        self.pose: tuple[float, float, float] | None = None  # x, y, yaw from odom
        self.host = Host()
        kind = self.declare_parameter("tracker", "none").value
        self.tracker = {"pid": PidTracker, "mpc": MpcTracker}.get(kind)
        if kind not in ("none", "pid", "mpc"):
            self.get_logger().warning(f"unknown tracker {kind!r}: using none")
        if self.tracker:
            self.tracker = self.tracker(dt=TICK_S, top_speed=TOP_SPEED)
        self.odom_max_age_s = self.declare_parameter("odom_max_age_s", WATCHDOG_S).value
        self.v_meas, self.pitch = 0.0, 0.0
        self.odom_at = -math.inf  # no odom yet counts as stale
        self.request: tuple[int, bool, float] | None = None
        self.received_at = 0.0
        self.driver: tuple[float, float] | None = None
        self.driver_at = 0.0
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 10)
        self.create_subscription(Twist, "cmd_vel", self.on_driver, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(MotionReport, "motion", self.on_motion, 10)
        self.wheels = self.create_publisher(Twist, f"{CHAIR}/wheels_cmd_vel", 10)
        self.tracks = self.create_publisher(Twist, f"{CHAIR}/tracks_cmd_vel", 10)
        self.wheel_lift = self.create_publisher(Float64, f"{CHAIR}/joint/wheel_lift/cmd_pos", 10)
        self.track_lift = [
            self.create_publisher(Float64, f"{CHAIR}/joint/track_lift_{side}/cmd_pos", 10)
            for side in ("left", "right")
        ]
        self.create_timer(TICK_S, self.tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_request(self, m: DriveRequest) -> None:
        if int(m.mode) not in (WHEELS, TRACKS):
            self.get_logger().warning(
                f"ignored a drive request with mode {int(m.mode)}: "
                "the host has wheels (0) and tracks (1)",
                throttle_duration_sec=5.0,
            )
        self.request = (int(m.mode), bool(m.stop), float(m.speed_limit))
        self.still = bool(m.still)
        self.steer_side = max(-1, min(int(m.steer), 1))
        self.steer_m = max(0.0, float(m.steer_m))
        self.received_at = self.now()

    def on_driver(self, m: Twist) -> None:
        self.driver, self.driver_at = (float(m.linear.x), float(m.angular.z)), self.now()

    def on_odom(self, m: Odometry) -> None:
        self.v_meas = float(m.twist.twist.linear.x)  # the encoders' forward speed
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = (float(p.x), float(p.y), yaw_of(q.x, q.y, q.z, q.w))
        self.odom_at = self.now()

    def on_motion(self, m: MotionReport) -> None:
        self.pitch = float(m.pitch_rad)

    def tick(self) -> None:
        now = self.now()  # the simulation clock (use_sim_time): the slides move on it
        driver, driver_at, follow = self.driver, self.driver_at, self.follow_driver
        if self.sidestep and not follow and self.request is not None and self.pose is not None:
            _, stop, limit = self.request  # going round: the turn only (the host caps the rest)
            turn = self.sidestep.turn(self.steer_side, *self.pose, self.steer_m)
            turn = 0.0 if stop and not self.steer_side else turn  # forward: none after a stop
            driver, driver_at, follow = (limit * TOP_SPEED, turn), now, True
        command = self.host.follow(
            self.request,
            self.received_at,
            now,
            self.watchdog_s,
            driver,
            driver_at,
            follow,
            self.still,
        )
        self.send(self.track(command))

    def track(self, c: HostCommand) -> HostCommand:
        """Pass the forward speed through the tracker. Never above what the host would send: the
        tracker is clipped to the core's speed limit; a stop or a reverse goes through as it is."""
        if self.tracker is None or self.request is None:
            return c
        mode, stop, limit = self.request
        wheels = c.wheels_mps if mode == WHEELS else c.tracks_mps
        if wheels < 0.0 or mode not in (WHEELS, TRACKS):
            self.tracker.reset()
            return c
        u, bypassed = track_speed(
            self.tracker,
            wheels,
            self.v_meas,
            self.now() - self.odom_at,
            self.odom_max_age_s,
            limit,
            stop,
            self.pitch,
        )
        if bypassed:
            self.get_logger().warning(
                f"odom older than {self.odom_max_age_s} s: tracker bypassed",
                throttle_duration_sec=5.0,
            )
        if mode == WHEELS:
            return replace(c, wheels_mps=u)
        return replace(c, tracks_mps=u)

    def report_tracker(self) -> None:
        """One line for the lab check (scripts tracker_inner.sh reads it from the log)."""
        t = self.tracker
        if t is not None:
            solves, ms = getattr(t, "solves", 0), 1000 * getattr(t, "solve_s", 0.0)
            mean = ms / solves if solves else 0.0
            fb = getattr(t, "fallbacks", 0)
            print(f"TRACKER_STATS solves={solves} mean_ms={mean:.3f} fallbacks={fb}", flush=True)

    def send(self, c: HostCommand) -> None:
        self.wheel_lift.publish(Float64(data=c.wheel_lift))
        for pub in self.track_lift:
            pub.publish(Float64(data=c.track_lift))
        self.wheels.publish(Twist(linear=Vector3(x=c.wheels_mps), angular=Vector3(z=c.wheels_turn)))
        self.tracks.publish(Twist(linear=Vector3(x=c.tracks_mps), angular=Vector3(z=c.tracks_turn)))


def main(args=None):
    rclpy.init(args=args)
    node = HostNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.report_tracker()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
