"""SAHARA mode controller.

Re-implements the SOLIDWORKS design equations (Tools > Equations) of
"Stair Climbing Wheelchair.SLDASM" so the simulated chair behaves exactly like the CAD model:

    Joystick_Forward  > 0 : stand  (seat +50 mm, armrests +60 mm)
    Joystick_Forward  < 0 : recline (backrest +30 deg, legrest +30 deg)
    Joystick_Side     > 0 : stair climbing (rear arms 87 deg, front arms 48 deg, legrest 40 deg)
    Joystick_Side     < 0 : fold (backrest -80 deg, armrests +25 mm)
    |value| = 30 deg is full travel, values in between give partial travel.

Topics
    in   /sahara/joystick   geometry_msgs/Vector3   x = Joystick_Forward [deg], y = Joystick_Side [deg]
    in   /sahara/mode       std_msgs/String         "drive" | "stand" | "recline" | "stair" | "fold" (+ optional percent)
    in   /cmd_vel           geometry_msgs/Twist     driving command (wheels in drive mode, tracks in stair mode)
    in   /joint_states
    out  /body_controller/joint_trajectory          all mechanism joints (smooth, rate limited)
    out  /wheel_controller/commands                 wheel velocities [rad/s]  (fl, fr, rl, rr, then the 4 track sprockets)
    out  /sahara/track_left/cmd_vel, /sahara/track_right/cmd_vel   std_msgs/Float64 [m/s]
    out  /sahara/status     std_msgs/String
"""
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from sahara_bringup.kinematics import MODES, clamp, equations, hold_speed, joint_targets, ramp
from sahara_bringup.linkage_fit import FITS, WHEEL_RADIUS, WHEEL_SEPARATION, TRACK_SEPARATION, TRACK_RADIUS

WHEELS = ["front_wheel_left_joint", "front_wheel_right_joint", "rear_wheel_left_joint", "rear_wheel_right_joint"]
ACTUATED = ["rear_arm_left_joint", "rear_arm_right_joint", "front_arm_left_joint", "front_arm_right_joint",
            "seat_lift_joint", "backrest_joint", "legrest_joint", "armrest_joint"]
JOYSTICK = ["joystick_side_joint", "joystick_forward_joint"]
PASSIVE = list(FITS.keys())
BODY = ACTUATED + JOYSTICK + PASSIVE

# actuator speed limits (per joint, SI units / s) -> time for a full mode change of ~3-4 s
RATE = {"rear_arm": math.radians(25), "front_arm": math.radians(20), "seat_lift_joint": 0.02,
        "backrest_joint": math.radians(25), "legrest_joint": math.radians(15), "armrest_joint": 0.025}
def rate_of(j):
    for k, v in RATE.items():
        if j.startswith(k):
            return v
    return None


class SaharaController(Node):
    def __init__(self):
        super().__init__("sahara_controller")
        p = self.declare_parameter
        self.max_lin = p("max_linear_speed", 1.0).value          # m/s on wheels
        self.max_ang = p("max_angular_speed", 1.2).value         # rad/s on wheels
        self.stair_lin = p("max_stair_speed", 0.15).value        # m/s on tracks
        self.stair_ang = p("max_stair_turn", 0.25).value         # rad/s on tracks
        self.track_sign = p("track_direction", 1.0).value        # flip if the tracks run backwards
        self.cmd_timeout = p("cmd_vel_timeout", 0.5).value
        self.skid_factor = p("skid_steer_factor", 1.6).value     # effective / geometric wheel separation
        self.creep = p("transition_creep_speed", 0.1).value     # m/s allowed (straight only) while the arms move
        # m/s^2 on wheels, speeding up and slowing down; 0: none (the wheels' velocity controller
        # then follows a step at once, which no real chair with a rider does)
        self.accel = p("max_linear_accel", 0.0).value
        self.decel = p("max_linear_decel", 0.0).value
        self.v_out = 0.0
        # standing on the tracks, held where it stopped (kinematics.hold_speed): the motors' brakes
        self.hold_gain = p("stair_hold_gain", 1.0).value  # 1/s; 0: no hold
        self.hold_max = p("stair_hold_max", 0.02).value  # m/s
        self.pose = None  # (x, y, yaw) from odometry
        self.hold_at = None  # where the chair stopped on its tracks

        self.F, self.S = 0.0, 0.0
        self.plan = None          # (t0, T, F0, S0, F1, S1)
        self.q_meas = {}
        self.cmd = Twist(); self.cmd_stamp = None
        self.status = ""

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.traj_pub = self.create_publisher(JointTrajectory, "/body_controller/joint_trajectory", 10)
        self.wheel_pub = self.create_publisher(Float64MultiArray, "/wheel_controller/commands", 10)
        self.track_pub = {s: self.create_publisher(Float64, f"/sahara/track_{s}/cmd_vel", 10) for s in ("left", "right")}
        self.status_pub = self.create_publisher(String, "/sahara/status", latched)
        self.create_subscription(Vector3, "/sahara/joystick", self.on_joystick, 10)
        self.create_subscription(String, "/sahara/mode", self.on_mode, 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, 20)
        self.create_subscription(Odometry, p("odom_topic", "/sahara/odom").value, self.on_odom, 10)
        self.create_timer(0.02, self.tick)
        self.create_timer(2.0, self.republish_target)  # re-send so a late-started controller gets the pose
        self.get_logger().info("SAHARA controller ready. Modes: " + ", ".join(MODES))

    # ---------------------------------------------------------------- inputs
    def on_joystick(self, msg):
        self.set_joystick(clamp(msg.x, -30, 30), clamp(msg.y, -30, 30))

    def on_mode(self, msg):
        words = msg.data.strip().lower().split()
        if not words or words[0] not in MODES:
            self.get_logger().warn(f"unknown mode '{msg.data}', use one of {list(MODES)}")
            return
        pct = clamp(float(words[1]), 0, 100) / 100 if len(words) > 1 else 1.0
        F, S = MODES[words[0]]
        self.set_joystick(F * pct, S * pct)

    def on_cmd(self, msg):
        self.cmd = msg; self.cmd_stamp = self.get_clock().now()

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def on_js(self, msg):
        for n, x in zip(msg.name, msg.position):
            self.q_meas[n] = x

    # ---------------------------------------------------------------- mechanism
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def current_joystick(self):
        if self.plan is None:
            return self.F, self.S
        t0, T, F0, S0, F1, S1 = self.plan
        a = clamp((self.now() - t0) / T, 0, 1) if T > 0 else 1.0
        return F0 + (F1 - F0) * a, S0 + (S1 - S0) * a

    def set_joystick(self, F, S):
        if self.plan is not None and abs(F - self.plan[4]) < 1e-6 and abs(S - self.plan[5]) < 1e-6:
            return
        F0, S0 = self.current_joystick()
        q0, q1 = joint_targets(F0, S0), joint_targets(F, S)
        T = 0.4
        for j in ACTUATED:
            r = rate_of(j)
            if r:
                T = max(T, abs(q1[j] - q0[j]) / r)
        self.F, self.S = F, S
        self.plan = (self.now(), T, F0, S0, F, S)
        self.send_trajectory(F0, S0, F, S, T)
        self.get_logger().info(f"joystick -> forward {F:+.1f} deg, side {S:+.1f} deg  ({T:.1f} s)")

    def send_trajectory(self, F0, S0, F1, S1, T):
        msg = JointTrajectory(); msg.joint_names = BODY
        n = max(2, int(T * 10))
        for i in range(1, n + 1):
            a = i / n
            q = joint_targets(F0 + (F1 - F0) * a, S0 + (S1 - S0) * a)
            qj = joint_targets(F1, S1)  # the handle itself snaps to the new position quickly
            pt = JointTrajectoryPoint()
            pt.positions = [qj[j] if (j in JOYSTICK and a * T >= 0.2) else q[j] for j in BODY]
            t = a * T
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            msg.points.append(pt)
        self.traj_pub.publish(msg)

    def republish_target(self):
        if self.plan is None:
            self.set_joystick(0.0, 0.0)
            return
        if self.now() - self.plan[0] > self.plan[1] + 0.5:
            # keep holding the target; harmless if already there
            msg = JointTrajectory(); msg.joint_names = BODY
            q = joint_targets(self.F, self.S)
            pt = JointTrajectoryPoint(positions=[q[j] for j in BODY], time_from_start=Duration(sec=0, nanosec=300_000_000))
            msg.points.append(pt)
            self.traj_pub.publish(msg)

    # ---------------------------------------------------------------- driving
    def ramp(self, v, dt, cap=math.inf):
        """v capped at the mode's cap, then reached from the speed sent last no faster than
        max_linear_accel / max_linear_decel (kinematics.ramp): v_out is what is sent."""
        self.v_out = ramp(v, self.v_out, self.accel, self.decel, dt, cap)
        return self.v_out

    def tick(self):
        F, S = self.current_joystick()
        stand, recline, climb, fold = equations(F, S)
        settled = self.plan is None or self.now() - self.plan[0] >= self.plan[1]
        fresh = self.cmd_stamp is not None and (self.get_clock().now() - self.cmd_stamp).nanoseconds * 1e-9 < self.cmd_timeout
        v = self.cmd.linear.x if fresh else 0.0
        w = self.cmd.angular.z if fresh else 0.0

        wheels = [0.0] * 4
        tracks = {"left": 0.0, "right": 0.0}   # belt speeds [m/s]
        held, self.hold_at = self.hold_at, None  # kept only while it stands on its tracks
        if settled and climb == 0.0:
            mode = "DRIVE" if max(stand, recline, fold) == 0 else ("STAND" if stand else "RECLINE" if recline else "FOLDED")
            scale = 1.0 - 0.6 * max(stand, recline, fold)
            v = self.ramp(v, 0.02, self.max_lin * scale)
            w = clamp(w, -self.max_ang * scale, self.max_ang * scale)
            # skid steering, +w = turn left: left side slower, right side faster
            for i, (pos, left) in enumerate((("front", True), ("front", False), ("rear", True), ("rear", False))):
                half = 0.5 * WHEEL_SEPARATION[pos] * self.skid_factor
                wheels[i] = (v - w * half if left else v + w * half) / WHEEL_RADIUS[pos]
        elif settled and climb > 0.0:
            # full stair mode, or partly deployed tracks (used to get the tracks onto the first nosings)
            mode = "STAIR" if climb >= 1.0 else "PARTIAL-STAIR"
            standing = v == 0.0 and w == 0.0 and climb >= 1.0 and self.pose is not None
            v = self.ramp(v, 0.02, self.stair_lin)
            w = clamp(w, -self.stair_ang, self.stair_ang)
            if standing and self.hold_gain > 0.0 and self.v_out == 0.0:
                self.hold_at = held or self.pose
                v = hold_speed(self.hold_at, self.pose, self.hold_gain, self.hold_max)
            half = 0.5 * TRACK_SEPARATION
            tracks["left"], tracks["right"] = v - w * half, v + w * half
            # wheels roll with the belts instead of braking (flush with the belt in full stair mode, still on the
            # ground in partial stair mode)
            for i, (pos, left) in enumerate((("front", True), ("front", False), ("rear", True), ("rear", False))):
                wheels[i] = (v - w * half if left else v + w * half) / WHEEL_RADIUS[pos]
        elif not settled:
            # while the arms move, allow a slow straight creep on wheels and tracks together, so the chair can
            # stay pressed against the first riser as the tracks deploy (braked wheels would push it away)
            mode = "MOVING"
            v = self.ramp(v, 0.02, self.creep)
            wheels = [v / WHEEL_RADIUS[pos] for pos in ("front", "front", "rear", "rear")]
            tracks = {"left": v, "right": v}
        else:
            mode = "LOCKED"
            self.v_out = 0.0  # nothing moves

        # wheel_controller: 4 wheels, then the belt-end sprockets (left front, left rear, right front, right rear)
        sprockets = [tracks[sd] / TRACK_RADIUS for sd in ("left", "left", "right", "right")]
        self.wheel_pub.publish(Float64MultiArray(data=[float(x) for x in wheels + sprockets]))
        for sd, val in tracks.items():
            self.track_pub[sd].publish(Float64(data=float(self.track_sign * val)))
        status = f"{mode}  forward={F:+.1f} side={S:+.1f}"
        if mode != self.status.split("  ")[0]:
            self.get_logger().info("mode: " + mode)
        if status != self.status:
            self.status = status
            self.status_pub.publish(String(data=status))


def main():
    rclpy.init()
    node = SaharaController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
