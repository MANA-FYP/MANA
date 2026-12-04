"""Automatic stair-climbing demo (Gazebo): reverse to the stair, switch to stair mode, climb backwards
onto the landing, switch back to driving.  Prints progress (position, chair pitch) as it goes.

    ros2 launch sahara_bringup sim.launch.py demo:=true
or, with the simulation already running:
    ros2 run sahara_bringup stair_demo
"""
import math


import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import String


def pitch_of(q):
    s = 2 * (q.w * q.y - q.z * q.x)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


class StairDemo(Node):
    def __init__(self):
        super().__init__("sahara_stair_demo")
        p = self.declare_parameter
        self.first_riser = p("first_riser_x", -1.3).value     # world x of the first riser (see stairs.sdf)
        self.steps = p("steps", 8).value
        self.run = p("step_run", 0.28).value
        self.landing_z = p("landing_height", 1.4).value
        # base_footprint distance from the first riser when stopping: 0.44 m = rear wheels touching it.
        # Deploying the tracks there puts the belt ends onto the first step; from further away the belts land
        # flat on the floor and their ends would have to climb the full riser.
        self.approach_gap = p("approach_gap", 0.44).value
        # where to park on the landing (base_footprint behind the top nosing), so all four wheels are on it
        self.park_behind_top = p("park_behind_top_nosing", 0.55).value
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.mode = self.create_publisher(String, "/sahara/mode", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Imu, "/sahara/imu", self.on_imu, 10)
        self.create_subscription(String, "/sahara/status", self.on_status, 10)
        self.pos = None; self.pitch = 0.0; self.status = ""
        self.state = "wait"; self.t_state = self.now(); self.max_z = 0.0
        self.create_timer(0.05, self.step)
        self.create_timer(1.0, self.report)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, m): self.pos = m.pose.pose.position
    def on_imu(self, m): self.pitch = pitch_of(m.orientation)
    def on_status(self, m): self.status = m.data

    def go(self, state):
        self.get_logger().info(f"--> {state}")
        self.state, self.t_state = state, self.now()

    def drive(self, v, w=0.0):
        t = Twist(); t.linear.x = v; t.angular.z = w; self.cmd.publish(t)

    def step(self):
        dt = self.now() - self.t_state
        if self.pos is None:
            return
        self.max_z = max(self.max_z, self.pos.z)
        if self.state == "wait":
            if self.status.startswith("DRIVE") and dt > 2.0:
                self.go("reverse to the stair")
        elif self.state == "reverse to the stair":
            gap = self.pos.x - (self.first_riser + self.approach_gap)
            if gap > 0:
                self.drive(-0.3 if gap > 0.25 else -0.08)
            else:
                self.drive(0.0); self.go("deploying the tracks")
                self.mode.publish(String(data="stair"))
        elif self.state == "deploying the tracks":
            self.drive(-0.08)   # keep the rear pressed against the first riser while the tracks come down
            if self.status.startswith("STAIR") and dt > 2.0:
                self.go("climbing")
        elif self.state == "climbing":
            self.drive(-0.15)
            top_nosing = self.first_riser - (self.steps - 1) * self.run
            if self.pos.z > self.landing_z - 0.3 and self.pos.x < top_nosing - self.park_behind_top:
                self.drive(0.0); self.go("on the landing - drive mode")
                self.mode.publish(String(data="drive"))
            elif dt > 300:
                self.drive(0.0); self.go("FAILED (timeout)")
        elif self.state == "on the landing - drive mode":
            self.drive(0.0)
            if self.status.startswith("DRIVE") and dt > 2.0:
                self.go(f"DONE - on the landing, {self.pos.z:.2f} m up")

    def report(self):
        if self.pos is not None:
            self.get_logger().info(f"[{self.state}] x={self.pos.x:+.2f} z={self.pos.z:.2f} pitch={self.pitch:+.1f} deg  ({self.status})")


def main():
    rclpy.init()
    n = StairDemo()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == "__main__":
    main()
