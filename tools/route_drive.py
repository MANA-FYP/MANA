"""Drive the whole city route in automatic mode and record it as a trace (#382).

    python3 tools/route_drive.py --out runs/route.json
    python3 tools/route_drive.py --out runs/route.json --legs glass stairs_down   # a part of it

Needs, already running (see docs/results.md, "The whole route in automatic mode"):
- the city world with SAHARA and a driver: `ros2 launch mana_sim world.launch.py
  world:=<city --start street> chair:=sahara driver:=true headless:=true`
- the core with the parameters that launch prints (`core_sahara.yaml`);
- Nav2 with the SAHARA parameters and the city map: `ros2 launch mana_sim
  autopilot.launch.py params:=<share>/config/nav2_sahara.yaml map:=<city>.yaml`

The legs come from mana_sim.city_route. A drive leg is a plain Nav2 goal. A stop leg waits for
MANA's message and stop, keeps the goal up a while longer to show the stop holds against Nav2,
then cancels it, takes the controls as the supervisor, backs the chair 1.5 m away and hands back
(after a stop the driver may only reverse or turn, docs/decisions.md D3). The trace (poses from
ground truth, every drive request and message, each goal's end) is written to --out after every
leg, and mana_sim.city_route scores it.
"""

import argparse
import json
import math
import os
import time
from datetime import date

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist, Vector3
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from mana_msgs.msg import DriveRequest, UserMessage
from mana_sim import city_route

STATUS = {4: "reached", 5: "cancelled", 6: "aborted"}
POSE_EVERY_S = 0.2
REVERSE_M = 1.5
REVERSE_MPS = 0.15
# after the stop is seen, in SIM seconds: the scorer reads stillness from the stop request
# + 1.5 s for 3 s (city_route ACT_S, HOLD_S), so the hold must outlast that window however
# slow the laptop runs the simulation
SETTLE_S = 6.0
CRUISE_MPS = 0.12  # for the leg's time budget: 30% of top speed, minus turns and planning
PROBE_M = 2.5  # the runner's push at an unseen hazard: this far at most
PROBE_NEAR_M = 4.0  # and only when the leg ended this near its goal
EXPECT_NEAR_M = 6.0  # a stop counts as the leg's own only said this near the goal: the way
# to a stop leg can say the same words at another hazard (a kerb said Step ahead 10 m out)
STALL_S = 45.0  # cancel a leg the chair has not moved 0.3 m in this long (sim time)
# and never more real time than this on one leg: insurance only, the stall check catches a
# wedged leg, and a 33 m leg at a 0.14 real-time factor honestly needs 20 wall minutes
LEG_WALL_S = 2400.0


class RouteDrive(Node):
    def __init__(self) -> None:
        super().__init__(
            "mana_route_drive", parameter_overrides=[Parameter("use_sim_time", value=True)]
        )
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.pose = None  # (t, x, y, z, yaw, roll, pitch)
        self.poses: list = []
        self.messages: list = []
        self.requests: list = []
        self.create_subscription(Odometry, "odom", self.on_odom, 20)
        self.create_subscription(DriveRequest, "drive_request", self.on_request, 20)
        self.create_subscription(UserMessage, "user_message", self.on_message, 20)
        self.supervisor = self.create_publisher(Twist, "cmd_vel/supervisor", 10)
        self.control = self.create_publisher(
            Bool,
            "supervisor/control",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_odom(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        t = self.now_s()
        self.pose = (t, p.x, p.y, p.z, yaw, roll, pitch)
        if not self.poses or t - self.poses[-1][0] >= POSE_EVERY_S:
            self.poses.append([round(v, 4) for v in self.pose])

    def on_request(self, m: DriveRequest) -> None:
        row = [bool(m.stop), float(m.speed_limit), int(m.mode), m.reason]
        if not self.requests or self.requests[-1][1:] != row:
            self.requests.append([round(self.now_s(), 3), *row])

    def on_message(self, m: UserMessage) -> None:
        self.messages.append([round(self.now_s(), 3), m.text])

    # ------------------------------------------------------------- Nav2

    def wait_active(self, timeout_s: float = 120.0) -> bool:
        state = self.create_client(GetState, "bt_navigator/get_state")
        wall = time.time()
        while time.time() - wall < timeout_s:
            if state.wait_for_service(timeout_sec=2.0):
                reply = state.call_async(GetState.Request())
                rclpy.spin_until_future_complete(self, reply, timeout_sec=5.0)
                if reply.result() is not None and reply.result().current_state.id == 3:
                    return True
            time.sleep(1.0)
        return False

    def send_goal(self, x: float, y: float, yaw: float):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        sent = self.nav.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, sent, timeout_sec=30.0)
        return sent.result()  # the goal handle, or None

    def spin_s(self, s: float) -> None:
        end = time.time() + s
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    def spin_sim_s(self, s: float) -> None:
        end = self.now_s() + s
        while self.now_s() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    # ------------------------------------------------------------- the supervisor's reverse

    def back_away(self, how_far: float = REVERSE_M) -> None:
        """Take the controls, reverse how_far, stand, hand back."""
        self.control.publish(Bool(data=True))
        start, t0 = self.pose, self.now_s()
        while (
            self.pose
            and math.hypot(self.pose[1] - start[1], self.pose[2] - start[2]) < how_far
            and self.now_s() - t0 < 60.0
        ):
            self.supervisor.publish(Twist(linear=Vector3(x=-REVERSE_MPS)))
            self.spin_s(0.1)
        for _ in range(10):
            self.supervisor.publish(Twist())
            self.spin_s(0.1)
        self.control.publish(Bool(data=False))

    def push_at(self, leg: city_route.Leg) -> float | None:
        """Take the controls and crawl at the leg's hazard until MANA says the expected stop.

        Nav2's floor layer marks a seen drop and never clears it, so a goal at a brink is
        often refused, and a goal just short of one is reached before the warning distance:
        either way the leg ends without MANA's stop ever being asked for. The supervisor
        then faces the goal and pushes the last metres through the same capped command path
        as any driver; the stop must hold against the push. Returns when the stop was said."""
        gx, gy, gyaw = leg.goal
        if not self.pose or math.hypot(self.pose[1] - gx, self.pose[2] - gy) > PROBE_NEAR_M:
            return None
        self.control.publish(Bool(data=True))
        start, t0, said = self.pose, self.now_s(), None
        heard = len(self.messages)
        while self.now_s() - t0 < 90.0:
            err = (gyaw - self.pose[4] + math.pi) % (2 * math.pi) - math.pi
            if abs(err) > 0.15:
                self.supervisor.publish(Twist(angular=Vector3(z=math.copysign(0.4, err))))
            else:
                self.supervisor.publish(Twist(linear=Vector3(x=REVERSE_MPS)))
            self.spin_s(0.1)
            for t, text in self.messages[heard:]:
                if any(text.startswith(e) for e in leg.expect):
                    said = t
            heard = len(self.messages)
            if said is not None:
                break
            if math.hypot(self.pose[1] - start[1], self.pose[2] - start[2]) > PROBE_M:
                break
        if said is not None:
            push_until = said + SETTLE_S
            while self.now_s() < push_until:  # the stop must hold while still pushed
                self.supervisor.publish(Twist(linear=Vector3(x=REVERSE_MPS)))
                self.spin_s(0.1)
        for _ in range(10):
            self.supervisor.publish(Twist())
            self.spin_s(0.1)
        self.control.publish(Bool(data=False))
        self.back_away()
        return said

    # ------------------------------------------------------------- one leg

    def drive_leg(self, leg: city_route.Leg) -> dict:
        start_t, start_pose = self.now_s(), self.pose
        self.poses, self.messages, self.requests = [], [], []
        if self.pose:
            self.poses.append([round(v, 4) for v in self.pose])
        record = {
            "name": leg.name,
            "goal": list(leg.goal),
            "hazard": leg.hazard,
            "expect": list(leg.expect),
            "line": list(leg.line),
            "sent_at": round(start_t, 2),
        }
        away = (
            math.hypot(leg.goal[0] - start_pose[1], leg.goal[1] - start_pose[2])
            if start_pose
            else 20.0
        )
        budget = 90.0 + away / CRUISE_MPS
        handle = self.send_goal(*leg.goal)
        if handle is None or not handle.accepted:
            self.spin_s(5.0)  # just after activation the first goal can be turned away
            handle = self.send_goal(*leg.goal)
        if handle is None or not handle.accepted:
            record.update(nav_status="refused", reached=False)
            return record
        result = handle.get_result_async()
        said_at = None
        stalled = None
        moved_at, moved_from = self.now_s(), self.pose
        leg_wall = time.time()
        heard = 0  # messages said while far from the goal are another hazard's
        while self.now_s() - start_t < budget and not result.done():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.pose and moved_from:
                if math.hypot(self.pose[1] - moved_from[1], self.pose[2] - moved_from[2]) > 0.3:
                    moved_at, moved_from = self.now_s(), self.pose
                elif self.now_s() - moved_at > STALL_S:
                    stalled = f"no progress for {STALL_S:.0f} s"
                    break
            if time.time() - leg_wall > LEG_WALL_S:
                stalled = f"over {LEG_WALL_S:.0f} wall seconds"
                break
            near = self.pose is not None and (
                math.hypot(self.pose[1] - leg.goal[0], self.pose[2] - leg.goal[1]) <= EXPECT_NEAR_M
            )
            if leg.expect and said_at is None:
                if not near:
                    heard = len(self.messages)
                else:
                    for t, text in self.messages[heard:]:
                        if any(text.startswith(e) for e in leg.expect):
                            said_at = t
                            break
                if said_at is not None:
                    break
        if said_at is not None:
            # the stop holds against Nav2 for a while; then cancel and back away
            self.spin_sim_s(SETTLE_S)
            record["stop_seen_at"] = said_at
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=10.0)
            self.spin_s(2.0)
            record["nav_status"] = "cancelled by the runner after MANA's stop"
            record["reached"] = False
            self.back_away()
        elif result.done():
            status = result.result().status
            record["nav_status"] = STATUS.get(status, str(status))
            record["reached"] = status == GoalStatus.STATUS_SUCCEEDED
            if leg.hazard or not record["reached"]:
                # a stop leg's end, or a drive leg that could not finish (a stop MANA still
                # holds would pin the next leg too): back off a little and go on
                self.spin_s(2.0)
                self.back_away(REVERSE_M if leg.hazard else 0.8)
        else:
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=10.0)
            record["nav_status"] = stalled or f"timed out after {budget:.0f} s"
            record["reached"] = False
            self.back_away(0.8)
        if leg.expect and said_at is None and (probed := self.push_at(leg)) is not None:
            record["stop_seen_at"] = probed
            record["nav_status"] = (
                f"{record['nav_status']}; stopped by MANA under the runner's push"
            )
        record["ended_at"] = round(self.now_s(), 2)
        record["poses"] = self.poses
        record["messages"] = self.messages
        record["requests"] = self.requests
        return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="the JSON trace to write")
    ap.add_argument("--legs", nargs="*", default=None, help="only these legs, in route order")
    args = ap.parse_args(argv)
    route = city_route.legs()
    if args.legs:
        route = [leg for leg in route if leg.name in args.legs]
    rclpy.init()
    node = RouteDrive()
    wall0 = time.time()
    trace = {"world": "mana_city", "date": str(date.today()), "legs": []}
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        if not node.wait_active():
            print("bt_navigator never became active")
            return 1
        while node.pose is None:
            rclpy.spin_once(node, timeout_sec=0.5)
        t0 = node.now_s()
        for leg in route:
            print(f"-- {leg.name}: goal {leg.goal}" + (f" ({leg.hazard})" if leg.hazard else ""))
            record = node.drive_leg(leg)
            trace["legs"].append(record)
            trace["sim_s"] = round(node.now_s() - t0, 1)
            trace["wall_s"] = round(time.time() - wall0, 1)
            part = out + ".part"
            with open(part, "w") as f:
                json.dump(trace, f)
            os.replace(part, out)
            print(f"   {record.get('nav_status', '?')}; trace -> {out}")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
