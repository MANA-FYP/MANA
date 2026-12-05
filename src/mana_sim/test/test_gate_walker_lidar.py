"""The gate node without the all-round view (the SAHARA chair's config: no surround cameras), a
walker crossing the robot's way: the game's cross_r4 recording (Gazebo, campus5 plaza, 5 Dec).
The chair drove west at 0.6 m/s; a walker crossed its way northwards at x 12 at 1.3 m/s. MANA
said "Level ground" until the walker was 0.7 m from the chair's centre, then "Drop ahead" for
under a second. Here the same motion is replayed through the node's callbacks: odometry and lidar
scans as the chair's lidar (0.70 m ahead of base_link) would see the walker. ROS 2 (rclpy), no
Gazebo."""

import math

import pytest
import rclpy
from geometry_msgs.msg import Twist, Vector3
from mana_sim.robot_gate_node import RobotGate
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan

from mana_msgs.msg import DriveRequest, ObstacleReport

FRONT, REAR, WIDTH, LIDAR_X = 0.70, 0.79, 0.75, 0.70  # robot_gate_sahara.yaml, the game's
WALKER_R = 0.25
BEAMS, STEP = 360, 2 * math.pi / 360


class Sink:
    def __init__(self):
        self.sent = []

    def publish(self, m):
        self.sent.append(m)


@pytest.fixture
def node():
    rclpy.init()
    n = RobotGate(
        parameter_overrides=[
            Parameter("device_width_m", value=WIDTH),
            Parameter("front_m", value=FRONT),
            Parameter("rear_m", value=REAR),
            Parameter("lidar_pose", value=[LIDAR_X, 0.0, 0.30, 0.0]),
        ]
    )
    n.obstacle, n.out, n.note = Sink(), Sink(), Sink()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def stamp(msg, t):
    msg.header.stamp.sec = int(t)
    msg.header.stamp.nanosec = int((t - int(t)) * 1e9)


def odom(t, x, y, yaw):
    m = Odometry()
    stamp(m, t)
    m.pose.pose.position.x, m.pose.pose.position.y = x, y
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return m


def scan(t, pose, walker):
    """The lidar's ranges to a walker (a circle) from where the lidar is."""
    x, y, yaw = pose
    lx, ly = x + LIDAR_X * math.cos(yaw), y + LIDAR_X * math.sin(yaw)
    ranges = []
    for i in range(BEAMS):
        a = yaw - math.pi + i * STEP
        dx, dy = math.cos(a), math.sin(a)
        ox, oy = walker[0] - lx, walker[1] - ly
        along = ox * dx + oy * dy
        miss2 = ox * ox + oy * oy - along * along
        hit = along - math.sqrt(WALKER_R**2 - miss2) if miss2 < WALKER_R**2 and along > 0 else None
        ranges.append(hit if hit is not None else math.inf)
    m = LaserScan(angle_min=-math.pi, angle_increment=STEP, range_min=0.1, range_max=12.0)
    m.ranges = ranges
    stamp(m, t)
    return m


def lateral(pose, p):
    """How far p is to the left of the robot's centre line, and how far ahead of its centre."""
    x, y, yaw = pose
    dx, dy = p[0] - x, p[1] - y
    return -math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy


def test_a_walker_crossing_the_way_is_reported_before_they_are_in_the_path(node):
    t0 = node.now() - 10.0
    pose, walker = (14.0, -1.67, -3.097), (12.0, -4.6)  # cross_r4 at rec 11 s
    first = None  # (walker's side offset, distance from the chair's centre) at the first report
    for k in range(45):  # 4.5 s at 0.1 s
        t = t0 + 0.1 * k
        node.on_driver(Twist(linear=Vector3(x=0.6), angular=Vector3(z=0.0)))
        node.on_request(DriveRequest(mode=0, stop=False, speed_limit=1.0))
        node.on_odom(odom(t, *pose))
        node.on_scan(scan(t, pose, walker))
        reports = [r for r in node.obstacle.sent if r.source == ObstacleReport.LIDAR]
        if reports and first is None:
            side, _ = lateral(pose, walker)
            first = (abs(side), math.dist(pose[:2], walker), reports[-1].distance_m)
        if first is None:  # the chair drives on until told
            pose = (pose[0] + 0.06 * math.cos(pose[2]), pose[1] + 0.06 * math.sin(pose[2]), pose[2])
        walker = (walker[0], walker[1] + 0.13)
    assert first is not None, "the crossing walker was never reported"
    side, centre, distance = first
    # told while the walker was still beside the path (half the width, their radius, a margin),
    # and not 0.7 m from the chair's centre as in the recording
    assert side > WIDTH / 2 + WALKER_R + 0.1 and centre > 1.5
    assert distance < 2.0  # near enough for the core to slow down and stop in time


def test_a_walker_going_away_from_the_way_is_not_reported(node):
    t0 = node.now() - 10.0
    pose, walker = (14.0, -1.67, -3.097), (12.0, -0.8)  # past the path, walking on north
    for k in range(30):
        t = t0 + 0.1 * k
        node.on_driver(Twist(linear=Vector3(x=0.6), angular=Vector3(z=0.0)))
        node.on_request(DriveRequest(mode=0, stop=False, speed_limit=1.0))
        node.on_odom(odom(t, *pose))
        node.on_scan(scan(t, pose, walker))
        pose = (pose[0] + 0.06 * math.cos(pose[2]), pose[1] + 0.06 * math.sin(pose[2]), pose[2])
        walker = (walker[0], walker[1] + 0.13)
    assert [r for r in node.obstacle.sent if r.source == ObstacleReport.LIDAR] == []


def gap(pose, walker):
    """The walker's edge to the chair's footprint (FRONT, REAR, WIDTH): 0 or less is contact."""
    side, ahead = lateral(pose, walker)
    dx = max(-REAR - ahead, 0.0, ahead - FRONT)
    dy = max(abs(side) - WIDTH / 2, 0.0)
    return math.hypot(dx, dy) - WALKER_R


def test_the_crossing_walker_is_not_touched_with_the_core_and_the_chair_braking(node):
    """cross_r4 as recorded (simulation time): the chair from (14.31, -1.66) west at 0.6 m/s, the
    walker standing at (12, -4.2) and walking north at 1.26 m/s from 0.86 s on; the game counted a
    contact at the chair's front right corner 2.42 s in, 0.4 s before its "Drop ahead" stop. Here
    the gate's lidar reports go to the core (the SAHARA chair's mana_core: front 0.70 m, top
    1.0 m/s, 0.5 s reaction, 3 m/s2), and the chair follows the core's decision 0.5 s late and
    brakes at 3 m/s2. The core must stop the chair, and the walker never touch it."""
    from mana_core.decision import DecisionCore, Ground, GroundReport, MotionReport, Mount, Source
    from mana_core.decision import ObstacleReport as Seen

    mount = Mount(
        front_wheels_m=FRONT,
        front_tracks_m=FRONT,
        camera_m=FRONT,
        depth_camera_m=FRONT,
        lidar_m=LIDAR_X,
        top_mps=1.0,
        reaction_s=0.5,
        decel_mps2=3.0,
    )
    core = DecisionCore(mount=mount)
    t0 = node.now() - 10.0
    pose, walker, v = (14.31, -1.66, -3.097), (12.0, -4.2), 0.6
    allowed = []  # (time, speed the core allows), for the chair 0.5 s late
    told, closest, stopped = 0, math.inf, False
    for k in range(50):  # 5 s at 0.1 s
        t = t0 + 0.1 * k
        node.on_driver(Twist(linear=Vector3(x=0.6), angular=Vector3(z=0.0)))
        d = core.decision
        node.on_request(DriveRequest(mode=0, stop=d.stop, speed_limit=d.speed_limit))
        node.on_odom(odom(t, *pose))
        node.on_scan(scan(t, pose, walker))
        for r in node.obstacle.sent[told:]:
            if r.source == ObstacleReport.LIDAR:
                core.on_obstacle(Seen(t, 0.9, Source.LIDAR, r.distance_m, r.label))
        told = len(node.obstacle.sent)
        core.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
        core.on_motion(MotionReport(t, 0.9))
        core.tick(t)
        stopped = stopped or core.decision.stop
        allowed.append(
            (t, 0.0 if core.decision.stop else 0.6 * min(1.0, core.decision.speed_limit))
        )
        late = [a for at, a in allowed if at <= t - mount.reaction_s]
        target = late[-1] if late else 0.6
        v = max(target, v - mount.decel_mps2 * 0.1) if target < v else target
        pose = (
            pose[0] + v * 0.1 * math.cos(pose[2]),
            pose[1] + v * 0.1 * math.sin(pose[2]),
            pose[2],
        )
        if k * 0.1 >= 0.86:
            walker = (walker[0], walker[1] + 0.126)
        closest = min(closest, gap(pose, walker))
    assert stopped, "the core never stopped the chair"
    assert closest > 0.0, f"the walker touched the chair (gap {closest:.2f} m)"


def test_a_person_coming_slowly_is_no_walker_but_gets_the_full_obstacle_stop(node):
    """A person coming head-on down the path at 0.3 m/s is under TrackSettings.min_mps (0.4 m/s),
    so not a walker (a wall's end "walked" 0.32 m/s, b14n). They are still the lidar's obstacle in
    the path: the core stops the chair at its full obstacle stop distance from the reported
    distance, as for someone standing, and they stop once it stands (the game's people wait)."""
    from mana_core.decision import DecisionCore, Ground, GroundReport, MotionReport, Mount, Source
    from mana_core.decision import ObstacleReport as Seen

    mount = Mount(
        front_wheels_m=FRONT,
        front_tracks_m=FRONT,
        camera_m=FRONT,
        depth_camera_m=FRONT,
        lidar_m=LIDAR_X,
        top_mps=1.0,
        reaction_s=0.5,
        decel_mps2=3.0,
    )
    core = DecisionCore(mount=mount)
    t0 = node.now() - 10.0
    pose, person, v = (0.0, 0.0, 0.0), (5.0, 0.0), 0.6
    allowed, told, walkers, first_stop = [], 0, 0, None
    for k in range(80):  # 8 s at 0.1 s
        t = t0 + 0.1 * k
        node.on_driver(Twist(linear=Vector3(x=0.6), angular=Vector3(z=0.0)))
        d = core.decision
        node.on_request(DriveRequest(mode=0, stop=d.stop, speed_limit=d.speed_limit))
        node.on_odom(odom(t, *pose))
        node.on_scan(scan(t, pose, person))
        walkers += len(node.tracker.moving())
        for r in node.obstacle.sent[told:]:
            if r.source == ObstacleReport.LIDAR:
                core.on_obstacle(Seen(t, 0.9, Source.LIDAR, r.distance_m, r.label))
        told = len(node.obstacle.sent)
        core.on_ground(GroundReport(t, 0.9, Source.DEPTH_CAMERA, Ground.FLAT, seen_to_m=3.0))
        core.on_motion(MotionReport(t, 0.9))
        core.tick(t)
        if core.decision.stop and first_stop is None:
            seen = [r for r in core.obstacles.values() if r.source == Source.LIDAR]
            first_stop = (seen[0].distance_m, core.obstacle_stop_m())
        allowed.append((t, 0.0 if core.decision.stop else 0.6 * min(1.0, d.speed_limit)))
        late = [a for at, a in allowed if at <= t - mount.reaction_s]
        target = late[-1] if late else 0.6
        v = max(target, v - mount.decel_mps2 * 0.1) if target < v else target
        pose = (pose[0] + v * 0.1, pose[1], pose[2])
        if v > 0.0:  # they wait once the chair stands
            person = (person[0] - 0.03, person[1])
    assert walkers == 0, "a person at 0.3 m/s was taken for a walker"
    assert first_stop is not None, "the core never stopped the chair"
    distance, stop_m = first_stop
    # the stop came at the full obstacle stop distance (one 0.1 s scan of closing at most late)
    assert distance >= stop_m - 0.09
    gap_m = person[0] - pose[0] - FRONT - WALKER_R
    assert gap_m > 0.3, f"the chair stood {gap_m:.2f} m from the person"


def test_letting_go_of_the_stick_keeps_a_walker_stop_that_holds(node):
    """komail0's review of #371 (point 17): a person comes from the side towards the robot's way;
    while the driver pushes forward, the walker is reported in the path (the stop). The driver
    lets go: the report stays, so the core's stop is not released and the next push sends no
    forward tick towards the walker. Without a walker stop held, a standing robot is still not
    reported for people walking by (test_a_walker_going_away_from_the_way_is_not_reported)."""
    t0 = node.now() - 10.0
    pose, walker = (0.0, 0.0, 0.0), (2.0, 2.4)  # standing; they walk towards its way at 0.6 m/s
    pushed, let_go = [], []
    for k in range(26):  # 2.6 s at 0.1 s
        t = t0 + 0.1 * k
        asked = 0.6 if k < 20 else 0.0  # the driver lets go at 2.0 s
        node.on_driver(Twist(linear=Vector3(x=asked), angular=Vector3(z=0.0)))
        node.on_request(DriveRequest(mode=0, stop=False, speed_limit=1.0))
        node.on_odom(odom(t, *pose))
        before = len(node.obstacle.sent)
        node.on_scan(scan(t, pose, walker))
        new = [r for r in node.obstacle.sent[before:] if r.source == ObstacleReport.LIDAR]
        (pushed if k < 20 else let_go).append(bool(new))
        walker = (walker[0], walker[1] - 0.06)
    assert pushed[-1], "the walker was not reported while the driver pushed"
    assert all(let_go), f"the walker report stopped when the driver let go: {let_go}"
