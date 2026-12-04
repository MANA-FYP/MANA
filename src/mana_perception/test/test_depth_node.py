"""End to end: a depth frame of stairs reaches the core's topic as a 3D camera stairs report."""

import time

import numpy as np
import pytest
import rclpy
from mana_perception.depth_node import DepthNode
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import CameraInfo, Image

from mana_msgs.msg import GroundReport, MotionReport, ObstacleReport
from mana_perception import depth as dp
from mana_perception import synthetic as syn

CAM = syn.CAMERA


def stairs_depth():
    """Stairs up 1.5 m ahead, in millimetres as a 16UC1 camera sends them."""
    metres = syn.render(syn.stairs(1.5, 0.17))
    return np.where(np.isfinite(metres), metres * 1000, 0).astype(np.uint16)  # 0: no reading


@pytest.fixture
def ros():
    # its own namespace: colcon runs the packages' tests side by side, and the scenario node test
    # publishes on ground too
    rclpy.init(args=["--ros-args", "-r", "__ns:=/depth_node_test"])
    yield
    rclpy.shutdown()


@pytest.mark.parametrize("stamped", [True, False], ids=["stamped", "stamp-0"])
def test_stairs_in_a_depth_frame_are_reported_by_the_3d_camera(ros, stamped):
    node, probe = DepthNode(), rclpy.create_node("probe")
    reports = []
    probe.create_subscription(GroundReport, "ground", reports.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "depth/camera_info", 10)
    image_pub = probe.create_publisher(Image, "depth/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)

    info = CameraInfo(width=syn.COLS, height=syn.ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]
    frame = stairs_depth()
    image = Image(height=syn.ROWS, width=syn.COLS, encoding="16UC1", is_bigendian=0)
    image.step = syn.COLS * 2
    image.data = frame.astype("<u2").tobytes()
    image.header.frame_id = "depth_camera"
    if stamped:
        image.header.stamp.sec, image.header.stamp.nanosec = 1_700_000_000, 5

    end = time.monotonic() + 5.0
    while not reports and time.monotonic() < end:
        info_pub.publish(info)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()

    assert reports, "no ground report was published"
    r = reports[0]
    assert r.source == GroundReport.DEPTH_CAMERA
    assert r.ground == GroundReport.STAIRS_UP
    assert abs(r.distance_m - 1.5) < 0.1
    assert r.trust == pytest.approx(0.9)
    assert r.header.frame_id == "depth_camera"
    if stamped:  # the frame's own stamp is kept
        assert (r.header.stamp.sec, r.header.stamp.nanosec) == (1_700_000_000, 5)
    else:  # a camera that leaves the stamp at 0 still gives reports the core will not drop
        assert r.header.stamp.sec > 0


@pytest.mark.parametrize("with_motion", [True, False], ids=["pitch-known", "no-motion"])
def test_the_chairs_pitch_from_motion_keeps_level_ground_level(ros, with_motion):
    """The chair is pitched 0.2 rad nose up on level ground. Read with the mounting tilt alone,
    the ground ahead is a curb at 0 m, which would stop the chair. With no motion report (the IMU
    lost) the pitch comes from the floor plane under the camera instead (#156)."""
    node, probe = DepthNode(), rclpy.create_node("probe")
    reports = []
    probe.create_subscription(GroundReport, "ground", reports.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "depth/camera_info", 10)
    image_pub = probe.create_publisher(Image, "depth/image", 10)
    motion_pub = probe.create_publisher(MotionReport, "motion", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)

    info = CameraInfo(width=syn.COLS, height=syn.ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]
    metres = syn.render(syn.flat, dp.tilted(CAM, -0.2)).astype("<f4")
    image = Image(height=syn.ROWS, width=syn.COLS, encoding="32FC1", is_bigendian=0)
    image.step = syn.COLS * 4
    image.data = metres.tobytes()

    end = time.monotonic() + 4.0
    while time.monotonic() < end and len(reports) < 10:
        if with_motion:
            motion_pub.publish(MotionReport(trust=0.9, pitch_rad=-0.2))
        info_pub.publish(info)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()

    assert reports, "no ground report was published"
    no_hazard = (GroundReport.FLAT, GroundReport.RAMP)  # against the chair's plane: a slope
    assert reports[-1].ground in no_hazard
    # read with the mounting tilt alone, the same image is a hazard: the pitch is what fixes it
    assert dp.read_ground(metres, CAM).ground not in no_hazard


def test_a_wall_in_a_depth_frame_is_reported_as_an_obstacle_and_clear_ground_is_not(ros):
    """The 3D camera also reports what blocks the path (mana_perception.structure): a wall 1.5 m
    ahead reaches the core's obstacle topic, and level ground sends no obstacle at all."""
    node, probe = DepthNode(), rclpy.create_node("probe")
    obstacles, grounds = [], []
    probe.create_subscription(ObstacleReport, "obstacle", obstacles.append, 10)
    probe.create_subscription(GroundReport, "ground", grounds.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "depth/camera_info", 10)
    image_pub = probe.create_publisher(Image, "depth/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)

    info = CameraInfo(width=syn.COLS, height=syn.ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]

    def send(metres, until):
        image = Image(height=syn.ROWS, width=syn.COLS, encoding="32FC1", is_bigendian=0)
        image.step = syn.COLS * 4
        image.data = np.where(np.isfinite(metres), metres, np.nan).astype("<f4").tobytes()
        end = time.monotonic() + 5.0
        while not until() and time.monotonic() < end:
            info_pub.publish(info)
            image_pub.publish(image)
            executor.spin_once(timeout_sec=0.05)

    send(syn.render(syn.flat), lambda: len(grounds) >= 5)
    assert grounds and not obstacles, "level ground gave an obstacle report"
    send(syn.render_boxes([(1.5, 1.6, -3.0, 3.0, 0.0, 2.5)]), lambda: bool(obstacles))
    for n in (node, probe):
        n.destroy_node()

    assert obstacles, "no obstacle report was published"
    o = obstacles[0]
    assert o.source == ObstacleReport.DEPTH_CAMERA
    assert o.label == "wall"
    assert abs(o.distance_m - 1.5) < 0.1
    assert o.trust == pytest.approx(0.9)


def test_the_chairs_roll_comes_with_its_pitch(ros):
    """structure.find takes the chair's roll from the same motion report as its pitch: leaning
    2 degrees on the stairs made the level floor ahead an obstacle. An untrusted report gives 0."""
    node = DepthNode()
    node.on_motion(MotionReport(trust=0.9, pitch_rad=-0.4, roll_rad=0.035))
    assert node.roll_now(node.get_clock().now()) == pytest.approx(0.035)
    node.on_motion(MotionReport(trust=0.1, pitch_rad=-0.4, roll_rad=0.035))
    assert node.roll_now(node.get_clock().now()) == 0.0
    node.destroy_node()


def test_on_tracks_the_ground_is_read_past_the_tracks_front_end(ros):
    """The tracks lie on the ground ahead of the 3D camera out to body_m: read from 0.3 m, the
    tracks coming down were a step at 0 m (Gazebo). On wheels the reader starts as before."""
    from mana_msgs.msg import DriveRequest

    node = DepthNode()
    node.structure = node.structure.__class__(body_m=0.75)  # as world.launch.py sets it
    assert node.ground_settings().min_range_m == node.settings.min_range_m
    node.on_drive(DriveRequest(mode=DriveRequest.TRACKS))
    assert node.ground_settings().min_range_m == pytest.approx(0.75)
    node.on_drive(DriveRequest(mode=DriveRequest.WHEELS))  # the slides still move for a while
    assert node.ground_settings().min_range_m == pytest.approx(0.75)
    from rclpy.duration import Duration

    later = node.get_clock().now() + Duration(seconds=3.0)
    assert node.ground_settings(later).min_range_m == node.settings.min_range_m
    node.destroy_node()


def test_each_frame_tells_the_core_which_way_is_free(ros):
    """A WayReport per frame: the three corridors as wide as the chair, a box ahead at 1.2 m."""
    from mana_msgs.msg import WayReport

    node, probe = DepthNode(), rclpy.create_node("probe")
    ways = []
    probe.create_subscription(WayReport, "way", ways.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "depth/camera_info", 10)
    image_pub = probe.create_publisher(Image, "depth/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    info = CameraInfo(width=syn.COLS, height=syn.ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]
    metres = syn.render_boxes([(1.2, 1.5, -0.3, 0.3, 0.0, 0.5)])
    image = Image(height=syn.ROWS, width=syn.COLS, encoding="32FC1", is_bigendian=0)
    image.step = syn.COLS * 4
    image.data = np.where(np.isfinite(metres), metres, np.nan).astype("<f4").tobytes()
    end = time.monotonic() + 5.0
    while not ways and time.monotonic() < end:
        info_pub.publish(info)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()

    assert ways, "no way report was published"
    w = ways[0]
    assert abs(w.ahead_m - 1.2) < 0.1 and w.trust == pytest.approx(0.9)
    assert w.left_m == float("inf") and w.right_m == float("inf")
    assert w.header.stamp.sec > 0


def test_with_no_imu_a_level_chair_at_the_top_of_a_flight_down_reports_stairs_down(ros):
    """#314: with no motion report and the edge 0.4 m ahead, the bottom rows see the edge and the
    floor plane is not found. Nothing was held from a climb, so the flight is still stairs down,
    sent with the node's trust, not UNKNOWN at trust 0."""
    node, probe = DepthNode(), rclpy.create_node("probe")
    reports = []
    probe.create_subscription(GroundReport, "ground", reports.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "depth/camera_info", 10)
    image_pub = probe.create_publisher(Image, "depth/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)

    info = CameraInfo(width=syn.COLS, height=syn.ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]
    metres = syn.render(syn.stairs(0.4, -0.17, run=0.3)).astype("<f4")
    image = Image(height=syn.ROWS, width=syn.COLS, encoding="32FC1", is_bigendian=0)
    image.step = syn.COLS * 4
    image.data = metres.tobytes()

    end = time.monotonic() + 4.0
    while time.monotonic() < end and len(reports) < 5:
        info_pub.publish(info)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()

    assert dp.floor_pitch(metres, CAM) is None  # the case: no floor plane
    assert reports, "no ground report was published"
    assert all(r.ground == GroundReport.STAIRS_DOWN for r in reports)
    assert reports[-1].trust == pytest.approx(0.9)


def test_the_pitch_rate_comes_from_the_fresh_motion_reports(ros):
    """How fast the pitch changes, for read_ground: from the motion reports' own stamps; 0 when
    an untrusted report clears the pitch, or the last report is too old."""
    from rclpy.duration import Duration

    node = DepthNode()
    now = node.get_clock().now()
    for i in range(11):  # 0.1 s of reports, the pitch rising 1 rad/s
        m = MotionReport(trust=0.9, pitch_rad=-0.3 + 0.01 * i)
        m.header.stamp = (now - Duration(seconds=0.1 - 0.01 * i)).to_msg()
        node.on_motion(m)
    assert node.rate_now(now) == pytest.approx(1.0, rel=0.01)
    assert node.rate_now(now + Duration(seconds=1.0)) == 0.0  # stale
    node.on_motion(MotionReport(trust=0.1, pitch_rad=0.0))
    assert node.rate_now(now) == 0.0
    node.destroy_node()


def test_each_frame_of_a_camera_at_the_rate_is_read(ros):
    """rate_hz 10 and a 10 Hz camera: a frame a hair under 0.1 s after the last one read is read
    too (with a whole period, every other frame of the Gazebo camera was skipped, 5 reports a
    second); one 0.05 s after is not; one from before the last (a new simulation) is."""
    from rclpy.duration import Duration

    node = DepthNode()
    now = node.get_clock().now()
    assert node.due(now)  # none read yet
    node.last = now
    assert node.due(now + Duration(nanoseconds=99_990_000))
    assert not node.due(now + Duration(seconds=0.05))
    assert node.due(now - Duration(seconds=5.0))
    node.destroy_node()


def test_the_low_things_on_the_floor_go_to_a_planner_as_a_cloud_when_asked(ros):
    """cloud_frame set (the simulated chair's Nav2): a 2 cm cable across the path 1.2 m ahead,
    seen in 3 frames, comes out on floor_cloud in base_link, the camera 0.35 m ahead of it and
    0.6 m above it: x 1.55 to 1.57 m, up to 2 cm above the floor 0.4 m below base_link."""
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import PointCloud2

    params = {"cloud_frame": "base_link", "cloud_x_m": 0.35, "cloud_z_m": 0.6}
    params["floor_noise_per_m2"] = 0.0  # a clean camera, as Gazebo's
    node = DepthNode(parameter_overrides=[Parameter(k, value=v) for k, v in params.items()])
    probe = rclpy.create_node("probe")
    clouds = []
    probe.create_subscription(PointCloud2, "floor_cloud", clouds.append, 10)
    info_pub = probe.create_publisher(CameraInfo, "depth/camera_info", 10)
    image_pub = probe.create_publisher(Image, "depth/image", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    info = CameraInfo(width=syn.COLS, height=syn.ROWS)
    info.k = [CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0]
    metres = syn.render_boxes([(1.2, 1.22, -3.0, 3.0, 0.0, 0.02)])
    image = Image(height=syn.ROWS, width=syn.COLS, encoding="32FC1", is_bigendian=0)
    image.step = syn.COLS * 4
    image.data = np.where(np.isfinite(metres), metres, np.nan).astype("<f4").tobytes()
    end = time.monotonic() + 5.0
    while not clouds and time.monotonic() < end:
        info_pub.publish(info)
        image_pub.publish(image)
        executor.spin_once(timeout_sec=0.05)
    for n in (node, probe):
        n.destroy_node()

    assert clouds, "no floor cloud was published"
    c = clouds[0]
    assert c.header.frame_id == "base_link" and c.point_step == 12 and c.width > 10
    assert [(f.name, f.offset) for f in c.fields] == [("x", 0), ("y", 4), ("z", 8)]
    xyz = np.frombuffer(bytes(c.data), "<f4").reshape(-1, 3)
    assert xyz[:, 0].min() > 1.5 and xyz[:, 0].max() < 1.6
    assert xyz[:, 1].min() < -0.3 and xyz[:, 1].max() > 0.3  # across the path
    floor = 0.6 - 1.0  # its points are on the cable, from the floor up to its top
    assert floor < xyz[:, 2].min() and xyz[:, 2].max() < floor + 0.021


def test_no_cloud_unless_a_frame_is_given(ros):
    node = DepthNode()
    assert node.cloud is None and node.count_publishers("floor_cloud") == 0
    node.destroy_node()
