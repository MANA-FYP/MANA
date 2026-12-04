"""Variants of the world file made when the launch file starts: no ROS.

A machine with no GPU (the CI runner) cannot render the cameras and the lidar. Without the
Sensors system of Gazebo they never start, and the rest of the simulation (physics, IMU, GPS, the
host) runs.
"""

import xml.etree.ElementTree as ET

SENSORS_SYSTEM = "gz-sim-sensors-system"


def without_rendering_sensors(sdf: str) -> str:
    """The world with the Sensors system (cameras and lidar) taken out. Comments are kept."""
    root = ET.fromstring(sdf, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    world = root.find("world")
    found = [] if world is None else world.findall("plugin")
    found = [p for p in found if p.get("filename") == SENSORS_SYSTEM]
    if len(found) != 1:
        raise ValueError(f"expected one Sensors system in the world, found {len(found)}")
    world.remove(found[0])
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


# A Velodyne-VLP-16-like lidar in place of the chair's 2D one: 16 beams from -15 to +15 degrees,
# all round, 10 Hz, 0.3 to 30 m. Same name, pose and frame as the 2D sensor; the cloud comes out
# on lidar3d/points (config/bridge.yaml).
LIDAR_3D = """
<sensor name="lidar" type="gpu_lidar">
  <pose>0.4 0 0.25 0 0 0</pose>
  <gz_frame_id>lidar_link</gz_frame_id>
  <topic>lidar3d</topic>
  <update_rate>10</update_rate>
  <always_on>true</always_on>
  <lidar>
    <scan>
      <horizontal>
        <samples>900</samples><resolution>1</resolution>
        <min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle>
      </horizontal>
      <vertical>
        <samples>16</samples><resolution>1</resolution>
        <min_angle>-0.2618</min_angle><max_angle>0.2618</max_angle>
      </vertical>
    </scan>
    <range><min>0.3</min><max>30</max><resolution>0.01</resolution></range>
    <visibility_mask>4294967293</visibility_mask>
  </lidar>
</sensor>
"""


def with_3d_lidar(model_sdf: str) -> str:
    """The chair's model with its 2D lidar swapped for LIDAR_3D. Comments are kept."""
    root = ET.fromstring(model_sdf, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    for link in root.iter("link"):
        for i, sensor in enumerate(link):
            if sensor.tag == "sensor" and sensor.get("name") == "lidar":
                link[i] = ET.fromstring(LIDAR_3D)
                return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    raise ValueError("no sensor named lidar in the model")


def without_chair(sdf: str) -> tuple[str, tuple[float, ...] | None]:
    """The world with the chair's <include> taken out (chair_control.launch.py spawns the chair
    from the URDF instead), and that include's pose (x y z roll pitch yaw), or None if the world
    had no chair. Comments are kept."""
    root = ET.fromstring(sdf, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    world = root.find("world")
    for item in [] if world is None else world.findall("include"):
        if (item.findtext("uri") or "").strip() == "model://mana_chair":
            pose = tuple(float(v) for v in (item.findtext("pose") or "0 0 0 0 0 0").split())
            world.remove(item)
            return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n", pose
    return sdf, None
