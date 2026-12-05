"""Variants of the world file made when the launch file starts: no ROS.

A machine with no GPU (the CI runner) cannot render the cameras and the lidar. Without the
Sensors system of Gazebo they never start, and the rest of the simulation (physics, IMU, GPS, the
host) runs.
"""

import math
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


# SAHARA's physics, as in its own stairs world (sahara_bringup/worlds/stairs.sdf; a test compares
# them): "bullet gives clean cylinder-box contacts (track ends against stair risers)"
SAHARA_PHYSICS = """<physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <dart><collision_detector>bullet</collision_detector></dart>
    </physics>"""
# mana_chair's chassis is this far above the ground it stands on (its include's z in a world)
CHAIR_Z = 0.38
# the friction of SAHARA's stairs and ground in its own world (docs/sahara-chair.md); MANA's worlds
# set none, which Gazebo takes as 1
SAHARA_FRICTION = "<surface><friction><ode><mu>2.0</mu><mu2>2.0</mu2></ode></friction></surface>"
SAHARA_Z = 0.03  # SAHARA is spawned this far above the ground (sahara_bringup)


def for_sahara(sdf: str) -> tuple[str, tuple[float, float, float, float]]:
    """A MANA world for SAHARA, and where to spawn it (x, y, z, yaw): the simulated chair's
    include taken out, SAHARA's physics put in, and its friction on what the world's models are
    made of, where they set none. SAHARA starts where that chair did, turned
    round: it climbs stairs backwards, so its back is the way the world's chair faced. A world
    with no mana_chair keeps SAHARA at its origin, facing +x."""
    text, pose = without_chair(sdf)
    root = ET.fromstring(text, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    world = root.find("world")
    found = [] if world is None else world.findall("physics")
    if len(found) != 1:
        raise ValueError(f"expected one physics in the world, found {len(found)}")
    world[list(world).index(found[0])] = ET.fromstring(SAHARA_PHYSICS)
    for collision in world.iterfind("model/link/collision"):
        if collision.find("surface") is None:
            collision.append(ET.fromstring(SAHARA_FRICTION))
    text = '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    if pose is None:
        return text, (0.0, 0.0, SAHARA_Z, 0.0)
    x, y, z, _roll, _pitch, yaw = pose
    back = math.remainder(yaw + math.pi, 2 * math.pi)
    return text, (x, y, round(z - CHAIR_Z + SAHARA_Z, 3), round(back, 4))
