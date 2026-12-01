"""A rider on the simulated chair: the world with a rider's mass at the seat, and the core's
centre of mass and support to match. No ROS.

    python -m mana_sim.payload 100 > core_payload.yaml    # for core_node's second --params-file
    ros2 launch mana_sim world.launch.py payload_kg:=100  # and the yaml in /tmp/mana_sim_<uid>

With no payload nothing changes: the world keeps its model:// include and core.yaml leaves the
centre of mass unknown, so the core's tip-over rule (mana_core/stability.py) is off. Every number
here is a placeholder: the mechanical team's real masses and centre of mass are not available, so
the chair's come from the model file (masses and link poses) and the rider's from a seated adult.
"""

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from mana_core.stability import with_payload


def find_model(source: Path | None = None, share: Path | None = None) -> Path:
    """The chair's model file: in the source tree, or, in an installed package (colcon build, where
    this module sits under lib/python3.x/site-packages and has no models folder beside it), in the
    package's share folder. Before this the installed launch failed on payload_kg:=N."""
    source = source or Path(__file__).resolve().parents[1] / "models" / "mana_chair" / "model.sdf"
    if source.exists():
        return source
    if share is None:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("mana_sim"))
    return share / "models" / "mana_chair" / "model.sdf"


MODEL = find_model()

# Placeholders (a seated adult, the seat block of model.sdf: centre -0.1 m, top 0.345 m above the
# chassis origin). Positions are in the chassis frame: x ahead, z up.
RIDER_X_M = -0.1
RIDER_Z_M = 0.345 + 0.25  # the hips and trunk: about 0.25 m above the seat
RIDER_SIZE_M = (0.4, 0.3, 0.6)  # only for the rider's inertia: a solid box
DESIGN_PAYLOAD_KG = 150.0  # the supervisor's plan; the sim default is no rider
# the chassis origin above the ground contact: wheel axle 0.22 m below it, wheel radius 0.15 m
# (the belts' undersides are 0.37 m below it too)
CONTACT_BELOW_M = 0.37
TRACK_LIFT_M = 0.15  # in wheels mode the tracks are lifted by this much (model.sdf)
# the support rectangles, from model.sdf: axles +-0.32 m and wheels +-0.35 m apart; tracks 0.48 m
# apart. The track contact on stairs is a placeholder (the belt is 0.7 m flat and 2.2 m with its
# slopes): on level ground, on the 0.7 m belt, the tracks' margin is overstated.
WHEEL_BASE_M, WHEEL_TRACK_M = 0.64, 0.70
TRACK_LENGTH_M, TRACK_SPACING_M = 1.6, 0.48


# The lift controllers are P only (model.sdf), so a slide gives under load: 3 cm under the 65 kg the
# wheels' slide carries (frames.SETTLED_CHASSIS_M, measured on #92), and 5 cm more under a 100 kg
# rider. The chair then sat lower than the 3D camera's mount height says, the depth reader took the
# floor for a step 5 cm high and the core stopped for it at the start of every run with a rider
# (Gazebo, 1 Dec). A real lift holds its height: the gains grow with the load (sag stays 3 cm).
LIFT_LOAD_KG = 65.0


def stiffen_lifts(model_xml: str, payload_kg: float) -> str:
    """The lift controllers' gains scaled by (LIFT_LOAD_KG + payload) / LIFT_LOAD_KG."""
    k = (LIFT_LOAD_KG + payload_kg) / LIFT_LOAD_KG
    return re.sub(
        r"<([pd]_gain)>([\d.]+)</\1>", lambda m: f"<{m[1]}>{float(m[2]) * k:g}</{m[1]}>", model_xml
    )


def rider_link(payload_kg: float) -> str:
    """A link with a mass and no shape, fixed to the chassis at the seat."""
    w, d, h = RIDER_SIZE_M
    ixx, iyy, izz = (payload_kg / 12 * (a * a + b * b) for a, b in ((d, h), (w, h), (w, d)))
    return f"""    <link name="rider">
      <pose>{RIDER_X_M} 0 {RIDER_Z_M} 0 0 0</pose>
      <inertial>
        <mass>{payload_kg:g}</mass>
        <inertia>
          <ixx>{ixx:.4f}</ixx><iyy>{iyy:.4f}</iyy><izz>{izz:.4f}</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
    </link>
    <joint name="rider_joint" type="fixed">
      <parent>chassis</parent><child>rider</child>
    </joint>
"""


def chair_mass_and_com(model_sdf: str) -> tuple[float, tuple[float, float, float]]:
    """The chair's mass and centre of mass in the chassis frame, in wheels mode (the tracks
    lifted: the higher centre), from the masses and poses of the links in the model file."""
    total, moment = 0.0, [0.0, 0.0, 0.0]
    for link in ET.fromstring(model_sdf).iter("link"):
        mass = link.findtext("inertial/mass")
        if mass is None:
            continue
        pose = [float(v) for v in (link.findtext("pose") or "0 0 0 0 0 0").split()]
        if link.get("name", "").endswith("_track"):
            pose[2] += TRACK_LIFT_M
        total += float(mass)
        moment = [m + float(mass) * p for m, p in zip(moment, pose[:3], strict=True)]
    return total, tuple(m / total for m in moment)


def with_rider(world_sdf: str, model_sdf: str, payload_kg: float) -> str:
    """The world with the chair's include replaced by the model itself, a rider added to it. The
    include's pose is kept. A payload of 0 or less leaves the world as it is."""
    if payload_kg <= 0:
        return world_sdf
    tag = "<include>"
    start = world_sdf.find(tag)
    end = world_sdf.find("</include>", start) + len("</include>")
    block = world_sdf[start:end]
    if world_sdf.count(tag) != 1 or "model://mana_chair" not in block:
        raise ValueError("expected one include of mana_chair in the world file")
    pose = block[block.index("<pose>") : block.index("</pose>") + len("</pose>")]
    model = ET.fromstring(model_sdf).find("model")
    body = ET.tostring(model, encoding="unicode")
    body = body.replace(model.find("pose").text.join(("<pose>", "</pose>")), pose, 1)
    body = stiffen_lifts(body, payload_kg).replace(
        "</model>", rider_link(payload_kg) + "  </model>"
    )
    return world_sdf[:start] + body + world_sdf[end:]


def core_params(payload_kg: float, model_sdf: str | None = None) -> dict[str, float]:
    """core_node's tip-over parameters for the chair with this rider; none with no rider."""
    if payload_kg <= 0:
        return {}
    mass, base = chair_mass_and_com(model_sdf or MODEL.read_text())
    x, y, z = with_payload(mass, base, payload_kg, (RIDER_X_M, 0.0, RIDER_Z_M))
    return {
        "com_height_m": round(CONTACT_BELOW_M + z, 3),
        "com_fore_m": round(x, 3),
        "com_left_m": round(y, 3),
        "wheel_base_m": WHEEL_BASE_M,
        "wheel_track_m": WHEEL_TRACK_M,
        "track_length_m": TRACK_LENGTH_M,
        "track_spacing_m": TRACK_SPACING_M,
    }


def params_yaml(payload_kg: float, model_sdf: str | None = None) -> str:
    lines = [f"    {k}: {float(v)!r}" for k, v in core_params(payload_kg, model_sdf).items()]
    head = f"# placeholders for a {payload_kg:g} kg rider (mana_sim/payload.py)\n"
    return head + "mana_core:\n  ros__parameters:\n" + "\n".join(lines) + "\n"


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    sys.stdout.write(params_yaml(float(args[0]) if args else DESIGN_PAYLOAD_KG))
    return 0


if __name__ == "__main__":
    sys.exit(main())
