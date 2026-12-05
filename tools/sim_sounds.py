"""Sirens and horns heard in the city world (#378).

    ros2 launch mana_sim world.launch.py world:=mana_city headless:=true
    python tools/sim_sounds.py --efficientat <EfficientAT checkout, as for demo.server --sounds>

Run it beside the simulation, with a Python that has torch, torchvision and torchaudio and sees
the sourced ROS workspace. It follows the chair's true position; in a sound zone
(mana_sim.sound_zones) the zone's clip plays in simulation time. The samples go to the demo's own
listener and model (demo.sounds: EfficientAT-mn10 on the last 10 s, once a second), and what it
hears goes to the core as a SoundReport. This stands in for a microphone: nothing plays on a
speaker, and there is no distance, direction or street noise.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402

from demo import sounds  # noqa: E402
from mana_msgs.msg import SoundReport  # noqa: E402
from mana_sim import sound_zones  # noqa: E402

STEP_S = 0.5  # of simulation time between the pieces of sound
KINDS = {"siren": SoundReport.SIREN, "horn": SoundReport.HORN}
TRUST = 0.9  # as the demo gives its microphone


class SimSounds(Node):
    def __init__(self, zones: sound_zones.SoundZones, listener: sounds.Listener) -> None:
        super().__init__("sim_sounds", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.zones = zones
        self.listener = listener
        self.pub = self.create_publisher(SoundReport, "sound", 10)
        self.create_subscription(Odometry, "/model/mana_chair/ground_truth", self.on_pose, 10)
        self.create_timer(STEP_S, self.tick)

    def on_pose(self, m: Odometry) -> None:
        p = m.pose.pose.position
        for zone, inside in self.zones.moved(p.x, p.y):
            t = self.get_clock().now().nanoseconds / 1e9
            self.get_logger().info(f"t={t:.2f} {'into' if inside else 'out of'} the {zone} zone")

    def tick(self) -> None:
        stamp = self.get_clock().now()
        now = stamp.nanoseconds / 1e9
        for hazard, score in self.zones.hear(self.listener, now).items():
            m = SoundReport(trust=TRUST, kind=KINDS[hazard], confidence=score, bearing_rad=math.nan)
            m.header.stamp = stamp.to_msg()  # the end of the window it was heard over
            self.pub.publish(m)
            self.get_logger().info(f"t={now:.2f} heard {hazard} {score:.2f}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Sirens and horns in the city world (#378)")
    p.add_argument("--efficientat", required=True, type=Path, help="the EfficientAT checkout")
    clips = ROOT / "src" / "mana_sim" / "sounds"
    p.add_argument("--clips", type=Path, default=clips, help="a folder with siren.wav and horn.wav")
    a, ros = p.parse_known_args(argv)
    zones = sound_zones.load(a.clips)
    listener = sounds.Listener(sounds.load(a.efficientat))
    rclpy.init(args=ros)
    node = SimSounds(zones, listener)
    node.get_logger().info(f"listening in the sound zones: {', '.join(zones.watch.zones)}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
