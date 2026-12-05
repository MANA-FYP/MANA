"""Send the chair to a place and follow the trip, from a terminal.

    ros2 run mana_sim go_to room 305              # by the lift if there is one
    ros2 run mana_sim go_to room 305 --stairs     # by the stairs
    ros2 run mana_sim go_to --list                # the places go_to knows
    ros2 run mana_sim go_to cancel

It publishes the place on go_to (go_to_node) and prints what go_to says until the chair has
arrived (exit 0) or the trip has failed or was cancelled (exit 1). Before stairs down go_to asks:
answer on the terminal (y or n), or start with --yes to say yes beforehand.
"""

import argparse
import json
import sys
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

DONE = ("arrived", "failed", "cancelled")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Send the chair to a named place.")
    ap.add_argument("place", nargs="*", help='a place ("room 305", "roof"), or "cancel"')
    ap.add_argument("--stairs", action="store_true", help="by the stairs")
    ap.add_argument("--lift", action="store_true", help="by the lift only")
    ap.add_argument("--yes", action="store_true", help="say yes to the stairs down beforehand")
    ap.add_argument("--list", action="store_true", help="print the places and leave")
    a = ap.parse_args(rclpy.utilities.remove_ros_args(argv)[1:] if argv else None)
    if a.list:
        from pathlib import Path

        from ament_index_python.packages import get_package_share_directory

        from mana_sim.floor_graph import FloorGraph

        share = Path(get_package_share_directory("mana_sim"))
        print("\n".join(FloorGraph.load(share / "config" / "campus5").places))
        return 0
    text = " ".join(a.place)
    if not text:
        ap.error("a place is needed")
    text += " by stairs" if a.stairs else " by lift" if a.lift else ""
    rclpy.init()
    node = Node("go_to_cli")
    pub = node.create_publisher(String, "go_to", 10)
    seen = {"text": None, "state": None, "trip": None, "before": None}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def on_status(m: String) -> None:
        s = json.loads(m.data)
        if seen["before"] is None:  # the trip count before this one was asked for
            seen["before"] = s["trip"]
        if s["trip"] == seen["before"]:
            return
        if s["text"] != seen["text"]:
            print(f"[{s['state']}] {s['text']}", flush=True)
        if s["state"] == "asking" and seen["state"] != "asking":
            if a.yes:
                pub.publish(String(data="yes"))
            else:
                print("  answer y or n: ", end="", flush=True)
        seen.update(text=s["text"], state=s["state"])

    node.create_subscription(String, "go_to/status", on_status, latched)

    def answers() -> None:  # the terminal's lines, while the trip runs
        for line in sys.stdin:
            word = line.strip().lower()
            if word in ("y", "yes", "n", "no", "cancel"):
                pub.publish(String(data={"y": "yes", "n": "no"}.get(word, word)))

    if not a.yes:
        threading.Thread(target=answers, daemon=True).start()
    # go_to_node must be there (its status seen, its subscription matched) before the place is sent
    while rclpy.ok() and (pub.get_subscription_count() == 0 or seen["before"] is None):
        rclpy.spin_once(node, timeout_sec=0.2)
    pub.publish(String(data=text))
    if text in ("cancel", "stop"):
        rclpy.spin_once(node, timeout_sec=0.5)
        rclpy.try_shutdown()
        return 0
    while rclpy.ok() and seen["state"] not in DONE:
        rclpy.spin_once(node, timeout_sec=0.2)
    rclpy.try_shutdown()
    return 0 if seen["state"] == "arrived" else 1


if __name__ == "__main__":
    raise SystemExit(main())
