"""Capture labelled frames from the city's capture world (#382): RGB + segmentation +
bounding boxes at each viewpoint of mana_sim.city_labels.

    python3 -m mana_sim.city_labels --out /tmp/labels_city.sdf
    GZ_PARTITION=... gz sim -s -r --headless-rendering /tmp/labels_city.sdf &   # keep it running
    python3 tools/sim_labels.py --out runs/labels

For each view it moves the rig (gz service set_pose), lets the cameras render, then keeps one
frame: <view>.npz (rgb, the segmentation labels map) and <view>.json (the camera's boxes, each
box an object's label id from city_labels.instances, and the rig's pose). Scored by
tools/sim_label_eval.py. Needs only the gz command line and numpy, no ROS.
"""

import argparse
import base64
import json
import math
import os
import subprocess
import time

import numpy as np

from mana_sim import city_labels

WORLD = "mana_city"


def run(cmd: list[str], timeout_s: float = 30.0) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {out.stderr.strip() or out.stdout.strip()}")
    return out.stdout


def set_pose(x: float, y: float, z: float, pitch: float, yaw: float) -> None:
    qw = math.cos(pitch / 2) * math.cos(yaw / 2)
    qx = -math.sin(pitch / 2) * math.sin(yaw / 2)
    qy = math.sin(pitch / 2) * math.cos(yaw / 2)
    qz = math.cos(pitch / 2) * math.sin(yaw / 2)
    req = (
        f'name: "label_rig" position {{ x: {x} y: {y} z: {z} }} '
        f"orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}"
    )
    run(
        [
            "gz",
            "service",
            "-s",
            f"/world/{WORLD}/set_pose",
            "--reqtype",
            "gz.msgs.Pose",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "5000",
            "--req",
            req,
        ]  # fmt: skip
    )


def echo(topic: str, timeout_s: float = 30.0) -> dict:
    out = run(["gz", "topic", "-e", "-n", "1", "--json-output", "-t", topic], timeout_s)
    return json.loads(out)


def image_of(msg: dict) -> np.ndarray:
    data = base64.b64decode(msg["data"])
    h, w = int(msg["height"]), int(msg["width"])
    a = np.frombuffer(data, dtype=np.uint8)
    return a.reshape(h, w) if a.size == h * w else a.reshape(h, w, -1)


def boxes_of(msg: dict) -> list[dict]:
    out = []
    for b in msg.get("annotatedBox", []):
        lo, hi = b.get("box", {}).get("minCorner", {}), b.get("box", {}).get("maxCorner", {})
        out.append(
            {
                "label": int(b.get("label", 0)),
                "x0": float(lo.get("x", 0)),
                "y0": float(lo.get("y", 0)),
                "x1": float(hi.get("x", 0)),
                "y1": float(hi.get("y", 0)),
            }
        )
    return out


def capture(view, out_dir: str, settle_s: float) -> dict:
    name, x, y, z, pitch, yaw = view
    set_pose(x, y, z, pitch, yaw)
    time.sleep(settle_s)
    echo("/rig/image")  # throw one frame away: it may still be from the last pose
    time.sleep(settle_s / 2)
    rgb = image_of(echo("/rig/image"))
    seg = image_of(echo("/rig/seg/labels_map"))
    boxes = boxes_of(echo("/rig/boxes"))
    np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), rgb=rgb, seg=seg)
    record = {
        "view": name,
        "pose": [x, y, z, pitch, yaw],
        "boxes": boxes,
        "classes": {b["label"]: city_labels.class_of(b["label"]) for b in boxes},
    }
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(record, f, indent=1)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="folder for the frames")
    ap.add_argument("--views", nargs="*", default=None, help="only these views")
    ap.add_argument("--settle-s", type=float, default=4.0, help="wall seconds after each move")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    views = city_labels.views()
    if args.views:
        views = [v for v in views if v[0] in args.views or v[0].rsplit("_", 1)[0] in args.views]
    for view in views:
        record = capture(view, args.out, args.settle_s)
        named = sorted({c for c in record["classes"].values() if c})
        print(f"{view[0]}: {len(record['boxes'])} boxes ({', '.join(named) or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
