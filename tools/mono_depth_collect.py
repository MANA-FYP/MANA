"""Colour images with the true depth behind each pixel, from the SAHARA chair's front camera in the
campus5 world, for scoring monocular depth models (tools/mono_depth_eval.py, docs/depth_models.md).

    python3 tools/mono_depth_collect.py views --out /data/views.json
    python3 tools/mono_depth_collect.py probe-sdf >> the world (before </world>)
    python3 tools/mono_depth_collect.py grab --views /data/views.json --out /data/day [--every 1]

Gazebo must be running the world with the probe in it (gz sim -s -r --headless-rendering). The
probe is a static model with two camera pairs, each a colour camera and a depth camera at the same
pose, as the chair's front camera is mounted (config/sahara_mounts.yaml camera_link: 1.25 m up,
0.3 rad down) and as its 3D camera is (depth_link: 1.20 m, 0.6 rad). Both have the chair's lens
(1.2 rad across, 640 x 480). The depth cameras see glass (the chair's own 3D camera does not): the
depth is the world as it is. The probe stands where the chair's base would, so the chair itself is
not in the picture (from either mount the footrest is below the bottom of the view).

Views: every named place both ways, sweeps up to the hazards (stairs down, stairwells, the
entrance steps, kerbs, curb cuts, ramps, the glass door, cables), and random places on the
level maps (seed 3). Each view has a group (its place or sweep): tools/mono_depth_eval.py splits dev
and test by group, so a sweep is never in both.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMPUS = ROOT / "src" / "mana_sim" / "config" / "campus5"
WORLD = "campus5"
# (name, height above the floor, tilt down): the chair's front camera and its 3D camera
MOUNTS = (("cam", 1.25, 0.3), ("dep", 1.20, 0.6))
MOUNT_X = 0.45  # both, ahead of base_link
HFOV, WIDTH, HEIGHT = 1.2, 640, 480
BACK = (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0)  # a sweep: the chair this far back from its place


def probe_sdf(rate: float = 5.0) -> str:
    links = ""
    for name, h, pitch in MOUNTS:
        cams = ""
        for kind, fmt in (("camera", "R8G8B8"), ("depth_camera", "R_FLOAT32")):
            topic = f"/g3/{name}/{'rgb' if kind == 'camera' else 'depth'}"
            cams += f"""
        <sensor name="{name}_{kind}" type="{kind}"><topic>{topic}</topic>
          <update_rate>{rate}</update_rate><always_on>true</always_on>
          <camera><horizontal_fov>{HFOV}</horizontal_fov>
            <image><width>{WIDTH}</width><height>{HEIGHT}</height><format>{fmt}</format></image>
            <clip><near>0.1</near><far>30</far></clip></camera></sensor>"""
        links += f"""
      <link name="{name}"><pose>{MOUNT_X} 0 {h} 0 {pitch} 0</pose><gravity>false</gravity>{cams}
      </link>"""
    return f"""
    <model name="g3_probe"><static>true</static><pose>0 0 -50 0 0 0</pose>{links}
    </model>"""


def _yaml(path: Path):
    import yaml

    return yaml.safe_load(path.read_text())


class Free:
    """The level maps (map_server images): where a chair can stand."""

    def __init__(self, folder: Path = CAMPUS):
        import cv2

        d = _yaml(folder / "destinations.yaml")
        self.levels = {}
        for k, lv in d["levels"].items():
            m = _yaml(folder / lv["map"])
            img = cv2.imread(str(folder / m["image"]), cv2.IMREAD_GRAYSCALE)
            r = int(round(0.6 / m["resolution"]))  # 0.6 m from anything
            occ = cv2.dilate(
                (img < 200).astype("uint8"), cv2.getStructuringElement(0, (2 * r + 1,) * 2)
            )
            self.levels[int(k)] = (lv["z"], m["resolution"], m["origin"], occ > 0)

    def free(self, k: int, x: float, y: float) -> bool:
        _, res, org, occ = self.levels[k]
        c, r = int((x - org[0]) / res), occ.shape[0] - 1 - int((y - org[1]) / res)
        return 0 <= r < occ.shape[0] and 0 <= c < occ.shape[1] and not occ[r, c]


def views(seed: int = 3, randoms: int = 140) -> list[dict]:
    """The views: dicts of name, group, kind, x, y, z (floor under the chair), yaw."""
    places = _yaml(CAMPUS / "destinations.yaml")["destinations"]
    out = []

    def add(name, group, kind, x, y, z, yaw):
        out.append(dict(name=name, group=group, kind=kind, x=round(x, 3), y=round(y, 3),
                        z=round(z, 3), yaw=round(yaw, 4)))  # fmt: skip

    for n, p in sorted(places.items()):
        for turn, tag in ((0.0, "a"), (math.pi, "b")):
            add(f"{n}_{tag}", n, p["kind"], p["x"], p["y"], p["z"], p["yaw"] + turn)

    def sweep(group, kind, x, y, z, yaw, back=BACK):
        for d in back:
            add(
                f"{group}_{d:.1f}",
                group,
                kind,
                x - d * math.cos(yaw),
                y - d * math.sin(yaw),
                z,
                yaw,
            )

    down = -math.pi / 2
    for n in ("stairs_top_2", "stairs_top_3", "stairs_top_4", "stairs_top_5", "stairs_top_roof"):
        p = places[n]
        sweep(f"sw_{n}", "stairs down", p["x"], p["y"], p["z"], p["yaw"])
    for k in range(1, 6):
        p = places[f"stairs_{k}"]
        sweep(f"sw_stairwell_{k}", "stairwell", p["x"], p["y"], p["z"], p["yaw"], BACK[::2])
    for x in (18.0, 20.0, 22.5, 24.5):  # the entrance steps, two down to the plaza
        sweep(f"sw_steps_{x:g}", "steps down", x, 3.4, 0.45, down)
    for x in (-5.0, 25.0, 40.0, 50.0, 85.0):  # the plaza kerb, 0.15 m down to the road (y -6)
        sweep(f"sw_kerb_{x:g}", "kerb down", x, -5.0, 0.15, down)
    for x in (12.0, 60.0):  # the curb cuts at the crossings
        sweep(f"sw_cut_{x:g}", "curb cut", x, -4.0, 0.15, down)
    for x in (25.0, 45.0):  # from the road, the kerb up
        sweep(f"sw_kerbup_{x:g}", "kerb up", x, -7.0, 0.0, math.pi / 2, BACK[::2])
    for n in ("entrance_ramp_foot", "car_park_ramp"):
        p = places[n]
        sweep(f"sw_{n}", "ramp", p["x"], p["y"], p["z"], p["yaw"], BACK[::2])
    p = places["east_glass_door"]
    sweep("sw_glass", "glass door", p["x"] - 1.0, p["y"], p["z"], 0.0, BACK[::2])
    for n in ("cable_floor2_across", "cable_floor3_part", "cable_floor4_dead_end"):
        p = places[n]
        sweep(f"sw_{n}", "cable", p["x"] - 1.0, p["y"], p["z"], p["yaw"], BACK[::2])

    free, rng = Free(), random.Random(seed)
    got = 0
    while got < randoms:
        if rng.random() < 0.35:  # the plaza and paths, a kerb above the road
            k, x, y, z = 0, rng.uniform(-12, 93), rng.uniform(-5.4, 2.4), 0.15
        else:  # inside, any floor, out of the stairwell
            k = rng.randrange(5)
            x, y, z = rng.uniform(4.5, 47.5), rng.uniform(6.5, 26.5), free.levels[k][0]
        yaw = rng.uniform(-math.pi, math.pi)
        if not free.free(k, x, y):
            continue
        add(f"rnd_{got:03d}", f"rnd_{got:03d}", "random", x, y, z, yaw)
        got += 1
    return out


def grab(views_path: Path, out: Path, every: int = 1, settle_s: float = 0.4, timeout_s=60.0):
    """Moves the probe to each view and keeps the first colour and depth images, of each pair,
    rendered at least settle_s (simulation time) after it got there, with the same stamp."""
    import numpy as np
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.clock_pb2 import Clock
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.pose_pb2 import Pose
    from gz.transport13 import Node

    node, last, now = Node(), {}, {"t": -1.0}

    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nsec * 1e-9

    def keep(topic):
        def cb(m):
            last.setdefault(topic, {})[round(stamp(m), 4)] = m
            if len(last[topic]) > 6:
                del last[topic][min(last[topic])]

        return cb

    def clock(m):
        now["t"] = m.sim.sec + m.sim.nsec * 1e-9

    node.subscribe(Clock, f"/world/{WORLD}/clock", clock)
    topics = [f"/g3/{n}/{k}" for n, _, _ in MOUNTS for k in ("rgb", "depth")]
    for t in topics:
        node.subscribe(Image, t, keep(t))
    out.mkdir(parents=True, exist_ok=True)
    todo = json.loads(views_path.read_text())[::every]
    done = {p.stem for p in out.glob("*.npz")}
    for v in todo:
        if v["name"] in done:
            continue
        req = Pose()
        req.name = "g3_probe"
        req.position.x, req.position.y, req.position.z = v["x"], v["y"], v["z"]
        req.orientation.w, req.orientation.z = math.cos(v["yaw"] / 2), math.sin(v["yaw"] / 2)
        while now["t"] < 0:
            time.sleep(0.1)
        node.request(f"/world/{WORLD}/set_pose", req, Pose, Boolean, 5000)
        t0, start = now["t"], time.time()
        got = None
        while time.time() - start < timeout_s and got is None:
            time.sleep(0.05)
            common = None
            for t in topics:
                ok = {s for s in last.get(t, {}) if s >= t0 + settle_s}
                common = ok if common is None else common & ok
            if common:
                s = min(common)
                got = {t: last[t][s] for t in topics}
        if got is None:
            print("timeout", v["name"], flush=True)
            continue
        arrays = {}
        for name, _, _ in MOUNTS:
            m = got[f"/g3/{name}/rgb"]
            arrays[f"{name}_rgb"] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            m = got[f"/g3/{name}/depth"]
            d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
            arrays[f"{name}_depth"] = d.astype(np.float16)
        np.savez_compressed(out / f"{v['name']}.npz", **arrays, meta=json.dumps(v))
        print("saved", v["name"], round(time.time() - start, 1), "s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("views")
    a.add_argument("--out", type=Path, required=True)
    sub.add_parser("probe-sdf")
    g = sub.add_parser("grab")
    g.add_argument("--views", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--every", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "views":
        v = views()
        a.out.write_text(json.dumps(v, indent=0))
        print(len(v), "views")
    elif a.cmd == "probe-sdf":
        print(probe_sdf())
    else:
        grab(a.views, a.out, a.every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
