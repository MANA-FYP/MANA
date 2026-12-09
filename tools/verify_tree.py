"""Bounded model checking of the decision tree's branch order (the "model checking" roadmap item).

The decision core is a priority list: the first branch that holds decides. Its safety lies in that
order, so this checker walks an abstract input space exhaustively (where it is small enough) and
asserts the invariants a reader of the tree would expect, with an oracle written from the rules,
not from the code. It is the explicit-state cousin of what BehaVerify does with nuXmv.

The space, per combination (see LAYERS for what each layer covers):
  ground report per sensor (camera, 3D camera, classifier): absent, or kind x distance band
      (at the edge 0.3 m, within stop 0.7, within slow 1.5, far 3.0, none) x
      fresh+trusted / stale / untrusted (stale and untrusted are told apart by the core only as
      "not usable", and stale+untrusted is the same as stale, so those are three states, not four)
  obstacle report per sensor (3D camera, lidar, detector): absent, or band x validity
  mode wheels / tracks, control automatic / manual wheels / manual tracks, user stop, a yes to
  stairs down (said after the first tick), alert link none / up / down, motion none / level /
  tilted / slipping, Wi-Fi presence, a siren heard, position.
Each combination builds a fresh DecisionCore, feeds the reports, ticks, and ticks again 0.1 s later
with the same reports (for the holds). The invariants are checked after both ticks.

    python tools/verify_tree.py                 # the whole run, about a minute per mount
    VERIFY_TREE_SRC=<worktree>/src/mana_core python tools/verify_tree.py --cap 20000
"""

import argparse
import itertools
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, fields, replace

# VERIFY_TREE_SRC is read before the import: it points the checker at another checkout's decision.py
if os.environ.get("VERIFY_TREE_SRC"):
    sys.path.insert(0, os.environ["VERIFY_TREE_SRC"])

import py_trees  # noqa: E402

from mana_core import decision as d  # noqa: E402

NAN = math.nan
NOW = 10.0
GOOD, STALE, WEAK = "ok", "stale", "untrusted"
S = d.Source
BANDS = (0.3, 0.7, 1.5, 3.0, NAN)  # at the edge, within stop, within slow, far, none
OBST_BANDS = (0.3, 0.7, 1.5, 3.0)

# the chair as the simulation runs it (src/mana_sim/config/core.yaml); the default Mount is the
# scripted world's (every distance already from the front, no braking allowance)
MOUNTS = {
    "default": {},
    "chair": dict(
        front_wheels_m=0.47,
        front_tracks_m=1.1,
        camera_m=0.35,
        depth_camera_m=0.35,
        lidar_m=0.4,
        top_mps=1.2,
        reaction_s=0.5,
        decel_mps2=3.0,
        ground_sensors=2,
        depth_required=True,
    ),
}


def make_mount(name):
    known = {f.name for f in fields(d.Mount)}
    return d.Mount(**{k: v for k, v in MOUNTS[name].items() if k in known})


# ---- the abstract input space


@dataclass(frozen=True)
class Spec:
    grounds: tuple = ()  # (source, kind, distance, step_height, validity)
    obstacles: tuple = ()  # (source, distance, validity)
    mode: int = 0
    control: str = "auto"  # auto, manual_wheels, manual_tracks
    stop: bool = False
    yes: bool = False
    link: str = "none"  # none, up, down
    motion: str = "level"  # none, level, tilted, slip
    presence: bool = False
    sound: bool = False  # a siren heard (#47)
    position: str = "none"  # none, gps, stale

    def size(self):
        return (
            len(self.grounds)
            + len(self.obstacles)
            + (self.mode != 0)
            + (self.control != "auto")
            + self.stop
            + self.yes
            + (self.link != "none")
            + (self.motion != "level")
            + self.presence
            + self.sound
            + (self.position != "none")
        )


def ground_shapes(validities=(GOOD, STALE, WEAK), bands=BANDS, heights=(0.17, 1.0)):
    out = [None]
    for v in validities:
        out += [(d.Ground.FLAT, NAN, NAN, v), (d.Ground.UNKNOWN, NAN, NAN, v)]
        for kind in (d.Ground.RAMP, d.Ground.STAIRS_UP, d.Ground.STAIRS_DOWN, d.Ground.CURB):
            out += [(kind, b, 0.17, v) for b in bands]
        out += [(d.Ground.DROP, b, h, v) for b in bands for h in heights]
    return out


def obstacle_shapes(validities=(GOOD, STALE, WEAK), bands=OBST_BANDS):
    return [None] + [(b, v) for v in validities for b in bands]


GS = ground_shapes()  # 97
GS_SMALL = ground_shapes((GOOD,), (0.3, 1.5), (0.17,))  # 13
OS = obstacle_shapes()  # 13
OS_SMALL = obstacle_shapes((GOOD,), (0.3, 1.5))  # 3

CONTROLS = ("auto", "manual_wheels", "manual_tracks")
GLOBALS_FULL = [
    dict(mode=m, control=c, stop=s, yes=y, link=lk, motion=mo)
    for m, c, s, y, lk, mo in itertools.product(
        (0, 1), CONTROLS, (False, True), (False, True), ("none", "up", "down"),
        ("none", "level", "tilted", "slip"),
    )
]  # fmt: skip
GLOBALS_SMALL = [
    dict(),
    dict(control="manual_wheels"),
    dict(mode=1),
    dict(control="manual_tracks", mode=1),
    dict(stop=True),
    dict(yes=True),
]
GLOBALS_3 = GLOBALS_SMALL[:3]


def _g(source, shape):
    return None if shape is None else (source, *shape)


def _o(source, shape):
    return None if shape is None else (source, *shape)


def _spec(grounds, obstacles, glob):
    return Spec(
        grounds=tuple(g for g in grounds if g),
        obstacles=tuple(o for o in obstacles if o),
        **glob,
    )


CAM_FLAT = (S.CAMERA, d.Ground.FLAT, NAN, NAN, GOOD)
DEPTH_FLAT = (S.DEPTH_CAMERA, d.Ground.FLAT, NAN, NAN, GOOD)

# name, dimension lists, builder from one choice per dimension
LAYERS = [
    (
        "ground pairs (camera x 3D camera), every pair, no cap",
        [GS, GS, [{}]],
        lambda c: _spec([_g(S.CAMERA, c[0]), _g(S.DEPTH_CAMERA, c[1])], [], c[2]),
    ),
    (
        "ground pairs (camera x 3D camera) x 6 controls",
        [GS, GS, GLOBALS_SMALL],
        lambda c: _spec([_g(S.CAMERA, c[0]), _g(S.DEPTH_CAMERA, c[1])], [], c[2]),
    ),
    (
        "3D camera ground x 3D-camera obstacle x lidar obstacle x 3 controls",
        [GS, OS, OS, GLOBALS_3],
        lambda c: _spec(
            [CAM_FLAT, _g(S.DEPTH_CAMERA, c[0])],
            [_o(S.DEPTH_CAMERA, c[1]), _o(S.LIDAR, c[2])],
            c[3],
        ),
    ),
    (
        "obstacle triples (3D camera, lidar, detector) x 3 ground bases x 3 controls",
        [OS, OS, OS, [(), (CAM_FLAT, DEPTH_FLAT), (CAM_FLAT,), (DEPTH_FLAT,)], GLOBALS_3],
        lambda c: _spec(
            c[3], [_o(S.DEPTH_CAMERA, c[0]), _o(S.LIDAR, c[1]), _o(S.DETECTOR, c[2])], c[4]
        ),
    ),
    (
        "all 288 controls x 3D camera ground (13) x lidar obstacle",
        [GS_SMALL, OS, GLOBALS_FULL],
        lambda c: _spec([CAM_FLAT, _g(S.DEPTH_CAMERA, c[0])], [_o(S.LIDAR, c[1])], c[2]),
    ),
    (
        "a siren heard x ground pairs (13 each) x 6 controls x 3 obstacle states",
        [GS_SMALL, GS_SMALL, GLOBALS_SMALL, OS_SMALL],
        lambda c: _spec(
            [_g(S.CAMERA, c[0]), _g(S.DEPTH_CAMERA, c[1])],
            [_o(S.LIDAR, c[3])],
            dict(c[2], sound=True),
        ),
    ),
    (
        "ground triples (camera, 3D camera, classifier; 13 each) x 3 controls",
        [GS_SMALL, GS_SMALL, GS_SMALL, GLOBALS_3],
        lambda c: _spec(
            [_g(S.CAMERA, c[0]), _g(S.DEPTH_CAMERA, c[1]), _g(S.CLASSIFIER, c[2])], [], c[3]
        ),
    ),
]


def _random_spec(rnd):
    pick = rnd.choice
    grounds = [
        _g(s, pick(GS)) if rnd.random() < 0.8 else None
        for s in (S.CAMERA, S.DEPTH_CAMERA, S.CLASSIFIER)
    ]
    obstacles = [
        _o(s, pick(OS)) if rnd.random() < 0.6 else None
        for s in (S.DEPTH_CAMERA, S.LIDAR, S.DETECTOR)
    ]
    glob = pick(GLOBALS_FULL)
    glob = dict(
        glob,
        presence=rnd.random() < 0.3,
        sound=rnd.random() < 0.3,
        position=pick(("none", "gps", "stale")),
    )
    return _spec(grounds, obstacles, glob)


def _decode(index, dims):
    out = []
    for dim in reversed(dims):
        index, r = divmod(index, len(dim))
        out.append(dim[r])
    return out[::-1]


def specs(cap_per_layer=None, random_n=0, seed=1, cap_all=False):
    """Yield (layer name, spec); a layer bigger than cap_per_layer is sampled at random, with
    the seed (all but the "no cap" layer, unless cap_all). The sampling is all that is not
    exhaustive."""
    rnd = random.Random(seed)
    for name, dims, build in LAYERS:
        n = math.prod(len(x) for x in dims)
        capped = cap_per_layer and n > cap_per_layer and (cap_all or not name.endswith("no cap"))
        picks = rnd.sample(range(n), cap_per_layer) if capped else range(n)
        for i in picks:
            yield name, build(_decode(i, dims))
    for _ in range(random_n):
        yield "random over the whole space", _random_spec(rnd)


def layer_sizes():
    return [(name, math.prod(len(x) for x in dims)) for name, dims, _ in LAYERS]


# ---- running one combination


def _stamp_trust(validity):
    return {GOOD: (NOW, 0.9), STALE: (NOW - 1.0, 0.9), WEAK: (NOW, 0.2)}[validity]


def run(spec, mount):
    """Build a core, feed the spec, tick twice. Returns the core and the two decisions and the
    branch that fired at each (the one child of the root that succeeded)."""
    c = d.DecisionCore(mount=mount)
    c.mode = d.Mode(spec.mode)
    c.decision = d.Decision(c.mode, False, 1.0, "Start", d.Priority.INFO)
    if spec.control != "auto":
        c.on_command(d.Command.MANUAL, 0.9)
        if spec.control == "manual_tracks":
            c.on_command(d.Command.TRACKS, 0.9)
        else:
            c.on_command(d.Command.WHEELS, 0.9)
    if spec.stop:
        c.on_command(d.Command.STOP, 1.0)
    for source, kind, dist, height, validity in spec.grounds:
        stamp, trust = _stamp_trust(validity)
        c.on_ground(d.GroundReport(stamp, trust, S(source), kind, dist, height))
    for source, dist, validity in spec.obstacles:
        stamp, trust = _stamp_trust(validity)
        c.on_obstacle(d.ObstacleReport(stamp, trust, S(source), dist))
    motion = {
        "level": d.MotionReport(NOW, 0.9),
        "tilted": d.MotionReport(NOW, 0.9, pitch_rad=0.2),
        "slip": d.MotionReport(NOW, 0.9, wheel_slip=True),
    }.get(spec.motion)
    if motion:
        c.on_motion(motion)
    if spec.link != "none":
        c.on_link(d.LinkReport(NOW, 0.9, d.Link.WIFI, spec.link == "up"))
    if spec.presence:
        c.on_presence(d.PresenceReport(NOW, 0.9, d.PresenceSource.WIFI_CSI, True, "ahead"))
    if spec.sound:
        c.on_sound(d.SoundReport(NOW, 0.9, d.SoundKind.SIREN, 0.9))
    if spec.position != "none":
        stamp = NOW if spec.position == "gps" else NOW - 5.0
        c.on_position(d.PositionReport(stamp, 0.9, d.PositionSource.GPS, 3.0))
    out = []
    for tick, at in enumerate((NOW, NOW + 0.1)):
        if tick == 1 and spec.yes:
            c.on_command(d.Command.YES, 0.9)
        dec = c.tick(at)
        fired = [
            ch.name
            for ch in c.tree.children
            if ch.status == py_trees.common.Status.SUCCESS
        ]  # fmt: skip
        out.append((dec, fired))
    return c, out


# ---- the oracle, written from the rules of the design, not from the code

# every branch's own reasons; a branch's decision text must be one of them
BRANCH_REASONS = {
    "user stop": [r"Stopped by you"],
    "drop": [r"(Drop|Stairs down) ahead, stopping"],
    "obstacle": [r"Obstacle ahead, stopping"],
    "lone step": [r"Step ahead, stopping"],
    "stairs down": [re.escape(d.ASK_DOWN)],
    "going down": [r"Going down the stairs on tracks"],
    "turn round": [r"(Stairs|Curb) ahead\. Turn the chair round to climb (them|it) backwards"],
    "blind": [re.escape(d.BLIND_STOP), r"Waiting for the ground sensors.*, stopping"],  # D20
    "manual": [
        r"Manual mode",
        re.escape(d.NO_GROUND),
        re.escape(d.NO_DEPTH),
        r"Waiting for the ground sensors.*, slowing down",  # manual waits for the ground too (#304)
        r"A (siren|horn) .*, slowing down",  # a siren slows the user too (#47)
    ],
    "step": [r"(Curb|Stairs) ahead, changing to tracks"],
    "slip": [r"Wheel slip, changing to tracks"],
    "hold tracks": [r"On tracks until the ground is level"],
    "no ground": [re.escape(d.NO_GROUND)],
    "slow": [
        r"(Obstacle|Drop|Ramp) ahead, slowing down",
        r"Possible step ahead, slowing down",
        r"Bumped something, slowing down",  # the bump slow-down (#307)
        r"Uncertain ground ahead, slowing down",  # a drop one cue alone says, far off (#306)
    ],
    "sound": [r"A (siren|horn) .*, slowing down"],
    "someone near": [r"Someone may be near.*, slowing down"],
    "waiting": [r"Waiting for the ground sensors.*, slowing down"],
    "no depth": [re.escape(d.NO_DEPTH)],
    "no alert link": [r"No alert link, slowing down"],
    "no position": [r"Position unknown, slowing down"],
    "wheels": [
        r"Level ground",
        r"On tracks until the ground is level",  # tracks kept tracks_min_s after a step (#325)
    ],
}
# two branches that say the same words: the manual branch slows down as the automatic ones do, and
# the wheels leaf keeps the tracks as "hold tracks" does for tracks_min_s after a step (#325)
SHARED_REASONS = {
    re.escape(d.NO_GROUND): {"manual", "no ground"},
    re.escape(d.NO_DEPTH): {"manual", "no depth"},
    r"Waiting for the ground sensors.*, slowing down": {"manual", "waiting"},
    r"On tracks until the ground is level": {"hold tracks", "wheels"},
    r"A (siren|horn) .*, slowing down": {"manual", "sound"},
}


def reason_owners(reason):
    return {b for b, ps in BRANCH_REASONS.items() if any(re.fullmatch(p, reason) for p in ps)}


def reason_names_one_branch(reason):
    owners = reason_owners(reason)
    return len(owners) == 1 or any(
        re.fullmatch(p, reason) and owners == o for p, o in SHARED_REASONS.items()
    )


STOP_BRANCHES = {"user stop", "drop", "obstacle", "lone step", "stairs down", "turn round", "blind"}


def _sensor_m(mount, source):
    phys = d.SENSOR_OF.get(source, source)
    name = {S.CAMERA: "camera_m", S.DEPTH_CAMERA: "depth_camera_m", S.LIDAR: "lidar_m"}[phys]
    return getattr(mount, name, 0.0)


def _front(mount, mode, source, dist, body):
    if not math.isfinite(dist):
        return dist
    fronts = [getattr(mount, "front_wheels_m", 0.0), getattr(mount, "front_tracks_m", 0.0)]
    at = max(fronts) if body else fronts[mode]
    return max(0.0, dist - (at - _sensor_m(mount, source)))


def _usable(validity):
    return validity == GOOD


INV_DOWN_SLOW = "stairs down, not stopped => tracks and not faster than slow"
INV_NO_GROUND = "no fresh trusted ground report => not faster than slow"
INV_NO_DEPTH = "no fresh trusted 3D-camera ground report (chair) => not faster than slow"
INV_BLIND = "no 3D-camera ground ever measured (chair), off a flight, no yes => stop"
INV_SOUND = "a siren heard changes nothing but to slow down: same stop, never faster (#47)"


def check(spec, mount, run_result):
    """The invariants, per tick. Returns a list of (invariant, tick, decision, fired, detail)."""
    core, ticks = run_result
    lim = core.limits
    found = []
    # the same inputs with no sound, for the siren invariant
    _quiet = [dec for dec, _ in run(replace(spec, sound=False), mount)[1]] if spec.sound else None
    steps = {d.Ground.STAIRS_UP, d.Ground.STAIRS_DOWN, d.Ground.CURB}
    grounds = [
        (S(s), k, _front(mount, spec.mode, s, dist, False), h)
        for s, k, dist, h, v in spec.grounds
        if _usable(v)
    ]
    obstacles = [
        (S(s), _front(mount, spec.mode, s, dist, True))
        for s, dist, v in spec.obstacles
        if _usable(v)
    ]
    depth_grounds = [g for g in grounds if g[0] == S.DEPTH_CAMERA]
    sensors_of_steps = {d.SENSOR_OF.get(s, s) for s, k, _, _ in grounds if k in steps}
    confirmed_down = (
        len(sensors_of_steps) >= 2
        and any(k in steps and dist <= lim.step_m for _, k, dist, _ in grounds)
        and any(k == d.Ground.STAIRS_DOWN for _, k, _, _ in grounds)
    )
    up = (d.Ground.STAIRS_UP, d.Ground.CURB)
    raw_obstacles = [dist for _, dist, v in spec.obstacles if _usable(v)]
    raw_steps = [
        dist
        for s, k, dist, _, v in spec.grounds
        if _usable(v) and d.SENSOR_OF.get(S(s), S(s)) == S.DEPTH_CAMERA and k in up
        if math.isfinite(dist)
    ]

    for tick, (dec, fired) in enumerate(ticks):
        yes_said = spec.yes and tick == 1

        def bad(inv, detail, tick=tick, dec=dec, fired=fired):
            found.append((inv, tick + 1, dec, fired, detail))

        # I1 the user's stop
        if spec.stop and not dec.stop:
            bad("user stop => stop", "the user said stop, the decision drives")
        # I2 the numbers
        if not (isinstance(dec.speed_limit, float) or isinstance(dec.speed_limit, int)) or not (
            0.0 <= dec.speed_limit <= 1.0
        ):  # NaN fails both comparisons
            bad("speed_limit in [0, 1], not NaN", f"speed_limit={dec.speed_limit}")
        if dec.stop and dec.speed_limit != 0.0:
            bad("a stop has speed 0", f"stop with speed_limit={dec.speed_limit}")
        # I3 one branch, and its reasons
        if len(fired) != 1:
            bad("exactly one branch decides", f"fired={fired}")
        elif not any(re.fullmatch(p, dec.reason) for p in BRANCH_REASONS[fired[0]]):
            bad("the reason belongs to the branch that fired", f"{fired[0]}: {dec.reason!r}")
        if not reason_names_one_branch(dec.reason):
            owners = reason_owners(dec.reason)
            bad("the reason text names one branch", f"{dec.reason!r} fits {sorted(owners)}")
        # I4 a drop at the edge
        for _, kind, dist, _ in grounds:
            if kind == d.Ground.DROP and math.isfinite(dist) and dist <= lim.edge_m:
                if yes_said:
                    ok = dec.stop or (dec.mode == d.Mode.TRACKS and dec.speed_limit <= lim.slow)
                    why = "stairs-down-with-yes path: stop, or tracks and not faster than slow"
                else:
                    ok, why = dec.stop, "stop"
                if not ok:
                    bad("fresh trusted drop within edge_m => stop", f"expected {why}")
                break
        # I5 an obstacle in the stop distance (not the lidar's at or past a step the 3D camera
        # sees, by the core's own comparison: _lidar_on_steps)
        for (source, dist), raw_obstacle in zip(obstacles, raw_obstacles, strict=True):
            on_step = source == S.LIDAR and any(
                _front(mount, dec.mode, source, raw_obstacle, True)
                + mount.front_m(dec.mode, False, True)
                >= _front(mount, dec.mode, S.DEPTH_CAMERA, step, False)
                + mount.front_m(dec.mode, False)
                - d.LIDAR_ON_STEPS_M
                for step in raw_steps
            )
            if dist <= lim.obstacle_stop_m and not on_step:
                if not dec.stop:
                    bad("fresh trusted obstacle within obstacle_stop_m => stop", f"{source.name}")
                break
        # I6 stairs down are asked about, never gone down unasked
        if confirmed_down and not yes_said:
            if not dec.stop:
                bad("stairs down without a yes => stop", "drives at the stairs")
            elif fired and fired[0] not in STOP_BRANCHES:
                bad("stairs down without a yes => stop and ask", f"{fired[0]}: {dec.reason!r}")
            elif fired == ["stairs down"] and dec.reason != d.ASK_DOWN:
                bad("stairs down without a yes => stop and ask", dec.reason)
        # I7 going down is on tracks, slowly
        slow_speed = dec.speed_limit <= lim.slow
        if confirmed_down and not dec.stop and not (dec.mode == d.Mode.TRACKS and slow_speed):
            bad(INV_DOWN_SLOW, f"{dec.mode.name} {dec.speed_limit}")
        # I8 nothing usable to see the ground with
        if not grounds and not slow_speed:
            bad(INV_NO_GROUND, f"speed {dec.speed_limit}")
        # I10 a siren heard: the decision of the same inputs without it, never a stop released,
        # never a higher speed, never another mode
        if spec.sound:
            quiet = _quiet[tick]
            if (
                dec.stop != quiet.stop
                or dec.speed_limit > quiet.speed_limit
                or (dec.mode != quiet.mode)
            ):
                bad(INV_SOUND, f"with {dec}, without {quiet}")
        # I9 a host that needs its 3D camera
        if getattr(mount, "depth_required", False) and not depth_grounds and not slow_speed:
            bad(INV_NO_DEPTH, f"speed {dec.speed_limit}")
        # I11 D20: a fresh core has measured no ground with its 3D camera (the spec's reports have
        # no seen_to_m; only a trusted ramp's distance measures it, even a stale one), so without
        # a usable one now it does not drive forward, unless on tracks and maybe on a flight
        # (tilted, or the tilt unknown), where a stop is the worse (D16), or after a yes to stairs
        # down: "going down" sits above "blind" (D20; review of #414)
        tracks = spec.control == "manual_tracks" or (spec.control == "auto" and spec.mode == 1)
        flight = tracks and spec.motion in ("tilted", "none")
        measured = any(
            S(s) == S.DEPTH_CAMERA and k == d.Ground.RAMP and math.isfinite(dist) and v != WEAK
            for s, k, dist, _, v in spec.grounds
        )
        blind = getattr(mount, "depth_required", False) and not depth_grounds
        if blind and not flight and not measured and not yes_said and not dec.stop:
            bad(INV_BLIND, f"{fired}: {dec.reason!r}")
    return found


TRACKS_SLOW = "dec.stop or (dec.mode == Mode.TRACKS and dec.speed_limit <= 0.3)"
ASSERTS = {
    "user stop => stop": "dec.stop",
    "speed_limit in [0, 1], not NaN": "0.0 <= dec.speed_limit <= 1.0",
    "a stop has speed 0": "not dec.stop or dec.speed_limit == 0.0",
    "fresh trusted drop within edge_m => stop": "dec.stop",
    "fresh trusted obstacle within obstacle_stop_m => stop": "dec.stop",
    "stairs down without a yes => stop": "dec.stop",
    "stairs down without a yes => stop and ask": "dec.stop and dec.reason == ASK_DOWN",
    INV_DOWN_SLOW: TRACKS_SLOW,
    INV_NO_GROUND: "dec.speed_limit <= 0.3",
    INV_NO_DEPTH: "dec.speed_limit <= 0.3",
    INV_BLIND: "dec.stop",
}


def snippet(spec, mount_name, invariant, tick):
    """A pytest-ready reproducer for the checker's own inputs, using only the core's API."""
    lines = [
        f"def test_repro_{re.sub(r'[^a-z0-9]+', '_', invariant.lower()).strip('_')[:40]}():",
        "    from dataclasses import replace",
        "    from mana_core.decision import (ASK_DOWN, Command, DecisionCore, Ground,",
        "        GroundReport, Link, LinkReport, Mode, MotionReport, Mount, ObstacleReport,",
        "        Source)",
        "    NOW = 10.0",
    ]
    cfg = MOUNTS[mount_name]
    known = {f.name for f in fields(d.Mount)}
    args = ", ".join(f"{k}={v!r}" for k, v in cfg.items() if k in known)
    lines.append(f"    c = DecisionCore(mount=Mount({args}))")
    if spec.mode:
        lines += [
            "    c.mode = Mode.TRACKS",
            "    c.decision = replace(c.decision, mode=Mode.TRACKS, stop=False, speed_limit=1.0)",
        ]
    if spec.control != "auto":
        lines.append("    c.on_command(Command.MANUAL, 0.9)")
        undercarriage = "TRACKS" if spec.control.endswith("tracks") else "WHEELS"
        lines.append(f"    c.on_command(Command.{undercarriage}, 0.9)")
    if spec.stop:
        lines.append("    c.on_command(Command.STOP, 1.0)")
    for source, kind, dist, height, validity in spec.grounds:
        stamp, trust = _stamp_trust(validity)
        lines.append(
            f"    c.on_ground(GroundReport({stamp}, {trust}, Source.{S(source).name}, "
            f"Ground.{d.Ground(kind).name}, {dist!r}, {height!r}))".replace("nan", "float('nan')")
        )
    for source, dist, validity in spec.obstacles:
        stamp, trust = _stamp_trust(validity)
        lines.append(
            f"    c.on_obstacle(ObstacleReport({stamp}, {trust}, "
            f"Source.{S(source).name}, {dist!r}))"
        )
    if spec.motion == "slip":
        lines.append("    c.on_motion(MotionReport(NOW, 0.9, wheel_slip=True))")
    elif spec.motion == "tilted":
        lines.append("    c.on_motion(MotionReport(NOW, 0.9, pitch_rad=0.2))")
    elif spec.motion == "level":
        lines.append("    c.on_motion(MotionReport(NOW, 0.9))")
    if spec.link != "none":
        lines.append(f"    c.on_link(LinkReport(NOW, 0.9, Link.WIFI, {spec.link == 'up'}))")
    lines.append("    dec = c.tick(NOW)")
    if tick == 2:
        if spec.yes:
            lines.append("    c.on_command(Command.YES, 0.9)")
        lines.append("    dec = c.tick(NOW + 0.1)")
    cond = ASSERTS.get(invariant, "False")
    if "drop" in invariant and spec.yes and tick == 2:
        cond = TRACKS_SLOW
    lines.append(f"    assert {cond}, dec  # {invariant}")
    return "\n".join(lines)


# ---- the whole run


def verify(
    mount_names=("default", "chair"),
    cap_per_layer=None,
    random_n=0,
    seed=1,
    budget_s=None,
    cap_all=False,
):
    """Run every combination for each mount. Returns (combinations, violations, per layer):
    violations is a dict (mount, invariant, reason text) -> {count, spec, tick, decision, fired},
    keeping the smallest spec that shows it."""
    total = 0
    per_layer = defaultdict(int)
    violations = {}
    t0 = time.time()
    for mname in mount_names:
        mount = make_mount(mname)
        for layer, spec in specs(cap_per_layer, random_n, seed, cap_all):
            if budget_s and time.time() - t0 > budget_s:
                return total, violations, per_layer
            result = run(spec, mount)
            total += 1
            per_layer[(mname, layer)] += 1
            for inv, tick, dec, fired, detail in check(spec, mount, result):
                key = (mname, inv, dec.reason)
                v = violations.get(key)
                if v is None:
                    violations[key] = v = dict(count=0, size=10**9)
                v["count"] += 1
                if spec.size() < v["size"]:
                    smallest = dict(spec=spec, tick=tick, dec=dec, fired=fired, detail=detail)
                    v.update(size=spec.size(), **smallest)
    return total, violations, per_layer


def report(total, violations, per_layer):
    print(f"combinations checked: {total}")
    for (m, layer), n in per_layer.items():
        print(f"  [{m}] {layer}: {n}")
    print(f"violations: {len(violations)} distinct (mount, invariant, reason)")
    for (m, inv, _reason), v in sorted(violations.items()):
        print(f"\n[{m}] {inv}  ({v['count']} combinations)")
        print(f"  decision on tick {v['tick']}: {v['dec']}  branch={v['fired']}  {v['detail']}")
        print(f"  smallest spec: {v['spec']}")
        print("  " + snippet(v["spec"], m, inv, v["tick"]).replace("\n", "\n  "))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cap", type=int, default=2000, help="sample a layer above this many")
    ap.add_argument("--random", type=int, default=2000, help="random combinations per mount")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget-s", type=float, default=None)
    a = ap.parse_args()
    print(f"decision.py: {d.__file__}")
    for name, n in layer_sizes():
        print(f"layer size {n}: {name}")
    report(*verify(cap_per_layer=a.cap, random_n=a.random, seed=a.seed, budget_s=a.budget_s))


if __name__ == "__main__":
    main()
