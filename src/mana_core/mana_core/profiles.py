"""Per-device profiles: what one assistive device can pass (curb, slope, gap, door) and how it
moves (speed, braking, reaction). MANA decides for any device; these are examples of hosts.

A curb is go for a cane user and stop for a powered wheelchair (Li et al., CHI 2025, arXiv
2502.19888), so the limits belong to the device, not to the core. Pure Python: no ROS, no
numpy. The core reads a profile through `mount_for` and `limits_for`; `passable` answers the one
question the core cannot answer today: can this device go over this hazard, or must it find a ramp.

Each value has a source in `Profile.sources`, starting with its basis: `sim` (the simulated
chair's own model), `standard` (published guidance), `literature` (a paper), or `estimate` (a
cautious round number with no source; replace it when a measurement exists).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .decision import Limits, Mount

KINDS = ("stair_chair", "manual_wheelchair", "powered_wheelchair", "rollator", "cane")

# (low, high) allowed for each number, in the unit its name ends with.
RANGES = {
    "width_m": (0.3, 1.2),
    "max_curb_up_m": (0.0, 0.5),
    "max_curb_down_m": (0.0, 0.5),
    "max_slope_deg": (0.0, 45.0),
    "max_gap_m": (0.0, 1.0),
    "door_clearance_m": (0.0, 0.5),
    "top_speed_mps": (0.1, 3.0),
    "braking_decel_mps2": (0.1, 10.0),
    "reaction_s": (0.0, 5.0),
}


@dataclass(frozen=True)
class Profile:
    name: str
    kind: str  # one of KINDS
    on_foot: bool  # a person walking (advice, not a drive command) or a wheeled device
    width_m: float  # widest point
    max_curb_up_m: float
    max_curb_down_m: float
    max_slope_deg: float
    max_gap_m: float
    door_clearance_m: float  # total room beyond width_m for hands, steering and sway
    top_speed_mps: float
    braking_decel_mps2: float
    reaction_s: float  # from a sensor frame to braking (or to the person stopping)
    can_climb_stairs: bool  # on tracks
    needs_ask_stairs_down: bool  # the user is asked before stairs down
    notes: str = ""
    sources: dict = field(default_factory=dict)  # field name -> "basis: where it comes from"

    def __post_init__(self):
        validate(self)


def validate(p: Profile) -> None:
    """Raise ValueError naming the field that is wrong."""
    if not p.name or not isinstance(p.name, str):
        raise ValueError("name: needed")
    if p.kind not in KINDS:
        raise ValueError(f"kind: {p.kind!r} is not one of {KINDS}")
    for key in ("on_foot", "can_climb_stairs", "needs_ask_stairs_down"):
        if not isinstance(getattr(p, key), bool):
            raise ValueError(f"{key}: must be true or false")
    for key, (lo, hi) in RANGES.items():
        v = getattr(p, key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{key}: must be a number")
        if not lo <= v <= hi:
            raise ValueError(f"{key}: {v} is outside {lo} to {hi} (unit in the name)")
    for key in p.sources:
        if key not in {f.name for f in fields(Profile)}:
            raise ValueError(f"sources: {key!r} is not a profile field")
    if p.can_climb_stairs and p.on_foot:
        raise ValueError("can_climb_stairs: a person on foot has no tracks")


_SRC_CHAIR = "sim: src/mana_sim/models/mana_chair/model.sdf"
_ADA = "standard: 2010 ADA Standards"
_CODE = "; a building-code value, a conservative stand-in, not the device's capability"

STAIR_CHAIR = Profile(
    name="stair_chair",
    kind="stair_chair",
    on_foot=False,
    width_m=0.76,
    max_curb_up_m=0.17,
    max_curb_down_m=0.17,
    max_slope_deg=20.0,
    max_gap_m=0.3,
    door_clearance_m=0.04,
    top_speed_mps=1.2,
    braking_decel_mps2=3.0,
    reaction_s=0.5,
    can_climb_stairs=True,
    needs_ask_stairs_down=True,
    notes="The simulated chair, on tracks. On wheels it cannot climb a 17 cm step.",
    sources={
        "width_m": _SRC_CHAIR + " (wheels at y +-0.35 m, 0.06 m wide: 0.76 m over the wheels)",
        "max_curb_up_m": _SRC_CHAIR + " header: wheels cannot climb a 17 cm step, tracks can",
        "max_curb_down_m": "estimate: same as up",
        "max_slope_deg": _SRC_CHAIR + " (track ends slope up 0.3491 rad, 20 deg)",
        "max_gap_m": "estimate: under half the 0.7 m flat belt (model.sdf), not measured in Gazebo",
        "door_clearance_m": "estimate: 0.80 m in all, as world.launch device_width_m",
        "top_speed_mps": "sim: mana_sim core.yaml top_mps (model.sdf max_linear_velocity is 1.5)",
        "braking_decel_mps2": "sim: core.yaml decel_mps2 (drive plugin max_linear_acceleration 3)",
        "reaction_s": "sim: core.yaml reaction_s (reports 0.2 s, core tick 0.1 s, host 0.05 s)",
        "can_climb_stairs": "sim: tracks mode",
        "needs_ask_stairs_down": "sim: core asks before stairs down (docs/decisions.md)",
    },
)

MANUAL_WHEELCHAIR = Profile(
    name="manual_wheelchair",
    kind="manual_wheelchair",
    on_foot=False,
    width_m=0.65,
    max_curb_up_m=0.04,
    max_curb_down_m=0.04,
    max_slope_deg=4.8,
    max_gap_m=0.013,
    door_clearance_m=0.10,
    top_speed_mps=1.0,
    braking_decel_mps2=1.0,
    reaction_s=1.0,
    can_climb_stairs=False,
    needs_ask_stairs_down=False,
    notes="Pushed by the user. Curb limit is the lowest height studied, kept cautious.",
    sources={
        "width_m": "standard: about 0.65 m (mana_perception structure.py comment)",
        "max_curb_up_m": "literature: PLOS ONE 2022 review (10.1371/journal.pone.0269657) found "
        "curbs of 4 to 12 cm negotiated with momentum by trained users; lowest taken",
        "max_curb_down_m": "estimate: same as up",
        "max_slope_deg": _ADA + " 405.2: running slope 1:12 (4.76 degrees)" + _CODE,
        "max_gap_m": _ADA + " 302.3: openings under 1/2 in (13 mm)" + _CODE,
        "door_clearance_m": "estimate: ISO 7193 asks 50 mm a side (UK DfT annex 2)",
        "top_speed_mps": "estimate",
        "braking_decel_mps2": "estimate",
        "reaction_s": "estimate: a person, not a drive plugin",
    },
)

POWERED_WHEELCHAIR = Profile(
    name="powered_wheelchair",
    kind="powered_wheelchair",
    on_foot=False,
    width_m=0.70,
    max_curb_up_m=0.05,
    max_curb_down_m=0.05,
    max_slope_deg=4.8,
    max_gap_m=0.013,
    door_clearance_m=0.10,
    top_speed_mps=1.5,
    braking_decel_mps2=1.5,
    reaction_s=0.5,
    can_climb_stairs=False,
    needs_ask_stairs_down=False,
    notes="Planning limits from accessibility guidance, not the chair's own climb rating "
    "(ISO 7176-10 tests ratings up to 200 mm, per chair).",
    sources={
        "width_m": "standard: typical unoccupied 700 mm (UK DfT annex 2, citing ISO/TR 13570-2)",
        "max_curb_up_m": "literature: commercial powered chairs climb curbs up to 50 mm "
        "(step-climbing power wheelchairs review); another paper gives up to 76 mm, lower taken",
        "max_curb_down_m": "estimate: same as up",
        "max_slope_deg": _ADA + " 405.2: running slope 1:12 (4.76 degrees)" + _CODE,
        "max_gap_m": _ADA + " 302.3: openings under 1/2 in (13 mm)" + _CODE,
        "door_clearance_m": "estimate: ISO 7193 asks 50 mm a side (UK DfT annex 2)",
        "top_speed_mps": "estimate",
        "braking_decel_mps2": "estimate",
        "reaction_s": "estimate",
    },
)

ROLLATOR = Profile(
    name="rollator",
    kind="rollator",
    on_foot=True,
    width_m=0.65,
    max_curb_up_m=0.04,
    max_curb_down_m=0.04,
    max_slope_deg=4.8,
    max_gap_m=0.013,
    door_clearance_m=0.10,
    top_speed_mps=0.8,
    braking_decel_mps2=0.8,
    reaction_s=1.3,
    can_climb_stairs=False,
    needs_ask_stairs_down=True,
    notes="A person walking behind a four-wheeled walker.",
    sources={
        "width_m": "estimate",
        "max_curb_up_m": "estimate: small front wheels; no study found",
        "max_curb_down_m": "estimate: same as up",
        "max_slope_deg": _ADA + " 405.2: running slope 1:12 (4.76 degrees)" + _CODE,
        "max_gap_m": _ADA + " 302.3: openings under 1/2 in (13 mm)" + _CODE,
        "door_clearance_m": "estimate: as for wheelchairs, hands on the handles",
        "top_speed_mps": "literature: 0.79 m/s walking uphill with a rollator "
        "(Eur Rev Aging Phys Act 2019, doi 10.1186/s11556-019-0222-5), taken for level too",
        "braking_decel_mps2": "estimate: as the person on foot",
        "reaction_s": "sim: decision.py walker comment, 1.3 s to hear and react",
        "needs_ask_stairs_down": "estimate: a person walking is asked",
    },
)

CANE_USER = Profile(
    name="cane_user",
    kind="cane",
    on_foot=True,
    width_m=0.6,
    max_curb_up_m=0.18,
    max_curb_down_m=0.18,
    max_slope_deg=7.1,
    max_gap_m=0.15,
    door_clearance_m=0.10,
    top_speed_mps=0.9,
    braking_decel_mps2=0.8,
    reaction_s=1.3,
    can_climb_stairs=False,
    needs_ask_stairs_down=True,
    notes="A person on foot with a white cane (phone path). Any step is a trip warning.",
    sources={
        "width_m": "estimate: shoulders and cane sweep",
        "max_curb_up_m": _ADA + " 504.2: stair riser at most 7 in (180 mm)" + _CODE,
        "max_curb_down_m": _ADA + " 504.2: stair riser at most 7 in (180 mm)" + _CODE,
        "max_slope_deg": _ADA + " 405.2 Table: nothing steeper than 1:8 (7.1 degrees)" + _CODE,
        "max_gap_m": "estimate: a step over; the cane tip finds the far side",
        "door_clearance_m": "estimate: shoulders and cane sweep",
        "top_speed_mps": "sim: decision.py walker comment, blind cane users walk about 0.9 m/s",
        "braking_decel_mps2": "literature: gait termination about 1.1 s (PMC9953996)",
        "reaction_s": "sim: decision.py walker comment, 1.3 s to hear and react",
        "needs_ask_stairs_down": "sim: the phone asks before stairs down",
    },
)

BUILTIN = {
    p.name: p for p in (STAIR_CHAIR, MANUAL_WHEELCHAIR, POWERED_WHEELCHAIR, ROLLATOR, CANE_USER)
}

# Profile fields and the core field each lands on. Anything not here has no core field yet.
MOUNT_MAP = {
    "top_speed_mps": "top_mps",
    "braking_decel_mps2": "decel_mps2",
    "reaction_s": "reaction_s",
}
# Limits has no curb, slope, gap or door field, so nothing maps onto it yet.
LIMITS_MAP: dict = {}
UNMAPPED = (
    "max_curb_up_m",
    "max_curb_down_m",
    "max_slope_deg",
    "max_gap_m",
    "door_clearance_m",
    "width_m",  # perception's device_width_m, not the core's
    "can_climb_stairs",
    "needs_ask_stairs_down",
    "on_foot",  # the phone sets Mount.unknown_drop_stops and walker_reach_m itself
)


def limits_for(profile: Profile, base: Limits) -> Limits:
    """Base limits with the profile's mapped fields applied (none yet: see UNMAPPED)."""
    return replace(base, **{core: getattr(profile, name) for name, core in LIMITS_MAP.items()})


def mount_for(profile: Profile, base: Mount) -> Mount:
    """Base mount with speed, braking and reaction from the profile. Geometry (where the front
    and the sensors are) stays the host's own."""
    return replace(base, **{core: getattr(profile, name) for name, core in MOUNT_MAP.items()})


def passable(profile: Profile, kind: str, size: float, tracks: bool = True) -> tuple:
    """Can this device go over the hazard? kind is curb_up or curb_down (height, m), slope
    (degrees), gap (width, m) or door (clear width, m; needs width_m plus door_clearance_m).
    Returns (ok, reason). A person on foot
    gets ok with a warning for any curb: it is a trip, not a stop. tracks: the device is on
    tracks (matters for the stair chair only; on wheels it climbs nothing a wheelchair cannot)."""
    if kind not in ("curb_up", "curb_down", "slope", "gap", "door"):
        raise ValueError(f"kind: {kind!r} is not curb_up, curb_down, slope, gap or door")
    if not math.isfinite(size) or size < 0:
        raise ValueError("size: must be a finite number, 0 or more")
    limit = {
        "curb_up": profile.max_curb_up_m,
        "curb_down": profile.max_curb_down_m,
        "slope": profile.max_slope_deg,
        "gap": profile.max_gap_m,
        "door": profile.width_m + profile.door_clearance_m,
    }[kind]
    unit = "degrees" if kind == "slope" else "m"
    if kind == "door":
        if size >= limit - 1e-9:
            return (
                True,
                f"door {size:g} m fits {profile.name} (needs width plus clearance, {limit:g} m)",
            )
        return False, f"door {size:g} m is narrower than the {limit:g} m {profile.name} needs"
    if kind.startswith("curb") and profile.kind == "stair_chair" and not tracks:
        return False, f"{kind} {size:g} m: on wheels, change to tracks first"
    if size <= limit:
        if profile.on_foot and kind.startswith("curb") and size > 0.013:
            return True, f"warning: {kind} {size:g} m ahead, a step to take with care"
        return True, f"{kind} {size:g} {unit} is within {profile.name}'s {limit:g} {unit}"
    way = "find a ramp" if kind.startswith("curb") else "find another way"
    return False, (
        f"{kind} {size:g} {unit} is above the {limit:g} {unit} {profile.name} can pass: {way}"
    )


def profile_to_dict(p: Profile) -> dict:
    return asdict(p)


def profile_from_dict(d: dict) -> Profile:
    """Build and validate. Unknown or missing keys are errors, so a typo cannot pass silently."""
    if not isinstance(d, dict):
        raise ValueError("profile: must be a mapping")
    names = {f.name for f in fields(Profile)}
    required = {f.name for f in fields(Profile) if f.name not in ("notes", "sources")}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    missing = required - set(d)
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")
    return Profile(**d)


def load_profile(path) -> Profile:
    import yaml  # PyYAML ships with ROS 2 (python3-yaml)

    with open(path, encoding="utf-8") as f:
        return profile_from_dict(yaml.safe_load(f))


def dump_profile(p: Profile, path) -> None:
    import yaml

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(profile_to_dict(p), f, sort_keys=False, allow_unicode=True, width=100)


def load_dir(directory) -> dict:
    """Every *.yaml in the directory, by profile name."""
    out = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        p = load_profile(path)
        out[p.name] = p
    return out
