"""Per-device profiles: built-ins validate, YAML round trips, mapping, and passable cases."""

from dataclasses import fields, replace
from pathlib import Path

import pytest
from mana_core.decision import Limits, Mount
from mana_core.profiles import (
    BUILTIN,
    LIMITS_MAP,
    MOUNT_MAP,
    UNMAPPED,
    Profile,
    dump_profile,
    limits_for,
    load_dir,
    load_profile,
    mount_for,
    passable,
    profile_from_dict,
    profile_to_dict,
    validate,
)

CONFIG = Path(__file__).resolve().parents[1] / "src" / "mana_core" / "config" / "profiles"
CHAIR, MANUAL, POWERED, ROLLATOR, CANE = (
    BUILTIN[n]
    for n in ("stair_chair", "manual_wheelchair", "powered_wheelchair", "rollator", "cane_user")
)


@pytest.mark.parametrize("name", sorted(BUILTIN))
def test_builtin_validates_and_has_a_source_per_number(name):
    p = BUILTIN[name]
    validate(p)
    for f in ("max_curb_up_m", "max_slope_deg", "max_gap_m", "door_clearance_m", "top_speed_mps"):
        assert p.sources.get(f), f"{name}.{f} has no source"


def test_shipped_yaml_equals_builtins():
    assert load_dir(CONFIG) == BUILTIN


@pytest.mark.parametrize("name", sorted(BUILTIN))
def test_yaml_round_trip(name, tmp_path):
    f = tmp_path / "p.yaml"
    dump_profile(BUILTIN[name], f)
    assert load_profile(f) == BUILTIN[name]
    assert profile_from_dict(profile_to_dict(BUILTIN[name])) == BUILTIN[name]


def test_validation_rejects_bad_values():
    d = profile_to_dict(CHAIR)
    for key, bad in [
        ("max_slope_deg", 80.0),  # degrees, not percent
        ("max_curb_up_m", 17.0),  # metres, not cm
        ("max_gap_m", float("nan")),
        ("top_speed_mps", "fast"),
        ("kind", "hoverboard"),
        ("on_foot", "yes"),
    ]:
        with pytest.raises(ValueError, match=key):
            profile_from_dict({**d, key: bad})
    with pytest.raises(ValueError, match="unknown"):
        profile_from_dict({**d, "max_curb_m": 0.1})
    with pytest.raises(ValueError, match="missing"):
        profile_from_dict({k: v for k, v in d.items() if k != "max_gap_m"})
    with pytest.raises(ValueError, match="tracks"):
        replace(CANE, can_climb_stairs=True)


def test_limits_for_changes_only_mapped_fields():
    base = Limits(edge_m=0.7)
    assert limits_for(CANE, base) == base  # no Limits field is mapped yet
    assert LIMITS_MAP == {}
    names = {f.name for f in fields(Limits)}
    assert set(LIMITS_MAP.values()) <= names


def test_mount_for_changes_only_mapped_fields():
    base = Mount(front_tracks_m=1.1, camera_m=0.35, ground_sensors=2)
    m = mount_for(MANUAL, base)
    assert (m.top_mps, m.decel_mps2, m.reaction_s) == (1.0, 1.0, 1.0)
    changed = {f.name for f in fields(Mount) if getattr(m, f.name) != getattr(base, f.name)}
    assert changed == set(MOUNT_MAP.values())
    assert (m.front_tracks_m, m.camera_m, m.ground_sensors) == (1.1, 0.35, 2)


def test_every_profile_field_is_mapped_or_listed_unmapped():
    plain = {"name", "kind", "notes", "sources"}
    mapped = set(MOUNT_MAP) | set(LIMITS_MAP)
    assert {f.name for f in fields(Profile)} - plain == mapped | set(UNMAPPED)


def test_chair_matches_the_core_config():
    m = mount_for(CHAIR, Mount())
    assert (m.top_mps, m.reaction_s, m.decel_mps2) == (1.2, 0.5, 3.0)


def test_curb_015():
    assert passable(CHAIR, "curb_up", 0.15)[0]
    ok, why = passable(POWERED, "curb_up", 0.15)
    assert not ok and "find a ramp" in why
    assert not passable(MANUAL, "curb_up", 0.15)[0]
    ok, why = passable(CANE, "curb_up", 0.15)
    assert ok and why.startswith("warning")
    assert not passable(CHAIR, "curb_up", 0.15, tracks=False)[0]


def test_slope_15_degrees():
    assert passable(CHAIR, "slope", 15.0)[0]
    assert not passable(MANUAL, "slope", 15.0)[0]
    assert passable(MANUAL, "slope", 4.7)[0]  # 1:12 is 4.76 degrees
    assert not passable(MANUAL, "slope", 4.9)[0]


def test_door_is_width_plus_clearance_not_the_building_rule():
    assert CHAIR.width_m == 0.76  # over the wheels, model.sdf
    assert passable(CHAIR, "door", 0.8)[0]
    assert not passable(CHAIR, "door", 0.75)[0]
    assert passable(POWERED, "door", 0.8)[0]  # 0.70 m wide: the ADA 815 mm is a building rule
    assert not passable(POWERED, "door", 0.75)[0]
    assert passable(CANE, "door", 0.7)[0]


def test_gap_and_bad_input():
    assert passable(CHAIR, "gap", 0.1)[0]
    assert not passable(POWERED, "gap", 0.1)[0]
    with pytest.raises(ValueError):
        passable(CHAIR, "stairs", 1.0)
    with pytest.raises(ValueError):
        passable(CHAIR, "gap", float("nan"))
