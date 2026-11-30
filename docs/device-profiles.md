# Device profiles

MANA decides for any assistive device. A profile says what one device can pass and how it moves, so a 15 cm curb can be go for a cane user and stop for a powered wheelchair (Li et al., CHI 2025: missing curb ramps were passable for 20 to 24% of wheelchair users). The ratings in that paper are of images, so they justify having a profile, not its numbers.

Code: `src/mana_core/mana_core/profiles.py`. Files: `src/mana_core/config/profiles/*.yaml` (the same values; a test checks they match). The door column is width plus `door_clearance_m` (0.10 m for hands and steering, 0.04 m on the stair chair): what the device needs, not what a building must give. Every number has a source in its `sources` map: `sim` (the simulated chair's own files), `standard`, `literature`, or `estimate` (a cautious round number, to replace when measured).

| Profile | Curb up / down (m) | Slope (deg) | Gap (m) | Door needs (m) | Speed (m/s) | Decel (m/s2) | Reaction (s) | Stairs |
|---|---|---|---|---|---|---|---|---|
| `stair_chair` (tracks) | 0.17 / 0.17 | 20 | 0.30 | 0.80 | 1.2 | 3.0 | 0.5 | climbs, asks down |
| `manual_wheelchair` | 0.04 / 0.04 | 4.8 | 0.013 | 0.75 | 1.0 | 1.0 | 1.0 | no |
| `powered_wheelchair` | 0.05 / 0.05 | 4.8 | 0.013 | 0.80 | 1.5 | 1.5 | 0.5 | no |
| `rollator` (on foot) | 0.04 / 0.04 | 4.8 | 0.013 | 0.75 | 0.8 | 0.8 | 1.3 | asks down |
| `cane_user` (on foot) | 0.18 / 0.18 | 7.1 | 0.15 | 0.70 | 0.9 | 0.8 | 1.3 | asks down |

## Sources

- `stair_chair`: `src/mana_sim/models/mana_chair/model.sdf` (width 0.76 m over the wheels; wheels cannot climb 17 cm, tracks can; track ends slope up 0.3491 rad = 20 degrees; drive plugin speed 1.5, acceleration 3) and `src/mana_sim/config/core.yaml` (`top_mps` 1.2, `decel_mps2` 3.0, `reaction_s` 0.5). The gap limit is an estimate, not measured in Gazebo; the curb-down limit is taken as the curb-up one.
- Reference values from building rules, used as conservative stand-ins where a profile has no capability figure (marked "building-code value" in `sources`; they say what a building must provide, not what the device can do): slope 1:12 (4.76 degrees), gap under 1/2 in (13 mm), stair riser at most 7 in (180 mm), nothing steeper than 1:8. The door clear opening of 32 in (815 mm) is also a building rule and is not a device limit: a 0.70 m powered chair passes a 0.80 m door. [2010 ADA Standards](https://www.ada.gov/law-and-regs/design-standards/2010-stds/), sections 405.2, 302.3, 404.2.3, 504.2. Device capability figures (not code): the stair chair's curb, slope, speed and braking (simulation files), and the wheelchair curbs (literature).
- Powered wheelchair width 700 mm: [UK DfT annex 2](https://assets.publishing.service.gov.uk/media/5e4d412986650c10e4580eb5/accessible-public-realm-annex-2-review-of-the-dimensions-of-wheeled-mobility-aids.pdf), citing ISO/TR 13570-2. Curb 50 mm: [step-climbing power wheelchairs review](https://www.researchgate.net/publication/316030352_Step-Climbing_Power_Wheelchairs_A_Literature_Review) (another paper, [PMC5672878](https://pmc.ncbi.nlm.nih.gov/articles/PMC5672878/), says up to 76 mm; the lower is taken). A chair's own rating is per model (ISO 7176-10 tests obstacles from 10 mm up to 200 mm), so these are planning limits.
- Manual wheelchair curb 0.04 m: [PLOS ONE 2022 review](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0269657), curbs of 4 to 12 cm negotiated with momentum by trained users; the lowest is taken. Speed, braking and reaction are estimates.
- Rollator speed 0.8 m/s: [0.79 m/s uphill with a rollator](https://eurapa.biomedcentral.com/articles/10.1186/s11556-019-0222-5). Curb and width are estimates.
- Door clearance 0.10 m: ISO 7193 allows at least 50 mm a side for hands and elbows (cited by the UK DfT annex above); an estimate for the other profiles.
- Cane user: speed 0.9 m/s and reaction 1.3 s from the walker comment in `decision.py` (`Mount.walker_reach_m`); braking from gait termination about 1.1 s (PMC9953996).

Not used: ISO 7176 stability angles and brake distances (not found in the sources read), and the ADA 405.6 rise per run (not confirmed).

## Which fields reach the core today

Mapped: `top_speed_mps` to `Mount.top_mps`, `braking_decel_mps2` to `Mount.decel_mps2`, `reaction_s` to `Mount.reaction_s` (`mount_for`). `Limits` has no curb, slope, gap or door field, so `limits_for` returns its input unchanged until one exists.

No core field yet: `max_curb_up_m`, `max_curb_down_m`, `max_slope_deg`, `max_gap_m`, `door_clearance_m`, `width_m` (perception has its own `device_width_m`), `can_climb_stairs`, `needs_ask_stairs_down`, `on_foot` (the phone sets `unknown_drop_stops` and `walker_reach_m` itself).

## `passable(profile, kind, size, tracks=True)`

`kind` is `curb_up`, `curb_down`, `slope` (degrees), `gap` or `door` (clear width; passes when it is at least `width_m + door_clearance_m`). It returns `(ok, reason)`. A curb over the limit says "find a ramp". A person on foot gets `ok` with a `warning:` reason for any curb over 13 mm.

## Hooks (not in this change)

1. `core_node.py`: a `profile` parameter (name or path); after building `Mount`, `mount = mount_for(load_profile(...), mount)`.
2. `decision.py`: when a curb or slope report arrives, `ok, why = passable(profile, "curb_up", height_m)`; if not ok, say `why` and stop or slow instead of requesting tracks.
3. `demo/middleware.py` `set_on_foot`: choose `cane_user` or `rollator` and apply `mount_for` the same way.
