# Evaluation pack

One command, `tools/eval_pack.py`, runs the same scenarios across the stages MANA is tested in and prints what each stage found, with safety kept apart from comfort and a confidence bound on every rate. It is a way of reading results already produced, not a new test: it plays the scripted scenarios and reads the Gazebo and walk output that other tools wrote.

```
python3 tools/eval_pack.py [--runs 200] [--seed 1] [--json pack.json] [folder ...]
```

## Current status

No stage here has run on hardware. The scripted world and Gazebo are simulations, and the phone walks (when there are any) test the camera path on a phone in a hand, not on an assistive device. The numbers below the tool prints are therefore about the decision layer in simulation and on recorded walks. They say nothing yet about people using it. The user study in the last section has not been planned with a supervisor, approved or run.

## The stages

| Stage | What plays | Read by the pack from | What it measures |
|---|---|---|---|
| scripted | the 20 scenarios in `scenarios.py`, exact; and `--runs` noisy runs of each (`repeat.py`: lost reports, noisy distances and trust, false one-sensor reports, faults and spoken commands moved) | played by the tool (`mana_core.evaluate.run`, `mana_core.repeat`) | whether the core meets its pass marks, and how often when its inputs are not perfect |
| Gazebo | 11 of the scenarios on the chair, and the campus route legs (`route_check`), and the assistance study (`assist_study`) | trace JSON from `mana_core.evaluate --world gazebo` (one file per scenario), route-check `summary.json`, assist-study row JSON | the same pass marks with physics and the chair's own sensors; falls, edge crossings and stops on routes |
| device (phone walks) | recorded walks replayed through the demo | the CSV that `tools/score_walks.py --out` writes (one row per hand mark), optional `walks_false.json` | whether MANA reacted to each hazard marked by hand, between the earliest fair moment and the moment the walker reached it |

Files of no known kind in a folder are left out and counted ("left out: n file(s)"). Folders named `baseline` are skipped: the pack scores MANA.

## One scenario id across the stages

The scripted scenario name is the common id. A Gazebo trace is matched by its file name. Route legs and walk hazards are matched to the nearest scripted scenario. These are not identical tests (a walk's stairs are a library's, not the scripted ones), so agreement here means "reacted alike", not "same numbers".

| Scripted scenario | Gazebo (scenario trace) | Gazebo route leg (`route_check`) | Phone walk hazard (`score_walks`) |
|---|---|---|---|
| `level`, `ramp`, `stairs`, `curb`, `stop`, `stairs_down`, `drop`, `manual_drop`, `picture`, `dark`, `imu_lost` | the trace with the same name | | |
| `stairs` | `stairs` | `stairs_up` | `stairs_up` |
| `stairs_down` | `stairs_down` | `stairs_down` | `stairs_down` |
| `curb` | `curb` | | `curb` |
| `drop` | `drop` | | `drop` |
| `ramp` | `ramp` | | `ramp` |
| `dark` (a person in the way) | `dark` | `corridor_people` | `person` |
| `low_box` | | | `obstacle` |
| `narrow_door` | | | `door` |
| the other scripted scenarios (`dark_stairs`, `dark_curb`, `entry`, `wifi_drop`, `glare`, `person_leaves`, `table_edge`) | | | |

Route legs `classroom_out`, `glass_door` and `slope` have no scripted twin; their marks are still counted in the safety and comfort tables (by the text of each mark) but not in the agreement.

Decision agreement: a run "reacted" if the chair stopped, asked for tracks or slowed below its top speed at any point. For each shared id, a stage agrees with the scripted exact run when both reacted or neither did. The pack gives agree/n with an exact interval and lists the ids where they differ.

## Safety and comfort, kept apart

A comfort number must never be traded against a safety number, so they are separate tables, and neither is averaged into the other.

**Safety** (a rate of runs; the bound quoted is the one-sided 95 percent exact upper bound):

| Metric | Counted when | n is |
|---|---|---|
| missed stop | a "Stops before ..." mark fails and the chair never stopped | runs with a "Stops before" mark |
| late stop (over 1 s) | "Stop acted on within 1 s" fails | runs with that mark |
| stop released early | a stop was made and the chair moved on (a "Stops before" mark fails after a stop), or it left a place it should wait (`Stays stopped until the user says go`, `Waits before ...`) | runs with those marks |
| fall, edge crossing or step on wheels | the world's mishaps list has one that is not a collision; in the assist study, `falls` or `edge_crossings` above zero | all runs of the stage |
| collision | a mishap "hit the ..."; in the assist study `collisions` above zero | all runs of the stage |
| missed hazard (walks) | a hand mark with no fitting reaction in its window (`caught` false) | hand marks |

**Comfort** (rate per run, per minute or per km, with a two-sided 95 percent exact interval):

| Metric | Counted when | Exposure |
|---|---|---|
| false stop | a stop starts in a run whose pass marks expect no stop | simulated minutes of those runs |
| extra stop after the first | a second or later stop in a run that expects one (a stop that was held and released again) | simulated minutes |
| needless slow-down | a "Full speed ..." mark fails | runs with such a mark |
| needless track request | "No track request on flat ground or ramps" fails | runs with that mark |
| stops (assist study) | the `stops` count of an assist-study row (the chair stood still for a second and moved again) | km of path |
| false alarm (walks) | `walks_false.json`: `{"false_alarms": k, "minutes": m}`, from `score_walks` output | minutes of walking |

A time to the end of the route, in seconds, is also printed for each scenario that both the scripted world and Gazebo reached the end of. It is a mean, not a bound.

The false-stop classifier relies on the text of the pass marks: a run counts as expecting a stop when one of its marks matches `STOP_EXPECTED` in `tools/eval_pack.py` ("Stops before", "stopping", "Waits before", "Stays stopped", "Stop acted on"). A new mark worded differently is read as expecting no stop, so its stops would be counted as false stops. That errs conservative (a stop may be counted as false that was expected), but a mark reworded or added needs `STOP_EXPECTED` checked.

A rate with no exposure (zero minutes or kilometres) has no rate and no bound: the JSON has null and the table says "no exposure".

False stops are counted in simulated minutes of scenarios built to be quiet (level ground, a ramp, a picture, a glare). That is not a rate per kilometre of real walking. A kilometre-based figure needs a route of real length; today only the assist study gives one.

## How the bounds are made

`src/mana_core/mana_core/stats.py`, in pure Python:

- `wilson(k, n)`: Wilson score interval, 95 percent.
- `clopper_pearson(k, n)`: the exact binomial interval. It never covers less than 95 percent, so it is a little wide, which is the safer side for a safety rate. The comfort table shows it as the interval, and the safety table quotes its one-sided upper end.
- `upper_bound(k, n)`: the one-sided 95 percent exact upper bound (the upper end of the two-sided 90 percent interval).
- `rule_of_three(n)`: with zero events in n runs, the rate is below 3/n with 95 percent confidence. 0 mishaps in 6,800 runs gives a bound near 4.4 in 10,000 (the exact value is 4.40). With the default 200 noisy runs of 20 scenarios and one pack, a stage's all-run safety count has n = 4,000.
- `poisson_rate(k, exposure)`: the exact (Garwood) interval for k events over an exposure in minutes or kilometres. With k = 0 the upper end of the two-sided interval is 3.69 per unit of exposure (2.996 one-sided).

The noisy runs are independent draws with the noise levels in `repeat.Noise`, which are assumptions and not measurements of our sensors. The bound is about those runs. It says what the layer does against that noise model, not how often a real sensor fails. Repeated runs of one scenario are not independent samples of the world, so "n runs" is not "n different situations".

A zero count with a small n says little: 0 of 6 missed stops is below 39 percent, which is no assurance. The bound is printed beside the count so that this is visible.

## What the user study would add

The pack covers the decision layer. It cannot say whether a person is helped or finds it tiresome. The review (`docs/navigation-literature.md`, roadmap row 16) points to the UNav efficacy study (Yang et al., 2024, Assistive Technology) as the template: 20 blind and low-vision users in a crossover, each walking the same routes with and without the aid, nine metrics (idle time, wrong turns, cane contacts, help requests and others). A MANA study would follow it:

- Crossover: every participant walks matched routes in both conditions (MANA on, MANA off or baseline), in counterbalanced order, so each person is their own control. About 20 participants, as UNav. Most studies of this kind use 4 to 20.
- A sighted-with-occluder pilot first, to find the problems before blind participants are asked.
- The same hazards as the scripted set, so a person's result lines up with the id table above.
- Per-person metrics beside the pack's: idle time, wrong turns, contacts, help requests, false alerts heard, per-hazard recall, and a usability score (`tools/sus_score.py`).
- The same safety/comfort split, and the same bounds. With 20 people a zero count still leaves a wide bound (0 of 20 is below 14 percent), and the write-up should say so.
- Needs ethics approval, a supervisor's agreement on the protocol, participants and a device or phone. None of that exists yet.

## Running it

Laptop, a quick look: `python3 tools/eval_pack.py --runs 5`. The full set (200 noisy runs per scenario) takes minutes of one core and belongs on the lab PC, as the other evaluations do. On the lab, `lab_morning/eval_pack.sh` runs it over `~/sim/out_*` and `~/route/after` and writes only numbers to `~/lab_morning/eval_pack.txt`.
