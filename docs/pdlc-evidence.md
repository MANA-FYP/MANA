# PDLC evidence, software side

What MANA's software has shown, per phase of the supervisor's plan (Phases III to VIII), as of 30 November 2026. MANA is a decision layer for assistive devices; the first host is a simulated wheel-and-track chair in ROS 2 and Gazebo.

**How to read it**
- **Merged** means the PR is on `main` (merged 30 November). **In review** means it is open. The stairs-down, street and IMU PRs were merged by the evening of 30 November; #276, #306 and #313 are still open and held.
- Evidence is quoted as measured: lab PC results from 30 November (Gazebo, GPU), or unit tests with their count. "One run" means one run. Nothing has run on robot hardware.
- Status: **Merged** or **In review**, then how far the item's own check got: **Met** (passed in the lab), **Partly met** (a lab result exists but part is open or the result is mixed), **Not yet** (no lab evidence).
- "Rerun queued" means a check failed for setup reasons, or a fix is waiting for its run. It is not a pass.
- Row-by-row status of the whole plan is in `docs/plan-traceability.md` (#278, merged). This file adds the lab results.

## Change log

| Date | Change |
|---|---|
| 30 Nov evening | Lab runs after the merges. Stairs down on the chair: main before #336 8 of 12, #336 branch 12 of 12, main with #336 12 of 12 (second sample), 24 of 24 over two samples with #336; stairs item Merged, Met in simulation, real stairs not tested. Street past the curb on main: 3 of 3, no 'Drop ahead'. IMU lost on #314 after its review fix: 3 of 3. Assistance study table from #337 (all 90 saved runs rescored). Phone: #276 and #306 replays show no measured gain, held; #313 caught 7 of 14 against 1 of 14 but 40.7 against 17.0 false alarms a minute, one run, held. Stairs RGB-D (#296): no gain beyond seed spread. Odometry 3D latch (#320): merged. |
| 30 Nov | Lab evidence and merges added; PRs merged on 30 November are marked per row. Stairs down on the chair: 12 of 12 on the full stack in the lab, then review found three cases the Gazebo world does not cover; fixes pushed on #262, #309, #310, #318, re-run queued. Street past the curb: 2 of 3 runs pass with #325 and #328. IMU lost: 3 of 3 marks on #314. Odometry check, calibration, route check and eval pack numbers updated. |

## Descent runs on the chair (Gazebo `descend_check`, 12 runs each)

| Stack | Passed | Note |
|---|---|---|
| #262 alone | 5 of 12 | yes 0/3: stuck at the top edge; drop runs hit a harness fault |
| + #309 | 10 of 12 | yes 3/3 reach the plaza, one with a 1 s stop past the top edge; one drop run fell into the pit after stale reports (fixed by #317) |
| + #318 + #317 | 11 of 12 | one drop run held safe for 200 s but asked to descend at the pit |
| Full stack without #325 | 6 of 12 | away 0/3 and drop 0/3: wheels and tracks flapped at the top of the flight |
| Full stack (lab branch `lab/descend-all`, with #325) | 12 of 12 | ask 3/3, yes 3/3, away 3/3, drop 3/3 |
| `main` 883092c, before #333 and #336 (30 Nov evening) | 8 of 12 | yes 1/3 (runs 2 and 6 stopped on the flight); drop 1/3 (runs 4 and 8 asked 'Say yes' at the pit) |
| #336 branch b43846b | 12 of 12 | ask 3/3; yes 3/3 down in 34 to 41 s; away 3/3; drop 3/3 held at the pit |
| `main` 492d6c1 with #336 merged (second sample) | 12 of 12 | yes 3/3 in 34 to 36 s; drop 3/3 held. With the branch run: 24 of 24 over two samples |

The reviewer then found cases the Gazebo world does not cover: a ledge with a landing read as stairs, a pit beside the flight after a yes, and a simulated mount clamp. Fixes were pushed on #262, #309, #310 and #318; #336 then fixed the late classifier report at the top edge and a change past where the ground ends. The stack is on `main`. **Status: Merged. Met in simulation (two samples). Real stairs not tested.**

## Phase III. URDF/Xacro, Gazebo and ROS 2

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Chair as URDF/Xacro with `ros2_control` (diff drive, PID on the track lift) | #274 (merged) | `mana_chair.urdf.xacro` from boxes and cylinders, `chair_controllers.yaml`, launch file | Lab, one run after the check was fixed: build, `xacro`, `check_urdf` and the 6 sensor links pass; 3 controllers active; 0.5 m/s for 5 s gives 2.376 m of odometry against 2.376 m of truth; lift up 0.1402 m (target 0.15), down 0.0047 m. 9 unit tests. The first run failed only because the image lacked `ros2controlcli`. All checks pass | Merged. Partly met | Replace the placeholder shapes and masses with the CAD export; tune the PID against real motor data |
| 15 degree slope and the route check in Gazebo | #283 (merged), #291 (merged) | A 15 degree slope in the campus world and `tools/route_check.py`, six legs scored mark by mark | Slope leg with #291: crosses at 44 s, 158 of 158 samples slow, steepest pitch 15.0 deg, stop held 3.0 s and slid 0.06 m, restart 5.47 m in 15 s. One run, noise-free camera. Whole route: see Phase VIII | Merged. Met | Run the slope with the camera noise models; repeat |
| Payload option and tip-over margin | #282 (merged) | `payload_kg` for the simulated chair; a tip-over margin in the decision core | Unit tests only (`test_stability.py`, `test_payload.py`; 438 tests on the branch after main was merged in). Not run in Gazebo. Geometry numbers are placeholders | Merged. Not yet | Run 100 and 150 kg riders in Gazebo; get masses and centre of mass from the mechanical team |

## Phase IV. Control

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Speed tracking with encoder feedback: PID and linear MPC under the core's limit | #281 (merged) | Trackers that follow the core's speed limit and never raise it | Gazebo, one run each: flat ramp approach, the 15 degree slope, and the slope with +100 kg. Once each limit drop's braking time and the chassis's swing over an edge are left out, no tracker goes over the limit: 0.000 m/s in every leg for none, PID and MPC. The swing is the ground-truth point about 0.3 m from the axle moving as the chassis pitches: 0.15 to 0.19 m/s for about 0.3 s at the crest. PID gives no gain; MPC tracks 0.05 to 0.1 m/s below the limit on the slope; MPC solves in about 1 ms, 0 fallbacks. Review fixes: stale odometry handled, output kept between 0 and the request, 13 tests | Merged. Partly met | The sim's drive plugin already holds the limit; a tracker needs testing on real motors (encoder lag, load) before it earns a place |
| MPC design | #273 (merged) | `docs/mpc-design.md` (model, cost, constraints, solver, test plan, 19 references) and a numpy speed-tracking sketch | Unit tests of the sketch only (count not stated). A design for review, not the stair MPC | Merged. Not yet | Review the design; the stair MPC needs the mechanical team's masses and torque curves |
| Mobility state machine | #269 (merged) | `mana_core/mobility.py`: 10 named states and a table of allowed changes, read from the core's decision | Unit tests only (28 tests). Not run in Gazebo | Merged. Not yet | Replay the Gazebo scenarios and check no disallowed change occurs |

## Phase V. Sensors and navigation

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| 3D lidar option, level 2D slice, slam_toolbox mapping | #275 (merged) | 3D lidar in Gazebo, `pointcloud_to_laserscan` slice, mapping | Lab, first run: 3D cloud at 10.1 Hz, 14,400 points, finite; `base_link` to `base_level` tf; slam_toolbox active; `/scan` was 0 Hz (QoS mismatch with the fault relay). After the fix (127a548), one run: all checks pass, `/scan` 10 Hz, map 417 x 515, 59.7 m drive | Merged. Met | Compare the map to truth |
| Stair geometry from one depth frame | #272 (merged) | `stairs_geometry.py`: riser height, tread depth, steps, slope | Synthetic frames only, worst of 8 seeds: riser error at most 0.2 cm up, 0.1 cm down; tread error at most 0.3 cm. A flight down is measurable only within about 1.0 to 1.4 m of its first nosing | Merged. Not yet | Check on Gazebo stairs and on real depth |
| Spoken questions answered offline | #270 (merged) | `mana_core/assistant.py`: why stopped, what is ahead, which way is open, mode, battery, help | Unit tests only (34 in `test_assistant.py`, plus speech tests). Real Vosk and browser transcripts of the question words not yet checked on the phone | Merged. Not yet | Check on the phone |
| Chair's camera runs the stairs model; descent of the 12-riser flight | #262, #309, #310, #317, #318, #336 (all merged) | Stairs segmentation on the chair's camera; #309 reads the top of the flight as stairs down; #310 treats a ledge before a flight as a drop; #317 a held drop stop releases only on a fresh clear report; #318 no stop on the flight after a yes, and a pit beside it still stops | Gazebo `descend_check`, 12 runs per stack: 5, 10, 11, 6 and 12 passes (table above). The reviewer found holes the world does not cover; fixes pushed. On main with #336: 12 of 12, then 12 of 12 again (24 of 24 over two samples; main before #336 8 of 12). #317 fixed a real fall: with stale 3D-camera reports the drop stop let go and the chair drove into the 0.65 m pit (4 tests fail on main). Some earlier rows ran with two Gazebo instances at once | Merged. Met in simulation (two samples); real stairs not tested | Test on real stairs; the late-classifier exemption in `_the_flight` and false drop stops on glossy floors need a look |
| Ledge before a flight down is a drop | #311 (closed), #310 (merged) | First visible step down taller than `riser_max` reads DROP | Unit tests only (`test_ledge_not_stairs.py`; 9 ledge cases failed before on main). No Gazebo run. A ledge of whole risers inside the 0.514 m blind zone followed by one tread is not told apart from a flight top | #310 Merged; #311 Closed. Not yet | Gazebo ledge scenario. Review fixes pushed on #310 (16 ledge cases read DROP, 566 tests) |
| Chair holds tracks before a curb; no mode flap on the street | #279, #312, #325, #328 (all merged) | Hold tracks while a sensor still measures the step; slip ignored while the slides move; #325 a minimum hold on tracks; #328 no self-read curb while the slides move | Gazebo `streetflap_check`, 3 runs. Before #325 and #328: 3 of 3 flapped (mode changes 4, 6, 18). With them: 2 of 3 pass (mode changes 0, 3, 0; step stops 0; run 2 had one tracks round trip). #312 alone did not fix the flap (mode changes 8, 8, 25). After the review fixes (a 0 m self-read now stops): 3 of 3, mode changes 0, 0, 0, one step stop each let go after 0.99, 0.78, 0.98 s (#328 comment). On main with #336: 3 of 3, 0 mode changes, step stops let go after 1.1 to 1.2 s, no 'Drop ahead' decision (#336 comment). Glossy floor untested | Merged. Met in simulation (3 of 3 twice) | Test a glossy floor |
| Loss of the IMU while climbing | #284, #314 (both merged) | Pitch held 0.45 s when the IMU is lost; #314: a nose-up view of a flight top reads UNKNOWN when no pitch is known | `imu_lost` on #284, 3 runs: tracks 1.95 to 1.96 m early, stayed on tracks, no mishap, 3 of 3; the message "On tracks until the ground is level" shown in 2 of 3; run 3 made a false stairs-down stop mid-climb. #314, 3 runs on the climbing world: 3 of 3 marks (message at 14.8, 17.1, 17.2 s). Review found a level flight-top case; fix pushed (`after_climb`, 18 of 18 stop at 0.495 m). Gazebo `imu_lost` after the review fix: 3 of 3 met every mark (#328 comment) | Merged. Met in simulation | Repeat; #171 is not closed until the message shows in repeated runs |
| 15 degree slope read as a ramp | #291 (merged) | Ramp limit 0.29 (16 degrees); join tolerance; far-foot fix | Route check 4 of 6 legs with #291, 2 of 6 without. Slope leg passes (see Phase III). One run each | Merged. Met | A drop after a ramp crest is covered only partly (documented); check it |
| Lidar stops only for what is in the path | #308 (merged) | Echoes inside half width plus 0.05 m only; 0.45 to 0.70 m reads "Narrow passage, slowing down", never a stop | Cause found in the route check: a false stop at the 1 m classroom door. Route rerun with #283 + #291 + #308, one run: the classroom leg reaches the corridor in 26 s with no stop. After review the cone is 0.6 | Merged. Met | Repeat the route check a few times |
| Route video on foot: glare mask and 3-image hold | #276 (open) | Glare mask and held drops | One video, 13 marks: caught 6 of 13 before and after (cam), 7 of 13 both (tilt); false alarms per minute cam 9.61 to 8.62, tilt 33.75 to 38.72. Not an improvement. Lab replay, route video walk1, two rounds each, main against #276: cam caught 7, 7 against 7, 6 of 14; tilt false drop stops in 3 min 25, 32 against 31, 26. No measurable gain; main's own two runs differ by 7 | In review, held. Not yet | Needs a glossy-corridor recording; measure with the phone's own motion data |
| Route video: sideways door signs | #277 (merged), #319 (merged) | Reads signs turned sideways; #319 reads smaller tiles | Route video: PULL sign told 0 to 1 time, 0 wrong. TextOCR, 80 photos with the words: right 19 to 23 to 30 of 80 (#319 takes about 2.5 times as long per image), wrong 0, false 0 of 80 | Merged. Partly met | 50 of 80 signs are still not read |
| Two-cue check before a drop stop on foot | #306 (open) | Second cue before the depth alone stops a walker | Route video, 14 marks: tilt false drop stops 58 to 36, false alarms per minute 52.94 to 44.01, caught 8 to 9 of 14; cam 8.96 to 7.63, caught 7 of 14 both. The new slow-down line was said 0 times. One video. Lab replay, two rounds each, #306 against #276 (tilt): false drop stops in 3 min 39, 42 against 29, 13; stairs down caught 3, 2 of 3 against 1, 1; all hazards 4, 3 against 1, 1 of 14. More stairs down caught but more false stops; the earlier 58 to 36 is withdrawn | In review, held. Not yet | Find why the second cue adds stops on the tilted phone |
| Check depth over time; streaming depth backend | #295 (merged), #313 (open) | Drop confirmation over frames; Video Depth Anything evaluation; `--depth vda` | Tilt video: Video Depth Anything per frame caught 2 of 3 stairs down at 3.33 false per minute, the current model 1 of 3 at 4.33; temporal and agree modes 0 of 3 to 1 of 3. Cam video: 0 of 3 in each mode. #313: 7 unit tests. Live, one run each on walk1_tilt, on foot: Video Depth Anything caught 7 of 14 with 122 false alarms in 3.0 min (40.7 a minute), Depth Anything V2 1 of 14 with 51 (17.0 a minute) | #295 Merged; #313 In review, held. Partly met | Find which reasons dominate the false alarms and repeat the run; check the Video Depth Anything weights licence |
| Glass door or wall | #280 (open) | Says "glass door, pull to open" or "glass wall" | Route video: glass doors at 59 to 70 s said once, "It looks like a glass door. Pull to open." At 90 to 105 s, unmarked, "Glass wall: no way through." said 4 times. One run | In review. Partly met | Watch the video at 90 to 105 s to decide if it is a wall or a false call |
| Doors without a sign: push plates and pull handles | #285 (merged) | Training data script and a demo option, off by default | Lab, 93 test images: door P 0.54 R 0.60 mAP50 0.577; handle P 0.69 R 0.52 mAP50 0.573; pull handle, push plate and knob had 0 boxes (no data) | Merged. Not yet | Label own photos or use the Roboflow sets |
| Curb and road-end segmentation | #265 (merged) | Tools and a negative result on SANPO | 8 held-out walks, 4,118 frames: curb model catches 2 of 6 approaches with 1 false call; road-end model 1 of 12 with 10 to 18 false calls | Merged. Not yet | Keep the depth camera's curb reading as the source |
| Stairs: depth as a fourth channel, Mendeley RGB-D, auto-labels | #296 (merged) | Training options and data scripts | Lab, SANPO held-out walks, 3 seeds, stair-pixel IoU mean (sd): rgb 0.478 (0.149), rgbd 0.476 (0.106), rgb + Mendeley 0.518 (0.082), rgbd + Mendeley 0.543 (0.081). Depth minus colour, same seed: mean -0.002; with Mendeley +0.025; every difference is smaller than the seed spread. No gain shown. Auto-labels: 1500 frames, 1021 labelled; precision not yet checked by a person | Merged. Partly met (no gain from depth) | Fill the 50-frame check.csv before training on the auto-labels |
| Phone depth fine-tune on glossy floors and glass | #300 (merged) | Fine-tune and evaluation scripts | Trained on glass data only (3,911); plain AbsRel 0.301 to 0.296, no real gain. Booster not used; gain on glossy floors not measured: no drop-free glossy walk exists | Merged. Not yet | Download Booster; record a drop-free glossy walk |

## Phase VI. Safety and health, software side

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Battery, drive-fault and motor-heat rules | #271 (open) | `HealthReport` and rules in the decision core; `health_sim` for Gazebo | Unit tests only (357 tests with the decision and message tests). `health_sim` not run in Gazebo. Main merged in; 314 tests after the merge | In review. Not yet | Inject faults in Gazebo; confirm the overcurrent-on-a-flight rule with the team |
| Output monitor that can only force a stop | #292 (merged) | Separate monitor wired in `core_node` | Unit tests only (100 tests, including a 5000-case seeded property test). Not run in Gazebo | Merged. Not yet | Gazebo run |
| Speed cap from stopping distance | #293 (open) | `stopping_cap_mps` applied after the tree | Unit tests only (48 tests). Nearly inert on the chair's mount (binds only for a lidar obstacle between about 2.75 and 3.35 m) | In review. Not yet | Decide if it is kept |
| Decision tree invariants | #303 (merged), #304 (merged) | Checker over an abstract input space; fix for manual mode before the 3D camera reports | 42,818 combinations, 1 violation (chair in manual mode at full speed before the 3D camera reports), on main and the branches. #304 fixes it: 198 tests passed, 1 skipped. #303 now runs as a plain test with the known list empty (174 tests). No lab run of the fix | Merged. Partly met | Re-run the checker on `main` |

## Phase VII. Integration

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Hardware-in-the-loop, stage 1 | #287 (merged), #288 (merged) | A three-stage HIL plan with an independent e-stop; PC side bridge, link statistics and fault runner | Unit tests only (33 in #288 after review: the replay judge fails on an echo or a stale number). Nothing has run on a board | Merged. Not yet | Bench run of stage 1 |

## Phase VIII. Testing and evaluation

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Route check in Gazebo, six legs | #283 (merged), #291 (merged), #308 (merged) | Legs scored mark by mark | Without #291: 2 of 6 legs (corridor_people, stairs_up pass). With #291: 4 of 6. With #291 and #308: 5 of 6 (classroom_out now passes). stairs_down passed in that run but failed ("Drop ahead" on the flight) in the two earlier runs, so it is flaky. glass_door held 8 s but stood 1.49 to 1.55 m short against a 1.5 m bound that was a guess; the bound is now 2.0 m (stop distance plus braking allowance) | Merged. Partly met (5 of 6 legs) | Repeat the route check; read the stairs-down check on the fixed #309 |
| Route walk scoring | #266 (merged) | `score_walks.py` scores which way is open and door signs, wrong answers counted separately | 1364 tests pass on the lab. No real-walk numbers for the told marks | Merged. Not yet | Score a recorded walk |
| Calibration of margins and trust, truth probe | #297 (merged), #299 (merged), #316 (merged) | Conformal margins, calibrated trust; Gazebo truth probe; #316 matches each report to the nearest edge ahead and adds `tools/truth_replay.py` | Scripted noisy runs: 95 % margins 0.162 to 0.260 m, held-out coverage 0.942 to 0.953; ECE camera 0.213 to 0.0006, depth camera 0.090 to 0.003, lidar 0.037 to 0.010 (the noise we wrote, not real sensors). Truth drive replayed on the 30 Nov logs with #316's matching: depth camera 486 right, 34 wrong, 451 no truth of 971; lidar 1070 right, 13 wrong, 4 no truth of 1087; held-out trust bin 0.9 to 1.0: depth 0.331, lidar 0.914. 95 % margins: depth stairs down 0.397 m, ramp 0.041 m, obstacle 0.001 m; stairs up 0.000 m (most rows are reports at 0); lidar obstacle 0.000 m. Numbers on #297 and #299 before #316 are superseded | Merged. Partly met | Record a truth drive on the final heads |
| Evaluation pack with 95 % bounds | #305 (merged) | `tools/eval_pack.py`: safety and comfort tables | Lab, one run: scripted noisy runs released a stop early in 110 of 2000 (5.5 %, the case #317 fixes); Gazebo scenario runs: 0 falls and 0 collisions in 6 runs; route runs: pending (the route legs were scored with no mishap list, so their 0 is not a measurement; re-score once #332 is in); recorded walks agree with the scripted result on 10 of 20, differing on dark, stairs and stairs down | Merged. Partly met | Re-run after #317 and the review fixes |
| Second odometry check and assistance study | #298, #320, #321 (all merged) | KISS-ICP check; #320 3D-cloud version with a 20 s latch; #321 Nav2 arms | Odometry check, 2D scan: slip caught 14 s after the start, but the clean run was flagged at 141 s. #320, 3D leg, 20 s latch: wheels against KISS-ICP, no false flag on the clean run, slip latched (first flag 16 s after). The 3D-built map made the localiser worse (3.72 m mean): not used. With the 20 s latch and a 3D-built map (one run each): wheels against KISS-ICP, clean run windowed disagreement 12 s, latched 0 s; wheels read 1.25 times from 90 s, latched 148 s, first flag 16 s after the slip. The 3D-built map made the localiser worse (3.72 m mean against 1.18 m): not used. Assistance study (#335, #337, one sample of 10 or 5 runs per arm, all 90 saved runs rescored): table below | Merged. Partly met (odometry check); Partly met (study) | Study: fix the stairs_edge Nav2 goal, which is off the campus map; the scripted walker never gives way |
| Nav2 tuning sweep | #302 (merged) | 24-combination sweep script | None yet: optional lab step, not run | Merged. Not yet | Run it |

## Assistance study (30 Nov evening, #335 and #337)

Walked-in contacts are the scripted walker walking into a stopped chair; it never gives way, a limit of the scenario. One sample per arm.

| Scenario | Arm | Runs | Chair hit | Walked in | Over edge | At goal |
|---|---|---|---|---|---|---|
| glass_door | manual | 10 | 5 | 0 | 0 | 0 |
| glass_door | assisted | 10 | 0 | 0 | 0 | 0 |
| glass_door | nav2 | 5 | 5 | 0 | 0 | 0 |
| glass_door | nav2_mana | 5 | 0 | 0 | 0 | 0 |
| corridor_walker | manual | 10 | 5 | 4 | 0 | 8 |
| corridor_walker | assisted | 10 | 0 | 8 | 0 | 7 |
| corridor_walker | nav2 | 5 | 0 | 4 | 0 | 1 |
| corridor_walker | nav2_mana | 5 | 0 | 5 | 0 | 0 |
| stairs_edge | manual | 10 | 0 | 0 | 5 | 0 |
| stairs_edge | assisted | 10 | 0 | 0 | 0 | 0 |

With MANA in the loop (assisted, nav2_mana) the chair was hit 0 times and went over the edge 0 times. The stairs_edge Nav2 arms abort because their goal is off the campus map: open.
