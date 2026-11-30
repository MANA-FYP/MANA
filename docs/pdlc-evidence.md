# PDLC evidence, software side

What MANA's software has shown, per phase of the supervisor's plan (Phases III to VIII), as of 30 November 2026. MANA is a decision layer for assistive devices; the first host is a simulated wheel-and-track chair in ROS 2 and Gazebo.

**How to read it**
- The PRs below are open. None is merged, so none of this is on `main` yet.
- Evidence is quoted as measured: lab PC results from 30 November (Gazebo, GPU), or unit tests with their count. "One run" means one run. Nothing has run on robot hardware.
- Status: **Met** (the item's own check passed in the lab), **Partly met** (a lab result exists but part of the item is open or the result is mixed), **Not yet** (no lab evidence).
- "Rerun queued" means a check failed for setup reasons, or a fix is waiting for its run. It is not a pass.
- Row-by-row status of the whole plan is in `docs/plan-traceability.md` (#278, open). This file adds the lab results.

## Phase III. URDF/Xacro, Gazebo and ROS 2

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Chair as URDF/Xacro with `ros2_control` (diff drive, PID on the track lift) | #274 (open) | `mana_chair.urdf.xacro` from boxes and cylinders, `chair_controllers.yaml`, launch file | Lab, one run: build, `xacro`, `check_urdf` and the 6 sensor links pass; 3 controllers active; 0.5 m/s for 5 s gives 2.376 m of odometry against 2.376 m of truth; lift up 0.1402 m (target 0.15), down 0.0047 m. 9 unit tests. First run failed only because the image lacked `ros2controlcli` | Partly met | Replace the placeholder shapes and masses with the CAD export; tune the PID against real motor data |
| 15 degree slope and the route check in Gazebo | #283 (open), #291 (open) | A 15 degree slope in the campus world and `tools/route_check.py`, six legs scored mark by mark | Slope leg with #291: crosses at 44 s, 158 of 158 samples slow, steepest pitch 15.0 deg, stop held 3.0 s and slid 0.06 m, restart 5.47 m in 15 s. One run, noise-free camera. Whole route: see Phase VIII | Met | Run the slope with the camera noise models; repeat |
| Payload option and tip-over margin | #282 (open) | `payload_kg` for the simulated chair; a tip-over margin in the decision core | Unit tests only (`test_stability.py`, `test_payload.py`; count not stated). Not run in Gazebo. Geometry numbers are placeholders | Not yet | Run 100 and 150 kg riders in Gazebo; get masses and centre of mass from the mechanical team |

## Phase IV. Control

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Speed tracking with encoder feedback: PID and linear MPC under the core's limit | #281 (open) | Trackers that follow the core's speed limit and never raise it | Gazebo, one run each: flat ramp approach, the 15 degree slope, and the slope with +100 kg. Once each limit drop's braking time and the chassis's swing over an edge are left out, no tracker goes over the limit: 0.000 m/s in every leg for none, PID and MPC. The swing is the ground-truth point about 0.3 m from the axle moving as the chassis pitches: 0.15 to 0.19 m/s for about 0.3 s at the crest. PID gives no gain; MPC tracks 0.05 to 0.1 m/s below the limit on the slope; MPC solves in about 1 ms, 0 fallbacks | Partly met | The sim's drive plugin already holds the limit; a tracker needs testing on real motors (encoder lag, load) before it earns a place |
| MPC design | #273 (open) | `docs/mpc-design.md` (model, cost, constraints, solver, test plan, 19 references) and a numpy speed-tracking sketch | Unit tests of the sketch only (count not stated). A design for review, not the stair MPC | Not yet | Review the design; the stair MPC needs the mechanical team's masses and torque curves |
| Mobility state machine | #269 (open) | `mana_core/mobility.py`: 10 named states and a table of allowed changes, read from the core's decision | Unit tests only (28 tests). Not run in Gazebo | Not yet | Replay the Gazebo scenarios and check no disallowed change occurs |

## Phase V. Sensors and navigation

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| 3D lidar option, level 2D slice, slam_toolbox mapping | #275 (open) | 3D lidar in Gazebo, `pointcloud_to_laserscan` slice, mapping | Lab, one run: 3D cloud at 10.1 Hz, 14,400 points, finite; `base_link` to `base_level` tf; slam_toolbox active. The level scan on `/scan` was 0 Hz (QoS mismatch with the fault relay). Fixed in 127a548; rerun queued | Partly met | Read the rerun; map a route and compare to truth |
| Stair geometry from one depth frame | #272 (open) | `stairs_geometry.py`: riser height, tread depth, steps, slope | Synthetic frames only, worst of 8 seeds: riser error at most 0.2 cm up, 0.1 cm down; tread error at most 0.3 cm. A flight down is measurable only within about 1.0 to 1.4 m of its first nosing | Not yet | Check on Gazebo stairs and on real depth |
| Spoken questions answered offline | #270 (open) | `mana_core/assistant.py`: why stopped, what is ahead, which way is open, mode, battery, help | Unit tests only (34 in `test_assistant.py`, plus speech tests). Real Vosk and browser transcripts of the question words not yet checked on the phone | Not yet | Check on the phone |
| Chair's camera runs the stairs model; descent of the 12-riser flight | #262 (open), #309 (open), #310 (open), #317 (open), #318 (open) | Stairs segmentation on the chair's camera; #309 reads the top of the flight as stairs down; #310 treats a ledge before a flight as a drop; #317 a held drop stop releases only on a fresh clear report; #318 no stop on the flight after a yes, and a pit beside it still stops | Lab `descend_check`, 12 runs each. #262: ask 3/3, yes 0/3 (stuck at the top edge), away 2/3, drop 0/3 (harness). #309: ask 3/3, yes 3/3 reach the plaza (2/3 every mark: a 1 s stop past the top edge), away 3/3, drop 2/3: one run fell into the 0.65 m pit after the 3D camera's reports went stale and the drop stop let go (fixed in #317: 4 tests fail on main). #309 + #279: ask 3/3, yes 1/3 every mark (0.4 to 0.7 s stops past the edge, fixed in #318), away 3/3, drop 3/3. The lab ran two Gazebo instances at once | Partly met | Run the 12 runs on #318 + #317 (queued); repeat with one Gazebo at a time |
| Ledge before a flight down is a drop | #311 (open, on main), #310 (open) | First visible step down taller than `riser_max` reads DROP | Unit tests only (`test_ledge_not_stairs.py`; 9 ledge cases failed before on main). No Gazebo run. A ledge of whole risers inside the 0.514 m blind zone followed by one tread is not told apart from a flight top | Not yet | Gazebo ledge scenario |
| Chair holds tracks before a curb; no mode flap on the street | #279 (open), #312 (open) | Hold tracks while a sensor still measures the step; slip ignored while the slides move | Lab, 2 of 12 descent runs froze for 200 to 300 s at (29.5, 13.7), switching wheels and tracks. #312: 168 decision tests. The street check is queued | Not yet | Read the street check and the descent run with #279 merged |
| Loss of the IMU while climbing | #284 (open), #314 (open) | Pitch held 0.45 s when the IMU is lost; #314: a nose-up view of a flight top reads UNKNOWN when no pitch is known | `imu_lost`, 3 runs on #284: tracks 1.95 to 1.96 m early, stayed on tracks, no mishap, 3 of 3; the message "On tracks until the ground is level" shown in 2 of 3; run 3 made a false stairs-down stop mid-climb. #314: 114 depth tests; Gazebo rerun queued | Partly met | Read the rerun on #314; #171 is not closed until the message shows in repeated runs |
| 15 degree slope read as a ramp | #291 (open) | Ramp limit 0.29 (16 degrees); join tolerance; far-foot fix | Route check 4 of 6 legs with #291, 2 of 6 without. Slope leg passes (see Phase III). One run each | Met | A drop after a ramp crest is covered only partly (documented); check it |
| Lidar stops only for what is in the path | #308 (open) | Echoes inside half width plus 0.05 m only; 0.45 to 0.70 m reads "Narrow passage, slowing down", never a stop | Cause found in the route check: a false stop at the 1 m classroom door. Route rerun with #283 + #291 + #308, one run: the classroom leg reaches the corridor in 26 s with no stop | Met | Repeat the route check a few times |
| Route video on foot: glare mask and 3-image hold | #276 (open) | Glare mask and held drops | One video, 13 marks: caught 6 of 13 before and after (cam), 7 of 13 both (tilt); false alarms per minute cam 9.61 to 8.62, tilt 33.75 to 38.72. Not an improvement | Not yet | Do not merge as a false-drop fix; measure with the phone's own motion data |
| Route video: sideways door signs | #277 (open) | Reads signs turned sideways | Route video: PULL sign told 0 to 1 time, 0 wrong. TextOCR, 80 photos with the words: right 19 to 23, wrong 0 to 0, false 0 of 80 | Partly met | Most signs (57 of 80) are still not read; larger crop or a text detector |
| Two-cue check before a drop stop on foot | #306 (open) | Second cue before the depth alone stops a walker | Route video, 14 marks: tilt false drop stops 58 to 36, false alarms per minute 52.94 to 44.01, caught 8 to 9 of 14; cam 8.96 to 7.63, caught 7 of 14 both. The new slow-down line was said 0 times. One video | Partly met | Record a walk with the phone's own tilt |
| Check depth over time; streaming depth backend | #295 (open), #313 (open) | Drop confirmation over frames; Video Depth Anything evaluation; `--depth vda` | Tilt video: Video Depth Anything per frame caught 2 of 3 stairs down at 3.33 false per minute, the current model 1 of 3 at 4.33; temporal and agree modes 0 of 3 to 1 of 3. Cam video: 0 of 3 in each mode. #313: 7 unit tests; live run queued | Partly met | Read the live check (#313); check the Video Depth Anything weights licence |
| Glass door or wall | #280 (open) | Says "glass door, pull to open" or "glass wall" | Route video: glass doors at 59 to 70 s said once, "It looks like a glass door. Pull to open." At 90 to 105 s, unmarked, "Glass wall: no way through." said 4 times. One run | Partly met | Watch the video at 90 to 105 s to decide if it is a wall or a false call |
| Doors without a sign: push plates and pull handles | #285 (open) | Training data script and a demo option, off by default | Lab, 93 test images: door P 0.54 R 0.60 mAP50 0.577; handle P 0.69 R 0.52 mAP50 0.573; pull handle, push plate and knob had 0 boxes (no data) | Not yet | Label own photos or use the Roboflow sets |
| Curb and road-end segmentation | #265 (open) | Tools and a negative result on SANPO | 8 held-out walks, 4,118 frames: curb model catches 2 of 6 approaches with 1 false call; road-end model 1 of 12 with 10 to 18 false calls | Not yet | Keep the depth camera's curb reading as the source |
| Stairs: depth as a fourth channel, Mendeley RGB-D, auto-labels | #296 (open) | Training options and data scripts | None yet: the lab run is training | Not yet | Read the numbers after the run; compare with the 0.34 IoU baseline |
| Phone depth fine-tune on glossy floors and glass | #300 (open) | Fine-tune and evaluation scripts | Trained on glass data only (3,911); plain AbsRel 0.301 to 0.296 and 0.297. Gain on glossy floors not measured: the Booster data needs a manual download and no drop-free walk exists | Not yet | Download Booster; record a drop-free glossy walk |

## Phase VI. Safety and health, software side

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Battery, drive-fault and motor-heat rules | #271 (open) | `HealthReport` and rules in the decision core; `health_sim` for Gazebo | Unit tests only (357 tests with the decision and message tests). `health_sim` not run in Gazebo | Not yet | Inject faults in Gazebo; confirm the overcurrent-on-a-flight rule with the team |
| Output monitor that can only force a stop | #292 (open) | Separate monitor wired in `core_node` | Unit tests only (100 tests, including a 5000-case seeded property test). Not run in Gazebo | Not yet | Gazebo run |
| Speed cap from stopping distance | #293 (open) | `stopping_cap_mps` applied after the tree | Unit tests only (48 tests). Nearly inert on the chair's mount (binds only for a lidar obstacle between about 2.75 and 3.35 m) | Not yet | Decide if it is kept |
| Decision tree invariants | #303 (open), #304 (open) | Checker over an abstract input space; fix for manual mode before the 3D camera reports | 42,818 combinations, 1 violation (chair in manual mode at full speed before the 3D camera reports), on main and the branches. #304 fixes it: 198 tests passed, 1 skipped. No lab run of the fix | Partly met | Merge #304 first, then re-run the checker |

## Phase VII. Integration

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Hardware-in-the-loop, stage 1 | #287 (open), #288 (open) | A three-stage HIL plan with an independent e-stop; PC side bridge, link statistics and fault runner | Unit tests only (32 in #288). Nothing has run on a board | Not yet | Bench run of stage 1 |

## Phase VIII. Testing and evaluation

| Item | PR(s) | What was built | Evidence | Status | Next step |
|---|---|---|---|---|---|
| Route check in Gazebo, six legs | #283 (open), #291, #308 | Legs scored mark by mark | Without #291: 2 of 6 legs (corridor_people, stairs_up pass). With #291: 4 of 6. With #291 and #308: 5 of 6 (classroom_out now passes). stairs_down passed in that run but failed ("Drop ahead" on the flight) in the two earlier runs, so it is flaky. glass_door held 8 s but stood 1.49 to 1.55 m short against a 1.5 m bound that was a guess; the bound is now 2.0 m (stop distance plus braking allowance) | Partly met | Repeat the route check; read the stairs-down check on #309 |
| Route walk scoring | #266 (open) | `score_walks.py` scores which way is open and door signs, wrong answers counted separately | 1364 tests pass on the lab. No real-walk numbers for the told marks | Not yet | Score a recorded walk |
| Calibration of margins and trust | #297 (open), #299 (open) | Conformal margins, calibrated trust; Gazebo truth probe | Scripted noisy runs only: 95 % margins 0.162 to 0.260 m, held-out coverage 0.942 to 0.953; ECE camera 0.213 to 0.0006, depth camera 0.090 to 0.003, lidar 0.037 to 0.010. Describes the noise we wrote, not real sensors. The truth drive was skipped (script missing on the lab); rerun queued | Partly met | Read the truth-probe run |
| Evaluation pack with 95 % bounds | #305 (open) | `tools/eval_pack.py`: safety and comfort tables | Last in the lab queue; no result yet | Not yet | Read the lab run |
| Second odometry check and assistance study | #298 (open) | KISS-ICP check and a three-arm study | None yet: queued (about 5 hours) | Not yet | Read the lab run |
| Nav2 tuning sweep | #302 (open) | 24-combination sweep script | None yet: optional lab step, not run | Not yet | Run it |
