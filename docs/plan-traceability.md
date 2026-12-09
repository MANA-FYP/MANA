# Plan traceability

The supervisor's development plan ("Design Procedure and Product Development Life Cycle for the proposed AI-based Autonomous Dual-Mobility Stair-Climbing Robot") has eight phases. This page takes the software requirements and deliverables of the plan one item at a time and says what we have for each, what shows it, and what is missing. MANA is a decision layer for assistive devices, and the chair of the plan is its first host. The plan's mechanical, structural, procurement and fabrication work belongs to the mechanical team and is marked "not ours".

Written on 29 November 2026 against `main` at commit `4108b15`.

## How to read it

| Status | Meaning |
|---|---|
| done | the code is merged on `main` and a test or a measured result shows it. "In simulation" is written next to it when that is all there is |
| in review | an open pull request, or a branch pushed with its pull request still to come. It counts for nothing until it is merged |
| partly | some of the item is merged and shown, and the rest is named in the last column |
| not started | nothing merged, and no branch |
| not ours | mechanical, structural, electrical or procurement work |

Three facts hold for every row:

- **Nothing has run on real robot hardware.** There is no chair, motor, track, lidar, RGB-D camera or industrial IMU in our hands. Every "done" below is a simulation result (Gazebo Harmonic, ROS 2 Jazzy), a test on recorded data or a scripted world.
- **The chair in the simulation is ours, not the mechanical team's.** `src/mana_sim/models/mana_chair/model.sdf` is a hand-written placeholder (a 25 kg chassis, four 1.5 kg wheels and two 20 kg tracks on slides, about 73 kg without a rider). Its sizes and masses are not from CAD.
- **The only real-world data is phone walks.** A phone on a person's chest, with the decision layer running on the lab GPU. One route video scored with `tools/score_walks.py` caught 6 to 7 of its 13 hazards, with many false alarms. That figure is not yet in `docs/results.md`. The other phone numbers are in the rows below.

Sources: `README.md`, `docs/coverage.md`, `docs/results.md`, `docs/decisions.md`, `src/`, `demo/`, `tools/`, `tests/`. The pull requests this document names are all merged (checked 9 Dec); no row is in review now, and a row that goes into review again counts 0 until it is merged.

## Phase I. User requirements (software requirements only)

The plan's requirement gathering (consultation, hospitals, XSTO X12, Pakistani buildings) is the team's and the supervisor's. The functional requirements are traced here.

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| I.1 | Consultation with users, rehabilitation centres, caregivers | not started | `docs/pilot-test.md` is a protocol for a simulation pilot | no session held, no result in `docs/results.md` | the consultation itself; the department's answer on ethics; the pilot is of a simulation, not of people who use assistive devices |
| I.2 | "Operate autonomously on smooth indoor floors and navigate through corridors, doorways, and common indoor obstacles" | partly | Nav2 autopilot through MANA (`src/mana_sim`, `tools/autopilot.sh`); `mana_core`; `mana_perception/structure.py` (wall, narrow doorway, low and overhanging obstacles) | in simulation: 24 of 24 goals in one set of 6 runs and 23 of 24 in a second set of 6, on the corridor loop (results.md, "Round the east corner"); `tests/test_structure.py` for doorways and obstacles | one indoor world; doors are walls to the depth reader; nothing on a real floor; the loop has no door |
| I.3 | "Detect and classify staircases using 3D perception" | partly | `mana_perception/depth.py`, `depth_node.py`, `classifier_node.py`; `demo/depth.py` | on real phone frames the depth reader read steps up on 3 of 12 stair frames and level on 3 of 14 level frames, so it is not sent to the core by default; the detector found 6 of 12 with 0 false alarms in 16; segmentation IoU 0.34 on SANPO walks no model saw (results.md, #131 and "Stairs: segmentation") | no real 3D camera data; the ground classifier (#38) is not trained; the phone has no depth sensor |
| I.4 | "Perform controlled floor-to-stair and stair-to-floor transitions" | partly | `mana_core/decision.py` (tracks at least 1.5 m before the step, back on wheels once level), `mana_sim/host.py` (slides) | in simulation, Gazebo `stairs`: tracks 1.97 m before the first step; `curb` 1.93 m (results.md, "Scenarios in Gazebo"); back on wheels only in the scripted scenarios, as the Gazebo route has no room for it after a step | a three-step flight of 17 cm; the placeholder chair; no real tracks |
| I.5 | "Ascend and descend stairs while maintaining mechanical stability" | partly | the host and the core above; model.sdf tracks with sloping ends | in simulation, a 3-step flight up and down (`stairs`, `stairs_down`), and a 12-riser flight down after a yes with pitch up to 33 degrees, using a perfect classifier as second sensor (results.md, "Down a 12-riser flight") | the stability margin (#282) is merged, and with a rider it refuses the 15 degree slope at its foot; the second sensor on a long flight is an oracle (#262, merged); the stop at the top edge of a long flight repeats |
| I.6 | "Operate on inclined surfaces up to the specified 15 degree design condition" | partly (in simulation) | #283 (merged): a 15 degree slope in the campus world and `tools/route_check.py`; #291 (merged): the depth reader takes it for a ramp, not a step | Gazebo, slope leg with #291, one run, noise-free camera: crosses at 44 s, every sample slow, steepest pitch 15.0 degrees (pdlc-evidence.md). With a 100 or 150 kg rider the tip-over margin stops the chair at the foot, 6 of 6 runs (I.7) | one run, no camera noise; with a rider the chair does not go up with these placeholder masses; no hardware |
| I.7 | "Support a design payload of 150 kg and maintain balance during acceleration, deceleration, turning, and terrain transitions" | partly (in simulation) | `payload_kg` (#282) puts a rider at the seat and gives the core a centre of mass; `tools/phys_check.py` | Gazebo, 1 Dec, 3 runs each at 0, 100 and 150 kg: level floor, pulling away and braking at 1.2 m/s: no tip, no slip, the stop 0.32 to 0.42 m at every weight. On the 15 degree slope the tip-over rule stopped the chair at the foot in 6 of 6 runs with a rider (stop at 12 to 14 degrees nose up, margin 6.3 to 6.7 degrees against the 8 degree stop), held 5.8 s, and the chair backed off 4.3 m and the stop released. 0 kg crossed in 3 of 3. Two bugs found and fixed on the way (the model path, and a 5 cm sag that made the chair stop for a step) | masses, centre of mass and support are placeholders (the wheel base 0.64 m, the rider a point at 0.6 m); the chair is velocity driven, so weight changes nothing in the braking; no turn or transition test with a rider; no hardware; the 1 Dec brake runs let go of the controls at the STOP and were scored on speed alone, so they show the chair braking, not that the core stopped it (`phys_check` now needs the core's stop; not run again yet) |
| I.8 | "Detect nearby obstacles and potentially hazardous terrain" | partly | `mana_core` rules (drop, obstacle, lone step, stairs down); `mana_perception`; lidar and depth in `mana_sim`; merged: speed cap by stopping distance (#293, kept; nearly inert on the chair's mount, `docs/pdlc-evidence.md`); merged: the slope fix in the depth reader (#291) | in simulation: 71 of 71 scripted pass marks (README, from `python3 -m mana_core.evaluate --compare`); 43 of 44 in Gazebo (the latest generated table, results.md #16); no mishap in 6,800 noisy runs (results.md, #54). On real data: one route video caught 6 to 7 of 13 hazards with many false alarms (measured 29 Nov, not yet in results.md); glass ahead found in 87 to 89 percent of still photos; door signs read right on 19 of 80 real photos | real-world detection is poor; a pothole under 0.3 m of missing ground is not a drop; nothing at head height; gravel is not read (docs/coverage.md) |
| I.9 | "Support voice-based user interaction" | partly | `demo/speech.py`, `demo/kws.py`, `mana_core/messages.py`; spoken questions in #270 (`feat/voice-assistant`) | BC-ResNet-8, 100 epochs: 92.7 percent of commands right at 10 dB, stop missed 1.7 percent, 51 of 6,931 other words heard as "go" (results.md, "Offline command words") | runs on the phone, not on a chair microphone; no spoken question is merged |
| I.10 | "Provide emergency stopping and manual supervisory control" | done, in simulation | spoken or button stop at any trust (`decision.py`); host watchdog (`mana_sim/host.py`); keyboard takeover and panel (`mana_sim`) | Gazebo `stop`: stopped 0.20 s after the command, held, moving 0.20 s after go; `test_failsafe.py`: wheels at 0 after 0.50 s with the core killed | the physical e-stop and its wiring are not ours to claim; real brake and deceleration unmeasured |
| I.11 | "Monitor battery condition, actuator status, and system health" | partly | #271 (merged): `HealthReport`, battery and drive-fault rules; node and sensor loss slows the chair (#85) | `tests/test_health.py`; fail-safe times in results.md (#85); Gazebo, 1 Dec (see VI.10) | no battery or motor signal exists to read, only a simulated one (`health_sim.py`) |
| I.12 | "Additional specifications (dimensions, speed, staircase dimensions, turning radius, battery endurance, ground pressure)" | not ours | the decision thresholds are parameters (`docs/decisions.md` D8) | the thresholds were swept in simulation | the mechanical team's numbers; the thresholds are tuned for the placeholder chair |

## Phase II. Conceptual mechanical design and CAD (SolidWorks)

All of it is the mechanical team's: configuration study, parametric SolidWorks model, motion simulation, FEA for 150 kg, optimisation, drawings, BOM. Nothing here is traced to the repository. What the software needs from it is in "What we need from the mechanical team" below.

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| II.1 | Conceptual design, 3D CAD, detailed CAD and drawings | not ours | | | |
| II.2 | SolidWorks motion simulation on floors and stairs | not ours | our Gazebo runs are a separate check on the decision layer, not a substitute | | |
| II.3 | FEA for 150 kg, load cases 1 to 5, optimisation | not ours | | | |
| II.4 | Deliverable: parametric model, drawings, mechanical BOM | not ours | | | |

## Phase III. URDF/Xacro, Gazebo and ROS 2 integration

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| III.1 | "CAD-to-URDF conversion": simplify geometry, rigid bodies, parent-child, joints, frames | not started | none | no CAD export received | the SolidWorks assembly and an export; the work follows it |
| III.2 | "Extracting component mass properties", centre of mass, inertia tensors | not started | the placeholder masses are guesses in `model.sdf` | | CAD masses, centres of mass and inertia tensors from the mechanical team |
| III.3 | "Exporting visual and collision geometries", "Generating URDF/Xacro descriptions" | partly | `urdf/mana_chair.urdf.xacro` (boxes and cylinders), `test/test_urdf.py` (#274, merged); spawned into any world by `chair_control.launch.py` | in simulation, lab check of 1 Dec: `xacro` and `check_urdf` pass, the chair spawns into the empty world and into the campus and stands; 13 links, 7 moving joints, all resolve to `base_link` on TF (`docs/pdlc-evidence.md`, Phase III); the 10 tests compare the Xacro with `frames.py` and the SDF | placeholder shapes, not CAD meshes; one lab session, no repeat |
| III.4 | The description's links, joints, geometry, inertial properties, joint limits, actuator and transmission interfaces; the articulated mechanism | partly | `model.sdf` (chassis, four wheels, two tracks on three prismatic slides, sloping track ends, drive plugins); Xacro with ros2_control merged (#274) | in simulation, `test_gazebo_scenarios.py` and `test_mount.py` check the frames and the tracks' tip against the model | wheel limits are guesses; the lift is open loop and its arrival is not checked; real mechanism geometry unknown |
| III.5 | Gazebo environment: floors, corridors, walls, obstacles, ramps and 15 degree surfaces, staircases, landings | partly | `worlds/mana_indoor.sdf`, `mana_route.sdf`, `mana_campus.sdf` (`mana_sim/campus.py`: stairs, a 12-riser flight, ramps, upper floor, walkers, glass) | in simulation: `test_campus.py`, `test_world_variants.py`, `test_zones.py`; results.md (#16, #43, #78) | the 15 degree slope is on `main` (`mana_campus`: 15 degrees, 0.8 m rise, a deck, and down; crossed in Gazebo 3 of 3 at 0 kg, 1 Dec); stairs of 12 risers, ramps of 4.8 to 9 degrees. Nothing yet for a slope beyond 15 degrees or a rough surface |
| III.6 | "Different floor contact surfaces" | partly (in simulation) | four floor patches in `mana_campus` (`campus.py`): polished mu 0.3, rubber mu 1.2, a split patch (0.3 on one side, 1.2 on the other) and wet mu 0.1, beside the default plaza mu 1.0; `tools/phys_check.py` | Gazebo, 1 Dec, 3 runs each at 0, 100 and 150 kg: at mu 0.3 and 1.2 nothing differs from the plaza (stop 0.32 to 0.42 m, no slip flagged). On wet mu 0.1 the stop is 0.78 to 0.92 m (0.84 m mean, against 0.36 on the plaza), the slip flag raises on 8 to 9 of about 270 samples, and pulling away from standing flags slip in 22 to 27 of about 100 samples and reaches 6 m in none of 9 runs in 60 s: it slips, goes to tracks, and goes back, stopping each time for a step ahead | the chair is velocity driven with a 1.2 m/s cap, so a floor of mu 0.3 grips enough that nothing shows; the wet patch shows slip, the wet-floor loop is not fixed; contact friction only (no water film, no tyre model, tracks not tested); mu is Gazebo's ODE value, not a measured floor; the 1 Dec stop distances were scored on speed alone with the controls let go at the STOP (see I.7) |
| III.7 | Gazebo scenario: straight-line floor movement | done, in simulation | `mana_sim/gazebo_scenarios.py`, `mana_core evaluate --world gazebo` | Gazebo `level`: full speed, reached 4.59 of 4.5 m, never on tracks | |
| III.8 | Scenario: turning and obstacle avoidance | partly | Nav2 autopilot (Smac lattice, MPPI) through MANA; Gazebo `dark` | in simulation: round the corner 24 of 24 and 23 of 24 goals (two sets of 6 runs); stopped 0.91 m before a person | the wheels turn at about 60 percent of the asked rate (README, mana_sim); avoidance is Nav2's, not ours |
| III.9 | Scenarios: floor-to-stair transition, stair ascent, stair descent, stair-to-floor transition | partly | as I.4 and I.5 | in simulation: Gazebo `stairs`, `curb`, `stairs_down`; the 12-riser run | 3 steps of 17 cm; the long flight with an oracle |
| III.10 | Scenarios: 15 degree plane; stopping and restarting on a slope; movement with the 150 kg payload | partly (in simulation) | #283 (merged): the `slope` leg (a 15 degree slope, a stop held mid-slope, going again after GO); #282 (merged): a payload option for the simulated chair | Gazebo, one run: stop held 3.0 s on the slope and slid 0.06 m, then 5.47 m on in 15 s after GO (pdlc-evidence.md). 150 kg: level floor, pulling away and braking run (I.7); on the slope it is refused at the foot | the slope with 150 kg is not driven (refused); one run; the payload is a placeholder, not the mechanical team's 150 kg |
| III.11 | "Contact modeling, friction coefficients, collision geometry, and solver parameters will be calibrated" | not started | | | calibration against anything; wheel slip is read, not calibrated |
| III.12 | ROS 2 packages: robot description, `robot_state_publisher`, joint state publisher | partly | `chair_control.launch.py` starts `robot_state_publisher` on the Xacro and the `joint_state_broadcaster` (#274, merged) | in simulation, lab check of 1 Dec: `/joint_states` at 83 Hz with all 7 moving joints and finite values; 13 of 13 links on TF from `base_link`, one root; slide transforms match the joint positions to 0.1 mm | on `main` the default `world.launch.py` still uses the SDF chair, the Gazebo plugin's joint states and `sensors_node`'s transforms; with `mana:=true` both `sensors_node` and `robot_state_publisher` publish the sensor frames (same values, not checked for conflicts) |
| III.13 | Gazebo simulation interfaces | done, in simulation | `config/bridge.yaml`, `launch/world.launch.py`, `docs/topics.md` | `tools/check_topic_rates.sh`; sim-smoke job in CI | |
| III.14 | `ros2_control`, joint controllers, differential or customised locomotion controllers | partly | `config/chair_controllers.yaml` (diff drive, PID on the three slides), `gz_ros2_control` in the Xacro (#274, merged); `chair_control_adapter` lets the test host drive it | in simulation, lab check of 1 Dec: 3 controllers active; diff drive 1 m in 0.984 to 0.996 m, 90 degree turn 86 to 90 degrees at 0.5 rad/s and 77 to 88 at 1.0 rad/s (after a fix: it turned 0.66 of the command); the core stops the Xacro chair 0.87 to 0.88 m before the glass door, 3 runs, as the SDF chair does (0.85 to 0.88, 3 runs) | the tracks are still Gazebo's tracked-vehicle plugin, not ros2_control; tracks mode, stairs and slopes not run on the Xacro chair; the SDF chair stays the default |
| III.15 | Sensor interfaces and TF frame management | done, in simulation | `mana_sim/sensors_node.py`, `frames.py`, `fault_node.py` | `test_sensors.py` (the frames in code are those in the model), topic rates | frames of real mounts |
| III.16 | "Customized controllers ... to coordinate the individual locomotion actuators" | partly | `mana_sim/host.py`, `host_node.py`, `switching.py`: wheels or tracks, slides moved together in 2.5 s | `test_host.py`, `test_switching.py` | slides are open loop and arrival is not checked; no controller for the articulated mechanism itself |
| III.17 | Deliverable: "Functional digital twin of the robot operating in Gazebo through ROS 2" | partly | the items above | the placeholder chair runs MANA, Nav2 and every scenario in Gazebo | not a twin of the CAD; waits for III.1 to III.3 |

## Phase IV. Control design and motion simulation

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| IV.1 | "Motor speed and position control based on encoder feedback" | partly | diff drive controller and a PID on the slides (#274, merged); #281: speed tracking on the odom speed, PID and linear MPC (`tracker:=none` by default). On `main`, Gazebo's plugins close the loops | in simulation, lab check of 1 Dec on the Xacro chair: the wheel speed loop gives the commanded 0.5 and 1.0 m/s (median of ground-truth speed), the slide position loops reach their set points (IV.5) | #281 not run in this check; the controller's odometry is the wheels' own (0.996 m against 0.996 m of truth for 1 m), no slip case run; the encoder is used for slip only (`mana_sim`, `motion`) |
| IV.2 | "Torque/current monitoring" | partly | #271 (merged): `HealthReport`, overcurrent and drive-fault rules | `tests/test_health.py`; Gazebo, 1 Dec: overcurrent stops on level ground and slows on a flight | no real current signal |
| IV.3 | "Acceleration and deceleration profiles" | partly | the core's speed limits (slow 0.3, full 1.0), host top speed 1.2 m/s, braking by the drive plugin | stopping distance against deceleration, 0.5 to 3 m/s2 (results.md, #84); chair keeps 0.35 m or more from every hazard at 1.5 m/s2 or more | no ramped profile; the real deceleration is not measured |
| IV.4 | "Joint synchronization and actuator limit enforcement" | partly | host caps: no forward motion after a stop, turn 1.0 rad/s, reverse 0.3 m/s, no motion while the slides change (D3) | `test_host.py` | the slides move together by timing, not by feedback; no motor limits (no motor data) |
| IV.5 | "PID or equivalent feedback controllers" | partly | `lift_pid` (gains from the SDF) (#274, merged); #281 speed PID | in simulation, lab check of 1 Dec, 3 cycles wheels to tracks and back: rise time (10 to 90 %) 0.84 s and 0.94 s for the wheel slide, 0.32 to 0.35 s for the track slides; overshoot 0.6 % at most; settled to 5 % within 0.99 s; all inside the host's 2.5 s switch time. Steady error: wheel slide 3.5 cm high when it carries the chair, track slides 0.9 to 1.0 cm (gravity, no integral term) | not tuned against anything real; the sag is left as it is (the SDF has it too); no payload run |
| IV.6 | "Hierarchical control architecture ... to manage the different mobility states" | done, in simulation | the decision core is the supervisor above the host and the drivers; `mana_core/decision.py` is a behaviour tree; `mana_core/mobility.py` (#269, merged) names its decision as one of 10 states | `tests/test_decision.py`, `test_core_node.py`, `test_mobility.py`; Gazebo, 1 Dec: 33 runs on main with the state machine on, 4 changes not allowed; `docs/diagrams/behaviour-tree.html` | the fix for the yes at the top edge is merged (#352); the stairs_down scenario still shows one (see pdlc-evidence); not run on hardware |
| IV.7 | The states: idle, floor navigation, obstacle avoidance, stair detection and approach, floor-to-stair, ascent, descent, stair-to-floor, emergency stop, recovery | done, in simulation | `mana_core/mobility.py` (#269, merged): the 10 states, read from the core's decision every tick and published on `mobility_state` | `tests/test_mobility.py` (33); Gazebo, 1 Dec: stairs up and down, curb, stop and the stairs-down check pass through them | recovery is only the first second after a stop is released; no recovery from an interrupted climb |
| IV.8 | "A supervisory finite-state machine will coordinate the transitions" | done, in simulation | #269 (merged): `mana_core/mobility.py`, an allowed-transition table over the core | `tests/test_mobility.py`: no scripted scenario makes a disallowed change; the table forbids shortcuts; Gazebo, 1 Dec: see IV.6 | the changes found in Gazebo: one fixed (#352, merged), one open (stairs_down) |
| IV.9 | "Terrain-aware constrained MPC", with position, velocity, motor speed, pitch and roll, torque and payload, centre of mass stability, terrain geometry, energy | partly | #273 (merged): `docs/mpc-design.md` and `tools/mpc_sketch.py`; #281 (merged): a linear speed MPC with a slope term (`mana_sim/tracker.py`) | the speed MPC in Gazebo, one run each on the flat, the 15 degree slope and the slope with +100 kg: never over the core's limit, about 1 ms a solve (pdlc-evidence.md). The note says no paper found does MPC on a wheel-and-track stair-climbing chair | speed only: no pitch, roll, torque, centre of mass, terrain or energy terms; no stair MPC; it needs the mechanical team's masses, centre of mass and motor curves |
| IV.10 | MPC "tested against conventional PID/state-feedback and non-adaptive MPC" | partly (in simulation) | #281 (merged): PID against a linear MPC | Gazebo, one run each: neither goes over the limit; MPC tracks 0.05 to 0.1 m/s below the limit on the slope, PID gives no gain, because the simulated drive already holds the speed (pdlc-evidence.md) | one run each; no adaptive MPC, so no non-adaptive against adaptive comparison; the if-else baseline we do have compares decision layers, not controllers |
| IV.11 | Validation: floor navigation | partly | as I.2 | in simulation: 24 of 24 and 23 of 24 goals | PID or MPC are not what drives it |
| IV.12 | Validation: stair climbing, descending | partly | as I.5 | in simulation, 3-step flight and 12-riser descent with an oracle | the controller under test is Gazebo's tracked-vehicle plugin |
| IV.13 | Validation: 15 degree slope | partly (in simulation) | #283 (merged) `slope` leg | as I.6: one run crosses at 15.0 degrees | as I.6 |
| IV.14 | Validation: obstacle avoidance | partly | as III.8 | Gazebo `dark`: 0.91 m before the person; no mishap in 200 noisy runs of each scripted scenario | |
| IV.15 | Validation: payload variation | partly (in simulation) | #282: a payload option for the simulated chair | | as I.7: 100 and 150 kg run in Gazebo, 3 runs each (1 Dec) |
| IV.16 | Validation: controlled stopping | done, in simulation | `decision.py` (D5, D6), `mana_sim/host.py` | Gazebo: stopped 0.60 m before a drop, 0.91 m before a person; end-to-end reaction 116 ms median, 184 ms most, on the laptop (results.md, #84) | the real chair's deceleration |
| IV.17 | Validation: recovery from interrupted movement | partly | stop release and hold (D5); fail-safe (#85); the `recovery` state (#269) | Gazebo `stop`: moving again 0.20 s after go; `test_failsafe.py`; Gazebo, 1 Dec: a drive fault on a flight stops the chair and, climbing, it moves again 3.6 s after the fault (2.9 s going down in 1 of 3 runs; in the other 2 the yes was asked again and the chair waited) | no disturbance other than a fault (a push, a slip on a stair) is tested |
| IV.18 | Validation: sensor uncertainty and selected actuator faults | partly | `mana_sim/faults.py`, `fault_node.py`, `fault_scenarios.py`, `tools/sim_faults.py`; `mana_core/repeat.py` | in simulation: sensor noise, dropout, darkness, Wi-Fi fade, wheel slip; GPS to lidar map within 2 s in 12 of 13 runs (results.md, #42); 6,800 noisy runs without a mishap | no actuator fault (a stuck track, a lost motor); `feat/core-health` has a simulated one |
| IV.19 | Deliverable: "Integrated ROS 2 control architecture with validated floor and stair motion simulation" | partly | the above | | validated floor motion on a placeholder chair; stair motion on 3 and 12 risers; no PID, MPC, slope or payload |

## Phase V. Sensor integration and autonomous navigation

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| V.1 | 3D LiDAR "integrated into ROS 2 for mapping, localization, and navigation" | partly | a single-plane 2D lidar in `model.sdf`; slam_toolbox mapping and localisation (`mana_position`, `config/slam_*.yaml`); a 3D option merged (#275) | in simulation (2D): map pose 0.17 to 0.22 m mean error over 88.9 m; with the EKF and the gate 0.17 and 0.18 m (results.md, #43) | 3D lidar merged (#275), with no run of it recorded here; no real lidar |
| V.2 | RGB-D: colour and depth for "staircase detection" | partly | `mana_perception/depth.py`, `classifier_node.py`, `detector_node.py` | as I.3 | as I.3 |
| V.3 | RGB-D: "staircase geometry estimation" | partly | #272 (merged): `stairs_geometry.py` (riser, tread, steps, slope, up or down); `depth_node` logs it when stairs are read | `tests/test_stair_geometry.py`; on synthetic frames riser error 0.1 to 0.2 cm, tread 0.2 to 0.3 cm, and nothing past about 1.0 to 1.4 m going down | synthetic depth only, not checked on Gazebo stairs or real depth; the core does not use it, it is only logged |
| V.4 | RGB-D: "obstacle recognition" | partly | `detector_node.py` (YOLO26n zero-shot), `structure.py` | fine-tuned YOLO26s on SANPO: AP50 0.81 people, 0.74 vehicles (results.md, #49); in Gazebo the detector reports only from 5 m out (#40) | the node still runs the zero-shot model; the detector is blind inside 5 m on the simulated mount |
| V.5 | RGB-D: "identification of traversable regions" | partly | `depth.py` ground reader, `structure.py` (blocked cells of the corridor) | in simulation, `test_sim_route_depth.py`, `test_structure.py`. On 28 real frames the reader took 3 of 14 level floors as level | not trusted on real frames; off by default on the phone |
| V.6 | "A computer vision model ... to recognize stairs and estimate their geometric parameters" | partly | `train_stair_seg.py`, `demo/vision.py`; `feat/chair-stairs-seg` (#262) | stairs IoU 0.34 on SANPO test walks (mean of 4 runs), no gain from depth shown (0.37 against 0.34, within run spread); 0 in the dark unless trained on dim frames (0.35) | geometry merged, synthetic frames only (V.3); the chair runs the older classifier; stairs from our own recordings with depth |
| V.7 | IMU: "linear acceleration and angular velocity and robot orientation" | done, in simulation | `mana_sim/sensors_node.py`, `motion` reports; `mana_position` EKF input; D11 (pitch from the floor if the IMU is lost) | `test_sensors.py`; `imu_lost` in Gazebo and in 200 noisy runs; the phone's tilt on the demo | industrial IMU not bought or read |
| V.8 | Encoders (wheel and track) | partly | `joint_states` read for slip and odometry (`mana_sim`, `mana_position`) | Gazebo `wheel_slip` fault changes to tracks | wheels only; tracks have no encoder in the model |
| V.9 | Microphone or array and "voice-based interaction" | partly | as I.9; sound hazards `demo/sounds.py`, `tools/sound_hazards.py` | EfficientAT-mn10 on UrbanSound8K: siren precision 95 percent, recall 79; horn 73 and 75 percent (results.md, #47). The core's rule at its floors (0.22 siren, 0.08 horn): 49 of 3,573 other-sound clips on folds 6 to 10 would slow the device (1.4 percent), 78 percent of siren and horn clips caught; tree check 46,818 combinations, 0 violations | phone microphone only; no array. The report to the core is made (#347, D18): `SoundReport`, a `sound` rule below every stop, the phone server and the `sound` topic feed it. Not on the live phone yet (servers off); no ROS microphone publisher exists, so the topic has the subscriber and the scenario node only |
| V.10 | "Speech recognition and chatbot functionality" | partly | #270 (merged): `mana_core/assistant.py` (offline questions answered from the core's state) | `tests/test_assistant.py`, 34 unit tests (pdlc-evidence.md) | not checked on the phone with real transcripts; no language model, by design; phone only |
| V.11 | "Voice commands will be interpreted by a high-level command manager" | done, in simulation | `core_node.py` `on_command`, `mana_core/messages.py` | `test_spoken_stop_wins_over_everything_until_go`; Gazebo `stop` | commands come from the phone page or a test, not a chair microphone |
| V.12 | "Safety-critical movements remain subject to navigation validation and the supervisory safety controller" | done, in simulation | `driver_select`, `host.py`, `decision.py`: every driver, Nav2 included, is capped by the drive request | `test_driver.py`, `test_autopilot_tree.py`; Gazebo `manual_drop` (baseline goes over the drop, MANA stops 0.88 m before) | "go" heard by mistake on 51 of 6,931 other words at 0.9 |
| V.13 | Sensor fusion of "LiDAR, RGB-D camera, IMU, and motor encoders", filtering | partly | `mana_position` (robot_localization EKFs on wheels, IMU and GPS, the gated lidar pose); the core's two-sensor rule fuses decisions. In review: a GPS trust score (#289) and a floor estimator from air pressure (#290) | in simulation: EKF 0.17 and 0.18 m mean, wheels alone 1.5 m off after two laps | RGB-D depth is not in the localisation filter; no real sensors |
| V.14 | "SLAM techniques" | done, in simulation | slam_toolbox mapping and localisation; `mana_position/lidar_gate.py` | results.md (#43): a 0.9 to 1.5 m jump on some runs, taken out by the gate; `test_lidar_gate.py` | the cause of the jump; one 16 by 10 m world; a 3D SLAM is not tried |
| V.15 | "The standard ROS 2 navigation framework ... for floor navigation" | done, in simulation | `mana_sim/launch/autopilot.launch.py`, `config/nav2.yaml` | 24 of 24 and 23 of 24 goals in two sets of 6 runs, mean end error 0.15 to 0.38 m | one loop; start and the first goal at the edge of tolerance |
| V.16 | "Stair-specific perception, planning, and control modules" | partly | perception: I.3 and V.3; control: the core's tracks request and the host | | no stair planner; no step-by-step controller; the chair drives straight up the flight |
| V.17 | Deliverable: "Integrated multi-sensor perception and autonomous navigation system" | partly | the above | the system runs end to end in Gazebo with a placeholder chair | no real sensor has been connected |

## Phase VI. Safety, and the software side of integration

The BOM, procurement, fabrication, assembly, wiring, power circuits, BMS hardware, motor drivers and gearboxes are not ours. The software side is traced.

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| VI.1 | BOM, procurement, fabrication, mechanical assembly, electrical wiring, power, BMS, grounding | not ours | | | |
| VI.2 | "Physical emergency-stop switches" and "hardware motor-power isolation" | not ours | | | the software cannot replace them |
| VI.3 | "Software emergency-stop handling" | done, in simulation | as I.10; an independent output monitor that can only force a stop is merged (#292) | as I.10; `test_failsafe.py` | the hardware motor controller needs its own command timeout (results.md, #85) |
| VI.4 | "A hardware-level emergency-stop mechanism will not depend solely on ROS 2 or the AI computer" | not ours | | | |
| VI.5 | "Overcurrent, motor overload and battery protection" (software rules) | done, in simulation | #271 (merged) | `tests/test_health.py`; Gazebo, 1 Dec (see VI.10) | thresholds are defaults, to be set from the motor and battery data |
| VI.6 | "Speed and acceleration limits" | partly | speed: core limit, host cap, turn and reverse caps (D3); acceleration: Gazebo plugin only; merged: a cap so the device can stop before the nearest hazard (#293; in Gazebo it changed the speed limit by at most 0.15 m/s and no difference was seen in where it stopped); merged: a 2 m/s per second limit on the speed tracker (#281) | `test_host.py`; results.md (#84) | acceleration limit has no software of ours; real values need motor curves |
| VI.7 | "Thermal monitoring" | partly | #271 (merged): a hot motor slows the chair | `tests/test_health.py`; Gazebo, 1 Dec: a hot motor slows to 0.3 of top speed on the floor | no temperature sensor; on a flight it is not said and changes no speed (already slow) |
| VI.8 | "Manual supervisory override" | done, in simulation | manual mode in the core; keyboard takeover (#77) and panel (#80) in `mana_sim` | `test_panel_node.py`, `test_driver_select_node.py`; Gazebo `manual_drop` | |
| VI.9 | "Safe-stop and recovery procedures" | partly | stop hold and release (D5); node-death fail-safe (#85) | `test_failsafe.py`: core killed, wheels at 0 in 0.50 s; a perception node killed, slowed in 0.50 s; the bridge killed, restarted in 3 s | recovery as a named state is #269; no procedure for the physical chair |
| VI.10 | "System health monitoring" and "real-time feedback monitoring" | done, in simulation | node and sensor loss slows the chair (merged); battery, drive-fault, overcurrent and motor-heat rules (#271, merged) with `health_sim` | as VI.9; `tests/test_health.py` (39); Gazebo, 1 Dec: 25 runs with a fault injected (battery, hot motor, drive fault, overcurrent) on level ground and on a flight, each as the rules say | no real battery or motor signal; thresholds are defaults; the core's reason does not mention a hot motor or a very low battery while on a flight |
| VI.11 | Motor driver interfacing, microcontroller programming, CAN, USB, Ethernet or serial | not started | none | | the drivers, their protocol and a real host in place of `host_node` |
| VI.12 | "Sensor data acquisition", "actuator command transmission", sensor drivers | not started | the simulation's bridge; the phone page for the phone's sensors | | drivers for the lidar, RGB-D camera, IMU, encoders |
| VI.13 | "Auto docking for charging interface" | not started | | | |

## Phase VII. System integration and software deployment

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| VII.1 | "The ROS 2 architecture will be transferred from the Gazebo simulation environment to the physical robot" | not started | the packages build and test in CI in a `ros:jazzy-ros-base` container and a Docker image (`release.yml`) | CI: lint, build-test, image | a physical robot |
| VII.2 | Hardware interface, motor controller communication, sensor drivers | not started | | | as VI.11 and VI.12 |
| VII.3 | Supervisory safety control | done, in simulation | as I.10 and V.12 | as above | not on hardware |
| VII.4 | "Hardware-in-the-Loop (HIL) testing": control command response, sensor delays, feedback stability, fault detection, e-stop response, recovery | partly | #287 (merged): a three-stage HIL plan (`docs/hil-plan.md`) with an independent e-stop and an ESP32 sketch (`firmware/esp32_hil`); #288 (merged): stage 1, the PC-side bridge, link statistics and fault runner. Also the latency probe `tools/measure_latency.py` and the fault tools, all in simulation | 33 unit tests on the bridge (pdlc-evidence.md); frame to wheels at 0: 116 ms median, 184 ms most, 50 trials on the laptop (results.md, #84) | nothing has run on a board: no stage on hardware; control hardware to put in the loop |
| VII.5 | "Mechanical locomotion, sensors and fusion, motor control, electrical power management, autonomous navigation, voice-based interaction, supervisory safety system" integrated | not started | each software part exists on its own in simulation | | one platform; power management; motor control |
| VII.6 | Deliverable: "Fully integrated autonomous dual-mobility robot prototype" | not ours | | | the prototype is the whole team's; the software side is VII.1 to VII.5 |

## Phase VIII. Experimental testing and performance evaluation

The plan tests the physical prototype. None of that has been done, so these rows are "not started". The simulation and dataset equivalents are in the Evidence column so the gap is plain; they are not the plan's tests.

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| VIII.1 | Chassis load, payload, drive mechanism, motor torque, joint movement, deformation, vibration, endurance | not ours | | | |
| VIII.2 | Forward, reverse, turning | not started | Gazebo scenarios and the autopilot | in simulation, `level`: reached 4.59 of 4.5 m; turns about 60 percent of the asked rate on wheels | the real chair |
| VIII.3 | Acceleration, deceleration, "stopping accuracy" | not started | `tools/stopping_distance.py`, Gazebo drop and person scenarios | stops 0.60 m before a drop, 0.91 m before a person, after rolling 0.01 m (results.md) | real braking |
| VIII.4 | "Navigation through narrow passages" | not started | `structure.py` narrow opening; the corridor loop | `test_structure.py`; Nav2 in 3 m corridors | real passages; the width is not sent on |
| VIII.5 | Obstacle avoidance | not started | as III.8 | | real obstacles; one route video caught 6 to 7 of 13 hazards on a phone, with many false alarms (measured 29 Nov, not yet in results.md) |
| VIII.6 | "Initial stair engagement, stair ascent and stair descent" | not started | as I.5 | in simulation | real stairs, real tracks |
| VIII.7 | Floor-to-stair and stair-to-floor transitions | not started | as I.4 | in simulation, tracks 1.93 to 1.97 m before the step | |
| VIII.8 | "Controlled interruption and recovery", "recovery after controlled disturbances" | not started | as IV.17 | in simulation, stop and go | no disturbance (a push, a slip on a stair) is tested |
| VIII.9 | "Wheel/track traction" | not started | slip is read from the wheels | | any traction measure |
| VIII.10 | "LiDAR-based mapping" and "depth-camera stair detection" | not started | as V.1 and I.3 | in simulation, mapping error 0.17 to 0.22 m mean. Real frames: stairs 6 of 12 by the detector, 3 of 12 by the depth reader | no real lidar or depth camera |
| VIII.11 | "Localization and path-planning performance" | not started | `mana_position`, Nav2 | in simulation: 0.17 m mean, GPS to lidar map within 1.4 to 1.6 s in 16 of 16 outages | real localisation |
| VIII.12 | "Navigation success rate" | not started | `tools/autopilot_goal.py` | in simulation, 24 of 24 and 23 of 24 goals reached (two sets of 6 runs, one loop) | real routes |
| VIII.13 | "Floor/stair classification" | not started | as I.3 | segmentation IoU 0.34 on unseen SANPO walks; on real phone frames the detector found 6 of 12 stair frames and 0 of 16 others | the ground classifier is not trained (#38); no result on our own recordings with depth |
| VIII.14 | "Voice command recognition" | not started | `tools/command_words.py`, `train_commands.py` | 92.7 percent right at 10 dB, stop missed 1.7 percent (Speech Commands clips, not our microphone, not our users) | the chair's microphone, our own speakers, the noise of a motor |
| VIII.15 | "Practicality: total cost, mass, maintainability" | partly | cost and mass are not ours. The software side: CI, `docs/mutation.md` | mutation score 84.4 percent for `decision.py`, 97.1 for `selector.py` (results.md, #83) | cost and mass |

## Final deliverables (the plan's "Last Phase")

| ID | Plan item | Status | Implemented by | Evidence | Missing |
|---|---|---|---|---|---|
| L.1 | "User requirements and system specification document" | partly | `README.md`, `docs/coverage.md` (hazards and requirements FR-10 to FR-26) | | requirements from users; the plan's specification numbers |
| L.2 | "URDF/Xacro robot description and Gazebo simulation" | partly | `src/mana_sim` (SDF, worlds, Xacro spawned in Gazebo) | Phase III rows | the Xacro from CAD |
| L.3 | "ROS 2 control, sensor integration and navigation packages" | partly | `mana_core`, `mana_perception`, `mana_position`, `mana_connectivity`, `mana_sim`, `mana_msgs`; `mana_voice` and `mana_ui` of the README table do not exist as packages | CI builds and tests them | the default chair still uses Gazebo's plugins; the Xacro chair's ros2_control runs in Gazebo with `chair_control.launch.py` |
| L.4 | "Stair and floor motion simulation reports" | partly | `docs/results.md` | Gazebo tables, drive summaries | stairs of one height, 3 and 12 risers |
| L.5 | "Safety and testing documentation" | partly | `docs/coverage.md`, `docs/results.md`, `docs/mutation.md`, `docs/pilot-test.md` | | the pilot has no result; no hazard analysis of a physical chair |
| L.6 | "Experimental performance evaluation report" | not started | | | the prototype |
| L.7 | "Final research publications and technology-transfer documentation" | not started | | | |
| L.8 | CAD, drawings, FEA reports, BOM, procurement records, wiring diagrams, fabricated prototype | not ours | | | |

## Summary by phase

Rule: done counts 1, partly counts 0.5, in review and not started count 0, "not ours" rows are left out. The percentage is points over the rows that are ours, rounded half up. `tests/test_plan_traceability.py` counts the table from the rows, so a changed status needs the table changed with it. "In simulation" does not lower a score here, but every percentage is a share of the plan's items that exist in simulation or on recorded data, not on hardware.

| Phase | Rows that are ours | Done | Partly | In review | Not started | Score |
|---|---|---|---|---|---|---|
| I. Requirements (software) | 11 | 1 | 9 | 0 | 1 | 50% |
| II. Mechanical design and CAD | 0 | | | | | not ours |
| III. URDF/Xacro, Gazebo, ROS 2 | 17 | 3 | 11 | 0 | 3 | 50% |
| IV. Control design | 19 | 4 | 15 | 0 | 0 | 61% |
| V. Sensors and navigation | 17 | 5 | 12 | 0 | 0 | 65% |
| VI. Safety (software side) | 10 | 4 | 3 | 0 | 3 | 55% |
| VII. Integration and deployment | 5 | 1 | 1 | 0 | 3 | 30% |
| VIII. Testing and evaluation | 14 | 0 | 1 | 0 | 13 | 4% |
| Final deliverables | 7 | 0 | 5 | 0 | 2 | 36% |
| **All** | **100** | **18** | **57** | **0** | **25** | **47%** |

Why each score is what it is:

- **I (50%):** obstacle and hazard stops and the e-stop work in simulation; the 15 degree slope is crossed in one noise-free Gazebo run (#283, #291), the payload runs on level floor, and with a rider the tip-over margin (#282) refuses the slope at its foot; real-world detection is poor.
- **III (50%):** the simulation world, bridge and frames are done; everything that needs CAD (conversion, masses, inertia) is not started, and the Xacro with ros2_control runs in Gazebo (one lab session, 1 Dec), so III.3, III.12 and III.14 count as partly.
- **IV (61%):** the supervisory logic and the stopping tests are strong; the ros2_control PID and diff drive now run in Gazebo (IV.1, IV.5 count as partly); the MPC design (#273) and the speed PID and MPC (#281) are merged and count as partly: one Gazebo run each, speed only, no stair MPC.
- **V (65%):** localisation, SLAM, Nav2 and the command path are done in simulation; stair geometry (#272) is checked on synthetic frames only and voice questions (#270) on unit tests only, so both count as partly, and the real-frame stair results are weak.
- **VI (55%):** the software e-stop, the battery and drive rules, manual override and health monitoring are done in simulation; speed limits, thermal monitoring and safe-stop recovery are partly; drivers and sensor acquisition need hardware.
- **VII (30%):** the supervisory safety control is the only item done, and in simulation; the hardware-in-the-loop plan (#287) and its PC-side bridge (#288) are merged with unit tests but nothing has run on a board, so HIL counts as partly; transfer to the robot needs hardware.
- **VIII (4%):** the plan's tests are of the physical prototype, and none has run. Counted as "partly" on their simulation equivalents (13 of the 14 rows count 0.5, every row with a simulation or dataset result in its Evidence column; VIII.9 has none; 6.5 of 14 points), the phase would read 46%, which is not a measure of the prototype.
- **Final (36%):** the repository holds the simulation, the packages and the results; the CAD, the drawings, the evaluation report and the publications do not exist yet.

The counts come from the Status column of the tables above (rows marked "done, in simulation" count as done).

## What we need from the mechanical team

For the URDF/Xacro (III.1 to III.4) and the controller models (IV.9, the stability margin of I.5):

- the SolidWorks assembly, and a STEP export of the simplified body; the SolidWorks-to-URDF export or the parts as meshes
- the mass of each rigid body, its centre of mass and its inertia tensor, and the whole chair's centre of mass empty and with a rider at 150 kg
- track geometry: length, width, belt pitch, ground contact length, the angle of the sloping ends, sprocket radius, how far the tracks lower and raise, and the stroke and speed of the lift
- wheel size, number and arrangement, and how the wheels and the tracks share the load
- the articulated mechanism: joint axes, limits, speeds and the order in which it moves
- motor curves: torque against speed, stall and peak torque, peak and continuous current, gear ratio, efficiency, thermal limit, and the driver's command interface
- the battery: voltage, capacity, mass and where it sits
- contact data: the friction of the tracks and wheels on stair nosings, tiles and ramps
- the specified top speed, acceleration, turning radius, the staircase sizes the chair is designed for, and the height and tilt at which each sensor is mounted
- how the hardware emergency stop and the motor-power isolation are wired, and what signal the software may read from them

## Hardware dependencies

Nothing below exists for us yet. Each blocks the rows named.

| Needed | Blocks |
|---|---|
| The chair, or at least a test rig with its drives | VII.1, VII.2, VII.4, all of Phase VIII |
| 3D lidar | V.1, V.13, VIII.10 |
| RGB-D camera (a real depth stream on stairs) | I.3, V.2 to V.6, VIII.13 |
| Industrial IMU and track encoders | V.7, V.8, IV.1 |
| Motor drivers, their protocol and a controller board | IV.1, IV.2, VI.11 |
| Current and temperature sensing, a BMS that reports | I.11, VI.5, VI.7 |
| Microphone array on the chair | V.9, VIII.14 |
| Embedded computer with a GPU | VII.1; the lab GPU is a stand-in |
| Hardware emergency stop and motor-power isolation | VI.3 (software side only), VII.4 |
| Test stairs, a 15 degree slope, ballast and restraints | I.6, I.7, III.10, VIII |

## Gaps that matter most

1. No real-robot hardware at all: no row of Phases VI to VIII can be "done".
2. The chair model is a placeholder: no CAD, masses, centre of mass or motor data, so the URDF, the stability margin and the MPC cannot be finished.
3. The ros2_control PID and diff drive run in Gazebo on the Xacro chair (one session); the MPC is speed only: the PID and the linear MPC speed tracker (#281) and the MPC design note (#273) are merged, run once each in Gazebo, and there is no stair MPC.
4. Stairs: real-frame detection is weak (6 of 12 stair frames, segmentation IoU 0.34 on unseen walks, the depth reader off by default) and the long-flight descent depends on an oracle.
5. Payload and slope: the 15 degree slope and its route check (#283, #291) and the payload option (#282) are merged; the slope is crossed in one noise-free run without a rider, and with 100 or 150 kg the tip-over margin stops the chair at its foot, with placeholder masses.
