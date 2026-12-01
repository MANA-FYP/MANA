# Software requirements and system specification

The supervisor's development plan lists a "user requirements and system specification document" as a final deliverable. This is the software half of it: what MANA must do, how it is checked, and what it talks to. The mechanical and electrical half belongs to the mechanical team. The plan, item by item, is in `docs/plan-traceability.md` (#278); this page does not repeat it, and section 6 only links the two.

Written on 29 November 2026 against `main` at commit `4108b15`.

**Status, plainly.** Nothing has run on robot hardware. Every result named here comes from the scripted world, Gazebo Harmonic with a placeholder chair that we wrote, recorded data, or a phone walk. "Merged" means it is on `main` with a test or a measured result. "In review" means an open pull request or a pushed branch, and counts for nothing until it merges.

## 1. Purpose, scope, users and hosts

### 1.1 Purpose

MANA is a decision layer for assistive devices. It reads reports from sensors and from the user, checks how far each can be trusted at that moment, and gives the device one safe drive request and the user one clear message. The first device it is built for is the plan's stair-climbing chair; the same layer runs on a phone for a person walking with a smart cane or a phone alone.

### 1.2 Scope

| Ours (software) | The mechanical team's |
|---|---|
| The decision core: wheels or tracks, speed, stop, mobility state | Chassis, tracks, wheels, articulated mechanism, seat, payload structure |
| Perception that feeds it (3D camera, camera, lidar, IMU readers, detector) | Choice and mounting of the real sensors; their drivers |
| Position, connectivity, voice, messages and the supervisor's views | Motors, drivers, gearboxes, encoders, battery and BMS |
| The simulation (ROS 2, Gazebo) and its placeholder chair | The CAD, masses, centre of mass, motor curves, deceleration |
| The host contract: what a host's controller must do with a drive request | The hardware emergency stop and motor-power isolation, which must not depend on ROS 2 |

What the software needs from the mechanical team, before it can stop guessing: the CAD export, the masses and centre of mass, the real braking deceleration, the sensor mounts, and the motor and battery signals the health report reads.

### 1.3 Users

| User | What they need from the software |
|---|---|
| Person with reduced mobility, riding the device | To be stopped before a hazard; to be told why; to say "stop" and be obeyed; to take control and still be protected |
| Person with reduced vision, walking with a cane or phone | A spoken stop and a spoken direction early enough to act on; no camera needed to be told a person is near |
| Carer | A read-only view of the status; no command from it |
| Operator (the team, the supervisor) | The decision and its reason in a log; tests and a simulation that anyone can run |

### 1.4 Hosts

A host is anything that takes a `DriveRequest` and moves or advises a person: the chair (in Gazebo, with Nav2 or a keyboard as the driver), a smart cane, or the phone demo. A host owns its own motor control. The core does not know how the host brakes; it is given the host's front, sensor positions, top speed and deceleration (`Mount`) and nothing else.

## 2. Functional requirements

Numbers FR-10 to FR-14 and FR-19 to FR-26 are the ones in `docs/coverage.md` and are kept as they are. FR-1 to FR-9, FR-11 and FR-15 to FR-18 are named only in issues and are not rebuilt here (coverage.md notes FR-4 is named in #48 without its text). New requirements continue from FR-27.

**Source:** *plan* is a functional requirement of the supervisor's plan (Phase I unless stated); *own* is ours. The committee's comments are not recorded in the repository, so none is attributed to it here.

**Status:** *merged*, *in review (#PR)*, *not started*; *simulation* means a Gazebo or scripted result only. Thresholds are the defaults in `mana_core/decision.py` (`Limits`) and were swept in simulation (`docs/decisions.md`, D8), so they are tuned for the placeholder chair.

### 2.1 Existing requirements

| ID | Requirement | Source | Acceptance | Status and evidence |
|---|---|---|---|---|
| FR-10 | The core takes position and link reports and acts on them. | own | No position from GPS or the lidar map for more than 2.5 s, or no alert link: speed limit 0.3 | Merged. `tests/test_decision.py`, #41 In review: a GPS trust score with hysteresis and a position bound for the phone's position switch (#289). |
| FR-12 | The system detects objects in the camera image. | plan (V, obstacle recognition) | Fine-tuned YOLO26s on SANPO: AP50 0.81 people, 0.74 vehicles (results.md, issue #49) | Merged. `tests/test_detection.py`, #40. The fine-tuned model exists in results.md but is not in the chair node or the phone node, which still run the zero-shot model |
| FR-13 | The detector is fine-tuned on our classes. | own | As FR-12 | Open (issue #49): the fine-tuned model exists in results.md but is not in the chair node or the phone node |
| FR-14 | The ground (level, ramp, stairs up and down, curb, drop) is read from the camera and the 3D camera. | plan (I, detect hazardous terrain) | In Gazebo's route, all pass marks of the ground scenarios. On 28 real phone frames the depth reader took 3 of 14 level floors as level and 3 of 12 stairs as steps, so it is off by default on the phone | Merged (#39); issue #38 open. The camera's ground classifier is not trained |
| FR-19 | Position moves from GPS to the lidar map within 2 s, and back. | own | Within 2 s in 12 of 13 Gazebo runs; the one failure is unexplained (results.md, #42) | Merged, simulation. `mana_position` tests, #42 In review: a floor estimator from air pressure (#290). |
| FR-20 | The alert link moves from Wi-Fi to Bluetooth with no alert lost. | own | Scripted Wi-Fi drop: all marks met in 186 of 200 noisy runs, no mishap | Merged. `mana_connectivity` tests, #44 |
| FR-21 | Command words are recognised offline. | plan (voice) | BC-ResNet-8: 92.7 % of commands right at 10 dB of noise, "stop" missed 1.7 %, 51 of 6,931 other words heard as "go". Vosk: 97.2 % clean | Merged for the phone (the work of issue #46; the issue is still open, as in `docs/coverage.md`). Not on a chair microphone |
| FR-22 | The user hears one message at a time, most urgent first. | own | An urgent message interrupts; one message each `message_gap_s` (1.5 s) | Merged. `tests/test_messages.py`, #48 |
| FR-23 | A carer sees the status and can send no command. | own | The view's endpoints accept no command | Merged. `tests/test_caregiver.py`, #50. No number applies |
| FR-24 | A Gazebo world with a test host runs the core. | plan (III, Gazebo environment) | 43 of 44 pass marks met in Gazebo, in eleven scenarios | Merged, simulation. `mana_sim` tests, #13, #16 |
| FR-25 | On stairs going down the device stops at the top and asks; it goes down on tracks only after the user says yes. | own | Scripted: all marks in 200 of 200 noisy runs. Gazebo: down a 12-riser flight after a yes, with a perfect classifier standing in for the second sensor | Merged, simulation. #52 |
| FR-26 | An if-else baseline gives a comparison for the core. | own | Compared in 6,800 noisy runs, results.md #54. No threshold applies | Merged. `tests/test_baseline.py`, #53 |

### 2.2 Moving and stairs

| ID | Requirement | Source | Acceptance | Status and evidence |
|---|---|---|---|---|
| FR-27 | The device drives autonomously on smooth indoor floors, through corridors and doorways, round common obstacles. | plan I | In Gazebo, 24 of 24 and 23 of 24 goals reached in two sets of 6 runs of the corridor loop (Nav2 through MANA). Gazebo `level`: full speed, never on tracks | Merged, simulation. One indoor world; doors are walls to the depth reader; nothing on a real floor |
| FR-28 | The system detects and classifies staircases with 3D perception. | plan I | Real frames: depth reader 3 of 12 stairs; detector 6 of 12 with 0 false alarms in 16; segmentation IoU 0.34 on SANPO walks no model saw (results.md, #131, issue #49). No target set by the plan | Partly merged. No real 3D camera data |
| FR-29 | The system measures a flight's riser, tread, steps, slope and direction from one depth frame. | plan V | On synthetic frames, riser error 0.1 to 0.2 cm, tread 0.2 to 0.3 cm; none beyond about 1.0 to 1.4 m going down | In review (#272). The core does not use it |
| FR-30 | Wheels change to tracks before the first step, and back to wheels once the ground is level. | plan I | Tracks at least 1.5 m before the step; level (tilt under 0.05 rad, about 3 degrees) for `level_hold_s` (2.0 s) before wheels. Gazebo: tracks 1.97 m before the first step; curb 1.93 m. Back to wheels is shown in the scripted scenarios only: on the Gazebo route the next edge is in the 3D camera's reach by the time the ground has been level 2 s, so the chair stays on tracks for it (1 Dec: 18 of 18 runs, 9 on main and 9 with #356) | Merged, simulation. 3 steps of 17 cm only |
| FR-31 | A change of motion mode needs two independent sensors to agree. A stop needs none. | own | One camera alone does not change the mode; the camera's classifier and detector count as one sensor. A picture of stairs: MANA 186 of 200 runs, baseline 0 of 200 | Merged. `test_one_camera_is_not_enough_to_change_mode` |
| FR-32 | The device ascends and descends stairs under the core's requests. | plan I | Gazebo: 3-step flight up and down; 12-riser flight down, pitch up to 33 degrees. Mechanical stability is the host's | Partly merged, simulation. No stair planner or step controller; the climb is the drive plugin's |
| FR-33 | The core's decision is a named mobility state (idle, floor navigation, obstacle avoidance, stair approach, floor-to-stair, ascent, descent, stair-to-floor, emergency stop, recovery) and only allowed changes occur. | plan IV | No scripted scenario makes a change that the table forbids (`tests/test_mobility.py`); recovery lasts `recovery_s` after a stop is released | In review (#269) |
| FR-34 | The device operates on inclined surfaces up to 15 degrees. | plan I | Reaches a 15 degree slope, stops and restarts on it. No number measured | In review (#283: a 15 degree slope in the campus world and a route check; #291: the depth reader takes it for a ramp, not a step); not on `main`, where the steepest slope in any world is about 9 degrees. Ramps up to about 3 degrees are read as level; above that the core slows |
| FR-35 | The device supports a 150 kg payload and keeps its balance in acceleration, deceleration, turns and transitions. | plan I | A static tip-over margin: slow below 15 degrees, stop below 8 degrees (not on a flight of stairs). A 150 kg run has not been made | In review (#282): margin and a payload option for the simulation. Masses and centre of mass are placeholders until the CAD |
| FR-36 | The tracked drive is held on a step while the tilt is unknown. | own | IMU lost on the stairs: all marks in 200 of 200 runs. The 3D camera takes the pitch from the floor (D11) | Merged, simulation |

### 2.3 Hazards and safety

| ID | Requirement | Source | Acceptance | Status and evidence |
|---|---|---|---|---|
| FR-37 | The device stops for a drop and for an obstacle ahead. | plan I | Stops at `edge_m` 0.5 m from a drop and `obstacle_stop_m` 0.8 m from an obstacle, measured from the front of the device; slows at 2.0 m. No mishap in 6,800 noisy scripted runs. Gazebo: 0.60 m before a drop, 0.91 m before a person | Merged, simulation. Real-world: one route video caught 6 to 7 of 13 hazards, with many false alarms (measured 29 Nov, not in results.md) In review: a speed cap so the device can stop before the nearest hazard (#293). |
| FR-38 | A stop holds. | own | A stop holds 0.5 s after its hazard was last seen, and while it holds a hazard up to 0.1 m past its limit still counts (D5). After stopping within the limit, the chair moves on in none of 200 runs | Merged |
| FR-39 | The stop distance allows for the reaction and braking of the host. | own | From a frame to wheels at 0: median 116 ms, 95th percentile 150 ms, most 184 ms (laptop, 50 trials). With 1.5 m/s² or more the chair keeps 0.35 m or more from every hazard in the table (results.md, #84). The real deceleration is not measured, so this holds only for the assumed one | Merged, simulation In review: the stopping-distance speed cap (#293). |
| FR-40 | A single sensor that sees a step at the edge stops the device. | own | Stops at `edge_m`; the user may choose tracks to cross (D4). Scripted `dark_stairs` and `dark_curb`: 200 of 200 | Merged |
| FR-41 | The core ignores reports that are old or doubtful, and slows down when the ground sensors are not available. | own | Older than 0.5 s or trust under 0.5: ignored. With no ground sensor: speed limit 0.3 ("Ground sensors not available, slowing down") after 0.50 s in 4 of 4 runs | Merged |
| FR-42 | The device slows down until each ground sensor has reported once, and when the 3D camera (the only sensor that sees a drop) is blind or gone. | own | Speed limit 0.3 until all `ground_sensors` have reported (D10); on a host with a 3D camera, also with no fresh, trusted report from it, in manual mode too | Merged |
| FR-43 | Wheel slip changes the device to tracks. | own | Gazebo `wheel_slip` fault: tracks. No friction calibration exists | Merged, simulation |
| FR-44 | The user is told which way is open when the way ahead is blocked. | own | "Way ahead blocked. Open to your right." from three corridors as wide as the device | Merged (#254) |
| FR-45 | A person sensed by Wi-Fi slows the device and never stops it. | own | Scripted, and 0.99 right on a person in zone 1 against 0.71 for the signal strength alone (ESP32-C6 boards, one office, held-out sessions) | Merged in the core (D15). Not wired to a chair |
| FR-46 | Warning sounds (sirens, horns) are detected. | own | EfficientAT-mn10 on UrbanSound8K: siren precision 95 %, recall 79 %; horn 73 % and 75 % | Phone only. The report to the core is not made (issue #47). Not started for the chair |

### 2.4 Voice, control and health

| ID | Requirement | Source | Acceptance | Status and evidence |
|---|---|---|---|---|
| FR-47 | A spoken or button "stop" is obeyed at any trust and holds until a trusted "go". | plan I | Gazebo `stop`: stopped 0.20 s after the command, moving 0.20 s after go. "Stop" missed 1.7 % at 10 dB of noise. 51 of 6,931 other words heard as "go" | Merged, simulation. Phone microphone only |
| FR-48 | The user can take manual control, and MANA's safety stops still apply. | plan I | Manual mode sits below drop, obstacle and stairs down: Gazebo `manual_drop`, MANA stops 0.88 m before the drop where the baseline goes over (200 of 200 against 32 of 200) | Merged, simulation |
| FR-49 | The user can ask MANA why it stopped, what is ahead, the mode and the battery, offline. A question never changes the mode, the speed or a stop. | plan V | `tests/test_assistant.py` on the branch. No recognition rate is measured for questions | In review (#270) |
| FR-50 | The device reports battery charge, motor fault, motor temperature and overcurrent; a fault or overcurrent stops it, a hot motor or a battery under 10 % slows it, and a battery under 20 % is told once. | plan I | Health report older than 2.5 s is ignored. The thresholds (0.2 and 0.1 of charge) are defaults, to be set from the real battery and motor data | In review (#271). No battery or motor signal exists to read, only a simulated one |
| FR-51 | If the core, a perception node, the position or link node, or the clock fails, the device ends up in a safe state. | plan VI | Host stops 0.50 s after the last drive request (4 of 4 runs); ground reports age out in 0.50 s; position and link in 2.5 s; the bridge to Gazebo restarts within 3 s | Merged, simulation (issue #85). The real motor controller needs its own command timeout In review: an independent output monitor that can only force a stop (#292). |
| FR-52 | The decision and its reason are logged and shown to the operator. | own | Every `DriveRequest` has a `reason` | Merged. No number applies |

### 2.5 Control and integration

| ID | Requirement | Source | Acceptance | Status and evidence |
|---|---|---|---|---|
| FR-53 | A robot description (URDF/Xacro) and ros2_control controllers run the chair in Gazebo. | plan III | The Xacro matches the model: 5 tests. Not yet spawned and driven in Gazebo | In review (#274). Placeholder shapes, not CAD |
| FR-54 | A 3D lidar option feeds mapping in the simulation. | plan V | Not run in Gazebo yet | In review (#275). The merged chair has a single-plane lidar |
| FR-55 | A terrain-aware constrained MPC tracks the path inside the core's limits. | plan IV | No number: "stable movement while minimising actuator effort, energy and tracking error" is the plan's wording. The core's stop is never softened by it | In review: the design (#273) and a speed tracker with a PID and a linear MPC (#281, synthetic comparison); not the terrain-aware MPC. needs the mechanical team's masses and motor curves |
| FR-56 | The device runs on another host with no change to the core. | own | The phone demo and the simulated chair use the same messages and the same core | Merged. Not tested on a real chair or cane |

## 3. Non-functional requirements

| ID | Requirement | Acceptance | Status and evidence |
|---|---|---|---|
| NFR-1 | **The core is the supervisor.** Every driver (the user, Nav2, a keyboard, a later MPC) is capped by the drive request. No driver can raise a speed limit or lift a stop. | `test_driver.py`, `test_autopilot_tree.py`; Gazebo `manual_drop` | Merged, simulation |
| NFR-2 | **Target: the decision for the phone must run on the phone**, so a stop does not depend on the network. On the chair the decision runs on the device; Wi-Fi loss slows it and Bluetooth carries the alerts. | Wi-Fi drop scenario as FR-20 | Not met on the phone today: the phone demo runs its decision on the lab server, so a hazard stop there needs the link; when the link goes quiet the phone itself says "Connection lost. Stop and wait." (#244). Met on the chair (merged, simulation). A version with the core on the phone is not built |
| NFR-3 | **Fail-safe times.** Host stop after the last request 0.5 s; ground, obstacle and motion reports 0.5 s; position and link 2.5 s; a clock that goes back drops what was seen. | `mana_sim` `test_failsafe.py` with real nodes killed or frozen | Merged, simulation. Measured times: results.md, issue #85 |
| NFR-4 | **The hardware stop does not depend on this software.** The software stop is in addition to the physical one, never instead. | Not ours to claim | Mechanical team (plan, VI) |
| NFR-5 | **Timing.** The core ticks at 10 Hz; the host at 20 Hz. A depth frame reaches wheels at 0 in 184 ms at most on the laptop (median 116 ms). The demo's frame to decision on the dashboard took 0.03 to 0.10 s on the lab server (5 trials). | `tools/measure_latency.py`. Not measured: the camera's own exposure, the detector path end to end, any other computer | Merged. 5 trials is few |
| NFR-6 | **Report ages.** A report older than its limit is ignored: 0.5 s for the ground, obstacle and motion reports; 2.5 s for position, link, presence, sound and health. | `test_stale_reports_are_ignored_and_the_core_slows_down` | Merged |
| NFR-7 | **Reliability under noisy inputs.** No mishap (over a drop, onto steps on wheels, into an obstacle) in noisy runs of the scripted scenarios. | 200 runs each, 6,800 in all, 0 mishaps. The noise levels are assumptions, not measurements of our sensors | Merged |
| NFR-8 | **Privacy.** Recordings show faces and hold GPS positions; they stay in `recordings/`, out of git. The demo server answers only a request with its key (`certs/access-key.txt`, not in git); a page from another site is refused. The caregiver view accepts no command. | `demo/access.py`; `tests/test_caregiver.py` | Merged. No consent form or ethics decision exists for a study with people |
| NFR-9 | **Offline operation.** Voice commands and questions need no network and no language model. | Vosk and BC-ResNet run locally; `assistant.py` reads the core only | Merged (commands); in review (#270, questions) |
| NFR-10 | **Maintainability.** Pure-Python core with no ROS in `decision.py`, unit tests for its rules (`docs/coverage.md` lists each), CI on every pull request: `ruff check .` and `ruff format --check .`, unit tests, a simulation smoke job. Mutation testing was run (#83). | CI runs on every pull request | Merged |
| NFR-11 | **Portability.** A host needs only the messages in section 4. Nothing in the core names a chair. | FR-56 | Merged |
| NFR-12 | **Honesty of results.** Every number in `docs/results.md` says what it was measured on. Numbers from papers are marked as the authors'. | Review | Ongoing |

## 4. Interfaces

### 4.1 Into the core (ROS 2, package `mana_msgs`)

Every report starts with a header (the time it was measured) and a `trust` from 0 to 1.

| Topic | Message | From | Carries |
|---|---|---|---|
| `ground` | `GroundReport` | camera, 3D camera, classifier, detector | flat, ramp, stairs up or down, curb, drop; distance and step height |
| `obstacle` | `ObstacleReport` | camera, 3D camera, lidar, detector | label, distance, bearing |
| `way` | `WayReport` | 3D camera | distance to the nearest blocking thing in the left, ahead and right corridors |
| `motion` | `MotionReport` | IMU and encoders | pitch, roll, wheel slip |
| `position` | `PositionReport` | GPS, lidar map, odometry | position, error in metres |
| `link` | `LinkReport` | Wi-Fi, Bluetooth | connected, signal strength, heartbeats missed |
| `presence` | `PresenceReport` | Wi-Fi sensing | a person is near, zone |
| `sound` | `SoundReport` | microphone (siren and horn tagger) | siren or horn, confidence, bearing |
| `health` | `HealthReport` | battery and drives | charge, fault, hot, overcurrent (in review, #271) |
| `user_command` | `UserCommand` | voice, touch, button | stop, go, left, right, speed up, slow down, yes, no, automatic, manual, wheels, tracks |

### 4.2 Out of the core

| Topic | Message | Carries |
|---|---|---|
| `drive_request` | `DriveRequest` | mode (wheels or tracks), `stop`, `speed_limit` 0 to 1 of the host's top speed, `reason` |
| `user_message` | `UserMessage` | text, priority (info, warning, urgent), whether to speak it |
| `mobility_state` | `std_msgs/String` | the named state of FR-33 (in review, #269) |

### 4.3 The host contract

A host must:
1. Obey `drive_request`. `stop` overrides mode and speed; `speed_limit` is an upper bound for every driver.
2. Stop if no request arrives within the watchdog time (0.5 s in the simulation's host). A request stamped in the future is also a reason to stand still.
3. Change mode when asked, and not move while the mode changes (the slides of the simulated chair take 2.5 s).
4. Publish what it can sense on the report topics above, and the `health` report when it has the signals.
5. Brake itself. The core knows the host's reaction time and deceleration only through `Mount`.

A host that cannot follow a speed limit, such as a person walking, gets the same request as advice, and the core adds the distance the person needs (`walker_reach_m`, 2.1 m for a drop).

### 4.4 The simulation

The sensors of the simulated chair are on `camera/image`, `depth/image`, `scan`, `imu`, `gps/fix` and `joint_states` (rates and frames in `src/mana_sim/docs/topics.md`). Every node runs on simulation time.

### 4.5 The phone demo

The phone page opens a WebSocket (`/ws/phone`) and sends its camera frames, tilt, position and spoken commands. The server runs the same core and answers with the decision and the message to speak. `/ws/dashboard` shows the decision to the operator; `/ws/caregiver` is read-only. Every route but `/static/` needs the key, and the WebSockets refuse a page from another site.

## 5. Constraints and assumptions

- **No hardware budget.** There is no chair, motor, track, lidar, RGB-D camera or industrial IMU in our hands. The sensors are simulated, or are a phone.
- **Simulation first.** ROS 2 Jazzy and Gazebo Harmonic. Work that needs hardware (a real braking deceleration, a real motor controller, a hardware stop) is named as such and not claimed.
- **Placeholder geometry until the CAD.** The simulated chair (`model.sdf`: a 25 kg chassis, four 1.5 kg wheels, two 20 kg tracks, about 73 kg without a rider) is ours, with sizes and masses that are not from CAD. Every threshold was tuned on it.
- **Assumed numbers.** The deceleration (0.5 to 3 m/s²), the noise levels of the scripted runs and the walking pace used for the phone (1.0 m/s for 1.3 s) are assumptions or taken from the literature, not measured on our devices.
- **The only real-world data is phone walks** and public datasets (SANPO, Speech Commands, UrbanSound8K, an ESP32 Wi-Fi set). The detector and the stairs readers have not seen the chair's camera.
- **Moving people and crowds, head-height obstacles, gravel, small potholes and sirens at the chair** have no rule yet (`docs/coverage.md`, limits of this version).
- **The plan's open specifications** (dimensions, speed, staircase dimensions, turning radius, endurance, ground pressure) wait for the stakeholders and the mechanical team.
- **No consultation with users or carers has taken place.** These requirements come from the plan and from our own reading, and will change once it has.

## 6. Traceability to the plan's Phase I

The plan's Phase I requirements, grouped into seven, and where each group is met. Evidence per item is in `docs/plan-traceability.md`.

| Plan Phase I requirement | Functional requirements | Where we stand |
|---|---|---|
| Operate autonomously on smooth floors, corridors, doorways and common obstacles | FR-24, FR-27, FR-37 | Partly, simulation |
| Detect and classify staircases with 3D perception; floor-to-stair and stair-to-floor transitions | FR-14, FR-28, FR-29, FR-30, FR-31, FR-25 | Partly; real-data results are poor |
| Ascend and descend stairs stably; 15 degree slopes | FR-32, FR-33, FR-34 | Stairs partly in simulation; slope in review (#283, #291) |
| 150 kg payload; balance in acceleration, turning and transitions | FR-35, FR-55 | In review (#282); not run with a payload |
| Detect nearby obstacles and hazardous terrain | FR-12, FR-13, FR-37 to FR-46 | Partly; real-world detection is weak |
| Voice interaction | FR-21, FR-47, FR-49 | Phone only; questions in review (#270) |
| Emergency stopping and manual supervisory control; battery, actuator and system health | FR-47, FR-48, FR-50, FR-51 | Stop and manual: simulation. Health: in review (#271) |

Not ours, and not traced: Phases II and VI as mechanics, structure, procurement and fabrication; the physical emergency stop and motor-power isolation.
