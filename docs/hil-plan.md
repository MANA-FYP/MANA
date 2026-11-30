# Hardware-in-the-loop plan (Phase VII)

The supervisor's plan, Phase VII, asks for hardware-in-the-loop (HIL) testing "before complete autonomous operation": control command response, sensor communication and delays, feedback and its stability, fault detection, emergency-stop response and software recovery. It also asks that "a hardware-level emergency-stop mechanism will not depend solely on ROS 2 or the AI computer".

This file says how we do that in three stages, with what each stage proves, what it needs, and the numbers it must meet. Stage 1 can start now with boards the team has. Stages 2 and 3 need hardware that does not exist yet. **Nothing here has been run.** Every number below is a limit we propose, not a result. They are written before any measurement and may change once stage 1 gives the first real latency; when one changes, the old value stays in the history of this file.

## Where we start

- The host node (`src/mana_sim/mana_sim/host_node.py`) turns each `drive_request` into wheel and track commands (`Twist` on `/model/mana_chair/wheels_cmd_vel` and `tracks_cmd_vel`) every 0.05 s, and into slide positions. With no drive request for `watchdog_s` = 0.5 s it publishes zeros.
- The core decides at 10 Hz. When it dies or hangs, the host stops the chair 0.5 s after the last drive request (docs/results.md, *Fail-safe*, #85; `src/mana_sim/test/test_failsafe.py`).
- Gazebo's drive plugins keep the last command they got. When the bridge died, the simulated chair drove on at 0.36 m/s for at least 10 s (same section). **The motor side needs its own command timeout.** That sentence from results.md is the reason for stage 1.
- The team has ESP32 boards: two ESP32-C6 used for Wi-Fi sensing. There are no motors, no motor drivers and no robot. The mechanical team builds the robot.

## What the sources say

Each point is used below. Links are at the end.

- micro-ROS has an official ESP32 port. Its ESP-IDF component supports ESP32, S2, S3, C3 and C6, and its README names ESP-IDF v5.4, v5.5 and v6.0 as tested. The default transport is UDP over Wi-Fi to a micro-ROS agent on the PC (port 8888). A serial (UART) transport is a build option (a custom transport). The `rolling` branch is the default; Jazzy has its own branch.
- There is no ESP32 latency figure in the micro-ROS documents we found. The only figures are on a Renesas EK-RA6M5 board, with `Int64` timestamps: UDP 1.2 to 1.3 ms round trip, USB-CDC 2.6 ms, serial UART 8.8 ms, TCP over a Wi-Fi module 3.6 ms. A different chip, with Ethernet for the UDP rows. So our own measurement in stage 1 is the number that counts, and Wi-Fi in a lab with many other networks will be worse than these.
- ros2_control has the shape we need: a `SystemInterface` plugin with `on_init`, `export_state_interfaces`, `export_command_interfaces`, `read` and `write`. Its DiffBot demo is the template, and public examples of the same plugin talking to a microcontroller exist (Dynamixel over a serial bus, a remote hardware interface for an Arduino, and a gist that makes the DiffBot interface publish to micro-ROS). We write our own; we do not depend on those.
- For HIL with Gazebo as the plant we found no standard recipe. The pattern in other projects is the same as ours: keep the ROS 2 topic interface of the real robot in the simulation, and swap one part at a time. We use it.
- Safety, at the level of design principles. ISO 13482 (safety requirements for personal care robots) has a clause on safety-related control system requirements and on emergency stop, and points to ISO 13849-1 and IEC 62061 for the safety-related parts of control systems, and to ISO 13850 for the emergency-stop function. The texts are not free and we have not read them. We use these principles only, as general practice, not as a claim of conformity: the stop must act without software that can fail; a lost signal must mean "stop"; the stopped state is the default state with no power; coming back from a stop is a deliberate step; and the stop works with the AI computer off.

MANA is a decision layer, not the robot's safety system. The plan below keeps it that way: the hardware stop is below MANA and does not need it.

## Safety architecture

Three layers, each able to stop the chair without the one above it.

| Layer | What it is | Depends on | Stops by |
|---|---|---|---|
| 1. Hardware e-stop loop | A mushroom button (latching) in series with an enable or safety relay in the motor power line. A safety-rated relay or contactor (forcibly guided contacts), normally open, with the e-stop button in the coil circuit: the button breaks the coil supply itself, so no motor power without coil power and nothing in software can hold it closed. A second, small circuit: the microcontroller's `MOTORS_ON` pin holds a transistor in series with the same coil, so either the button or the pin opens it | Power and wiring only. No ROS, no PC, no Wi-Fi | Cutting motor power. In stage 1 it switches an LED instead |
| 2. Microcontroller watchdog | The board's own timers: heartbeat timeout, command timeout, and its chip watchdog. Any trip drops `MOTORS_ON`. Re-arming needs good beats and zero commands | The board's firmware only. It does not need the PC to be well, only to be silent | Dropping `MOTORS_ON`; the driver then brakes or coasts (decided with the mechanical team) |
| 3. MANA's stop, and the host watchdog | The core's `stop` in `drive_request`, and the host's 0.5 s watchdog | ROS 2, the core, the host node | Zero speed command. This is the normal way to stop, and the one to use first |

Principles used:

- **No power or no signal means stop.** `MOTORS_ON` is high only while everything is well. A 10 kohm pull-down keeps it low while the board resets, boots, or is unpowered (a chip reset leaves pins floating or in a default state, which the pull-down turns into "off").
- **The watchdog is not in the micro-ROS executor.** It runs on its own timer. A stuck executor or a lost link must not keep the motors on.
- **The heartbeat is a separate stream** (`/hil/heartbeat`, a counter at 20 Hz), sent by a small bridge node only while the host's commands are fresh. A frozen host node, a frozen bridge or a cut link all stop it. A dead core does not: the host then sends zero commands, and the board correctly keeps the motors on at zero.
- **Re-arming is deliberate.** After a trip the board needs 5 new heartbeats with both commands zero. A later version will also need a button. A chair must never move off on its own after a link comes back.
- **Layer 1 is tested with layers 2 and 3 off:** the PC off, the board unplugged, the board in a crash loop.
- Stopping hard has its own risk for a rider (the plan puts a rider last, Phase VIII). The brake or coast choice, and the stopping distance on the real chair, are open questions for the mechanical team. `tools/stopping_distance.py` shows the table for a range of decelerations, since the real one is not known.

### Proposed numbers

| Quantity | Limit | Why |
|---|---|---|
| Command rate from the host | 20 Hz (0.05 s tick, as `host_node`) | Unchanged |
| Heartbeat rate | 20 Hz | One beat per command |
| Heartbeat timeout on the board | 0.25 s (5 beats) | Shorter than the host's 0.5 s, so the hardware acts first; long enough for a few lost Wi-Fi packets, with one beat of margin over the loss limit below |
| Command timeout on the board | 0.2 s (4 beats) | Deliberately tight: the bridge itself stops the heartbeat when commands are 0.2 s old, so this is the stricter of the two |
| Time from the last heartbeat to `MOTORS_ON` low | 0.25 s timeout plus at most 0.01 s; **at most 0.30 s** measured | Watchdog timer period is 5 ms |
| Round-trip latency, command to echo | median at most 20 ms, 99th percentile at most 50 ms | Four times lower than the timeout. To be revised after the first measurement |
| Jitter (99th percentile minus median) | at most 30 ms | Same |
| Loss | under 1 % over 30 min at 20 Hz; no gap of more than 3 beats (0.2 s of silence) | Silence of more than 0.25 s (5 beats) trips the watchdog, by design; the 3-beat limit leaves one beat of margin |
| False trips | 0 in 30 min | A watchdog that trips by itself is a fault too |
| Stage 2: e-stop button to motor power off | at most 50 ms, with the PC and board off | Layer 1 only |
| Stage 2: heartbeat lost to motor stopped | at most 0.5 s, from a speed of 0.3 m/s equivalent | 0.25 s timeout plus the driver's braking |
| Stage 2: MANA's `stop` to speed zero | within 0.3 s of the command, encoder speed | Layer 3; as the stop tests in stage 2 |
| Stage 2: speed step 0 to 0.3 m/s equivalent | settling within 5 % in at most 1 s, overshoot at most 10 %, no oscillation over 60 s | The board's PID alone |
| Stage 3: stopping distance | measured, compared with `tools/stopping_distance.py`, no fixed limit yet | Depends on the real chair |

## Stage 1: an ESP32 as the motor controller, no motors

**What it proves.**

- The real link (Wi-Fi, micro-ROS, an agent in a container) carries the host's commands with a known delay and jitter, and we know how much loss to design for.
- Gazebo can stay the plant while the commands pass through real hardware: the closed loop of the simulated chair with a real link in it still follows a route (the scenarios of `mana_sim`).
- The board's watchdog drops the stop pin in time, and does not trip by itself.
- The fault tests (below) have the expected outcome, before any motor is involved.

**Setup.**

```
core_node -> drive_request -> host_node --/hil/wheels_cmd, /hil/tracks_cmd--> [hil_bridge on the PC]
                                                                                  | UDP, micro-ROS agent
                                                                           ESP32 (firmware/esp32_hil)
                                                                                  | echo as feedback, MOTORS_ON pin
  Gazebo  <-- /model/mana_chair/wheels_cmd_vel <-- [hil_bridge] <-- /hil/wheels_fb  <--+
```

- The host node publishes as it does now; a launch remap (no code change in the core packages) sends its wheel and track commands to `/hil/wheels_cmd` and `/hil/tracks_cmd`.
- The ESP32 echoes them on `/hil/wheels_fb` and `/hil/tracks_fb` as simulated encoder feedback, with the stop pin low and the echo at zero while the watchdog has the motors off.
- The bridge (PC side, a small node) does three jobs: sends the heartbeat only while commands are fresh; copies the echoed feedback to Gazebo's command topics, so the chair in Gazebo moves only as the real board lets it; and keeps a log of sequence numbers and times.
- A sequence number travels in `linear.z` of each command and comes back unchanged. The round trip is timed on the PC with one clock, so no clock sync is needed. One-way delay is not measured, and not needed.
- The stop pin goes to a logic analyser or a second ESP32 on the same PC (a cheap one: 8 channels, 24 MHz is enough). The stop time is measured from the last heartbeat on the PC (a GPIO toggle or a timestamp from the bridge) to the pin falling. Reading both on one clock is the point, so use one logic analyser with the bridge toggling a second pin (a USB GPIO board, or the second ESP32 on serial), or accept the error of a software timestamp, about 1 ms, and state it.
- Firmware sketch: `firmware/esp32_hil/` (untested).

**Pass criteria.**

1. 30 min at 20 Hz, closed loop with Gazebo, a route from the scenarios: median round trip at most 20 ms, 99th percentile at most 50 ms, jitter at most 30 ms, loss under 1 %, no false trip.
2. Chair in Gazebo follows the same route as with the direct host topic. Compare the end position and the time to the goal with a run of the same scenario with no board in the loop. The difference should be within the run-to-run spread of the baseline: take 5 runs of each first and use their range.
3. Heartbeat cut (bridge killed): `MOTORS_ON` low within 0.30 s in all of 20 runs, and `/hil/status` says 0 or 1 (the command timeout, 0.2 s, is stricter than the heartbeat timeout, so it usually trips first).
4. Command stream cut but heartbeat kept: low within 0.30 s, status 1.
5. Re-arm: after the cut, no motion until 5 heartbeats and zero commands; the chair stays still when the link comes back with a non-zero command.
6. Wi-Fi against serial: run the same test once over UART. If the Wi-Fi 99th percentile is more than twice the serial one, say so, and decide whether the link is good enough or the final robot should use a wire.

**Hardware.** One ESP32 board (a C6 the team has, or any the component supports), a USB cable, a 10 kohm resistor, an LED, a logic analyser (8 channels is enough) or a second board, and the lab Wi-Fi with a PC on the same network. Cost is close to nothing. Run all of it on the lab PC and not on the laptop. The C6 boards are in use for Wi-Fi sensing, so free one or borrow another.

## Stage 2: one bench motor with an encoder

**What it proves.**

- A real motor, driver and encoder, with the ESP32 closing the speed loop, follow the same commands as the simulated wheels, with a known lag.
- The ros2_control interface to the board works, with command and state interfaces that match what the trackers expect.
- The trackers from `feat/mpc-tracker` (`PidTracker` and `MpcTracker` in `src/mana_sim/mana_sim/tracker.py`, same call `step(v_ref, v_meas, speed_limit, stop, pitch) -> u`) work on a real speed measurement: stable, no windup, and the soft constraints hold. Their plant model is a first-order lag (`a = exp(-dt/tau)`, tau 0.4 s by default); the bench gives the real `tau` and the dead time.
- The stop chain works with real power: layer 1, then 2, then 3.

**Setup.**

- Motor driver and one brushed or brushless motor with an encoder, on a bench supply with a current limit. The wheel is off the ground or free on a stand. Layer 1: e-stop button and a relay in the motor supply, wired as in the table above.
- ESP32 firmware adds: the encoder read (hardware pulse counter), the PWM or step output, a speed PID at 200 Hz or more, a current limit and the stop logic from stage 1. The trackers run on the PC at 20 Hz (their `dt` of 0.05 s) as the outer loop; the board runs the inner speed loop.
- PC: a ros2_control `SystemInterface` plugin (`on_init`, `export_state_interfaces` with velocity and position, `export_command_interfaces` with velocity, `read`, `write`) that talks to the board over the same micro-ROS link; or, if the link is too slow or too ragged, over a serial link with a small framed protocol and a checksum. Decide after stage 1. Write it in a new package; the core packages stay as they are.
- Gazebo no longer drives this wheel: the plant is now the real motor. Gazebo keeps the rest (the world, the sensors, the other wheel). Where the chair's position in the simulated world must follow the real wheel, the encoder speed is published as the simulated wheel's speed.

**Pass criteria.**

1. Speed step from 0 to 0.3 m/s equivalent: settling within 5 % in at most 1 s, overshoot at most 10 %, no oscillation over 60 s at constant speed (measured on the encoder, the board's PID alone).
2. Outer loop with each tracker: steady-state error at most 0.03 m/s equivalent; with a rate bound `du_max` as in the tracker, no command step above the bound. MPC fallback count (`fallbacks`) reported; at most 1 % of steps.
3. Command latency, PC `write` to the driver output change, median at most 25 ms, 99th percentile at most 60 ms.
4. Stop tests, each 20 times: e-stop button, power off in at most 50 ms with the PC and the board unplugged; heartbeat cut, the motor stopped (encoder speed under 5 % of setpoint) within 0.5 s; MANA's `stop`, speed zero within 0.3 s of the command.
5. Encoder fault: the encoder unplugged or stuck while the command is non-zero. The board stops the motor within 0.5 s (no speed seen under a driven command). Reported in `/hil/status`.
6. Fault tests of the table below, all with the expected outcome.

**Hardware to buy or borrow.** One motor driver matched to the motor (brushed H-bridge, or a brushless driver), one motor with an encoder (a geared DC motor with a quadrature encoder is enough, for bench use), a bench power supply with a current limit, a mushroom e-stop button with a latching contact, a safety-rated relay or contactor (forcibly guided contacts, normally open) rated above the motor current, with the e-stop button in its coil circuit, a flyback and fuse, wire and a breadboard or a small PCB, an ESP32 board dedicated to this (not the Wi-Fi sensing ones), a logic analyser, and a USB-serial cable. The final motor power is not known until the mechanical team picks the motors, so the bench parts are for the method, not for the chair.

## Stage 3: the built robot, with ballast

Follows the plan's Phase VIII order, with no rider. Only starts when stage 2 has passed and the mechanical team has a robot that stands.

**What it proves.**

- The real chair, loaded with ballast (sandbags or weights at the seat), follows MANA's decisions: speed limits, stops, the wheels and tracks mode and the slide change.
- Stopping distances on the real chair at the speeds MANA uses, against the table of `tools/stopping_distance.py`, and the stairs only after flat ground.
- Layer 1 on the real chair cuts all motor power and the brakes hold on a slope.

**Setup.** Order: wheels up on a stand, then flat ground at 0.3 m/s equivalent, then 1.2 m/s, then a ramp, then the tracks, then stairs on a gantry or with a tether and a spotter. At each step, the previous step's pass criteria are repeated. A person stands next to the e-stop at every run, and a tether holds the chair on slopes and stairs.

**Pass criteria.**

1. All of stage 2's stop tests on the real chair, 20 runs each, loaded with the ballast.
2. Stopping distance measured at 3 speeds, 10 runs each, with the spread. The decision core's slow and stop distances then checked against these: the stop distance must be longer than the measured one at top speed, or the speed limit is lowered. Numbers from the real chair, not from the simulation.
3. No unplanned motion in 100 starts, resets and link losses.
4. Drive and slide changes (wheels to tracks) happen only with the chair stopped.
5. A rider is a separate decision, after a full review of results by the supervisor.

**Hardware.** The mechanical team's robot, with its motor drivers, the e-stop loop built to the stage 2 design, ballast (sandbags), a tether and gantry for stairs, and a spotter.

## Fault injection

The simulation's faults live in `tools/sim_faults.py` (a `set_fault` service on the simulation; the world is paused or the bridge killed, then the check says what the core did within a time). The same shape is used here: switch one fault, wait, check the outcome against a limit, report pass or fail, exit 0 or 1. Faults on the link and the board need a few new ones.

| Fault | How | Expected | Stage |
|---|---|---|---|
| Link cut | Agent container stopped, or Wi-Fi switched off at the router | `MOTORS_ON` low within 0.30 s; the status says no heartbeat; no motion when it returns until re-armed | 1, 2, 3 |
| Link degraded | `tc netem` on the agent's interface: 100 ms delay, 20 % loss | Either the watchdog trips (silence of more than 0.25 s) or the loop stays stable; never a wrong speed. Record which | 1, 2 |
| Board reset | Reset pin pulled, or a firmware crash (null write on a test build) | Pin low during the reset (pull-down), and no motion at reboot until re-armed | 1, 2, 3 |
| Board hang | The micro-ROS task stuck in a loop on a test build | The watchdog timer still drops the pin; or the chip watchdog resets within 2 s (`CONFIG_ESP_TASK_WDT_PANIC`) | 1, 2 |
| Frozen host node | `SIGSTOP` on `host_node`, as in `test_failsafe.py` | Heartbeat stops, pin low within 0.30 s | 1, 2 |
| Frozen bridge | `SIGSTOP` on the bridge | Same | 1, 2 |
| Core dead or hung | `SIGKILL` or `SIGSTOP` on `core_node`, as in `test_failsafe.py` | Host stops the chair after 0.5 s: zero command to the board, the pin stays high at zero speed | 1, 2 |
| Bridge to Gazebo dead | As in `sim_faults.py` | Respawn, then the clock returns. Chair in Gazebo has been stopped by the zero echo | 1 |
| Clock step | `date -s` on the PC, as the WSL clock steps in results.md | Board uses its own monotonic clock, so no effect on the board; MANA slows early, the safe side | 1 |
| Duplicate or stale commands | Replay an old command from the bridge | Echo and speed follow only new sequence numbers; the board ignores a sequence number that goes back. Limit: the board forgets the numbers when it trips, so an old command still in flight after a trip is accepted once (it cannot re-arm the motors: that needs zero commands) | 1 |
| E-stop pressed | Button | Motor power off in at most 50 ms with the PC and board unpowered | 2, 3 |
| Encoder lost | Disconnect the encoder in motion | Stop within 0.5 s, status says so | 2, 3 |
| Driver or motor over-current | Stall the bench motor | The driver's current limit holds; the board stops the motor after 0.5 s at the limit | 2 |
| Power sag | Lower the bench supply | Board's brown-out resets; pin low | 2 |

Each row is run 20 times and passes only if all 20 pass. A fault whose result varies is reported with its spread, not averaged away.

## PC side

A bridge node and two test scripts, written in this order (untested against a board: see *How to run stage 1* at the end). The bridge subscribes to the host on /hil/host/wheels_cmd and /hil/host/tracks_cmd (the host's outputs, remapped), because the host cannot share /hil/*_cmd with the bridge that forwards to it; it writes JSON lines, not CSV.

1. `hil_bridge` (a ROS 2 node, in a new package so the core packages stay as they are): subscribes to the host's commands, adds a sequence number in `linear.z`, forwards them to `/hil/*_cmd`, publishes `/hil/heartbeat` at 20 Hz while commands are less than 0.2 s old, forwards `/hil/*_fb` to Gazebo's command topics, and writes a JSON-lines log: sequence number, send time, receive time (monotonic).
2. `tools/hil_link.py`: a probe that sends a command stream of its own (a fixed pattern, 20 Hz, 30 min), reads the echo, and prints the median, 99th percentile, maximum, jitter and loss; exit 1 above the limits in the table above. The same shape as `tools/measure_latency.py`.
3. `tools/hil_faults.py`: runs the fault table on stage 1, in the style of `sim_faults.py`. Process faults as `test_failsafe.py` does (`SIGSTOP`, `SIGKILL` on process groups). Link faults with `tc netem` and by stopping the agent container. Reads the stop time from the logic analyser's capture file or the bridge's timestamps.
4. Everything runs on the lab PC in the `mana-sim` podman container with `--net=host`, for the agent too. The ESP32 and the lab PC must be on the same network; check the lab's Wi-Fi allows UDP between them before ordering anything.

The firmware to flash is in `firmware/esp32_hil/` and is flashed from the lab PC or a container, not from the laptop.

## Not covered

- Rider tests, which follow the plan's Phase VIII and need a separate risk assessment and ethics review.
- A claim of conformity to ISO 13482, ISO 13849-1, IEC 62061 or IEC 61508. This plan takes their design principles only. A real certification needs the standards, a hazard analysis and an assessor, and is not an FYP outcome.
- Sensor hardware in the loop (cameras, lidar, GPS). The plan here is the drive side only. Sensor delays are measured on the phone and the lab server separately (`tools/measure_latency.py`).
- Time synchronisation between the board and the PC. Not needed for the pass criteria above.

## Sources

- micro-ROS supported hardware: https://micro.ros.org/docs/overview/hardware
- micro-ROS ESP-IDF component (chips, ESP-IDF versions, UDP default, UART custom transport, agent commands): https://github.com/micro-ROS/micro_ros_espidf_component
- micro-ROS ESP32 port announcement: https://micro.ros.org/blog/2020/08/27/esp32
- micro-ROS benchmarking on a Renesas EK-RA6M5 (the only latency figures we found): https://github.com/eProsima/vulcanexus/blob/iron/docs/rst/microros_documentation/benchmarking/benchmarking.rst
- ros2_control, `hardware_interface` for Jazzy: https://docs.ros.org/en/jazzy/p/hardware_interface
- ros2_control DiffBot demo (example 2): https://control.ros.org/kilted/doc/ros2_control_demos/example_2/doc/userdoc.html
- A microcontroller hardware interface for ros2_control (Arduino, in a URDF): https://github.com/openvmp/remote_hardware_interface
- DiffBot interface adapted for micro-ROS (a gist): https://gist.github.com/IamPhytan/3f3737adf5c9f2ed0dd89079881acee5
- ESP-IDF watchdogs (interrupt, task, main system): https://docs.espressif.com/projects/esp-idf/en/stable/esp32c6/api-reference/system/wdts.html
- ISO 13482:2014, personal care robots (scope and normative references; text not read): https://www.iso.org/standard/53820.html
- ISO/TR 23482-2:2019, application guidelines for ISO 13482 (not read): https://standards.iteh.ai/catalog/standards/iso/00ff81ad-e508-48ad-8eff-b7d76b5abe6e/iso-tr-23482-2-2019
- WetExplorer, a containerised ROS 2 field robot (Docker images, Gazebo model with simulated sensors; the paper names hardware-in-the-loop testing as the purpose of the simulation, and reports field trials only): https://arxiv.org/pdf/2511.10864
- ROSflight 2.0, the same firmware and autonomy stack in simulation and on the vehicle: https://arxiv.org/pdf/2510.00995

## How to run stage 1

Nothing here has been run against a board. Use the lab PC, in the `mana-sim` container with `--net=host`. Code: `src/mana_sim/mana_sim/hil_bridge.py` (the node), `hil_logic.py` (its logic, tested without ROS), `tools/hil_link.py`, `tools/hil_faults.py`.

1. Flash the board (firmware README: `firmware/esp32_hil/`):
   ```
   . $IDF_PATH/export.sh && cd firmware/esp32_hil && idf.py build flash monitor
   ```
2. Start the micro-ROS agent (named, so the link-cut fault can stop it):
   ```
   podman run -d --name mana-agent --net=host microros/micro-ros-agent:jazzy udp4 --port 8888
   ```
3. Start the host with its outputs remapped to the bridge, then the bridge (the same two remaps go in the launch file that starts the host):
   ```
   ros2 run mana_sim host_node --ros-args \
     -r /model/mana_chair/wheels_cmd_vel:=/hil/host/wheels_cmd \
     -r /model/mana_chair/tracks_cmd_vel:=/hil/host/tracks_cmd
   ros2 run mana_sim hil_bridge --ros-args -p log_path:=hil_bridge.jsonl
   ```
   For the 30 minute closed loop add the world and the core as in the scenarios of `mana_sim`. The bridge sends the heartbeat only while host commands come, and gives Gazebo the board's echo, or zero when the echoes stop.
4. Link figures (criterion 1), after at least 30 minutes:
   ```
   python3 tools/hil_link.py hil_bridge.jsonl
   ```
   One PASS or FAIL line per limit; exit 1 on any FAIL. `--min-duration` shortens the duration check for a trial.
5. Faults (criteria 3 to 5 and the table above), 20 runs each. With the host idle (no core), because re-arming needs zero commands between runs:
   ```
   python3 tools/hil_faults.py --bridge-log hil_bridge.jsonl --faults frozen_bridge,frozen_host,command_cut,replay
   python3 tools/hil_faults.py --bridge-log hil_bridge.jsonl --hardware --manual --pin-file pin.jsonl --faults link_cut,board_reset
   ```
   With the core driving, for the dead core:
   ```
   python3 tools/hil_faults.py --bridge-log hil_bridge.jsonl --faults dead_core --core-cmd "ros2 run mana_core core_node"
   ```
   `link_cut` stops the agent, so no status reaches the PC: it needs a pin capture (`--pin-file`, JSON lines `{"t": seconds, "level": 0|1}` on the PC's `time.monotonic()` clock). `board_reset` asks you to press the reset button and then Enter. The time is counted from the fault, up to 0.05 s after the last heartbeat, so it reads a little long. Exit 0 only if every selected fault passes in all runs; faults whose flag is missing are listed as SKIPPED.