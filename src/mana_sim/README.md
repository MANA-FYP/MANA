# mana_sim

The Gazebo test route, the wheel-and-track test host and its sensors. The chair follows the core's
`DriveRequest` and publishes a camera, a 3D camera, two lidars (front and back, 270 degrees each: all
round the chair), an IMU, a GPS and wheel encoders on ROS 2
([docs/topics.md](docs/topics.md)), and `set_fault` switches sensor faults during a run
([docs/faults.md](docs/faults.md)). Eleven scripted scenarios play on the route in Gazebo with the
same pass marks (see below), and a smoke test runs in CI.

## Run it

Needs Ubuntu 24.04 with ROS 2 Jazzy and Gazebo Harmonic (`bash tools/setup_ubuntu.sh`).

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select mana_msgs mana_sim
source install/setup.bash
ros2 launch mana_sim world.launch.py                  # with the Gazebo window
ros2 launch mana_sim world.launch.py headless:=true   # no window
ros2 launch mana_sim world.launch.py driver:=true     # a driver steers (see below)
ros2 launch mana_sim world.launch.py panel:=true      # the supervisor's panel (see below)
```

The launch file sets the model path, starts Gazebo, bridges the chair's topics to ROS 2
(`config/bridge.yaml`) and starts the host node, `sensors_node` (transforms, `odom`, and the `motion`,
`obstacle` report), `fault_node` (the faults, and the heartbeats of the two radios), MANA's own
`position_node` and `link_node` (the `position` and `link` reports) and `depth_node` (the `ground` reports from the 3D camera). It
also unpauses the simulation, because the window sometimes starts paused. The scripted perception
stub is off; `stub:=true` starts it as well. `sensors:=false` leaves out the cameras and the lidar
(for a machine with no GPU). `depth_node` is told where the 3D camera is mounted (`frames.depth_mount()`,
tilted 0.6 rad), because it reads the ground against that height. `detector:=true` also starts
`detector_node` on the RGB camera (it needs `pip install ultralytics`; `weights:=yoloe-26n-mana.pt`
picks the open-vocabulary model); with `sensors:=false` there is no camera image for it.

Drive the chair by hand (the request must repeat: the chair stops 0.5 s after the last one):

```bash
ros2 topic pub -r 10 /drive_request mana_msgs/msg/DriveRequest \
  "{mode: 0, stop: false, speed_limit: 0.5, reason: test}"      # wheels, half speed
ros2 topic pub -r 10 /drive_request mana_msgs/msg/DriveRequest \
  "{mode: 1, stop: false, speed_limit: 0.3, reason: test}"      # tracks, 30 percent
```

To drive it with the decision core instead, start
`ros2 run mana_core core_node --ros-args --params-file $(ros2 pkg prefix mana_sim)/share/mana_sim/config/core.yaml` in another terminal. `config/core.yaml` sets the simulation clock and where the chair's front and sensors are, so that the core's stop distances count from the front of the chair: 0.47 m ahead of its centre on wheels, 1.1 m on tracks (#96). The host node runs
on the simulation clock (`use_sim_time`), so the 2.5 s slide switch and the 0.5 s watchdog count
simulation seconds, also when Gazebo runs slower than real time. The core must use the same clock.

### Steering, with a driver

With `driver:=true` the host also follows `cmd_vel` (`geometry_msgs/Twist`: `linear.x` forward in
m/s, `angular.z` turn in rad/s, positive to the left) from whoever drives: the supervisor's keyboard
(#77) or the autopilot (#78). MANA's drive request still decides, whoever drives:

- the mode is always the drive request's, and nothing moves while the slides change;
- forward is capped at `speed_limit` times 1.2 m/s, turning at 1.0 rad/s and reversing at 0.3 m/s;
- after a stop, the driver can only turn on the spot or reverse, to move away from what stopped the
  chair (docs/decisions.md, D3);
- if the driver goes quiet for 0.5 s (keys let go), the chair stands still. It never drives on by
  itself in this mode.

Without `driver:=true` the chair drives straight at the speed limit, as the scripted scenarios need.

To drive as the autopilot would, by hand (`driver_select` passes it on to `cmd_vel`):

```bash
ros2 topic pub -r 10 /cmd_vel/autopilot geometry_msgs/msg/Twist \
  "{linear: {x: 0.5}, angular: {z: 0.4}}"                       # forward 0.5 m/s, turning left
```

### The supervisor's keyboard: taking over from the autopilot

`driver:=true` also starts `driver_select`, which passes on the command of whoever drives: the
autopilot (`cmd_vel/autopilot`, #78) or the supervisor (`cmd_vel/supervisor`). It publishes who
drives on `driver` (`std_msgs/String`). Taking the controls is a latch: once the supervisor drives,
the autopilot is ignored until the supervisor hands back. A driver that goes quiet for 0.5 s gives
no motion; the chair never falls back to the other driver by itself.

Run the keyboard in a terminal of its own:

```bash
ros2 run mana_sim keyboard --ros-args -p use_sim_time:=true
```

| Key | What it does |
|---|---|
| arrows | up and down change the speed by 0.1 m/s, left and right the turn by 0.2 rad/s; the first one takes the controls |
| `x` | stand still, keeping the controls |
| `h` | hand the controls back to the autopilot |
| space | STOP to the core (and the supervisor's own motion to 0) |
| `g` | GO |
| `y` / `n` | YES / NO, to answer MANA's question about stairs down |
| `m` / `a` | MANUAL / AUTOMATIC |
| `w` / `t` | WHEELS / TRACKS |
| `+` / `-` | speed up / slow down |
| `q` | quit |

Taking the controls does **not** put the core in manual mode. In manual mode the core leaves the
mode and the speed to the user, and skips its own change to tracks and its slow-downs, which is
what a test drive is meant to show. `m` and `a` stay available as the user's own commands.

### The autopilot: Nav2 to a goal on the map (#78)

Nav2 drives the chair to a goal, and MANA caps it like any driver. Nav2's controller publishes on `cmd_vel/autopilot` (the behaviour tree here has no recovery behaviours). `driver_select` passes them on below the supervisor's keyboard, and the host caps them with MANA's decision. Nav2's own localisation is not used:
- `/map` comes from slam_toolbox localising on a saved map (#43);
- `map` to `odom` comes from `ekf_global`, fed by the lidar gate.

```bash
tools/autopilot.sh --map ~/mana_maps/indoor --out runs/t78       # all of it, and four goals
ros2 launch mana_sim autopilot.launch.py                          # Nav2 only, beside a running world
rviz2 -d $(ros2 pkg prefix mana_sim)/share/mana_sim/config/autopilot.rviz   # then "2D Goal Pose"
python3 tools/autopilot_goal.py --goal 13 0 0                     # one goal from the command line
```

`tools/autopilot.sh` starts these, then sends four goals around the indoor corridor loop with `tools/autopilot_goal.py`:
- the indoor world with a driver and wheel odometry;
- the core;
- slam_toolbox on the saved map, the lidar gate and `ekf_global`;
- Nav2.

Nav2 plans with the Smac lattice planner, which plans with the chair's full footprint (2.2 by 0.8 m) and lets it turn on the spot, and follows the path with the MPPI controller, which scores sampled trajectories with the same footprint (`config/nav2.yaml`). It plans again only when the path is blocked or the goal changes.

For each goal it writes down:
- whether it was reached, and how long it took;
- how far from the goal the chair stopped, by Gazebo's ground truth;
- what MANA did on the way: its lowest speed limit, its stops and its modes.

**When MANA stops or slows the chair mid-goal**, the intent is that Nav2 keeps its goal: a stop is a cap on Nav2's command, not a new command, so the chair stands and Nav2 can go on once the stop is lifted. With no retries, though, any failure of the controller ends the goal, and the controller fails when every trajectory it samples hits something (MPPI logs "Optimizer fail to compute path"), as a person in front could cause; that a goal survives a stop has not been observed with this tree, so it may end instead. `tools/autopilot_goal.py` then stops sending goals, unless `--keep-going` (Komail, #187). Nav2's progress checker would abort a goal that makes no progress, so it allows 60 s (`config/nav2.yaml`). A longer stop (MANA deactivated by the user, a question about stairs) ends the goal: the behaviour tree (`config/navigate_no_recovery.xml`) has no recoveries and no retries, so when the progress checker fails the goal is aborted and has to be given again. Nav2's default tree would instead clear the costmaps, spin, wait and back up, up to 6 times, and the chair could set off by itself if the stop lifted meanwhile (Waqas, #187). That the abort happens has not been measured in a run yet.

Limits of this first version:
- Nav2 plans in 2D on the lidar's map. Stairs, curbs and drops are walls to it or are not seen at all, so goals are on routes without them. MANA's own rules still stop the chair at them.
- The indoor world has no ramps. Goals over ramps need a lidar map of the route world, which is not made yet.
- The campus building has a map (`--world campus`, above); goals there need `--start`-scored
  results (`tools/autopilot_goal.py --start 12 9 1.5708`, which `autopilot.sh --world campus` passes).
- In this world the camera's ground classifier does not run. MANA therefore holds the chair at 30% of top speed, waiting for its second ground sensor ("Waiting for the ground sensors (1 of 2 up: the 3D camera)").

### The supervisor's panel

With `panel:=true`, `panel_node` serves a page on http://localhost:8090, on this computer only (it
listens on 127.0.0.1). It shows, as it happens:

- who is driving;
- the core's decision: mode, speed limit, a stop and its reason;
- the message said to the user;
- the position source;
- whether Wi-Fi and Bluetooth can carry an alert now;
- the ground and obstacle reports, split into those MANA trusts now and those it does not use. A
  report is not used when it is older than the core's `max_age_s` or trusted less than its
  `min_trust`, and the panel says which.

Its buttons switch every fault of `fault_node` (each sensor's dropout and noise, darkness, the Wi-Fi
fade and wheel slip) through `set_fault`. A button shows a fault as on when `fault_state` says it
is. The user's STOP, GO, YES and NO go out as a button press on `user_command`. `panel.py` has the
logic and no ROS; `panel_node.py` adds the topics and the web server (Python's own `http.server`).

The caregiver's view in `demo/` (#65) is not reused. It reads the phone demo's state, not ROS
topics, and it has no switches by design.

## The scenarios in Gazebo

Eleven scripted scenarios (`level`, `ramp`, `stairs`, `curb`, `stop`, `stairs_down`, `drop`,
`manual_drop`, `picture`, `dark`, `imu_lost`) play on this route with the same pass marks:

```bash
ros2 run mana_core evaluate --world gazebo                # all eleven, one simulation each
ros2 run mana_core evaluate --world gazebo stairs curb    # some of them
ros2 run mana_core evaluate --world gazebo --rerun        # play again; traces are kept in gazebo_traces/
python3 -m mana_sim.gazebo_results gazebo_traces --update docs/results.md
```

For each scenario `gazebo_run.py` writes the world of the run (the chair at its start, a box for the
person), starts the simulation headless, waits for `scenario_runner` to say the chair has settled,
starts the core (with `config/core.yaml`), and the runner plays the scenario: it says the user's
commands, switches the faults, stands in for the camera's ground classifier (still to be trained) and
records the chair's place, the drive requests and the messages as a trace. The chair's place is its
front, as in the scripted world: the front wheels (0.47 m ahead of the centre) on wheels, the tracks'
tip (1.1 m) on tracks. A box is hit when the tracks' tip reaches its face, on wheels too, because the
raised tracks reach as far. `evaluate` scores the trace with `check()`, as it scores a scripted run.
If the chair does not settle, the core does not answer or the run takes too long, no trace is written
and every mark of that scenario fails; the next scenario is still played. The logs of a run are in
`gazebo_traces/<scenario>_logs/`. The scenarios, their start and end on the route, and what differs from the scripted
route are in `gazebo_scenarios.py`; the results are in the Gazebo section of
[docs/results.md](../../docs/results.md).

### The same drive with the baseline in place of the core (#81)

`core_node` takes the parameter `controller`: `mana` (the default) or `baseline`, the if-else
controller of `mana_core/baseline.py`. With `baseline` the node decides with the same thresholds
and sends the same drive requests and messages, so a drive can be repeated with only the decider
changed. The step directions of `directions:=true` are not available for it.

```bash
ros2 run mana_core evaluate --world gazebo --baseline      # every scenario with the baseline deciding
ros2 run mana_core evaluate --world gazebo --compare       # both, one simulation each, side by side
python3 -m mana_sim.drive_summary gazebo_traces --update docs/results.md
```

The baseline's traces go in `gazebo_traces/baseline/`. `drive_summary` reads both folders and
writes a section of `docs/results.md`: for each drive its time and distance, each stop and
slow-down with its cause and place, the time on tracks, the messages, the takeovers and the
mishaps, and, for the same drive with the baseline, the first place on the route where the two
decided differently. The two are separate simulations, so they are compared at the same place on
the route, not at the same time. For a drive with a person at the controls (the test drive,
#76 to #80) the same parameter puts the baseline between the driver and the chair; the summary
reads any trace in the format of `gazebo_scenarios.trace_to_json`.

## Smoke test

`tools/sim_smoke.sh` starts the world headless with no cameras and no lidar (`sensors:=false`, for a machine
with no GPU), starts the core, and passes when a `DriveRequest` and a `UserMessage` (from the core), and a `PositionReport` and a `LinkReport` (from
the position and link nodes) are published within 90 s.
`--no-core` runs it without the core and must fail. In CI the workflow `.github/workflows/sim-smoke.yml` runs
both, when the simulation, the core or the script change and every night. Locally, after
`colcon build` and `source install/setup.bash`:

```bash
tools/sim_smoke.sh               # passes in a few seconds
tools/sim_smoke.sh --no-core     # fails after the time limit
```

## The route

One straight course along +x, 3 m wide. The chair starts at x = 1 m.

![The route from the side: the chair at the start, the ramp, the stairs, the curb and the drop](docs/route.png)

| x (m) | What | What the core should do |
|---|---|---|
| -2 to 8 | level ground | wheels, full speed |
| 8 to 12 | ramp up, 0.5 m rise (7 degrees) | wheels, slow |
| 12 to 14 | plateau, 0.5 m high | |
| 14 to 18 | ramp down | wheels, slow |
| 18 to 22 | level ground | |
| 22 to 22.66 | stairs up: 3 risers of 17 cm (x = 22, 22.33, 22.66) | tracks, slow |
| 22.66 to 26 | top of the stairs, 51 cm high | stay on tracks until level for 2 s |
| 26 to 26.66 | stairs down: 3 risers (x = 26, 26.33, 26.66) | stop and ask |
| 26.66 to 31 | level ground | on tracks: the curb is in reach before the ground has been level 2 s |
| 31 to 34 | curb, 12 cm high | tracks |
| 34 to 38 | level ground | |
| 38 to 46 | a drop of 1 m (the ground ends) | stop 0.5 m before the edge |

## The campus: every hazard, from any side (#79)

The route has its hazards in a row; the campus puts them where they can be reached in any order and
from any side, for free drives and the autopilot. `mana_sim/campus.py` makes it from simple boxes,
and `worlds/mana_campus.sdf` is its default (do not edit it by hand: the tests check it matches).

| Where | What |
|---|---|
| y -16 to -6 | the street, with a curb cut at x 20 to 22 |
| y -6 to 34 | the plaza, a curb above the street along its whole length |
| x 0 to 24, y 6 to 26 | a building, its floor 3 risers up: steps and a ramp at the south door, stairs down at the north door; inside a lobby, a corridor, a dark room (roofed), a room with tables and a hall with tables and chairs, 1 m doors; a closed glass door and glass wall across the corridor at x 21 |
| x -26 to -12, from y 6 | a terrace, a drop above the plaza on three sides, a ramp up from the south |
| x -8 to -5, y 12 to 21 | an inclined plane: up a 15 degree ramp (0.8 m), a level deck of 3 m, down again; start `before_slope`. Played, with the other legs of the real route, by `tools/route_check.py` (the lab's `route_check.sh`): how the 3D camera's reader and the core take 15 degrees is in `docs/coverage.md` |
| x 26 to 35, from y 11.63 | an upper floor, 12 risers above the plaza (2.04 m at 17 cm): a flight of stairs up from the south (x 28 to 31, from y 8), walled on both sides; walls round the floor, open only at the top of the stairs |

```bash
python3 -m mana_sim.campus --start before_steps > /tmp/campus.sdf    # another start
python3 -m mana_sim.campus --seed 7 > /tmp/campus7.sdf               # a varied campus
ros2 launch mana_sim world.launch.py world:=/tmp/campus.sdf headless:=true
```

- **Starts.** Named start poses are listed at the top of the file: the plaza, the street, before
  the steps and each ramp, the lobby, the corridor, outside the dark room, the hall, behind the
  building, the terrace. Each of the ten Gazebo scenarios has one too (`scenario_stairs` ...), at
  the place of its hazard.
- **Seeds** vary what the real world varies: the step height and the curb (10 to 20 cm), the ramp
  slopes (3 to 6 and 5 to 9 degrees), the drop (0.5 to 1.5 m), the sunlight and the floor colours.
  A long terrace ramp moves the terrace north, so the ramp never starts in the street.
- **Zones** switch the faults (#15) of a place: GPS is lost indoors, the camera is dark in the dark
  room, Wi-Fi fades in the hall. `ros2 run mana_sim zone_node --ros-args -p use_sim_time:=true`
  follows the chair's true position and calls `set_fault` on entering or leaving; it leaves a
  zone only 0.3 m outside it, so a doorway does not flicker. In Gazebo, with the chair moved from
  the plaza to the lobby, the dark room and back, `fault_state` read `none`, `gps dropout`,
  `camera dark, gps dropout`, then `none`. A change `fault_node` refuses is logged as a
  warning. Leaving a zone switches its fault off even when `fault_script`, the `dark` scenario or
  the panel's "Darkness" toggle switched it on, so do not use them with `zone_node`.
- **People walking** (`--walkers`): three people walk a fixed path there and back, again and
  again, turning for 1 s at each end: across the plaza 2.5 m in front of the plaza start
  (1.2 m/s), along the corridor (1.0 m/s) and across the hall (0.8 m/s). They are Gazebo actors
  (the walking person of Gazebo Fuel, downloaded once): moved, not pushed, so they pass through the
  chair instead of stopping it. The lidar sees them: from the plaza start, over 2 minutes of
  simulation on a GitHub machine (`tools/scan_watch.py`, the nearest return within 30 degrees of
  ahead), 185 of 1,124 scans had something within 4 m, the nearest at 1.85 m. The same world
  without them: 0 of 1,186, the nearest at 4.04 m. The camera sees them too: in a second run, with
  a frame kept every 2 s (`scan_watch.py --frames`), the demo's detector (YOLO26n at 416) found a
  person in 12 of the 58 frames, 11 of them at 0.5 or more (up to 0.89). The person is only in view
  while crossing in front, and with the camera pitched down the head is out of the frame at 2.5 m.
- **Glass** (`glass_wall_s`, `glass_door`, `glass_wall_n`, start `before_glass_door` 4 m before it):
  it collides, so the way on is shut, and the camera sees it, but the lidar looks through it, as
  a real lidar's light mostly passes through glass: its visuals carry `GLASS_FLAG`, which the
  lidar's `visibility_mask` leaves out (`models/mana_chair/model.sdf`). In Gazebo, from that start,
  the lidar read 6.50 m straight ahead with the glass and without it (the wall behind, not the
  glass at 3.6 m). The depth camera has the same mask, but Gazebo's depth camera does not apply
  it: it reads the glass (3.3 m in its top rows, against 4.4 m to beyond its 6 m range without
  the glass). So in the simulation the 3D camera sees glass, the best case of a real one.
  Driven at it from that start, with the core on and nobody driving, the chair stopped with its
  front 0.2 m short of the glass door ("Obstacle ahead, stopping"), on the 3D camera's wall at
  0.96 m; the lidar's nearest was 3.81 m. With the glass taken out, it drove on to the end wall.
  The chair's own camera reports glass when `detector_node` is given the glass weights
  (`glass_weights`, `mana_perception.glass`), as a real 3D camera that sees through it would need.
- **Checked** (`test/test_campus.py`, no Gazebo): every start stands clear of walls and furniture
  and is reachable from the plaza moving no higher than a step or the curb (so never down the drop),
  for the default and four seeds; each ramp's top meets the ground at both ends; the seed ranges.
  In Gazebo (WSL, 10 November 2026) the chair settled 0.3345 m above the ground it stood on, the
  same as on the route: on the plaza (0.12 m) by default, and on the terrace (1.535 m) of seed 2.
- **Real-time factor** (default campus, headless, on the lab PC in a container limited to 8
  processor cores, the sensors rendered on the processor by Mesa; Gazebo's `/stats` over 60
  samples after 30 s): 0.82 without the sensors, 0.62 with the cameras and the lidar. The
  samples swing widely (0.04 to 2.7), so time a run by the simulation's clock, as the scenarios
  do (`use_sim_time`).
- **The autopilot on the campus building.** `tools/indoor_localisation.sh --world campus` drives
  a loop round the building's corridor and hall from the lobby (`mana_sim.localisation.ROUTES`),
  all on its floor, and saves slam_toolbox's map; `tools/autopilot.sh --world campus` drives Nav2
  on it, goals after `--`. On the lab PC (one run each): the 59.7 m mapping lap kept the map pose
  0.12 m from the ground truth on average (95th percentile 0.33 m), and a lap localising on the
  saved map 0.13 m (0.32 m). With the autopilot, a goal in the hall was reached in 36 s, 0.42 m
  from it. A goal past the glass door: the lidar's map has no glass, so Nav2 planned straight
  through it, and MANA stopped the chair with its front 0.28 m short of the glass ("Obstacle ahead,
  stopping", from the 3D camera), held the stop for 60 s, and Nav2's progress checker then ended
  the goal (aborted). The planner cannot see the glass; the decision layer stops for it.
- **The flight to the upper floor** (starts `before_upper_stairs`, `upper_floor`), in Gazebo with
  the core on and nobody driving (lab PC, one run each), shows two things MANA does not do yet:
  - Up: the 3D camera alone sees the first riser, so the core stops ("Step ahead, stopping", a
    lone step). With the user's TRACKS pressed it still does not climb: the flight, 2 m of risers,
    is in the device's corridor and `structure.py` reports it as an obstacle ("Obstacle ahead,
    stopping"). The route's 3 risers (0.51 m) do not show this. Stairs the device is to climb must
    not count as an obstacle.
  - Down: facing the flight from the upper floor, the core said "Drop ahead, stopping" and the
    chair stopped with the front of its tracks 0.02 m past the top step's edge: the stop is
    measured from the 3D camera, and the tracks reach 1.1 m ahead of the chair's centre.
- **Not done yet:** the camera's mounting angle; a map of the plaza, ramps and terrace (the lidar
  is one plane, so ramps and curbs need more than this loop on one floor).

## The city world: every hazard on a laptop (#377)

`mana_sim/city.py` writes `worlds/mana_city.sdf`: a street, a plaza, a terrace and a two-storey
building with every hazard of #377 in one place, made from simple shapes with PBR textures of our
own (`mana_sim/city_art.py`) and shadows. It needs no download. It grows the campus, which stays as
it is. The larger `campus5` world (`docs/campus5_world.md`) has five floors, real models and
traffic; this one is for a laptop.

```bash
ros2 launch mana_sim world.launch.py world:=mana_city headless:=true   # the chair on the plaza
python3 -m mana_sim.city --start before_lift > /tmp/city.sdf            # the chair elsewhere
python3 -m mana_sim.city --walkers > /tmp/city_people.sdf               # with people walking
ros2 launch mana_sim world.launch.py world:=/tmp/city.sdf headless:=true
ros2 launch mana_sim world.launch.py world:=mana_city walkers:=true headless:=true  # with boxes
python3 tools/sim_sounds.py --efficientat ~/EfficientAT                 # beside it: sirens, horns
gz topic -t /city/lift/cmd_pos -m gz.msgs.Double -p "data: 2.72"        # the lift up (0: down)
```

| Hazard | Starts |
|---|---|
| Stairs up | `before_steps`, `before_floor_stairs` (16 risers), `before_terrace_stairs` |
| Stairs down | `hall`, `floor_stairs_top`, `terrace_stairs_down` |
| Curb and kerb ramp | `street`, `before_kerb_ramp` |
| Other ramps | `before_entrance_ramp`, `before_terrace_ramp` |
| Road end and drops | `road_end`, `pavement_end`, `terrace`, `upper_floor` |
| Poles, benches, chairs | `poles`, `bench`, `cafe_chairs`, `hall` |
| Cables, flat boxes, bags | `floor_lane`, `floor_lane_bags` |
| Glass wall and glass door | `before_glass_door`, `behind_glass_door` |
| Hinged door with a PUSH sign | `push_door`, `hall_push_side` |
| Hinged door with a PULL sign | `pull_door`, `office_pull_side` |
| Dark room | `outside_dark_room`, `dark_room` |
| Lift | `before_lift`, `in_lift` |

All the start poses are listed at the top of the world file.

- **Doors** swing one way, with a weak closer: the chair can push them open from the PUSH side, and
  nothing pulls them from the other. The project's sign reader (`demo/doorsign.py`) read the four
  sides on frames of the chair's camera in Gazebo: push 0.95 and 0.95, pull 0.93 and 0.87.
- **Dark room.** Gazebo has one ambient light for the whole world, so the room is dark by its roof
  and near-black surfaces: the camera frame from `dark_room` has a mean of 5.9 of 255, other frames
  about 70 to 160.
- **Lift.** A platform on a vertical slide, with no doors and no buttons, moved by the gz topic
  above.
- **People walking** (`--walkers`, or `walkers:=true`) are Gazebo actors (the walking person of
  Gazebo Fuel, downloaded once) on four paths, there and back: along the pavement (1.2 m/s), the
  corridor (1.0) and the hall (0.8), and across the plaza 3 m north of the plaza start (1.0, 8 m
  each way). Actors are only drawn: by themselves they pass through the chair.
- **A box with each person** (`walkers:=true`, `mana_sim/walker_boxes.py`, #378): a collision box,
  0.4 by 0.5 by 1.7 m and not drawn, moved along the person's path in simulation time. The lidar
  and the cameras see the drawn person, the physics feels the box. A person **gives way**: while
  the walk would take the box into the chair, the box waits beside it, so a person never pushes the
  chair; the drawn person cannot be held back and is seen walking on through it. Without that, a
  box walking into a standing chair carried it 6.3 m; with it, the chair moved 0.000 m (the chair
  set on the plaza walker's line, one run each). The chair driven into a waiting box is stopped
  (a run without the core, the wheels commanded forward: it stopped at x -4.76; without the box it
  went on to -10.04). `walkers:=true` also takes a city made with `--walkers`; `--walkers` alone
  writes the people without boxes. Only the city world takes
  `walkers:=true`.
- **The chair stops for a person crossing its path** (Gazebo on the laptop, headless, from the
  plaza start, nobody driving, `walkers:=true`, 0.36 m/s, 0.34 to 0.37 of real time). The core was
  started late enough for the chair to meet the person. Started at 6.6 s of simulation time, it
  stopped at 12.4 s ("Obstacle ahead, stopping"), came to rest with its front wheels 0.88 m short
  of the person's line, stood 2.1 s and drove on. Started at 15.5 s, it stopped at 21.4 s, 0.48 m
  short, stood 2.0 s and drove on. With that later start and no walkers it drove past the line
  without a stop. Started at 10.1 s, the person had crossed while the chair was still 2 m off: it
  slowed and did not stop (that run had an earlier version of the boxes).
- **All round the chair** (`mana_sim/allround.py`, lab PC, headless, `walkers:=true`, one run each,
  main 9f9da14 against this). The chair had one lidar on its front half, and only a return already
  in its path counted. From the plaza start with the core at 15.5 s, the person crossing was first
  reported at 21.12 s, at the edge of the lidar's cone 0.18 m ahead of the tracks' ends; the chair
  stopped at 21.40 s and stood with the ends at y 5.38 (the person's line is y 5.5, their box from
  5.25), the box giving way from 21.36 s. It then drove on into the line as the person came back
  and did not stop. The core and the stop distances were not the cause: the chair stood 0.03 m on
  from where it was told to stop. Now a second lidar looks back from the chair's rear (both 270
  degrees), what moves is followed, and a person about to meet the chair is told to the core as
  an obstacle as far off as the chair goes before they meet (`beside` or `behind` when they would
  meet its side or back: the stop then holds the turn and the reverse too, DriveRequest `still`).
  Same start: stopped at 19.3 s with the person 2.7 m from its centre line, standing with the
  ends 0.95 m short of the line; when the person came back it stopped at 28.2 s ("Obstacle beside, stopping")
  with them 2.4 m off its side and stood until 32.4 s, after they had passed. The person walking
  into a chair standing in their line still walks through it (Gazebo's actors keep to their
  script; the box waited 1.3 s). Over the runs (crossing; the chair turning on the spot as the
  person passes; reversing across their line; already across the line as they come back), the
  drawn person was inside a moving chair's footprint in 13, 2, 2 and 25 samples (20 Hz) on main
  and in none with this; the stop held until they had passed each time. In each run with this the
  chair, standing across their line, was walked through as above (17 to 24 samples). With no
  walkers the chair drove 50 s from the plaza start without a stop, on main and with this.
- **Sirens and horns** (`mana_sim/sound_zones.py`, `tools/sim_sounds.py`, #378): Gazebo has no
  sound, so while the chair is in a zone the zone's clip (`sounds/`, CC0, NOTICE) is what its
  microphone would hear: the samples go, in simulation time, to the demo's listener and sound model
  (`demo/sounds.py`, EfficientAT-mn10, #47), and what it hears goes to the core as a `SoundReport`.
  Zones: `siren` on the plaza (x -12 to -0.2, y 9 to 17, ahead of the plaza start) and `horn` on
  the road at the crossing (x -8 to 4, y -15 to -7, start `before_kerb_ramp`). Nothing plays on a
  speaker, and there is no distance, direction or street noise. Run the tool with a Python that has
  torch, torchvision and torchaudio and sees the sourced workspace. In Gazebo on the laptop, from
  the plaza start with nobody driving: the chair came into the siren zone at 22.9 s of simulation
  time, the siren was heard from 24.5 s (31 reports, scores 0.27 to 0.82) and "A siren nearby,
  slowing down" was said once, at 24.6 s; the chair left the zone at 46.0 s, and the siren was heard
  until 55.5 s, as the listener keeps the last 10 s. The chair was already at the slow speed there
  (one ground sensor of two up), so the speed did not change. From `before_kerb_ramp` the horn was
  heard from 1.0 s, and said three times, as "Ramp ahead, slowing down" took over twice on the way.
- **Real-time factor** with the sensors on, headless, on a laptop (WSL Ubuntu, 8 logical
  processors, the sensors rendered on the processor), shadows on, the chair standing on the plaza:
  0.35 and 0.33 (two runs; simulation time over wall time across 60 s, load average 1.7 and 2.9
  before the launch). The cameras and the lidar came at 3.3 to 3.5 Hz of wall time. `campus5`,
  measured the same way on the same laptop without shadows or its traffic, ran at 0.19 (two runs).
  Time a run by the simulation's clock (`use_sim_time`).
- **Checked** without Gazebo (`test/test_city.py`): the committed world and textures are the
  generator's; every start is clear of walls and furniture; a walk from the street, through the
  doors and by the lift, reaches every hazard; the upper floor is reached by the stairs alone and
  by the lift alone. In Gazebo the chair was set down at all 35 starts and settled 0.335 m above
  the ground (the one start that did not was moved and tried again). Driven: up the kerb ramp, up
  in the lift, off it and the lift down again, and through both doors from the PUSH side. The
  16-riser flight has not been climbed.
- **Not in it** (left for #377): a ready-made building, the Urban Stairwell of Gazebo Fuel, lift
  doors, maps for Nav2.

## The whole route in automatic mode (#382)

SAHARA drives itself through the city past every hazard it can meet on wheels: Nav2 goals under
MANA, which stays the safety authority (Nav2's commands go out on `cmd_vel/autopilot`, through
`driver_select` and the host, capped by the core's drive request).

- `mana_sim/city_map.py` writes an occupancy map from the city generator's own geometry: what the
  chair's one-plane lidar could map. Free is ground wheels can roll to from a start (the ramps
  connect the levels); occupied is what stands above the lidar's plane and any step between
  neighbouring cells wheels cannot take (the curb's line, risers, the brink of a drop). On purpose
  it does **not** hold glass, things on the floor or the doors: Nav2 plans through or over those,
  and MANA's own stops stay the only protection, as on the campus (#78).
- `config/nav2_sahara.yaml` is `config/nav2.yaml` with SAHARA's footprint (0.74 m ahead of
  base_link, 0.46 m behind, 0.75 m wide), speeds and sensors; `autopilot.launch.py map:=<yaml>`
  also starts nav2 map_server on such a map (left empty, nothing changes: /map comes from
  slam_toolbox as before). With `chair:=sahara` the front `depth_node` also offers `floor_cloud`
  for the costmaps' floor layer, published only while something subscribes.
- `mana_sim/city_route.py` holds the legs and the pass marks, stated before the run; a stop leg
  drives at a hazard Nav2 cannot see and MANA must stop short of it while Nav2 still holds the
  goal. `tools/route_drive.py` sends the goals, records the trace, and after a stop backs the
  chair away as the supervisor and hands back (D3). The recorded run and its marks are in
  [docs/results.md](../../docs/results.md).
- `tools/run_city_route.sh OUTDIR [legs...]` runs all of the below in one go on a loaded laptop:
  it gates the bring-up on the wheel controller really being active (relaunching up to three
  times), kills orphaned nodes between tries so a stale odometry or tf publisher never fights
  the live one, and writes the logs, the ground readings and the trace under `runs/OUTDIR`.

```bash
python3 -m mana_sim.city --start street > /tmp/city.sdf
python3 -m mana_sim.city_map --out runs/city
ros2 launch mana_sim world.launch.py world:=/tmp/city.sdf chair:=sahara driver:=true headless:=true
ros2 run mana_core core_node --ros-args --params-file /tmp/mana_sim_$(id -u)/core_sahara.yaml
ros2 launch mana_sim autopilot.launch.py \
    params:=$(ros2 pkg prefix mana_sim)/share/mana_sim/config/nav2_sahara.yaml map:=runs/city.yaml
python3 tools/route_drive.py --out runs/route.json
python3 -m mana_sim.city_route runs/route.json --update docs/results.md
```

## Frames labelled by Gazebo's cameras (#382)

`mana_sim/city_labels.py` writes a capture copy of the city for the segmentation and bounding-box
cameras: the furniture materials are drawn as one labelled visual per shape instead of the baked
mesh, each **object** gets a label id of its own (a chair's seat, legs and back share one id),
standing people (the cached walking mesh, frozen) and a camera rig are added. `tools/sim_labels.py`
moves the rig over the listed views and keeps RGB, the segmentation map and the camera's boxes;
`tools/sim_label_eval.py` scores the project's detectors on those frames beside their real-data
rows. The committed worlds and launch files are unchanged. Results and the commands are in
[docs/results.md](../../docs/results.md).

## SAHARA in the same launch (#375)

```bash
ros2 launch mana_sim world.launch.py chair:=sahara headless:=true     # mana_route, SAHARA
ros2 run mana_core core_node --ros-args --params-file /tmp/mana_sim_$(id -u)/core_sahara.yaml
```

`chair:=sim`, the default, is `mana_chair` as above. With `chair:=sahara` the SAHARA wheelchair is
spawned where the world has `mana_chair`, turned round, because it climbs stairs backwards. With no
driver it therefore reverses along the route. How it is driven, what the world copy changes and what
was run are in [docs/sahara-chair.md](../../docs/sahara-chair.md).

The scenarios in Gazebo on SAHARA (#376), with the same pass marks and three of its own (climbing
the stairs backwards, `climb_back`; a curb ahead; a drop behind); the table beside the simulated
chair's is in [docs/results.md](../../docs/results.md):

```bash
python3 -m mana_sim.gazebo_run --chair sahara                 # all fourteen, one simulation each
python3 -m mana_sim.gazebo_run --chair sahara climb_back      # one of them
```

## The host

![The test host on its wheels, with the tracks lifted](docs/host.png)

`mana_chair` has a chassis on two sets of undercarriage, each on a vertical slide: four driven wheels
(wheels mode) and two tracks (tracks mode). Only one set touches the ground. `host.py` turns each
drive request into four commands (the two slide positions and a speed for each set). A change of
mode stops the chair, moves the slides (2.5 s) and then drives on the new set. `host_node.py` runs
it in ROS 2, and stops the chair when no request has arrived for `watchdog_s` (0.5 s).

| Topic | Type | Meaning |
|---|---|---|
| `drive_request` | `mana_msgs/DriveRequest` | what the host follows (mode, stop, speed_limit) |
| `/model/mana_chair/ground_truth` | `nav_msgs/Odometry` | where the chair really is |

Speed is `speed_limit` times 1.2 m/s, the same top speed as the scripted world. With a driver it
is the driver's speed, capped there.

## Chair from a URDF, with ros2_control

`urdf/mana_chair.urdf.xacro` describes the same chair as `models/mana_chair/model.sdf` (links, masses,
inertias, slides, sensor frames) for `robot_state_publisher`, TF and `ros2_control`.
`launch/chair_control.launch.py` is separate from `world.launch.py`, which still spawns the SDF.

```
ros2 launch mana_sim chair_control.launch.py headless:=true
ros2 topic pub --once /lift_pid/reference control_msgs/msg/MultiDOFCommand \
  "{dof_names: [wheel_lift, track_lift_left, track_lift_right], values: [0.0, 0.0, 0.0]}"
ros2 topic pub -r 20 /diff_drive_controller/cmd_vel_unstamped geometry_msgs/msg/Twist "{linear: {x: 0.5}}"
```

It needs `xacro`, `robot_state_publisher`, `ros_gz_sim`, `gz_ros2_control` and `ros2_controllers`
(`pid_controller`, `diff_drive_controller`, `joint_state_broadcaster`). `config/chair_controllers.yaml`
sets up `diff_drive_controller` on the four wheels (separation 0.7 m, radius 0.15 m) and `lift_pid`
for the three slides (P 20000, D 800, effort limit 3000 N, the SDF's values). The `gz_ros2_control`
position interface teleports a joint, so the slides take an effort command from a PID. On Jazzy the
drive command topic is `cmd_vel` (stamped) or `cmd_vel_unstamped`, whichever the controller offers.
The tracks are driven by the Gazebo tracked-vehicle plugin on `/model/mana_chair/tracks_cmd_vel`.

Placeholder until the CAD arrives: every dimension, mass and inertia is a xacro property copied from
the SDF, and the shapes are boxes and cylinders. For the export, replace the `<geometry>` of each
link with its mesh and the property values with the CAD masses and inertias; joint names, the
sensor frame names and the controller file stay. The wheel velocity and effort limits are guesses
(the SDF has none). The sensors and frame ids are the same as the SDF's; MANA's other nodes are not
started by this launch. `test/test_urdf.py` compares the Xacro numbers with `frames.py` and the SDF.
## Known limits

- The tracks climb the 17 cm steps (the step height of the scripted world), the ramps and the curb at
  up to 0.5 m/s. Faster, they have not been tried on the stairs.
- Without a driver the chair drives straight; steering needs `driver:=true` and `cmd_vel`.
- On wheels the chair turns at about 60 percent of the asked turn rate (0.8 rad/s for 2 s gave
  about 55 degrees, not 92): four wheels steered as two sides skid. The tracks turn at about the
  asked rate. A driver corrects for it by steering; the autopilot (#78) closes the loop itself.
- The route is 3 m wide with nothing beyond its sides: steer far off the centre line and the chair
  falls off. Free driving needs the open test world (#79).
- Turning on the spot after a stop swings the ends of the chair: on tracks the front is 1.1 m from the
  centre (below), so near a drop the turn itself can bring an end over the edge. The two lidars see
  a person or a thing beside or behind the chair, and a turn or a reverse that would meet one is
  held (`allround.py`), but not a drop: reversing stays slow.
- The slides are open loop: both sets move at once for the 2.5 s of a mode change, so for a moment
  neither fully carries the chassis, and the host does not check that the slides have arrived.
- The tracks (belt and sloping ends) are about 2.2 m long, against a 0.9 m chassis: the front of the
  chair is 1.1 m from its centre. Take that into account when a scenario measures the distance to an edge.
- A drive request with a mode other than 0 or 1 is ignored (the chair stands still) and logged.
- The cameras and the lidar need the rendering engine. In a window or headless
  (`--headless-rendering`) they run on the CPU in WSL, so the real-time factor drops a little.
- The simulated GPS gives no covariance, so the error in `position` is the fixed 1.5 m.
- The lidars are single planes 63 cm above the ground: they do not see the curb, a low step or a drop.
- With `lidar:=3d` the sides are not all covered: the 3D lidar's cut (`config/level_scan.yaml`) is
  the front 180 degrees, so at 0.5 m out from the centre line the front sees only from x 0.4 on and
  the rear lidar only to x 0.05.

## Tests

`colcon test --packages-select mana_sim` runs `test/test_host.py` (the mode switch, the speeds, the
stop, and a driver's steering capped by the drive request), `test/test_driver.py` (who drives, and
the keys), `test/test_sensors.py` (the sensor maths, and that the frames in the code are the ones in
the model) `test/test_faults.py` (the faults and their scenarios), `test/test_gazebo_scenarios.py` and
`test/test_gazebo_results.py` (the scenarios on the route, the world files, the traces and the results
page) without Gazebo, and
`test/test_driver_select_node.py` in ROS 2. With the simulation running,
`tools/check_topic_rates.sh` checks that every sensor publishes at the rate in
[docs/topics.md](docs/topics.md).
