# The campus drive: MANA on the SAHARA chair, played in a web page

A game made of the simulation: the SAHARA wheelchair in the campus5 world (docs/campus5_world.md),
driven from a web page with the keyboard and the mouse, or by its autopilot. It runs main's SAHARA
campus stack (launch/sahara_campus.launch.py: the chair's front and rear cameras and 3D cameras,
lidar and all-round view, MANA's readers, stairs classifiers, core and the SAHARA gate with its
flight phases) and Nav2 with go_to (launch/multifloor.launch.py). With MANA on, every drive command
(the keys, or the autopilot's) goes to MANA's SAHARA gate and the chair follows what MANA sends;
with MANA off the commands go straight to the chair.

```bash
ros2 launch mana_sim game.launch.py models:=<campus5 models> key_file:=<file with the access key>     stairs_weights:=<stairs_plain.pt>@0.02,<rgb_mend_s2.pt>@0.10 torch_path:=<site-packages with torch>
# then open http://127.0.0.1:8450/?k=<key> (once; the key is then kept in a cookie)
```

Do not run the game near a real robot. The launch keeps ROS on this machine
(`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`) and Gazebo in a partition of its own (`GZ_PARTITION`),
but with MANA off the chair's command is the page's as it is.

On a loaded machine Nav2's bring-up can stand (the localisation's lifecycle manager waits for good):
`nav:=false` and multifloor.launch.py started beside it, again if needed, is how the lab runs it.

## How it works

| Part | File | What it does |
|---|---|---|
| Chair and MANA | `launch/sahara_campus.launch.py` | the SAHARA chair (`urdf/sahara_campus.urdf.xacro`), its controllers, MANA as on that chair; here with `chair_cmd`/`chair_mode` so that the game node can switch MANA off, the stairs classifiers on the whole picture (`stairs_roi_m:=0`), and the extras (cliff sensors, ultrasonic ring, lamps) and `light` |
| Autopilot | `launch/multifloor.launch.py`, `mana_sim/go_to.py` | Nav2 on the level's map, AMCL, go_to (lift, stairs, the zebra crossings, other ways when one is blocked); its commands on `/game/auto_cmd`; MANA's front obstacles in Nav2's costmaps (`/mana_cloud`) |
| Launch | `launch/game.launch.py` | the two above and the game node |
| Game node | `mana_sim/game_node.py` | the web server and websocket, the driver's Twist on `/cmd_vel_driver` (keys, or go_to's in autopilot), the switch that sends the chair (`/game/chair_cmd`, `/game/chair_mode`) MANA's (`/sahara/cmd_vel`, `/sahara/mode`) or the driver's command, the SAHARA gate's flight phase and MANA's question (yes/no) for the page, the chase camera, objects dropped in Gazebo, start points, missions (tests with ROS, Gazebo and the web server stubbed: `test/test_game_node.py`) |
| Rules | `mana_sim/game.py` | keys to speeds, the switch, the HUD's reading of the drive request, posture changes, the chase camera, contacts and counters, missions, a path on one floor's map, the access key (tests: `test/test_game.py`) |
| Page | `web/game.html` | the chase view, the chair's camera, the 3D camera, MANA's decision, spoken lines (subtitles and the browser's voice), counters |
| Map | `web/game_map.js`, `web/game_map.css` | the minimap, the next-turn banner and the full map with search (below) |
| Navigation | `mana_sim/game_map.py` | the places, the route across floors (floor_graph's lift or stairs, `game.plan_path` on each floor in a process of its own), where the chair is on it, the next turn, distance and time left, the autopilot on this stack (tests: `test/test_game_map.py`) |

## The map

The minimap (bottom right) turns with the chair: up is where the chair faces, north is the N on
its rim. It shows the floor, the route ahead (purple), people (pink), things dropped (orange) and
the destination (a yellow pin; on the rim when it is further away or on another floor). The banner
over it says what comes next ("In 12 m turn left", "Take the lift to floor 3", "Stairs up to floor
2: MANA will climb backwards"), and the distance and time left.

Tab or G (or the minimap) opens the full map: the floor plans drawn from `config/campus5/level<k>.png`,
a floor switcher (it follows the chair), drag to move, the wheel or a pinch to zoom, the places with
their icons and names. Click a place or a free point on any floor to set the destination; the route
is planned at once and drawn on each floor (dashed on the floors not shown), with its steps, the
distance and the time. "Go" (or Enter) lets MANA drive it; a driving key takes over and keeps the
route, as a car's satnav does; Cancel drops it. For another floor the card offers the lift or the
stairs. The search box (and the "go to" box on the left, where Enter also starts the drive)
suggests places as you type: the ones on your floor first. The time is the distance at 0.4 m/s
plus floor_graph's time for a lift ride or a storey of stairs.

The chase camera is a camera model that the game node moves behind the chair 30 times a second
(it stays on the chair's side of walls on the floor map and under the ceiling indoors); Gazebo
renders it. Frames go to the page as JPEGs over the websocket; the page acknowledges each one and
at most 6 are on the way, so a slow link gets fewer frames rather than older ones. Gazebo's
service calls (moving the camera, dropping objects, start points) run in a process of their own:
in a thread, the Python binding held the interpreter's lock while it waited and starved the image
callbacks (about 1 frame a second).

Posture changes go through `game.mode_allowed` with MANA on: stand and recline only at a
standstill on level ground, stair mode only at a standstill where MANA sees a step, stairs or a
drop; with no drive request from MANA (not started, or quiet for over a second) only drive mode
is allowed. "Go to" (the map, below) plans the route and its autopilot drives it through MANA
like a player would. A driving key, Space, or the page going quiet for 0.6 s (it sends its keys
every 150 ms, so this is also a closed page) turns the autopilot off and the chair stops; the
route stays on the map until it is cancelled or reached.
Dropping objects, clearing them, start points, missions, posture changes and "go to" run one at a
time, in order, off the websocket loop, so a slow Gazebo call or path plan does not hold up the
keys or the MANA switch.

X takes the dropped objects away; a dropped person stays (Gazebo refuses to remove an actor:
"is not a model or a light") and is still counted if the chair drives into them. A dropped person
uses the standing clip's file as its skin: with the walking skin and the standing clip added to it,
the renderer did not find the clip and the person walked on the spot. A start point or a mission,
once the chair has been moved there, begins a new scene (a failed move keeps the old one): the notes of the set-up go off the screen, the counters start from zero (a
stop already going on, say for something dropped during the set-up, is not counted), and nothing
is counted in the first second (the odometry can still give the pose from before the move).
Notes leave the screen after 6 s. For recordings, `chase_width:=`, `chase_height:=`, `chase_hz:=`
and `jpeg_quality:=` set the chase view (defaults 800, 450, 30, 60).

What the page shows at the bottom is the drive itself: the keys held (W A S D, the arrows light
the same keys, and Space), and a line with what the player asks for and what MANA lets through to
the chair, for example "You: forward 0.60 m/s · MANA lets: 0.00 m/s" ("MANA is holding the chair"
under it). The chair's mode ("Chair: on wheels") comes from sahara_controller's status; the rest
of that status is the seat joystick's tilt, not the drive command, and is not shown. MANA's
decision, its reason and the line it speaks are together at the top. Frame rates and delays are
shown only with `?debug=1` in the address.

`log_file:=<file>` makes the game node append a JSON line every tick (20 a second): the time
(wall and simulated), the keys held (`"W"`, `"W+A"`), whether "go to" drives, the command asked
for (`asked`, m/s and rad/s), the gate's latest output (`gate`, null when it is silent), what the
chair was sent (`sent`), MANA on or off, MANA's decision, the chair's speed and whether MANA held
back the speed asked for (`holds`). Set-up actions (drops with where, clears, start points, MANA on
or off, modes, "go to") are lines with an `event` and the same times.

## Measured (in simulation, lab PC, 5 Dec 2026)

Gazebo rendered on the lab's GPU (RTX 4000 Ada, EGL) in a container. Page in Chrome on a laptop
over Tailscale (direct connection, ping about 50 ms).

| | |
|---|---|
| Real-time factor, the chair driving | 0.95 to 1.0 |
| Chase camera from Gazebo | 20 to 24 frames/s (800 x 450) |
| Chair's camera / 3D camera on the page | 5.5 to 8.5 frames/s each (capped at 10) |
| Frame delay (image from Gazebo at the game node to shown in the page) | median 37 to 46 ms in the last runs, 110 to 172 ms in earlier ones |
| Websocket round trip | 48 to 170 ms |
| Key press at the game node to the chair moving | median 71 to 163 ms |
| Load | about 2.1 CPU cores and 2.8 GB of memory for the container; about 0.6 GB of GPU memory |

A Chrome window that is not on screen draws far fewer frames (about 1 a second): Chrome slows
pages it does not show.

Played from Chrome by script, one run each: a person dropped 2.5 m ahead on the plaza, W held,
MANA on: MANA slowed the chair to 30 % and stopped it after 0.54 m, no contact; MANA off: the
chair drove at 0.6 m/s through the person (people hit 1; actors have no collision in Gazebo).
"Go to room 305" on floor 3 drove the corridor through MANA, which stopped it for a bottle lying
in the path and later for a person walking into it. At floor 2's stairs MANA stopped the chair at
the top ("Drop ahead" or "Stairs down ahead").

## Not done or not working

- On this stack the route is planned across floors, but the autopilot drives one floor at a time:
  at the lift or the stairs it stops and waits (the SAHARA stack's go_to rides them).
- MANA stopped the chair at the x 12 curb cut ("Step ahead") in the one run there.
- The object detector (`detector_weights:=`) reported an obstacle 0.6 m ahead in a clear corridor
  and held a stop in one run, so it is off by default.
- The SAHARA model climbs stairs backwards and up only; going down the stairs is not possible, so
  the stairs mission ends when MANA holds the chair at the top.
- The counters are the game's own: contacts are footprint overlaps with the walkers' scripted
  positions and the dropped objects; "people hit" counts a person only when the chair moves
  towards them (not a walker who walks into it standing, or overtakes it from behind: walkers
  do not avoid the chair); "people avoided" counts a person MANA stopped or slowed for in the
  path once the chair has moved forward, along the way it faced when MANA stopped or slowed, at
  least as far as where they were and they are level with or behind it (turning away on the spot,
  or a person walking round a standing chair, does not count); anyone the chair touched, or who
  walked into it, since the counting began is never counted as avoided.
