# go_to: a named place, across floors, through MANA

`go_to` takes the SAHARA chair to a named place of the campus5 building ("room 305", "the roof",
"bus stop"): along corridors with Nav2, between floors by the lift or the stairs. MANA stays
between whatever drives and the wheels the whole way: Nav2's command and go_to's own short moves
both go to the input of MANA's gate, and nothing here publishes the chair's own command.

Everything below was run in simulation only (Gazebo Harmonic, ROS 2 Jazzy, the lab PC). The
Gazebo measurements on this page (the localisation's error and lag, the stairwell on 5 Dec, the
runs in `~/sim/out_b14n_*`) are not yet backed by a committed log; reruns on the lab Monday 7 Dec. The unit tests (`test/test_go_to.py` and the others,
no ROS) run on any computer.

## Run it

```bash
# 1. the world, the chair and MANA (the SAHARA gate: docs/sahara_mana.md)
ros2 launch mana_sim sahara_campus.launch.py world:=campus5 x:=22.5 y:=9.0 z:=0.5 yaw:=1.571
# 2. Nav2 on the level's map, AMCL, the lift's topics and go_to
ros2 launch mana_sim multifloor.launch.py level:=0 x:=22.5 y:=9.0 yaw:=1.571
# 3. a place
ros2 run mana_sim go_to room 305            # by the lift; --stairs: by the stairs
ros2 run mana_sim go_to --list              # the places
```

or the page on http://localhost:8095 (a place, Go, Cancel, and Yes / No when it asks; it takes
only JSON from its own page, so a page on another site cannot send it a yes), or
`ros2 topic pub --once /go_to std_msgs/msg/String "{data: 'room 305'}"`. `/go_to/status` is a
JSON line twice a second: the state (running, asking, arrived, failed, cancelled), the legs, what
go_to last said, MANA's decision. What go_to says also goes out as `mana_msgs/UserMessage` on
`user_message`, beside MANA's own lines.

For a faster world to try things in: `python3 -m mana_sim.campus_small --out /tmp/campus2` writes
the same building with two floors and the roof (`campus2.sdf`, its maps and graph in
`/tmp/campus2/maps`; give the launch `graph_dir:=/tmp/campus2/maps`).

## The pieces

| File | What it is |
|---|---|
| `config/campus5/floor_graph.yaml` | the building as a graph: corridor junctions and the pieces between them, the door between classrooms B and C, the lift and the stairwell with their measures; the places are `destinations.yaml`'s |
| `mana_sim/floor_graph.py` | the quickest way as legs (Dijkstra, seconds): drive, lift, stairs; blocked pieces and connectors left out |
| `mana_sim/go_to.py` | the legs carried out one tick at a time through a `Robot` interface (no ROS; the tests give it a simulated chair and building) |
| `mana_sim/scan_checks.py` | from the lidar: is the way ahead clear (a lift's doorway), and where the chair is between the stairwell's walls |
| `mana_sim/go_to_node.py`, `go_to_cli.py`, `web/go_to.html` | the ROS node, the command and the page |
| `launch/multifloor.launch.py`, `config/nav2_multifloor.yaml` | map server, AMCL, Nav2 for the SAHARA chair, the lift's bridge, the node |
| `mana_sim/campus_small.py` | the two-floor test building |

## How a trip goes

**The route.** From where the chair is to the place, the cheapest way in seconds: a metre driven
at 0.4 m/s, the lift 60 s and 12 s a level, the stairs 240 s a storey up and 270 s down. So the
lift is taken when there is one; `--stairs` (or `use:=stairs`) takes the stairs, and a lift that
does not come is left out and the stairs taken instead.

**Driving on a level** is a Nav2 goal on that level's map (`config/campus5/level<k>.yaml`), with
the lattice planner, MPPI and the floor layer as on MANA's own chair. Nav2's `cmd_vel` is
remapped to `/cmd_vel_driver`, the gate's input. A goal that Nav2 gives up while MANA is stopping
the chair (someone in the way) is given again when MANA lets go.

Nav2's goals lie along the way it comes. Turning at the end to face a door, the lift or a wall
is go_to's own move, and so is turning round where the chair stands: from the corridor's middle
the nose is then within MANA's stop distance of the wall, MANA holds the chair (it lets a stopped
chair turn), and Nav2's controller does not turn this chair on the spot. A goal Nav2 stands
within 0.45 m of for 3 s is finished by go_to the same way (round, straight, round). A place
that lies nearer a wall than MANA lets the chair go (the lift's, 0.4 m before its door; a room's,
a metre before its furniture) is reached as near as MANA allows.

So is turning at the start: a chair facing more than 0.6 rad away from its way is turned on
the spot before Nav2 gets the goal. Left to Nav2, a chair facing east with the stairwell to the
west was swung round forwards, nose to the corridor's wall, where MANA stopped it. A turn that
MANA's gate holds for 3 s (a corner of the chair would touch something beside it) is made the
other way round.

Nav2 left standing with MANA holding the chair (it had swung the chair at the corridor's far
wall on its way round a bottle on the floor) is helped the same way: after 6 s go_to turns the
chair towards the next point of its route and gives Nav2 the goal again. A goal that fails
while MANA holds the chair off its way is treated alike: that stop is not over by waiting.

go_to's own short moves are not insisted on. MANA stops a chair for what is ahead of it and,
backing, for what is behind it; a short move it holds for 3 s ends there, as near as MANA lets
the chair go. Nav2's costmaps keep
it as clear of things as MANA slows for: half the lethal cost 0.67 m from the chair's centre
line (MANA slows for a thing within 0.25 m of its side), nothing past 1.2 m.

**A room is entered square on.** A room off the corridor hangs on the graph by a point before its
door, on the corridor's middle: Nav2 goes to that point, go_to turns the chair to the door and
drives straight through to the place (and out the same way). Left to Nav2, the chair turned
into a classroom door at an angle, MANA stopped it for the door post in its lane, and it stood
there. The stairwell's landing is reached through its 1.1 m door the same way.

Before a door the chair lines up by the lidar, not by the map: `scan_checks.door_ahead` finds
the opening in the wall ahead (its middle, its width, the chair's turn from square to the
wall) and the chair takes its place across the door from that. The localisation had the chair
0.37 m beside the stairwell door's axis, and MANA held it before the door's post. Where no
opening is found (the door's leaf hides the wall from inside a room) the chair goes by the
place it has. Only what the chair is off across the door's line is made up: it does not back
for a place it is already past, nor step at a slant towards the door's wall (MANA held both).

**Out of a room with no room to turn round.** At room 105's place the open door's leaf ends
0.7 m from the point the chair turns about, and its corners swing 0.78 m: MANA's gate holds
the turn round to the door both ways. The chair then turns back as it came in and backs out
through the door along its line, and turns in the corridor.

**The localisation** (AMCL on the level's map; the numbers here are not yet backed by a committed log; reruns on the lab Monday 7 Dec) is
within 0.1 m while Nav2 drives (measured against Gazebo's pose). It lags a turn on the spot: 0.2 m and 0.16 rad out after one, 1.2 m
after three. So go_to makes its own short moves by odometry from where the localisation had
the chair before them, and afterwards tells the localisation where they left it. Nav2 gets its
next goal only once the localisation agrees with the place told (within 0.3 m, up to 10 s):
inside the stairwell it had the chair 5.6 m away, was still there 0.8 s after it was told, and
Nav2's planner, which starts from where the localisation has the chair, said "Start occupied".

**The lift** (Gazebo's Elevator; it has no door sensors, its door shuts on whatever is in it):

1. Nav2 to the stop in the corridor, 1.8 m before the door; go_to turns the chair to the door
   and squares it to the wall the door is in by the lidar (`scan_checks.wall_angle`): 0.09 rad
   off square, its look through the doorway met the door's jamb and the door never counted as
   open.
2. Call the lift. Wait until the lidar has seen the door shut and then open with the way clear
   through to the cabin's back wall. A door found open is not trusted: it may shut at any moment.
   It is the door that is watched (`scan_checks.sees_past`: open when the lidar sees past the
   door's plane into the cabin), so somebody standing in an open doorway is not taken for a
   shut door, and the door's 12 s count from when it was seen to open.
3. Straight in, by the time the door has left (it stays open 12 s; `open_s`): not into the
   doorway without time for all of it and a second more, at the pace of the last second (MANA
   slows the chair between the jambs); on while backing out would still be in time;
   held by MANA in the doorway for 1.5 s, out again; at the last moment to back out, out unless
   MANA lets the chair go and the way on takes less than half the time left. Past that moment a
   hold of MANA's can leave the chair in the doorway: only door sensors would help. A passage
   given up before the doorway leaves the chair where it stands (MANA holds a chair backing
   towards the corridor's wall); one given up in it is backed out of, just clear of the door.
   The lift is called again from there; three tries, then the lift counts as blocked.
4. Ask for the level, turn round in the cabin while the door shuts and the lift goes. A turn
   MANA's gate holds there (something beside the chair) is made again once the lift stands;
   held still, the trip stops in the cabin and says so: never out facing the back wall.
5. On arrival the level's map is loaded and AMCL told where the chair is. Out, nose first, when
   the door is open and the way out clear; not through in time: back into the cabin, ask for the
   door again.

**The stairs** (the chair climbs backwards on its tracks; a storey is two flights and a half
landing):

1. Through the stairwell's door onto the landing, **the wheels held with MANA**
   (`UserCommand WHEELS`: the core's manual mode, on wheels) and the user's speed at its lowest
   (as many `SLOW_DOWN`s as take it to 0.25). After, the user's speed and mode are put back as
   MANA had them before (`DriveRequest` `automatic`, `user_mode`, `user_speed`): as many
   `SPEED_UP`s, `AUTOMATIC` only to a user who was in automatic mode, `TRACKS` to one in manual
   mode on tracks. MANA sees the stairs from the door, and its gate, left
   to choose, turns the chair round where it stands and backs it up the flight; held, it
   starts no flight while the chair is still in the doorway or being lined up. Its stops and
   its question before stairs down hold as ever. The speed matters because MANA's stop
   distance grows with the speed it allows: 1.47 m from the nose at the user's full speed,
   more than a landing 2.5 m deep leaves, 0.94 m at the lowest. On landings the chair finds
   itself from the stairwell's walls with the lidar (Nav2 has no map of a half landing): across
   the stairwell and its heading from the side walls, along it from an end wall where one is in
   the lidar's sight (it looks ahead, 240 degrees: nose to a flight none is), else by odometry.
   It turns about the landing's middle and goes across rear first. **That move was written for
   a core that looked ahead only and does not work with the core as it is now** (5 Dec): MANA
   holds a backing chair for what is behind it too (0.96 m off at the lowest speed, by its
   settings), and on a
   landing 2.5 m deep with the flight's line 0.9 m from the side wall no move onto the line is
   left. It waits for MANA's rule for coming close to walls at a crawl. The test chair has the
   same rear stop, and `test_held_behind_as_ahead_on_a_landing_the_stairs_are_given_up_and_said_so`
   shows the result: the stairs given up and said so, the chair on the landing on its wheels.
   (The 5 Dec runs in this item are not yet backed by a committed log; reruns on the lab Monday 7 Dec.) One flight has been
   climbed in Gazebo by MANA's gate with go_to saying go on (5 Dec, ground floor to the half
   landing, the chair started on the landing nose to the flight); the move on the half landing
   to the second flight has not been made.
2. Up a flight: onto the flight's line, nose to it (a chair whose tracks are 0.15 m clear of
   the side wall and the spine keeps the line it stands on), MANA's own choice given back (`AUTOMATIC`),
   and slowly forward, no nearer than 0.45 m. `AUTOMATIC` whatever the user's mode, since the
   gate takes no flight in manual mode; a user's manual mode comes back with the hold after the
   flight. A trip stopped while the gate takes a flight leaves MANA in automatic mode: manual
   mode there would put the chair back on the wheels it had held. MANA stops the chair and asks ("Stairs ahead.
   Turn the chair round to climb them backwards", the core's `climb_reverse`; before that
   setting it said "Stairs ahead, changing to tracks"), its gate takes the driver's go on for
   the answer and takes the flight (round, back to the first riser, tracks, up, wheels past
   the top, round again) while go_to only says go on. Under that question go_to goes forward
   nowhere else: asked while the chair is not lined up (coming through the stairwell's door),
   it stands, and the stairs are given up and said so. Where MANA lets the chair go right up to the
   flight without taking it, go_to does it itself: rear to the flight, back to 0.44 m from the
   first riser, **the tracks asked of MANA** (`UserCommand TRACKS`), up at 0.15 m/s, 0.55 m
   past the top edge, wheels again (`WHEELS`). **Never while MANA stops the chair for the
   ground ahead** ("Step ahead, stopping", a drop, stairs down): on its tracks MANA lets the
   user over a step, and a stop of MANA's is not go_to's to lift. The stairs then count as
   blocked and the trip says so.
3. Down a flight: go_to asks the user first ("Stairs down ahead. Say yes to go down on tracks")
   and does nothing until the yes. Nose to the flight. Where MANA sees the stairs it stops the
   chair and asks itself; go_to passes the user's yes on (`UserCommand YES`: on a flight down
   after the user's own yes only, never going up) and MANA's gate
   brings the tracks down and takes the flight. Down at 0.12 m/s, wheels again past the foot.
4. On the new level: its map, AMCL's pose, out through the door, the user's speed and mode
   back as they were.

**A blocked way.** Nav2 plans round what the floor layer and the lidar put in its costmaps by
itself. When a goal cannot be reached, go_to drives that level junction by junction; the piece
that fails is left out of the graph and the route found again: through classrooms B and C round
a cable across the corridor between their doors, by the stairs when the lift is blocked. When
nothing is left it says so ("There is no way to corridor east 4 (c42@3-c46@3 blocked)") and
stays where it is. A junction itself is a point to pass, not a place to stand: with something
lying on it (the world's clutter has a 5 cm stack of paper 0.2 m from one; MANA's floor finder
puts it in the costmap, and a goal there has no valid path) the next point is the goal.

## What had to change in the campus5 world for this chair

Found with the chair as delivered, no MANA (`~/sim/out_b14n_stairs1`, `_lift1`, `_idle`; these
runs are not yet backed by a committed log; reruns on the lab Monday 7 Dec):

* **Friction.** The world's collisions had Gazebo's default friction of 1.0. The chair's tracks
  are made for stairs with 2.0 (its own `stairs.sdf`), and two surfaces slide at the lower of
  the two: the track ends slipped on the stairwell's first riser and the chair stood 0.55 m from
  it. Every static collision now has 2.0, so the chair's own coefficients decide.
* **The ground floor.** It was a 1 cm collision box lying on the plinth's box, 2 mm lower. The
  chair's wheels sank through it and jammed: in the corridor before the lift it moved 14 cm and
  stood with its wheels commanded. The ground floor now collides as one box down through the
  plinth, which is only drawn.

`test_campus_floor.py` fails on the world as it was and passes now.
