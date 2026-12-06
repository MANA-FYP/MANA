# The campus5 world: a street, a plaza and a 5-floor teaching building

A large test place for MANA on a wheeled robot (the Sahara team's megabot) or our chair, built
from real models (Gazebo Fuel, open licences) on a generated street and building. It is made by
`mana_sim/campus_world.py`; the models are downloaded by `mana_sim/campus_fetch.py` and are not
in the repository.

```bash
python3 -m mana_sim.campus_fetch ~/sim/campus5_models                 # once, about 135 MB on disk
python3 -m mana_sim.campus_world --models ~/sim/campus5_models --out /tmp/campus5
GZ_SIM_RESOURCE_PATH=~/sim/campus5_models:/tmp/campus5 gz sim -r /tmp/campus5/campus5.sdf
python3 -m mana_sim.campus_traffic megabot   # the moving cars and the cyclist (gz-transport)
```

By default the sun casts no shadows and there are no indoor lamps (the sun and the ambient light
light the rooms): that is what keeps the robot's sensors near or above half real time on the lab
PC (below). `--shadows` and `--lights rooms|corridors` look better and run slower; `--photo` adds
a free camera publishing `/photo` (for stills); `--maps-only` writes only the maps.
Without `--models` the generator still writes the world with a plain box for each model (the
tests use this).

## What is where

Frame: x east, y north, metres; the road surface is z = 0, the plaza 0.15 m above it.

| Part | Where | What |
|---|---|---|
| Road | y -14 to -6, x -70 to 95 | two 4 m lanes, asphalt, edge lines, dashed centre line; two cars drive west along it, keep their distance, and stop for people or the robot on a crossing or close ahead in their lane |
| Zebra crossings | x 12 and x 60 | 4 m stripes; a 3 m curb cut (1:12) with tactile paving at each end; signals at x 60 |
| Kerbs | y -6 and y -14 | 0.15 m drops everywhere else (a hazard) |
| Car park | x -50 to -14, y -6 to 16, at road level | 22 bays, 14 cars (hatchbacks, SUV, Prius, pickup), cones; a pedestrian ramp up to the plaza at x -14, y 2 to 4.5 |
| Plaza | x -14 to 95, y -6 to 45 | paving, lawns, oak and pine trees, lamp posts, benches, bins, a hydrant, a post box |
| Bicycle rack | x 4 to 11, y 3 | five bicycles; one more by the bus stop |
| Bus stop | x 64 to 76, y -6 to -2.6 | glass shelter with benches, a sign, a bus at the stop |
| Building | x 0 to 48, y 6 to 27 | 5 floors (3.6 m) and a roof; ground floor 0.30 m above the plaza |
| Entrance | x 15 to 26, y 2.7 to 6 | a platform with a step along its south side (a hazard), a 1:12 ramp at its east end, open glass automatic doors at x 19 to 22 |
| Across the road | y -32 to -22 | a brick terrace, seen but not reachable |

Inside, every floor has a 3 m corridor (y 15 to 18) the full length of the building, and:

* south side: the stairwell (x 0 to 4), classrooms A (x 4 to 12), B, C, the computer lab
  (x 28 to 36), D, a store room (narrow 0.75 m door); B and C are joined by an inner door, so a
  blocked corridor between them has a way round;
* north side: women's and men's toilets (0.85 m doors, cubicles, basins), the lift (x 8 to 12),
  classrooms E, F, G, a staff room, H;
* on the ground floor the lobby (x 12 to 28) takes the place of B and C: reception counter,
  sofas, a kiosk, a vending machine; a closed glass door ends the corridor at x 48 (a hazard).

Classrooms have a whiteboard, a teacher's desk and chair, 9 to 12 student desks with chairs, a
bookshelf, a cabinet, a bin and an open door leaf; some seats have a seated person. Rooms are
numbered floor * 100 + n (room 305 is classroom D on floor 3, which is level 2): 01 A, 02 B,
03 C, 04 lab, 05 D, 06 E, 07 F, 08 G, 09 staff room, 10 H (the ground floor has no 102 or 103).

Hazards, by floor: the stairwell's down flight beside every landing above the ground floor (the
top step is open to the landing), the entrance step, the kerbs, the closed glass door, glass fire
doors held open across the corridor at x 34, floor clutter on every corridor (a bag, a bottle on
its side, a can, a cup, paper, boxes) and a 2 cm cable: across the corridor between B and C on
floor 2 (with the way round through B and C), across half the corridor on floor 3, across the
corridor's dead-end east of D on floor 4.

People (animated, scripted, looping): on the pavement, on the x 12 crossing, across the plaza (a
child), a person with a walking cane by the bus stop, from the car park up its ramp, in the lobby,
one along each corridor (up and down its south half, y 15.5 and 16.25, from x 3 to 46.5); two
people talking on the plaza and at the corridor's west end on floors 1, 3 and 5, one waiting at
the bus stop; static seated and standing people. Actors have no collision in Gazebo, so the robot
can drive through them; the camera, the depth camera and the lidar see them. They do not step
aside either, so the corridor's north half (y 16.6 to 17.9) is left to a wheelchair.

## The lift

gz-sim's Elevator system (Harmonic) on a 2.0 x 2.4 m cabin and one sliding door per stop, stops
at every floor and the roof (6). Call it with
`gz topic -t /model/elevator/cmd -m gz.msgs.Int32 -p 'data: 3'`; its state is on
`/model/elevator/state`. The doors stay open 12 s. There are no door sensors (the system's
optional door lidars are left out for speed), so a door closes on whatever is in it.

Tried on the lab PC (in simulation, one run): the megabot spawned in the cabin on floor 1,
the lift called to level 2 rose 7.20 m (robot base 0.45 to 7.65 m) in about 12 s of simulation
time with the robot on board, and called back to level 0 brought it back to 0.45 m. The doors
were not checked on camera, and the robot did not drive in or out under its own power.

## Maps and destinations

`config/campus5/level<k>.yaml` (Nav2 map_server, 5 cm cells) for levels 0 to 4 (floors 1 to 5) and
5 (the roof), made from the world's geometry: every wall, slab edge, stair and model box that
reaches 0.05 to 1.9 m above the level's floor is occupied, and so are the stair voids, the kerbs
except the curb cuts, the open sides of the curb cuts and ramps, the entrance step, and the road except the zebra crossings (the robot is
meant to cross there). The lift's cabin is free on every level. People and floor clutter are not
in the maps. `config/campus5/destinations.yaml` names the rooms (`room_305`), toilets, lift doors
(`lift_3`), stairwell doors, hazards, the entrances, the bus stop, the car park and the roof, each
with its level, x, y, z and the yaw to face. The test `test_campus_world.py` checks that these
files are what the generator makes and that every destination is a free cell.

## Measured on the lab PC

Lab PC (RTX 4000 Ada, but Gazebo renders on the CPU there, in the mana-sim-nav container with 6
CPUs), shared with other simulation jobs at the time (load average 11 to 16 of 28 cores). One
run each, 60 s of wall time, the megabot (`mws_tilt.urdf`: RGB-D camera 640 x 480 at 30 Hz and
2D lidar) driving at 0.3 m/s with every sensor topic subscribed, the traffic node running:

| World options | Robot on | Real-time factor | Camera / lidar rate |
|---|---|---|---|
| default (no shadows, no lamps) | plaza | 0.82 | 24.5 / 8.2 Hz |
| default | corridor, floor 2 | 0.74 | 22.2 / 7.4 Hz |
| `--lights rooms` | plaza | 0.57 | 17.2 / 5.7 Hz |
| `--lights rooms` | corridor, floor 2 | 0.42 and 0.46 (two runs) | 12.5 to 13.8 / 4.2 to 4.6 Hz |
| `--lights rooms --shadows` | plaza | 0.14 | 4.3 / 1.5 Hz |

Real-time factor here is simulated time over wall time across the 60 s. Start-up: the server
publishes its first statistics 2 to 7 s after `gz sim` starts, and the robot's camera its first
image 4 to 8 s after the robot is spawned.

Two choices in the generator came from these measurements: every static collision is in one
link, checked with Bullet (`<collision_detector>bullet`): with DART's default checker the
2400-odd static boxes ran the world at 0.33 of real time without any robot, with Bullet at 0.96;
and the walkers' `male_visitor` and `cane_walk` skins are not stride-timed (`interpolate_x`),
as a walking `male_visitor` with it froze the rendering, and with it the simulation.

## Models and licences

All from Gazebo Fuel (fuel.gazebosim.org), downloaded without an account by `campus_fetch`, which
reads each model's licence from Fuel and refuses anything but CC0 1.0 or CC BY 4.0, and records
owner, name, version, licence and link in `SOURCES.json` beside the models. Each model's page is
`https://fuel.gazebosim.org/1.0/<owner>/models/<model>` (spaces as `%20`), for example
https://fuel.gazebosim.org/1.0/OpenRobotics/models/Prius%20Hybrid. Licences:
CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/) and CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/); the CC BY 4.0 models below are by the Fuel owner
named with them.

Changes made to the models: `campus_fetch` points each model's SDF at its own folder
(`model://<key>/`) and copies its textures beside its meshes; the generator draws the `desk`
model at 1.35 times its size (1.5 for the teacher's desk), copies the models' visuals into the
world with their poses (collisions replaced by boxes of their size), and makes the grass texture
from the CC BY `Grass Plane` photograph with its green channel raised by 12 %. Nothing else is
changed.

| Key | Fuel owner / model | Licence |
|---|---|---|
| prius | OpenRobotics / Prius Hybrid | CC0 1.0 |
| hatchback | OpenRobotics / Hatchback | CC0 1.0 |
| hatchback_red | OpenRobotics / Hatchback red | CC0 1.0 |
| hatchback_blue | OpenRobotics / Hatchback blue | CC0 1.0 |
| suv | OpenRobotics / SUV | CC0 1.0 |
| pickup | OpenRobotics / Pickup | CC0 1.0 |
| bus | OpenRobotics / Bus | CC0 1.0 |
| bicycle | athackst / bicycle | CC BY 4.0 |
| oak_tree | OpenRobotics / Oak tree | CC0 1.0 |
| pine_tree | OpenRobotics / Pine Tree | CC0 1.0 |
| lamp_post | OpenRobotics / Lamp Post | CC0 1.0 |
| stop_sign | OpenRobotics / Stop Sign | CC0 1.0 |
| stop_light | OpenRobotics / Stop light | CC0 1.0 |
| hydrant | OpenRobotics / Fire hydrant | CC0 1.0 |
| mailbox | OpenRobotics / Mailbox | CC0 1.0 |
| litter_bin | OpenRobotics / LitterBin | CC BY 4.0 |
| trash_bin | OpenRobotics / TrashBin | CC BY 4.0 |
| bench | OpenRobotics / AirportBench | CC0 1.0 |
| cone | OpenRobotics / Construction Cone | CC0 1.0 |
| asphalt | OpenRobotics / Asphalt Plane | CC0 1.0 |
| grass | OpenRobotics / Grass Plane | CC BY 4.0 |
| actor_walk | OpenRobotics / actor - relative paths | CC BY 4.0 |
| female_walk | Luca / FemaleVisitorWalk | CC BY 4.0 |
| kid_walk | Luca / VisitorKidWalk | CC BY 4.0 |
| cane_walk | Luca / PatientWalkingCane | CC BY 4.0 |
| male_visitor | OpenRobotics / Male visitor | CC0 1.0 |
| male_phone | OpenRobotics / MaleVisitorPhone | CC BY 4.0 |
| female_visitor | OpenRobotics / FemaleVisitor | CC BY 4.0 |
| male_sit | OpenRobotics / MaleVisitorSit | CC BY 4.0 |
| desk | OpenRobotics / Desk | CC BY 4.0 |
| office_chair | OpenRobotics / OfficeChairBlack | CC BY 4.0 |
| office_chair_grey | OpenRobotics / OfficeChairGrey | CC BY 4.0 |
| wooden_chair | OpenRobotics / WoodenChair | CC0 1.0 |
| table | OpenRobotics / Table | CC0 1.0 |
| bookshelf | OpenRobotics / Bookshelf | CC0 1.0 |
| cabinet | OpenRobotics / WhiteCabinet | CC BY 4.0 |
| vending | OpenRobotics / VendingMachine | CC BY 4.0 |
| sofa | OpenRobotics / Sofa | CC BY 4.0 |
| info_counter | OpenRobotics / InformationCounter | CC0 1.0 |
| kiosk | OpenRobotics / DigitalKiosk | CC0 1.0 |
| toilet | OpenRobotics / Toilet | CC BY 4.0 |
| sink | OpenRobotics / BathroomSink | CC BY 4.0 |
| exit_sign | OpenRobotics / ExitSign | CC BY 4.0 |
| extinguisher | OpenRobotics / Extinguisher cabinet | CC BY 4.0 |
| monitor | OpenRobotics / MonitorAndKeyboard | CC BY 4.0 |
| backpack | OpenRobotics / JanSport Backpack Red | CC0 1.0 |
| backpack2 | OpenRobotics / Backpack | CC0 1.0 |
| coke_can | OpenRobotics / Coke Can | CC0 1.0 |
| plastic_cup | OpenRobotics / Plastic Cup | CC0 1.0 |
| water_bottle | iche033 / Water Bottle | CC BY 4.0 |
| cardboard_box | OpenRobotics / Cardboard box | CC0 1.0 |

Generated here (no outside source): the road, kerbs, plaza, building, stairs, lift, glass, cables
and their paving, brick, terrazzo, vinyl, tile, ceiling and concrete textures (drawn by the
generator; the grain of several is taken from the CC0 asphalt photograph).

## Not in this world

* No real cat or dog: Fuel has only toy and cartoon animals (Google Scanned Objects plush toys);
  none were found in AWS RoboMaker's or osrf's model sets.
* No bus shelter, whiteboard or zebra model on Fuel: those are built here from boxes.
* The cyclist is a seated person's model on a bicycle, moved as one; there is no pedalling.
* The outdoor area is generated, not a real map: no Fuel or AWS world was a campus with a
  street (Baylands is a park, the city worlds are Gazebo Classic).
