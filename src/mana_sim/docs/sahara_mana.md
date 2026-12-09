# MANA on the SAHARA chair (Gazebo)

`launch/sahara_campus.launch.py` starts the SAHARA stair-climbing wheelchair (`src/sahara_description`,
`src/sahara_bringup`; its controller gets a braking limit, see below) in a Gazebo world with MANA
between its driver and the chair. It
builds on `launch/sahara.launch.py` (#388, `docs/sahara-chair.md`): the same sensor overlay
(`urdf/sahara_sensors.urdf.xacro`, mounts in `config/sahara_mounts.yaml`), the same two 3D camera
readers, SAHARA node (motion, the rear readers' reports marked `behind`, the lidar) and core with
`rear_sensors`, and #394's SAHARA host (`sahara.SaharaHost`, in the SAHARA node with `drive`), the
last gate before the chair: the core's stop and speed limit, the chair's speeds, the watchdog, the
way a request was decided for, the wheels held until stair mode is in, no turn on a flight. It adds
the all-round view (`urdf/sahara_campus.urdf.xacro`: eight 3D cameras round the chassis) and the SAHARA
gate (`mana_sim/sahara_gate_node.py`) in front of the host: the all-round view, the walkers, the
swept turns and edges, and the flight plan, which sends the chair's mode (the SAHARA node's
`mode_map` is false and the host follows the mode sent). Driver -> `/cmd_vel_driver` -> gate ->
`/sahara/gate_cmd` -> host -> `/sahara/cmd_vel` -> `sahara_controller`. Its own settings are in
`config/sahara_mana.yaml`.

```bash
colcon build --packages-up-to mana_sim && source install/setup.bash
ros2 launch mana_sim sahara_campus.launch.py                          # stairs.sdf, MANA on
ros2 launch mana_sim sahara_campus.launch.py world:=campus5 start:=lobby models:=$HOME/sim/campus5_models
ros2 launch mana_sim sahara_campus.launch.py world:=campus5 start:=room_305 with_mana:=false
```

## Arguments

| Argument | Default | |
|---|---|---|
| `world` | `stairs` | `stairs` (sahara_bringup's 8 steps and landing), `campus5` (written by `mana_sim.campus_world` into `/tmp/mana_campus5_<uid>`), or a path to an SDF world |
| `start` | | campus5: a name in `config/campus5/destinations.yaml` (`lobby`, `room_305`, `lift_2`, `stairs_1` ...) |
| `x`, `y`, `z`, `yaw` | | spawn pose, over `start` |
| `models` | `$CAMPUS5_MODELS` | the campus models (`python3 -m mana_sim.campus_fetch <dir>`); without them plain boxes |
| `with_mana` | `true` | `false`: the driver drives the chair directly |
| `shadow` | `false` | with `with_mana:=false`: MANA still runs, its gate writing to `/mana_shadow/sahara/cmd_vel` and `/mana_shadow/sahara/mode`, not followed |
| `headless` | `true` | Gazebo server only |
| `traffic` | `true` | campus5: the moving cars and cyclist |
| `stairs_weights` | | stairs segmentation weights for the RGB cameras' ground classifier (needs torch): the camera's half of the core's two-sensor rule for stairs. Without them the core has the 3D camera alone: it stops at a step and never takes a flight by itself. Several files are comma-separated, each with its own share as `file@share` (below, "Stairs weights") |
| `rear_stairs_weights` | `stairs_weights` | the rear camera's classifier's own weights. It only has to find a flight going up behind (the chair climbs backwards); a down flight behind is a drop the rear 3D camera stops for. Gazebo frames from the rear mount (9 Dec): `stairs_plain.pt` at 2 % called 101 of 375 level views stairs (15 of 20 in corridors), `rgb_mend_s2.pt` at 10 % (#523's `file@share`) 1 of 375 (0 of 20), at the default 2 % 18 of 375, with flight A behind 35/36 and flight B 36/36 for both |
| `torch_path` | | a folder of Python packages with torch, for the classifiers only |
| `mounts` | | where the sensors sit; empty: `config/sahara_mounts.yaml` |
| `detector_weights` | | object detector (YOLO) on the front camera, reports on `/mana_detector/obstacle`; the gate passes them on to `/obstacle` (below) |
| `glass_weights` | | glass segmentation weights for the detector (glass doors and walls) |


## Stairs weights

`stairs_weights:=` takes one file, or several separated by commas, for both cameras' classifiers.
With a share after a file (`file@share`), each model is held to its own share of the picture and
the frame is stairs when any one of them marks that much; without, one mask (the most any model
gives a pixel) against 2 %. Use

    stairs_weights:=<stairs_plain.pt>@0.02,<rgb_mend_s2.pt>@0.10

| | `stairs_plain.pt` | `rgb_mend_s2.pt` |
|---|---|---|
| File | 7,758,811 bytes, sha256 `039cfc7356161bc8a7e47392dac67ea452f30748e5148e49c948f644345e49c9` (lab PC: `~/mana_live_assets/`) | 13,085,785 bytes, sha256 `2a696711e0ca04b41cca6c6dead4e7929b759475289a9ae67f64b7dbb5b7a2a8` (lab PC: `~/stairs_rgbd/runs/`) |
| Model | the small U-Net of `tools/train_stair_seg.py` | LR-ASPP on a MobileNetV3-Large backbone (torchvision, BSD-3; ImageNet start); needs torchvision beside torch in `torch_path` |
| Trained on | SANPO's training walks (CC BY 4.0) | `train_stair_seg.py --arch pretrained --augment --val-walks --epochs 20 --cap 3000 --seed 2` with `--extra-root` Mendeley's RGB-D stairs (#296, the `rgb_mend` arm, seed 2 of 3): SANPO's training walks (CC BY 4.0) and Mendeley's stairs (CC BY 4.0; its upstream data's licence not checked, `docs/datasets.md`). Colour only, no Gazebo frames |
| SANPO test walks, stair pixels | IoU 0.334 (`docs/results.md`) | precision 0.902, recall 0.609, IoU 0.572 (#296's run, 1,324 frames) |
| What it brings | stairs seen from a down flight's top edge (the stairs-down question needs them), at 2 to 5 % of the picture | flights going up whose risers are lit like their treads (flight B from the half landing), at 30 % and more |

`stairs_plain.pt` alone reads flight B of the campus stairwell as level from the half landing, so
MANA stops there for a step and never turns the chair round. `rgb_mend` weights alone never read a
down flight from its top edge (no stairs-down question) and call kerbs stairs (the zebra's curb
cut became a curb to climb). The 10 % for `rgb_mend_s2.pt` was chosen on the Gazebo frames of
`docs/results.md`, "Flight B from the half landing"; the check on frames that played no part in
choosing it is there too.

## Topics

The chair's own topics are under `/sahara` (its controller's `/cmd_vel` is remapped), so they do
not meet the names MANA's own simulated chair uses.

| Topic | Type | |
|---|---|---|
| `/cmd_vel_driver` | `geometry_msgs/Twist` | the driver (keyboard, Nav2, a script). Forward is the way the chair faces when it drives |
| `/user_command` | `mana_msgs/UserCommand` | the user: `YES` when MANA asks before stairs down |
| `/user_message` | `mana_msgs/UserMessage` | what MANA says |
| `/drive_request` | `mana_msgs/DriveRequest` | the core's decision (mode WHEELS or TRACKS, stop, speed limit, reason, steer advice) |
| `/sahara/flight` | `std_msgs/String` | the flight phase (below); `drive` when there is none |
| `/sahara/asked` | `geometry_msgs/Twist` | the move the gate asks of the chair, in the chair's frame: the core looks behind while it is backwards |
| `/sahara/cmd_vel`, `/sahara/mode` | | what the chair is sent (by the gate; by the driver with `with_mana:=false`) |
| `/sahara/status`, `/sahara/odom`, `/sahara/imu`, `/joint_states`, `/tf` | | the chair's (odometry is Gazebo's pose in the world frame) |
| `/camera/image`, `/depth/image`, `/rear/camera/image`, `/rear/depth/image` (and `camera_info`) | | #388's cameras and 3D cameras, front and rear |
| `/surround/<name>/depth`, `.../camera_info` | | the eight all-round 3D cameras |
| `/scan` | `sensor_msgs/LaserScan` | front 2D lidar, 180 degrees |
| `/gate_note` | `std_msgs/String` | what the gate held back this tick |
| `/floor_cloud` | `sensor_msgs/PointCloud2` | low things on the floor from the front 3D camera, in `base_link`, while something subscribes (Nav2 floor_layer) |

Frames: `odom` -> `base_footprint` from Gazebo (`/tf`, the chair's world pose: odometry starts at
the world's origin, not at the spawn point), then the chair's links from `robot_state_publisher`;
the sensors' frames are `config/sahara_mounts.yaml`'s.

## Stairs

MANA decides as for its own chair: tracks for stairs or a curb up, a stop and a question before
stairs down ("Stairs down ahead. Say yes to go down on tracks"), tracks after the yes, wheels on
level ground. The SAHARA chair climbs backwards on its tracks and goes down front first, so the
gate (`mana_sim/sahara_flight.py`) takes a flight in phases, while the driver keeps asking to go
forward (letting go pauses it; backing away before the climb ends it):

| Phase | |
|---|---|
| `turn` | at the foot: stop, turn round on the wheels so that the back faces the flight |
| `back` | reverse slowly until the rear wheels touch the first riser |
| `deploy` | stair mode, creeping back against the riser while the arms move |
| `climb` | up the flight backwards at up to 0.15 m/s; no turning while the chassis is pitched |
| `top` | the tracks lie flat on the landing and the chair has gone 0.8 m on (or stood still 1.5 s): drive mode |
| `face` | turn round again, the front the way the driver was going |
| `deploy down` | after the yes, at the top: stair mode |
| `descend` | down the flight front first at up to 0.15 m/s, no turning while pitched |
| `foot` | level again and 0.8 m on (or stood still 1.5 s): drive mode |

The user may also choose the tracks: `UserCommand` `TRACKS` on `/user_command` (the core's manual
mode: "Manual mode" on TRACKS) puts the chair in stair mode (phase `manual tracks`) and passes the
driver's command, capped at 0.15 m/s, both ways: going backwards MANA looks backwards. `WHEELS`
brings the wheels back, `AUTOMATIC` MANA's own decisions.

While the chair goes backwards (`back` to `top`) MANA looks the way it goes: the gate asks the chair
to go back on `/sahara/asked`, so the core reads the sensors behind (`rear_sensors`), the host
applies a request only for the way it was decided for (`DriveRequest.behind`), and the all-round
view is turned round and reported with `behind` set, to the core's memory of the way behind (the
gate reports for the way the core looks: also while the driver backs up on the wheels). The rear
3D camera's reader is `sahara_depth_node` with Stair mode's settings of its own
(`rear_stair_settings`), so the SAHARA node passes its reports on in drive mode and in stair mode,
never while the arms move (`sahara.rear_depth_reads`); the gate tells the front 3D camera's reader
its height in stair mode. A navigator that drives the chair
up a flight brings it to the foot facing the flight and then sends forward on `/cmd_vel_driver`
until `/sahara/flight` is back to `drive` on the landing; down, to the top edge facing down, answers
the question with `YES` on `/user_command` (the user's answer in a real chair) and sends forward
until `drive` at the foot.

## Sensors added to the chair

`urdf/sahara_sensors.urdf.xacro`'s (front and rear camera and 3D camera, lidar, GPS; the delivered
IMU), and the all-round view's, on the chassis (`base_link`) in `urdf/sahara_campus.urdf.xacro`:

| 3D cameras | Where | |
|---|---|---|
| `left`, `right`, `front_left`, `front_right` | 0.85 m up, 0.75 rad down, at the sides and front corners | 160x120, 1.75 rad wide |
| `rear_left`, `rear_right` | 1.0 m up at the back corners (in stair mode the back goes down) | |
| `front_low`, `rear_low` | 0.30 m up at the front of the footrest, 0.95 m up at the back, 0.9 rad down | the floor just ahead and behind |

There is no rider in the model: nothing stands for the rider's legs in front of the front camera.

With `extras:=true` (`urdf/sahara_extras.urdf.xacro`, mounts in `config/sahara_mounts.yaml`
`extras`), read by `mana_perception` `proximity_node` in the drive phase only:

- **Cliff lines**: 7 downward time-of-flight beams at each end, 0.25 m up and 0.6 rad down, over
  +-0.75 rad. They meet level floor 0.37 m ahead, 0.41 m to each side (past the wheels' lines).
  They report `GroundReport.CLIFF`: FLAT, or DROP with its depth (never CURB). Limits:
  - They read the floor against the chair's own level, so at a change of slope a step reads too
    shallow or too deep (only 1:12 ramps on the campus).
  - With a side 0.04 m or less from a kerb's edge they latch a drop stop.
  - The stop they latch holds while they are quiet (on manual tracks).
- **Ultrasonic ring**: three cones ahead and one behind, 0.5 m up. It reports
  `ObstacleReport.ULTRASONIC`, and it sees glass. Ahead, it leaves to the lidar:
  - an echo the lidar has at the same range in that cone;
  - an echo behind a nearer lidar return that is in the path.

  Nearer than 0.35 m, the lidar's blind range, it leaves an echo to the close approach only while
  that echo is the lidar's, come in as the chair came on (`proximity.Ring`). Limit: an echo at
  the same range as a lidar return off the path, in its cone, is taken for that return, even
  glass in the path.
- **Glass in Gazebo 8.15**: `visibility_mask` is honoured by `gpu_lidar` only. The 3D cameras
  (`depth_camera`, `rgbd_camera`) render glass whatever their mask (`runs/g4_sensors/probe`). So
  in simulation every 3D camera sees glass, which real ones mostly do not, and the ring's worth
  against glass cannot be measured here.

## What the gate checks besides the core

- A detector report reaches the core only while the chair goes forwards, and then only when a
  3D source (the 3D camera reader the chair travels towards or the all-round view, in the last
  0.5 s) also has something in the path within 1 m; glass always (the 3D cameras see through it).
  A detector alone mistook the corridor floor for a bed and stopped the chair in Gazebo.
  Not at all once the arms are tilted (stair posture): there the front 3D camera looks up and
  sees no ground, so the lidar is the only obstacle sensor ahead on the tracks.
- Behind in stair mode on and atop a flight (backwards, the arms all down): a lidar on the
  backrest, level in that posture (`/stair_rear/scan`), and a 3D camera on the backrest's top
  (`/stair_rear/depth`, read by `mana_depth_stair_rear` as it sits then, 0.51 m above the
  landing, 0.2 rad down). The lidar counts in `climb` once the tracks are all on the flight
  (pitched, and backed their length up it: at the foot it looks into the steps) and in `top`; the
  camera only with the chassis level as well (on the flight its reader takes the steps for
  things). The gate sends their obstacles to the core as `Source.STAIR_REAR`, behind, measured
  from the chair's end; of the two sensors' fresh reports, the nearer. In any other posture they
  look at the floor or the sky and are not read.
- People walking (all-round view, `surround.Tracker`): a cluster counts as a walker once it has
  walked 0.15 m; its velocity is a line fit over the last second (one leg's swing is not a turn);
  clusters in the shadow of something nearer are dropped. A walker is checked against the move the
  driver asks for: a chair asked to stand is not stopped for people passing it.
- Edges beside the wheels hold a turn; no turning on the tracks while the chassis is pitched; a
  turn on the spot that swings the chair into a walker's way within 1 s is held.
- The camera's stairs, kept with their place (`flight_witness.py`): turned round at the foot of a
  flight, the rear camera sees the steps close up, filling the frame, and the stairs models call
  that level ground (Gazebo, campus5 flight A). The front camera's stairs, seen with the 3D
  camera's step going forwards, are kept with the riser line (odometry), its height and the way
  in; backing onto that same riser, with the rear 3D camera reading a step of that height there,
  they count as the camera's report behind (`Source.CAMERA`). Anywhere else, another height, more
  than 60 s or 3 m on, the rear 3D camera's step stays a lone step and the core stops.
- The core stops for the chair's braking: SAHARA's model sets no acceleration limit on the wheels,
  so the launch sets the controller's (`max_linear_accel` 1.0, `max_linear_decel` 1.5 m/s2, a
  powered wheelchair with a rider; sources in the launch file) and `sahara_core.yaml`'s
  `decel_mps2` is the same.
