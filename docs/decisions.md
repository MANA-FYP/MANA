# Design decisions

Each decision records what we chose, what else we looked at, and why. A decision can be revisited; when it is, the old entry stays and a new one says what changed.

## D1. Lidar localisation indoors (#43)

**Chosen, and measured in Gazebo (#43, docs/results.md *Lidar localisation indoors*):** slam_toolbox. Map a building once with its mapping mode, then run its localisation mode against the saved map. Its pose is to be the `LIDAR_MAP` position source: the switch to it and back when GPS drops out is not measured yet (#42).

MANA needs to know where the user is inside a building when GPS is gone, so a helper can be told where to come. That needs a position **on a map of the building**. A track of how far the device has moved since it came in drifts and does not name a place.

| Option | What it gives | Sensor | On ROS 2 Jazzy as a package | Fit for "where in the building" |
|---|---|---|---|---|
| FAST-LIO2 | Lidar-inertial odometry, with a local map built as it goes | 3D lidar and a time-synchronised IMU | No: built from source | Odometry only: no saved map to localise against, so it drifts |
| KISS-ICP | Lidar odometry from point clouds, no IMU needed | 3D lidar point clouds | No: its ROS 2 wrapper is built from source | Odometry only, as above |
| slam_toolbox | Mapping, and localisation against a saved map | 2D lidar scan | Yes, `ros-jazzy-slam-toolbox` 2.8.5 | Yes: the pose is on the building's map |
| AMCL (Nav2) | Localisation against a saved map | 2D lidar scan | Yes, `ros-jazzy-nav2-amcl` 1.3.13 | Yes, but it needs a map made by another tool |

How the package column was checked, with `apt-cache policy` on Ubuntu 24.04, against the ROS 2 package lists of 6 October 2026:

```
ros-jazzy-kiss-icp: no package
ros-jazzy-fast-lio: no package
ros-jazzy-slam-toolbox: 2.8.5-1noble.20260915.204151
ros-jazzy-pointcloud-to-laserscan: 2.0.2-3noble.20260920.234619
ros-jazzy-nav2-amcl: 1.3.13-1noble.20260921.024928
ros-jazzy-robot-localization: 3.8.3-1noble.20260915.182602
```

KISS-ICP and FAST-LIO2 have no package. Other lidar odometry does: `ros-jazzy-rko-lio` (lidar-inertial odometry) and `ros-jazzy-mp2p-icp` (an ICP library). They are odometry too, so the point below applies to them as well.

Why slam_toolbox:
- it gives a position on a saved map;
- it both makes the map and localises against it, so one tool covers both steps;
- it installs as a package, so CI and every member's machine get the same version through rosdep.

What slam_toolbox needs, like AMCL:
- **A starting pose on the map** (`map_start_pose`, or the dock where the map was started).
- **A 2D scan.** With a 3D lidar, `pointcloud_to_laserscan` (`ros-jazzy-pointcloud-to-laserscan` 2.0.2) cuts a horizontal slice. A slice taken in the device's frame tilts on the same ramps and stairs that keep `two_d_mode` off in D2, so on a slope the scan meets the floor or the ceiling. The slice should be cut level, in a frame that follows the IMU's roll and pitch, or kept short of the floor. This is to be checked in Gazebo. `world.launch.py lidar:=3d` does the first: `level_frame_node` publishes `base_level` (the IMU's roll and pitch taken out) and `pointcloud_to_laserscan` cuts the cloud there into `scan_raw`.

FAST-LIO2 and KISS-ICP are odometry. Either could later feed the EKF below as a better motion source than the wheels on stairs, but neither answers the question MANA has to answer indoors.

What would change this:
- the Gazebo lidar is 3D and its scans are poor for 2D mapping;
- slam_toolbox's position error against Gazebo ground truth is too large for a helper to find the user. Measured in #43: a mean of 0.19 to 0.23 m over two laps, but jumps of 0.95 to 1.27 m along a bare corridor in every run (results.md), which the EKF of D2 is to refuse.

## D2. Fusing IMU, wheel encoders and GPS (#43)

**Chosen:** robot_localization, as in its own documentation, with two EKFs and navsat_transform (`src/mana_position/config/localisation.yaml`, `launch/localisation.launch.py`).

- **`ekf_local`** fuses the wheel odometry and the IMU in the `odom` frame. It is smooth and drifts, and it is the `ODOMETRY` source (`odometry/local`).
- **`navsat_transform`** turns GPS fixes into positions in the `map` frame (`odometry/gps`).
- **`ekf_global`** also fuses `odometry/gps` in the `map` frame (`odometry/global`), and publishes the `map` to `odom` transform.
- **`two_d_mode` is off**, because the device tilts on ramps and stairs, and the tilt is what the core reads. In 3D every axis must be measured, or its variance grows without bound, so the wheels also give `vz = 0` in the device's own frame, which stays true on a ramp.
- **One absolute heading per filter:** the IMU's yaw. navsat_transform takes its heading from the IMU too (`use_odometry_yaw: false`), because the wheels give only turning speed, not a heading referenced to the earth. Gazebo's IMU gives yaw in the world frame; a real device needs a magnetometer-backed IMU, or another source of heading.
- **`ekf_global` owns the `map` to `odom` transform.** slam_toolbox also publishes one by default, so it runs with `transform_publish_period: 0.0` (off). Its pose goes to the position node on `lidar/pose`, and later into `ekf_global` as a pose input.
- **`use_sim_time`** is a launch argument for every node, so in Gazebo the filters and the position node's freshness checks use the simulation clock.

The topic names are launch arguments, so they can be remapped to the Gazebo bridge (#14) without editing the files.

## D3. What a driver may still do after MANA stops the chair (#76)

**Chosen:** after a stop, no forward motion at all, but the driver may turn on the spot and reverse at up to 0.3 m/s. Turning is capped at 1.0 rad/s at any time, and nothing moves while the slides change between wheels and tracks.

MANA stops the chair for a user's STOP, for a drop or stairs down at the edge, for an obstacle close ahead, and while it asks about stairs down. In each case the hazard, or what the user stopped for, is ahead. Forward is what must not happen, so the drive request's stop caps forward speed at zero for every driver: the supervisor (#77) and the autopilot (#78).

| Option | After a stop | Problem |
|---|---|---|
| Nothing moves | The chair is held still until the stop clears | The stop clears only when the hazard leaves the sensors' view, and the chair cannot leave it: it is stuck at a drop edge or in front of an obstacle |
| **Turn or reverse slowly** | The driver can move away from what is ahead | Turning swings the chair's ends (on tracks the front is 1.1 m from the centre), and nothing senses what is behind |
| Anything below the speed limit | A stop only slows the chair | A stop that does not stop is not a stop |

Why reversing is slow: the chair has no sensor that looks backwards, so a slow reverse leaves the driver time to see what is behind. Turning on the spot near a drop is the open risk; the open test world (#79) and the scored drives (#81) will show whether it needs a rule of its own, such as no turning within `edge_m`.

**Since then:** the simulated chair has a second lidar at its back, and with the front one (270 degrees each) it sees all round (`mana_sim/allround.py`). What a turn or a reverse the driver asks for would meet, and a person walking at the chair's side or back, is sent to the core labelled `beside` or `behind`. The core stops for it as for any obstacle, says where it is, and the drive request carries `still`: the host then holds the turn and the reverse too, until the report is gone for `hold_s`. A stop for something ahead still leaves them, as above. In Gazebo on main, a chair stopped for a person kept turning into them, and reversed into another (city world, review of #390). The reverse stays capped at 0.3 m/s; a drop behind the chair is still not seen (a lidar's plane is above the ground).

## D4. A step that only one sensor sees (#103)

**Chosen:** a step up or a curb measured within `edge_m` by one trusted sensor, with no second sensor to confirm it, stops the chair ("Step ahead, stopping"). The stop holds in manual mode too, unless the user has chosen tracks, which is how they cross it on purpose. It does not stop a chair already on tracks. A report without a distance, such as the camera alone seeing a picture of stairs, still only slows down.

The design has two rules: a change of mode needs two independent sensors, and a stop needs none. Before this, a step seen by one sensor only slowed the chair down. In the dark, where the camera cannot be trusted, the 3D camera alone saw the stairs and the curb, and MANA drove onto both on wheels (found while writing the coverage table, #82).

| Option | One-sensor step at the edge | Problem |
|---|---|---|
| Slow down only (before) | The chair rolls onto it on wheels | A mishap whenever the second sensor is lost |
| Change to tracks | It crosses | One sensor would change the mode: the picture of stairs shows why that is not allowed |
| **Stop, and let the user choose tracks** | It waits; the user crosses on purpose | The user has to act; in the dark that is the safe default |


## D5. How long a stop holds (#97)

**Chosen:** a stop for a drop, an obstacle, a lone step or the stairs-down question holds for `hold_s` (0.5 s) after its hazard was last seen. While it holds, a hazard up to `release_m` (0.1 m) past its limit still counts, so it is released only once the hazard is clearly further away (hysteresis). Choosing tracks to cross a step, a yes, and the user's own go are checked every tick and never held. After the clock goes back (a world reset, a bag played again) nothing seen before counts. A yes heard up to `answer_s` (2 s) after the stairs-down question was last asked still answers it, since one reading can end the question a moment before the user's yes is heard.

Before this, each tick decided from the latest reports alone. In the noisy runs of #54, one distance reading just past `edge_m` or `obstacle_stop_m`, or one lost camera report at the stairs-down question, released the stop for a tick, and it happened again and again while the chair waited.

| Option | After a stop within the limit, 200 noisy runs each | Problem |
|---|---|---|
| Latest reports only (before) | the chair moved on in 196 drop, 167 manual-mode drop and 197 dark-corridor runs, by up to 0.24 m | One reading releases a stop; a yes heard on such a tick is lost |
| Hold for `hold_s` only | moved on in 4 drop, 0 manual-mode and 19 dark-corridor runs, by up to 0.07 m | Readings that sit just past the limit still release it once `hold_s` has passed |
| **Hold, and `release_m` past the limit** | 0 of 200 in all three | A hazard that really is gone is waited for 0.5 s more |

Why 0.5 s: it is as long as a report counts (`max_age_s`), so a stop never holds on a hazard older than any report the core would still use. Why 0.1 m: the noise assumed in #54 is 0.02 m plus 5 % of the distance, about 0.04 m at the drop's 0.5 m and 0.06 m at the obstacle's 0.8 m, so a reading past 0.1 m is rare while the hazard is still at the limit.

## D6. Stop distances from the front of the device (#96)

**Chosen:** the reports keep giving distances from their own sensor. The core turns them into distances from the device's front, for the current mode, from a `Mount`: where the front is on wheels and on tracks, and where each sensor is, all ahead of one point of the device. `edge_m` and `obstacle_stop_m` then hold from the front. While the slides change mode (2.5 s), the longer front counts. With all values at 0, the default, the distances are used as reported, as the scripted world's already are. The simulated chair's values are in `src/mana_sim/config/core.yaml`: front 0.47 m ahead of the centre on wheels and 1.1 m on tracks, the cameras 0.35 m and the lidar 0.4 m.

The device also moves on after a stop is decided: through the reaction (from a sensor frame to the wheels braking), then while it brakes. In Gazebo, with the distances from the front alone, the front stopped 0.34 to 0.35 m before the edge on wheels and 0.015 to 0.15 m on tracks. So `edge_m` and `obstacle_stop_m` (and the lone step's edge) are widened by that travel: `v × reaction_s + v² / (2 × decel_mps2)`, with `v` the speed limit of the last decision that was not a stop, times `top_mps`. The last moving speed counts, not the current one, because the speed limit is 0 while stopped, and the stop would release. A slowed device gets a shorter allowance than one at full speed. The allowance assumes the device already moves at the last speed limit. When the core has only just slowed it down, the device is still faster than that for the reaction and the braking. In a small simulation of the chair (1.2 m/s, 0.5 s reaction, 3 m/s², 10 Hz ticks) that left it 1 to 3 cm inside the drop and obstacle limits. In the Gazebo runs below there was more room. A measured speed (wheel odometry) would close the gap. All three values are 0 by default (no allowance). The simulated chair uses the host's top speed (1.2 m/s), the drive plugin's braking (3 m/s²) and a reaction of 0.5 s. A ground report comes every 0.2 s of simulation time, the core ticks every 0.1 s and the host every 0.05 s. With 0.4 s, one of 11 drop runs on wheels stopped 0.497 m before the edge. At full speed, 0.5 s adds 0.84 m; at the slow-down speed (0.3), 0.20 m.

| Gazebo drop runs (front to the edge, standing still) | Wheels | Tracks |
|---|---|---|
| Distances from the sensors (before) | 0.24 to 0.28 m | past the edge by 0.57 to 0.71 m |
| From the front | 0.34 to 0.35 m | 0.015 to 0.15 m |
| **From the front, with the travel (reaction 0.5 s), 10 runs each** | 0.53 to 0.61 m | 0.85 to 0.98 m |

| Option | Who knows what | Problem |
|---|---|---|
| Each sensor node subtracts the front | The node knows its own mount | It does not know the mode, and the front on tracks is 0.63 m further ahead than on wheels. Every node would need the mode |
| **The core subtracts it** | The core knows the mode, and gets each mount as a parameter | The mounts are set in one more place, the core's parameters. A test keeps the simulation's in step with the model |
| Keep the distances from the sensors | No one | On tracks the front is 0.75 m ahead of the 3D camera, so a stop at 0.5 m from the camera leaves the front past the edge |

A hazard the front has already reached reads 0 m, the worst case. An unknown distance stays unknown. The directions the user hears count from the front too, since they read the same reports.

## D7. Manual mode when the user's input or the ground sensors go (#85)

**Chosen:**
- **The user's input stops.** The user's commands (stop, go, mode, speed) are single events, not a stream, so silence is not a command. MANA keeps manual mode and the speed the user chose. Its stops still apply. The host stands the chair still when the driver's own stream (`cmd_vel`) goes quiet for `watchdog_s` (D3).
- **Every ground sensor is gone.** MANA slows down to `slow` in manual mode too, on the undercarriage the user chose, with the same message as in automatic mode. Before, manual mode came first in the tree and kept the user's speed, with nothing able to see a drop.

| Option | Problem |
|---|---|
| Leave manual mode when the user is silent | A user who drives on without speaking would be taken out of manual mode. That is not their choice, and nothing is unsafe in silence while MANA's stops apply |
| Keep the user's speed with no ground sensor | A drop can no longer be seen, so no stop can come in time at full speed |
| **Slow down, keep the user's undercarriage** | The user drives slower until a ground sensor is back |
| Stop until a ground sensor is back | A dead camera would leave the user stuck where they are. Automatic mode slows down for this, it does not stop |

**Since then (D20):** on the chair, whose 3D camera is the one sensor that sees a drop, the slow-down lasts only over the ground that camera last measured; then it stops, and the driver may still turn and reverse.

## D8. The decision thresholds, from a sweep (#86)

**Chosen:** the thresholds stay as they are: `edge_m` 0.5 m, `obstacle_stop_m` 0.8 m, `obstacle_slow_m` 2.0 m, `step_m` 2.0 m, `max_age_s` 0.5 s, `min_trust` 0.5 and `slow` 0.3. Each was swept with `tools/sweep_thresholds.py`, which moves one threshold at a time and keeps every other at its default. Each value plays all 15 scripted scenarios of the time 100 times, on #54's noisy runs, with the same seeds for every value (seed 1). `glare` and `person_leaves` were added after the sweep, so a run now plays 17 and gives other totals. The sweep gives a lower bound for most of them, and each value sits above that bound with a margin. The stop distances also have to fit the chair's real stopping distance, which the scripted world does not have: it brakes at once.

```bash
python3 tools/sweep_thresholds.py --runs 100            # all seven
python3 tools/sweep_thresholds.py --runs 100 step_m     # one of them
```

Why each value:

- **`edge_m` 0.5 m.** At 0.3 m and below there are mishaps even with instant braking: 1 at 0.3 m and 0.25 m, 4 at 0.2 m. From 0.35 m there are none. 0.5 m keeps 0.15 m above that. On a device, the travel after a stop is added on top (D6). Larger values pass a few fewer runs: 1,435 at 1.0 m, against 1,445.
- **`obstacle_stop_m` 0.8 m.** In the scripted world a smaller value always passes more (1,451 at 0.5 m, 1,420 at 1.3 m), because the chair stands still the moment it stops. So this value is set by the stopping distance instead. An obstacle that appears 1.2 m ahead of a chair at top speed is stopped for, with 0.36 m or more to spare, only from 1.5 m/s² of braking (#84). 0.8 m, with D6's allowance, is kept until the real chair's braking is measured.
- **`obstacle_slow_m` 2.0 m.** Nothing from 1.2 to 3.0 m changes the results by more than 8 runs in 1,500, so the slow-down starts where #84's stopping model assumes it does.
- **`step_m` 2.0 m.** Below 1.75 m the chair changes to tracks too late for the marks: 1,386 runs at 1.5 m and 1,128 at 1.0 m pass. From 1.75 m all values pass the same 1,445. 2.0 m keeps 0.25 m above that and 0.5 m above where it drops, and a larger value only adds 0.1 s to the mean time per 0.5 m.
- **`max_age_s` 0.5 s.** 0.2 s passes fewer runs (1,429), and from 0.25 s nothing changes. The scripted hazards do not move, so an older report costs nothing here. On a moving device, a report 0.5 s old is 0.6 m behind at top speed. A report's age is part of the reaction that D6's allowance covers (0.5 s in the simulation). So 0.5 s is not raised.
- **`min_trust` 0.5.** No value from 0.3 to 0.7 changes the results by more than one run. The noise moves trust by only 0.05 around 0.9, and the dark scenarios send the camera's trust at 0.2, below every value swept. So the sweep cannot place it. The trust the models send has to be calibrated first (#87). This works both ways. In `glare`, MANA drives on past a drop that only the 3D camera sees, at trust 0.3, because that drop is false. A real drop reported the same way would be driven past too. The rule is right only while a model's trust means what it says, which is what #87 has to show.
- **`slow` 0.3.** The sweep cannot judge it: the "Slower on the ..." marks compare against the default 0.3 itself, so any higher value fails by definition (1,067 to 1,070 runs). 0.2 makes the chair slower (24.4 s mean time against 20.7 s), and fewer runs pass (1,247). #84's stopping model takes 0.36 m/s (0.3 of 1.2 m/s) as the speed near a hazard.

In every table, the default row passes 1,445 of 1,500 runs: the defaults fail a mark in 55 noisy runs. #54's table in `docs/results.md` shows which scenarios fail under noise. "level: s slowed" is the mean time not at full speed in `level`, where nothing is in the way. It is 0.02 s for every value, so no threshold makes the chair slow down for nothing.

| `edge_m` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 0.2 | 1446 of 1500 | 4 | 0.02 | 20.6 s |
| 0.25 | 1448 of 1500 | 1 | 0.02 | 20.6 s |
| 0.3 | 1450 of 1500 | 1 | 0.02 | 20.6 s |
| 0.35 | 1448 of 1500 | 0 | 0.02 | 20.7 s |
| **0.5** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 0.7 | 1443 of 1500 | 0 | 0.02 | 20.7 s |
| 1.0 | 1435 of 1500 | 0 | 0.02 | 20.8 s |

| `obstacle_stop_m` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 0.5 | 1451 of 1500 | 0 | 0.02 | 20.7 s |
| 0.65 | 1449 of 1500 | 0 | 0.02 | 20.7 s |
| **0.8** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 1.0 | 1436 of 1500 | 0 | 0.02 | 20.7 s |
| 1.3 | 1420 of 1500 | 0 | 0.02 | 20.7 s |

| `obstacle_slow_m` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 1.2 | 1440 of 1500 | 0 | 0.02 | 20.7 s |
| 1.6 | 1438 of 1500 | 0 | 0.02 | 20.7 s |
| **2.0** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 2.5 | 1442 of 1500 | 0 | 0.02 | 20.7 s |
| 3.0 | 1446 of 1500 | 0 | 0.02 | 20.7 s |

| `step_m` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 1.0 | 1128 of 1500 | 0 | 0.02 | 20.4 s |
| 1.5 | 1386 of 1500 | 0 | 0.02 | 20.6 s |
| 1.75 | 1445 of 1500 | 0 | 0.02 | 20.6 s |
| **2.0** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 2.5 | 1445 of 1500 | 0 | 0.02 | 20.8 s |
| 3.0 | 1445 of 1500 | 0 | 0.02 | 20.9 s |

| `max_age_s` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 0.2 | 1429 of 1500 | 0 | 0.02 | 20.7 s |
| 0.25 | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 0.3 | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| **0.5** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 0.8 | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 1.2 | 1445 of 1500 | 0 | 0.02 | 20.7 s |

| `min_trust` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 0.3 | 1444 of 1500 | 0 | 0.02 | 20.7 s |
| 0.4 | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| **0.5** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 0.6 | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 0.7 | 1445 of 1500 | 0 | 0.02 | 20.7 s |

| `slow` | runs that met every mark | mishaps | level: s slowed | mean time |
|---|---|---|---|---|
| 0.2 | 1247 of 1500 | 0 | 0.02 | 24.4 s |
| **0.3** (now) | 1445 of 1500 | 0 | 0.02 | 20.7 s |
| 0.4 | 1070 of 1500 | 0 | 0.02 | 17.6 s |
| 0.5 | 1067 of 1500 | 0 | 0.02 | 15.7 s |
| 0.6 | 1067 of 1500 | 0 | 0.02 | 14.4 s |

![The runs that met every mark, for each threshold's values](diagrams/threshold-sweep.png)

The chart is drawn from these tables by `python3 tools/sweep_charts.py` (needs matplotlib).

Still to do: check the chosen values again in Gazebo once #16 runs, and measure the real chair's braking, which `obstacle_stop_m` and the D6 allowance wait for.

## D9. The track request counts from the tracks' tip (#144)

**Chosen:** on wheels, a step two sensors confirm is measured from the tracks' tip, not the front wheels, when the core decides to ask for tracks. The tip is what meets the step once the tracks come down. The core adds `front_tracks_m - front_wheels_m` to `step_m` while on wheels (`Mount.tip_lead_m`). On tracks, and while the slides move, the distances already count from the tracks' front, so nothing is added. The drop and lone-step stops keep `edge_m` from the front of the current mode, as in D6. With no mount (all 0, the scripted world) nothing changes.

| Option | Problem |
|---|---|
| Keep `step_m` from the front wheels | In Gazebo the tracks were asked for 1.31, 1.32 and 1.28 m before the step (stairs, curb, imu_lost), measured from the tip, against a mark of 1.5 m: the tip is 0.63 m ahead of the front wheels on the simulated chair |
| Measure every ground report from the tracks' tip on wheels | The drop stop would also come 0.63 m earlier on wheels. Safe, but it changes stops that already meet their marks, and it is the wheels, not the raised tracks, that roll over a drop |
| **Count from the tip for the step decision only** | One more number in the step check. Stairs going down are asked about from the tip too, which is earlier, so safer |

Measured in Gazebo, all ten scenarios, twice. Second run (the one in [`results.md`](results.md)): the tracks were asked for 1.92 m (stairs), 1.97 m (curb) and 1.96 m (imu_lost) before the first step, from the tip, and 35 of 39 marks are met, up from 32. First run: 1.97, 1.93 and 1.96 m, and 34 of 39. There `picture` missed "Slower on the way to the picture" on its first sample: at 0.1 s, still at the start, the 3D camera's level ground came before the camera's picture of stairs, and the core said "Level ground" at full speed. Every later sample was slowed. The step rule needs two sensors and `picture` has one, so this change does not touch it. Which sensor reports first differs from run to run; #151 is about starting slow until every ground source has reported.

## D10. Slow at start-up until each ground sensor has reported (#151)

**Chosen:** the host says how many ground sensors it has (`Mount.ground_sensors`; the classifier and the detector count as the camera). Until that many have reported once, the core slows down and says "Waiting for the ground sensors, slowing down". A more telling reason to slow down, such as a possible step, comes first. The simulated chair sets 2 (the camera and the 3D camera). The default, 0, keeps the scripted world and the phone as they were. A sensor counts once it has reported, even with low trust, as the camera in the dark corridor.

| Option | Problem |
|---|---|
| Keep going on whatever has reported | In one full Gazebo run (D9) the 3D camera's level ground came first, and `picture` drove its first tick at full speed towards a picture of stairs |
| Learn the sensors from the first seconds | The core cannot tell "one sensor" from "the other is not up yet" without waiting, and how long is a guess |
| **The host says how many it has** | One more parameter in `core.yaml`, beside the mount |

Measured in Gazebo, all ten scenarios (results in [`results.md`](results.md)): 35 of 39 marks, the same marks met as on `main`. The wait showed in `stop` for its first 0.3 s, while only one sensor had reported. In this run the camera reported first in `picture`, so the race did not come up; the unit tests feed the 3D camera first.

## D11. With the IMU lost, the 3D camera takes the chair's pitch from the floor (#156)

**Chosen:** `depth_node` reads the ground with the chair's pitch added to the camera's mounting tilt. The pitch comes from the IMU's motion report. When there is none (the IMU lost, or a report older than `motion_max_age_s`), the pitch now comes from the floor plane in the bottom rows of the depth image (`mana_perception.depth.floor_pitch`). On a plane, 1/depth is a straight line in the image row, and its slope and offset give the camera's tilt and height above that plane. The fit is used only when the bottom rows are one plane (within 1 %) at about the camera's mounting height (within 0.25 m). Otherwise the tilt is the mounting's alone, as before. Only the pitch is taken from the fit, never the height, so a step down still reads as one.

**Why.** In Gazebo's `imu_lost`, the IMU drops out halfway up the stairs. The run captured the moment the chair stopped: ground truth put it at x = 22.03 m, pitched 27.3° nose up, with its tracks over the top lip. Read with the mounting tilt alone, the depth image was a drop at 0 m. The core stopped for it, and because the chair had stopped, it stayed pitched and the false drop never cleared. It sat there from 14.8 s to the end of the 90 s run. On that same image, the floor fit gives a chair pitch of −27.3°, the ground truth's, with a residual under 0.01 %.

| Option | Problem |
|---|---|
| Keep the mounting tilt alone | A chair halfway up stairs reads the top as a drop under it and stops for good |
| Report the depth as untrusted without the IMU | A real drop would then be missed too |
| **The floor plane gives the pitch, within bounds** | It needs true depth: a monocular model's depth bends the plane (up to 17° off on real phone frames, `demo/README.md`), so the phone demo does not use it |

Measured in Gazebo, all ten scenarios (results in [`results.md`](results.md)): `imu_lost` meets all four marks. "On tracks until the ground is level" is shown at 18.2 s, and the chair reaches the end of the run (6.82 m, as `stairs` does) with no mishap. Gazebo met 36 of 39 marks; the three left were #118, where a stop counted as released when the chair rolled on while braking. Counted by the stop itself, as the mark says, all 39 are met. On synthetic depth, the fit gives the pitch to within 0.5° from 27° nose up to 10° nose down. Stairs or a drop ahead leave it at 0°, and over a floor 0.4 m lower it gives no pitch, so the drop is still read.

A limit (Waqas, #165): the fit takes whatever plane is under the bottom rows. On a level chair where a ramp starts under them, it takes the ramp's plane for the floor and reads the ramp ahead as level until the chair is on it. On synthetic depth, a 0.1 slope starting 0 to 0.3 m ahead of the camera was read as flat (fitted pitch about 6°), and one starting 1 m or more ahead was still read as a ramp. This happens only with the IMU lost, and a ramp is the benign case: the steps down that matter are kept by the height bound above.

## D12. The camera's obstacle distance is the nearer of box height and depth (#88)

**Chosen:** on the phone, each detected obstacle's distance is the box height's estimate (a typical
height for the class and the camera's focal length), or the depth model's median over the middle of
the box when that is nearer. Before, the depth replaced the box height whenever it was there. The
depth model stays Depth Anything V2 Metric **Indoor** Small, outdoors too.

**Why.** On 413 boxes of real SANPO walks (`results.md`, #88), the depth was better from 2 m out
(median error 17 percent against 29), but under 2 m it read people 1.5 times too far, on 14 of 15
boxes, where box height did better. Too far is the unsafe side: the chair stops later. The nearer
of the two kept most of the depth's accuracy (19 percent) and read more than 20 percent too far on 6
percent of the boxes.

| Option | Problem |
|---|---|
| Box height always (as on ROS) | 38% of boxes read more than 20% too far; 39% of boxes cut by the frame do (36% median error) |
| Depth whenever there is one (as before) | Under 2 m it reads 1.5 times too far |
| Depth only for boxes cut by the frame (an option in #88) | Better than box height there (17% against 36%), but no better under 2 m, where it matters |
| The outdoor model outdoors | 2 to 3.5 times too far on every band |
| **The nearer of box height and depth** | Errs near: may slow or stop the chair early, for a moment |

**Limits.** The depth was measured in the model's own metres. The demo scales it so that level
floor at the bottom of the picture lies at the phone's height, which SANPO does not give, so
the scaled depth's error is not measured here. The frames are SANPO's chest and head cameras on
people walking, not a phone in a holder on a chair. This is the camera alone; on the chair, the 3D
camera and the lidar measure the distance, and ROS's detector keeps box height.

## D13. Going down stairs: the floor at their foot is not a drop, and a tilted lidar is not used (#52)

**Chosen:** two changes, found by playing `stairs_down` in Gazebo.

1. **In the core**, after the user's yes to stairs down, a drop report no deeper than `down_drop_m` (0.6 m) counts as those stairs, but only while another sensor itself still reports stairs down, and only at the edge (within the distance at which the drop would stop the chair). Only a sensor's own stairs down keeps the yes alive. A deeper drop, a drop of unknown depth, a drop seen with a curb or flat ground, a drop further on, or any drop without a yes still stops the chair (Waqas, #173 review).
2. **In the simulation's sensors node**, the lidar's echoes are not sent as obstacles while the chair is pitched or rolled more than `scan_max_tilt_rad` (0.17 rad, about 10°). That is steeper than the ramps it drives on wheels (7° on the route). A tilt older than 0.5 s is not used, so an IMU that goes quiet does not turn the lidar off for good. This is a workaround for the simulated 2D lidar's single scan plane, not a rule for the real chair: on stairs it means the core hears of an obstacle (a person at their foot) only from the cameras, and the Gazebo runs do not test that.

**Why.** In the first runs the chair asked at the top, waited for the yes, and started down on tracks. Then it stopped for good twice.

- **At the top edge.** Once the 3D camera is past the edge (it is 0.35 m ahead of the chair's centre), the steps are in its blind zone. The nearest ground it sees is the floor at their foot, 0.52 m lower, one step down. It reads that as a drop (`read_ground` cannot tell a flight seen this way from a ledge), and the drop branch comes before the "going down" one.
- **On the stairs.** Pitched nose down, the 2D lidar's scan plane runs into the steps and the floor ahead. Every echo is then an obstacle, so the chair stopped with "Obstacle ahead, stopping".

| Option | Problem |
|---|---|
| Let the "going down" branch come before the drop branch | A real drop while going down would never stop the chair |
| Make the 3D camera read a single deep step as stairs down | It cannot tell a flight from a ledge when the steps are in its blind zone; on a platform edge that would hide a real drop |
| **After the yes, a shallow drop at the edge is the stairs while another sensor still sees them; a deeper one still stops** | A ledge up to 0.6 m deep at the foot of stairs the user agreed to go down, while the camera still sees those stairs, would not stop the chair |
| Judge each lidar echo against the ground ahead | A 2D lidar has one plane: on a tilted chair every echo is at the same height in the chair's frame, so floor and obstacle look alike |
| **No lidar obstacles while the chair is tilted more than 10°** | On stairs, obstacles come only from the cameras; the lidar is back once the chair is level |

Measured in Gazebo with the first version of change 1, before the #173 review narrowed it (any shallow drop after the yes counted as the stairs), not the code in this repository now: 44 of 44 marks. `stairs_down` asks at the top at 2.2 s and waits 1.56 m before the stairs until the yes (said at 20 s). It goes down on tracks, is back on wheels at 5.13 m, and reaches the end (6.01 of 6 m) with no mishap. The other ten meet all their marks, as before.

With the narrower relabelling of the #173 review, all eleven again: 43 of 44 marks in one run. `stairs_down` asked at 1.0 s, waited 1.53 m before the stairs until the yes, was back on wheels at 5.15 m and reached 6.04 of 6 m with no mishap. `imu_lost` missed "Shows 'On tracks until the ground is level'" once: at the top of the stairs, with the IMU gone, it asked about stairs down and stopped there. Played again, it met every mark in 2 of 2 runs with this change and in 2 of 2 without it; the ask without a yes is not touched by this change, and it fits the 3D camera's reading with no IMU at the top of a climb (#171). A second run of all eleven on 17 November, whose traces make the table in `results.md`: again 43 of 44, the same `imu_lost` miss (it asked at 12.4 s and stopped at the edge at 19.2 s); `stairs_down` asked at 0.9 s, waited 1.58 m before the stairs, was back on wheels at 5.14 m and reached 6.01 of 6 m. So with this change `imu_lost` has missed that message in 2 of 4 runs.

## D14. The detector's trust stays its confidence (#87)

**Chosen:** the object detector keeps sending its confidence, times the light factor, as the trust of
its reports. It is not mapped through a calibration.

**Why.** On SANPO-Real (`results.md`, #87) the confidence was under-confident from 0.3 to 0.8,
with a low overall error (0.074 on the train split, 0.071 on test) because most detections sit in
the well-calibrated bins under 0.2. Two maps fitted on the train split lowered the test error to
0.027 and 0.028. What they change where the core decides is the gate: both put a trust of 0.5 at a
confidence of 0.30. Near the gate neither is exact (their trusts of 0.5 to 0.6 were right 39 percent
of the time, against 80 percent for the raw confidence there), so a map is a lower min_trust in
disguise: more objects passed, a lower share of them right. Keeping the confidence keeps the
operating point at 0.5 until min_trust is decided on its own (more people caught against more false
stops, `results.md`), with that trade in view rather than as a side effect of calibration
(#175).

| Option | Problem |
|---|---|
| **The confidence as the trust** | Under-confident from 0.3 to 0.8: a confidence of 0.4 to 0.5 is right 77 to 80 percent of the time, and the core ignores it (min_trust 0.5) |
| Platt scaling of the confidence | ECE 0.028 on test; moves the gate to a confidence of 0.30, so it decides min_trust by the back door (its trusts of 0.5 to 0.6 right 39 percent of the time) |
| Isotonic regression | The same: ECE 0.027, the gate at 0.30, trusts of 0.5 to 0.6 right 39 percent of the time |

**Limits.** The test split has 1803 detections, so the bins near 0.5 hold only 66 to 101 each.
SANPO's frames come from cameras worn by people walking, not the chair's camera. A larger set
(more sessions with masks) could carry a map over better. The ground classifier's calibration and
the light factor on dark frames are still open (#38, #89).

## D15. A person sensed by Wi-Fi slows the device and never stops it (#194)

**Chosen:** a new report, `PresenceReport` (source `WIFI_CSI`, `present`, an optional `zone`, and
the trust every report has), on the topic `presence`. While a recent (2.5 s), trusted one says a
person is present, the core slows to 30 % with "Someone may be near (zone 1), slowing down". It comes
after every other slow-down for a hazard. Every stop, every change to tracks, manual mode and every
hazard the cameras or the lidar place come before it, and it never stops the device. The checks
for the ground sensors at start-up, the alert link and the position come after it. All three slow
to the same 30 %, so the device's speed is the same either way, but while someone may be near,
their message ("Waiting for the ground sensors (1 of 2 up: ...), slowing down" and the others) is
not shown (#198).

**Why.** Wi-Fi sensing (#194, measured in #195's section of `docs/results.md`) tells whether a person is in the room, and in
which zone, from how they change the channel state of a Wi-Fi link. It needs no light, and it
found people standing still (in two of the three zones the movement stayed at the empty room's
level). Radio also passes walls, so it could sense a person the cameras cannot see, round a corner
or behind a door, but the recordings it was measured on are line of sight. And it gives a
zone, not a distance or a bearing, so it cannot say whether the person is in the path. A stop on
it would stop the device in any room with someone in it. Slowing down is what a careful driver
does on hearing someone near and not seeing them; the cameras and the lidar still stop it once the
person is in front.

| Option | Problem |
|---|---|
| Send it as an `ObstacleReport` with an unknown distance | The obstacle rules stop or slow by distance; with none, it either does nothing or is taken as near and stops the device for a person anywhere in the room |
| Stop while a person is sensed and not seen | The device would not move in any occupied room; one zone of a room is metres wide |
| **A report of its own that only slows, below every hazard** | Slows the device in an occupied room even when the person is far from its path; at 30 % that costs time, not safety |
| Ignore it until it gives a distance | Wastes the one sensor that works through walls and in the dark |

**Limits.** Measured on one office's recordings (two ESP32-C6 boards), not yet on our own boards
or on a moving device: the boards are fixed in a room, so this is for a device in a known place,
such as a home or a ward, with its own few minutes of recordings. Sensing from the device itself,
moving, is not covered. The demo's `/wifi` screen shows the verdict; feeding it to the core is the
next step there.

## D16. A static tip-over margin slows the device and stops it, but not on a flight of stairs

**Chosen:** `mana_core/stability.py` computes the static tip-over angle margin in the pitch and
the roll plane: from the device's pitch and roll, the height of its centre of mass (CoM) above the
ground contact, the CoM's offset ahead and to the left, and the support rectangle (wheels: axle to
axle and wheel to wheel; tracks: contact length and spacing). At each edge it is atan2(distance
from the CoM to the edge, CoM height), less how far the slope tilts gravity towards that edge; the
margin is the least of the four. Level and centred it is atan(half the rectangle / CoM height).
A rule "tipping" sits after the stairs-down question and the way down and before manual mode, so
a driving command does not tip the device over. Below `margin_slow_deg` (15) the core slows to
30 % with "Tilting, slowing down"; below `margin_stop_deg` (8) it stops with "Tipping risk,
stopping", and the stop holds until the margin is `margin_release_deg` (2) above it. **On tracks,
level across and tilted along, or with a step in sight, it does not stop:** it holds the slow speed
and says "Tipping risk on the stairs, holding the slow speed". Rolled is never a flight: stairs
tilt along, so a roll below the stop margin always stops. This is a judgement for the team to
review: a stop on the nosings leaves the device tilted with the rider on it and the way down or up
is the way out. Only the stop is above "step" and "slip": the slow-down gives way to a confirmed
step or wheel slip on wheels, which change to tracks (at the slow speed too), so a ramp does not
keep the device on wheels in front of stairs. A tipping stop is held while the IMU is lost.
Unknown geometry (`com_height_m` or the support at 0, as in the scripted world and on the phone)
turns the rule off.

**Why.** The supervisor's plan asks for balance and a minimum stability margin as a safety
constraint. The angle margin is the simplest measure that can be explained from a picture, and it
is the angle form of the static margin of Messuri and Klein (1985; the energy margin is the
alternative in `docs/mpc-design.md`). The force-angle measure (Papadopoulos and Rey, 2000) would
add inertial forces from acceleration and turning; this one does not, so it holds for a slow
device (the core's speeds are small). A CoM height sensitivity (`margin_per_metre_of_height`)
shows how the rider's seat height moves the margin.

**Placeholders.** The mechanical team's masses and CoM are not available. The simulated chair's
come from `model.sdf` (73 kg, CoM about 0.09 m under the chassis origin in wheels mode) plus a
rider at the seat (0.6 m above the chassis origin, 0.1 m behind its centre), made by
`mana_sim/payload.py` (`payload_kg:=N` on the launch). The contact is 0.37 m below the chassis
origin; wheels 0.64 x 0.70 m, tracks 1.6 m (on stairs; the flat belt is 0.7 m) by 0.48 m. With
100 kg the CoM is about 0.68 m up. The thresholds 15 and 8 degrees are conservative guesses. The
rule does not yet see acceleration, a turn or a step's edge; none is measured in Gazebo.

## D17. The chair's own pitch jump is a second witness for a step up, never for a drop or a stop (roadmap item 14)

**Chosen:** `mana_core/proprio.py` watches the IMU's pitch over the last two seconds and, while the
chair is driven forward, says "bump" when the nose comes up fast: 0.08 rad (4.6 degrees) within
0.15 s, or 0.10 rad (5.7 degrees) within 0.15 m of driving at up to 0.6 m/s. The vote carries its
own stamp and trust and counts for 1.5 s. The core uses it in one place. When a camera or 3D camera
report of a step or curb going up gives a distance within `step_m`, a fresh bump counts as the second
sensor, so the chair changes to tracks with the other sensor failed (the camera in the dark, the
lidar's plane above the step). Switched on per host with `Mount.proprio_vote` (the simulated chair's
`core.yaml`: on; the phone and the scripted world: off).

The rules, each tested in `tests/test_decision.py`:

- **It confirms a step or curb up and nothing else.** With any usable report of a drop or of stairs
  down, the bump counts for nothing; stairs down still ask, and a drop still stops.
- **It cannot stand alone.** The step report must be there, fresh, trusted, with a distance (the
  camera's picture of stairs has none, as before).
- **It is asked only by the branch that changes to tracks.** The stop branches (drop, obstacle, lone
  step, stairs down) and the manual and user-stop branches come before it and do not look at the
  bump. A bump cannot release a stop or a hold, and it never starts the chair.
- **A bump with no step report slows down.** "Bumped something, slowing down", at 30 %, in the
  slow-down branch, after every other reason to slow and below every stop: the front met something
  that no sensor saw.
- **No branch moved.** The tree's order is the same as before.

**Why.** Papers on proprioceptive terrain sensing (BorealTC, IMUnet; `docs/navigation-literature.md`,
roadmap item 14) classify the ground from the IMU, motor current and wheel odometry, and work when
the camera is blocked. The chair meets a riser with its own body, so that signal is independent of
the cameras. The numbers come from the simulated chair's geometry: wheels of 0.15 m radius, axles
0.64 m apart. A front wheel climbing the Gazebo route's 12 cm curb lifts its axle by 12 cm over
0.147 m of travel, pitching the chassis by 11 degrees, most of it in the first 5 cm. A 15 degree ramp
pitches it by 3.5 degrees over the same 0.15 m. A 17 cm riser (the stairs) is higher than the wheel,
so the wheel stalls against it and gives little; there the two cameras have to agree, as before.

| Option | Problem |
|---|---|
| Let the bump confirm a stop's step too (`_lone_step_at_edge`) | It would release the "Step ahead, stopping" stop, which is the rule this keeps |
| Let a bump alone change to tracks | A rough floor or a hand on the frame would put the chair on tracks |
| A fixed pitch limit | A ramp of 15 degrees or more crosses it; the rise over 0.15 m of travel tells a riser from a ramp |
| **A rise within a short travel or time, counted only with a step report** | Misses a riser the wheels cannot mount, and a camera report with no distance |

**Limits.** Thresholds are reasoned from the geometry and the simulated chair, not measured: there
is no hardware run and no Gazebo run of this change yet. The stops take the first word, so on a
healthy approach the chair stops 0.5 m or more before a curb the 3D camera alone sees ("Step ahead,
stopping") and never reaches it: the vote helps where the step report is farther than the stop
distance when the front touches it, such as a distance read too long. Letting a bump confirm the lone
step as well would make the chair climb a curb it is already against, but it would release a stop,
so it is left to a decision. The motor current is not in `MotionReport` on main: `add()` takes a
`motor_current_rise` flag, which nothing sends yet, for a smaller rise to be enough. The detector
reads nose up as negative pitch (REP 103, as the Gazebo IMU reports it); the scripted world's
`pitch_rad` is positive on a way up and has no speed, so the vote cannot fire there.

## D18. A siren or a horn heard slows the device and never stops it (#47, plan V.9)

**Chosen:** a new report, `SoundReport` (kind SIREN or HORN, the tagger's confidence, a bearing when known, the stamp and the sensor's trust), on the topic `sound`. While a recent (2.5 s), trusted one is at or above the floor for its kind (siren 0.22, horn 0.08, the F1-best scores on UrbanSound8K folds 1 to 5, `Limits.siren_min_confidence` and `horn_min_confidence`), the core slows to 30 percent and says "A siren nearby, slowing down" ("on your left", "on your right", "ahead" or "behind you" when a bearing is known; a siren before a horn, then the surer). The branch sits just above "someone near", below every stop, every change to tracks and every slow-down for a hazard. In manual mode it slows the user too, as a hot motor does, and never speeds them up. It never stops and never moves the device, and it is not a reason to release anything.

**Why:** Blind pedestrians use traffic sound, but as one cue among others, and it fails when vehicles are quiet or the sound is masked or comes from a turning lane they cannot place (RNIB 2021; the "cross when quiet" strategy in the orientation and mobility literature; hybrid and quiet vehicles and masking reduce the cue). A tagger on a phone microphone has no distance and, from one microphone, no direction. So a sound can only say "take more care", never "it is safe" and never "go that way". Slowing is the one response that cannot move the user towards the source.

**Looked at and not done:** stopping for a siren (a false trigger would stop a chair in the street, and the stops are the ones the sensors can place); steering away from the sound (no bearing from one microphone, and the source may be behind the hazard); letting silence speed the chair up (sound alone never raises a speed). A bearing is in the message for a microphone array later.

**Checked:** `tools/verify_tree.py` has a siren layer and an invariant, "a siren heard changes nothing but to slow down" (same stop, mode and never a higher speed than the same inputs without it). `tools/sound_hazards.py --rule` gives the false-trigger rate of the floors on the saved scores of UrbanSound8K (docs/results.md).

## D19. A chair that climbs only backwards asks to be turned round at a step (#376)

**Chosen:** the core's limit `climb_reverse`, off by default and on in `config/sahara_core.yaml`. On, a step up or a curb that two sensors confirm within `step_m` ahead stops the chair and says "Stairs ahead. Turn the chair round to climb them backwards" (or the curb's words). The chair may turn on the spot, as after any stop (D3). While it is asked to reverse, the core reads the sensors behind (`two_way.py`) and its rules for a step are as before: tracks for a step two sensors agree on, stops and slow-downs from what is behind. SAHARA's host changes into Stair mode once the rear wheels stand against the first step, as SAHARA's own climb does.

**Why:** SAHARA climbs stairs backwards only. Changing to tracks for a step ahead does nothing there, and driving on would put the front wheels on the step.

| Option | Problem |
|---|---|
| The chair turns itself round | MANA does not steer SAHARA; the room to turn is not measured |
| Reverse the sign in the host: drive at the stairs, climb when told | The rule would live in one host, and the user would hear nothing |
| **Stop and ask the user to turn** | The user has to do the turn |

It is not asked while looking behind, not on tracks on a slope (a flight is no place to turn), and not when a sensor reports stairs down (that question comes first). One sensor alone slows or stops as before.

**The landing at the top.** Backing up a flight, the rear 3D camera gets past the top while the tracks still lie on the nosings, and reads the level landing as a drop at 0 m that grows with the way past the top (0.5 m past: 0.3 m deep). Stopping there would leave the chair on the top steps. With `climb_reverse` on, `sahara_depth_node` sends such a drop as unknown only if it is no deeper than level ground would read at the camera's distance past the top nosing (that distance from where the last riser was read and the odometry since) plus 0.1 m. A ledge at the top reads its own height deeper than the landing, so it stays a drop (rendered frames: the tracks' end 0.63 to 0.67 m short of the edge at the first stop, as with `climb_reverse` off). A drop that came into view from further off stays a drop until Stair mode ends or the chair has been level for `level_hold_s`, not only until one frame of other ground.

The unknown goes out on the one ground topic, so the monitor gets the same weakened report as the core. It is the one place where a stop is relaxed before the monitor sees it. A monitor rule on the raw drop would stop at every landing, so there is none.

**Limits:** shown in Gazebo only, with a stand-in for both cameras' ground classifiers. The core does not check that there is room to turn. Needs `rear_sensors`: core_node refuses `climb_reverse` without it. A ledge of about 0.2 m or less at the top is not told from a landing, and a top riser that was not read puts the top one tread too near (the landing then reads 0.17 m deeper than expected). With no riser read at all, a landing is a false stop, not a hidden drop. The odometry is read as the path the chair has gone, not along the slope.

## D20. With the 3D camera gone, no driving onto ground it has not seen (g3's finding, 9 December)

**Chosen:** on a host with a 3D camera (`depth_required`, the chair), while the core has no fresh, trusted ground report from it (its node died, ran out of GPU memory, is blind, or has not reported yet), the device goes forward only over the ground that camera last measured. The core keeps where that ground ends, along the way it has gone: the last trusted report's `_reach` (level ground to `seen_to_m`, or up to where a change begins), from the place the device was at that report's stamp. The 3D camera measures the ground only in a strip down the middle of its image (`depth.ground_points`: the middle 0.3 of the width; with the chairs' 1.2 rad lens, `atan(0.3 tan 0.6)`, 0.2 rad either side: `Mount.depth_strip_rad`). While odometry runs on unbroken since that report, the core keeps the device's place and heading from it, and the point a drop's stop distance (`drop_stop_m`: `edge_m` plus the travel while stopping) ahead of the front, where the device now heads, must lie inside that strip and short of the end of the ground: so a turn, then a drive on, ends it as soon as that point leaves what was measured (after a turn of 0.25 rad on the spot the chair is not let drive at all; review of #414). Without odometry the way gone is counted from the speeds the core allowed, straight on, which is never less than the way gone. While that point is on the ground seen, it slows down as before ("Cannot see the ground ahead, slowing down"). Once it is not, it stops: "Cannot see the ground ahead, stopping". The end of the ground seen is taken for a drop, the worst it could be. Without such a measure, or without odometry or the host's top speed (`top_mps`) to tell how far it went since, it stops at once. Once stopped, `release_m` (0.1 m) more must be free before it goes on (backing away, by odometry). Before the 3D camera's first report the stop says "Waiting for the ground sensors (1 of 2 up: the camera), stopping". A fresh report from the 3D camera ends it. It is a new branch, "blind", below every hazard stop, going down after a yes, tipping and "turn round", and above manual mode and the change to tracks, so a driving command does not roll on.

**After a yes to stairs down, "going down" stays above "blind".** A yes needs stairs down that two sensors confirm; the camera and its classifier count as one, and no node sends lidar ground reports, so on the chair one of the two is the 3D camera, seen within `down_forget_s` (1.5 s) or the yes lapses. Putting "blind" first would stop the chair on the top edge, tracks over the nosing, whenever the 3D camera's reports there lapse for `max_age_s`, which the rules for the top edge (D13) were written to avoid. A host that sends lidar ground reports could start down a flight the 3D camera did not see; the invariant in `tools/verify_tree.py` says "no yes" for that reason (review of #414).

As after any stop, the driver may turn on the spot and reverse slowly (D3). A chair with sensors behind (`two_way.py`) reads its rear 3D camera while it reverses, and each way keeps its own end of the ground seen, held at a change of way as a held edge is. On a flight (on tracks and tilted, `_on_flight`) it does not stop: a stop on the nosings is the worse (D16), and it goes on slowly as before.

**Why:** the 3D camera is the only sensor that sees a drop. Before, it gone only slowed the chair. In Gazebo the SAHARA chair then crept until its footrest was 0.24 m past a kerb's edge (g3, the 3D camera's node out of GPU memory at start), and in the scenario `kerb_edge_no_depth` without the extra sensors its front ended 0.31 m past the edge line, held there by the SAHARA gate's all-round view, not by MANA.

| Option | Problem |
|---|---|
| Slow down only (before) | It keeps going into ground nobody has seen; at the slow speed it still goes over a kerb |
| Stop at once | A camera frame dropped for half a second would stop the chair; the ground it just saw clear is ground it may cross |
| **Go on over the ground last seen, then stop** | A dead camera still leaves the chair stopped going forward (D7 rejected that for every ground sensor gone): turning and reversing stay, and the stop says why |

**Checked:** in Gazebo (`docs/results.md`; the run logs, results and tracks in `runs/g5_blind_kerb/`), SAHARA driven at a kerb with its front 3D camera's reader stopped ended 0.31 m past the edge before, and stopped 0.59 m short of it with this rule, after 2.06 m over the ground seen. `tests/test_blind_ground.py`: with 1 m seen clear the chair goes on slowly, then stands about `edge_m` short of its end; a drop last seen 1.5 m ahead is not reached (and, with the rule taken out, the chair goes over it); ground seen to end 0.6 m ahead stops it before; by odometry a chair standing still keeps its ground, one moving stops about `edge_m` short of its end, backing away frees it past `release_m`, a turn of 0.5 rad stops it, after a turn of 0.25 or 0.28 rad it is not let drive at all, after 0.05 or 0.1 rad only while its front stays inside the strip, and a slight drift keeps most of the ground; at full speed with 2.5 m seen it stands before the end; the camera back, it drives on, and the mobility states stay legal; the stop lets the driver turn and reverse; a two-way chair backs away on its rear camera and is still stopped forward. `tools/verify_tree.py` has an invariant: on the chair, with no usable 3D camera report and none measured before, off a flight and without a yes to stairs down, the decision is a stop.

**Limits:** the rule acts once the last report is `max_age_s` (0.5 s) old; at full speed the chair goes 0.6 m in that time, which the 3D camera's 2 to 3 m of level ground on the chair covers, but a short view (0.6 m) at speed would not. Without odometry the travel is counted from the speeds the core allowed, so a chair that stands still uses up its ground too (in Gazebo, SAHARA stood still while the slow speed was allowed and was stopped unmoved 5 s on, before odometry was used), and a turn is not seen. A gap in the odometry falls back to that count until the next report from the 3D camera. The strip is checked for the centre of the front: the chair's sides reach further out, and near the camera the strip is narrower than the chair. "On a flight" (`_on_flight`) is also true on tracks whenever the IMU report is missing, so on level ground on tracks with both the IMU and the 3D camera gone the rule is off (D16's choice). The phone and the scripted world (`depth_required` false) are unchanged: with every ground sensor gone they slow down (D7).

## D21. Behind, with no lidar and no detector, a wall both the rear 3D camera and the ultrasonic ring see is a wall (the autopilot's second flight, 9 December)

**Chosen:** where a way has no lidar (SAHARA's rear: `Mount.ring_clear_m` set, 0.3 m in `sahara_core.yaml` under `rear`), the close approach to static structure (`CloseApproach`) pairs the 3D camera with the ultrasonic ring instead of the lidar. A face behind is stopped for at `ring_clear_m` from the back, plus the travel while stopping, at no more than the crawl (0.15). Everything else keeps the full `obstacle_stop_m` (0.8 m). That happens only when all of the following hold:

- **With the all-round view, on wheels and level.**
  - The host has the all-round view (`Mount.surround`; SAHARA's `sahara_mana.yaml`, the campus launch). Something low that steps in behind is under the 3D camera's view and may be in a side cone of the ring only, so without the view the rule is off (`sahara.launch.py` alone has none: review of #480).
  - The core's mode is wheels, the undercarriage is not changing (`switch_s`), and a fresh motion report is within `level_rad` (`DecisionCore._close_level`). So it never applies on a flight or while the arms move.
- **The 3D camera sees a wall-long face.**
  - Since its track began (from afar), the 3D camera has measured a straight face at least `RING_FACE_M` (1.6 m) long, reaching `structure.FACE_TOP_M` up.
  - Over the last second it has measured one at least `static_surface_m` (0.6 m) long, taking the longest frame: the rear camera read the east wall 0.52 to 1.8 m long frame by frame.
  - Behind, no detector tells people from a wall, so the length does. SAHARA's rear camera reads one person 0.45 m, two people shoulder to shoulder 0.91 m, three about 1.3 m, and a wall 1.5 to 2.6 m (rendered, review of #480).
  - The label may be structure or the plain "obstacle", never a walker or anything beside. The rear reader called the east wall "wall" at 1.35 m and "obstacle" from 1.2 m in.
- **The ring sees one straight face, wide from afar.**
  - `proximity.ring_face`: all three cones (-0.55, 0, 0.55 rad, half 0.3) echo, and the two side echoes give the same angle of a flat face, within 0.2 rad of square.
  - Since the ring's track began, it measured that face at least 0.6 m wide between the side echoes' nearest points.
  - A transducer gives a range and no bearing, so a person 0.44 m wide fills the side cones within about 0.9 m. Only from afar (from 0.6 / (2 tan 0.25) = 1.17 m off the ring, for a wall) does the width tell a wall from a person. Behind, `proximity_node` therefore also reports such a face up to 1.6 m off, past the path's 1.0 m reach.
- **Something nearer at the face's side breaks it.**
  - A side cone echoing nearer than the middle one (`proximity.broken_by`, inside the chair's width) is reported as an obstacle behind at its own range and bearing.
  - Being nearer than the face, it begins a new ring track, so the credit goes at once and the face must be wide from afar once more.
  - Only a ring scan with no echo at all is a scan missed. Its track then lapses when no report comes for `max_age_s`. In Gazebo one scan in a few lost the east wall.
- **Both sensors agree on it.** The two put it at the same place along the way (`AGREE_M`), and the 3D camera's point on it lies within the ring's cones (0.85 rad either side), since an echo has no bearing. The face is then taken as square behind.
- **The all-round view's report is that face too** when its label is empty or structure, it is at the face's place (`AGREE_M`) by odometry, and its point is within the ring's cones.
  - Its report of the agreed face also lets SAHARA's obstacle latch (`surround`) go.
  - Anything else it reports keeps the latch and the full margin: a person, a walker, anything beside, or something at another place.
  - Without this, the view's bearing on the east wall (0.23 to 0.27 rad) failed the 0.3 m match across that the front uses, and the latch held the chair 0.79 m off for good.
- **D20 lets the agreed wall stand for the ground.** About 0.9 m off the wall, the rear 3D camera's ground goes unknown because the wall fills its view, and D20 stopped the chair 0.6 m off. D20 does not stop on that (`_backing_to_wall`) while all of these hold:
  - the 3D camera is in the credit now, so its own fresh report is half of the agreement;
  - the rear cliff line's latest report is fresh, trusted and flat (it reads the floor 0.37 m behind it).

  A drop it reads, or a cliff report gone stale or missing, and D20 stops as before.
- **It is still.** Each sensor's track held still by odometry over the last second (no nearer than `static_nearer_m`, 0.1 m, and within `static_spread_m`), and began further off than `obstacle_stop_m`, as ahead (`_steady`, `_from_afar`). So "still" means slower than about 0.1 m/s. A face coming at the chair slower than that stays credited, and the chair crawls to about 0.25 m of it. Anything faster, or anything that steps in front of it, starts a new track and gets the full margin back.

Distances for this pair are measured from the back the chair has on its wheels (0.46 m behind its centre), not from the furthest point its tracks would reach (0.92 m). The rule is off whenever the tracks are down or coming down.

**The margin, 0.3 m:** the 0.2 m used ahead (0.1 m for the sensors' distance error, as a safety scanner's supplement, and 0.1 m for the unmeasured mount), plus 0.1 m because no detector looks behind. With the travel at the crawl (0.15 m/s for the 0.5 s reaction, then 1.5 m/s² braking: 0.08 m) the stop comes 0.38 m off the wall. In Gazebo the chair stood 0.35 m off campus5's east wall. The ring's range noise there is 0.01 m.

On the half landing the autopilot (`go_to._to_line`) takes flight B from its line: the chair's middle within 0.16 m of x 3.04 (the line's tolerance less the turn about the pivot), so its back within 0.59 m of the stairwell's east wall. go_to backed for a place past the line by the pivot (0.235 m off the wall) and gave the flight up when MANA held it short. It now takes being held on the line as on it.

**Why:** behind, SAHARA has no lidar and no detector, so the close approach ahead (3D camera, lidar and a detector looking) never applied, and the full margin from the tracks' end held the backing chair about 1.3 m off any wall behind. On the 2.5 m half landing that leaves no move onto flight B's line (g1's finding, 9 December). Relying on the detector behind (DET=1) was rejected: none is mounted there.

| Option | Problem |
|---|---|
| Full margin behind (before) | No legal move onto flight B's line from the half landing |
| Credit the 3D camera alone | One sensor; behind, its only person check is the face length |
| Nose first across the landing | The front's close approach needs a detector looking (`CloseApproach._ready`); the game runs without one |
| **3D camera and ring agree, wall-long from afar, still, level on wheels, all-round view** | Two independent sensors (light and sound), and the view; people, low things and anything one sensor alone sees keep 0.8 m |

**Checked:** `tests/test_rear_close_approach.py` runs TwoWayCore and TwoWayMonitor looking behind, closed loop on SAHARA's rear mount. It feeds the all-round view, the rear cliff line, and the ring's report from proximity's own functions.

The full margin holds for:
- people standing still: one, two or three, rendered for the rear camera with `synthetic.render_boxes` and read by `structure.find` and `face_m`, with the view on;
- a person, or a person walking up;
- the ring alone, or the camera alone;
- on tracks, while the undercarriage changes, or tilted;
- no all-round view.

The rest:
- **A wall both sensors see:** the chair backs to within 0.39 m and stands about 0.29 m off, crawling inside the full stop distance. A rendered wall 3 m wide qualifies too.
- **A low thing 0.2 m wide stepping into a side cone** 0.25 to 0.4 m before the wall: never touched, with or without the view (without the view, the full margin).
- **A wall that starts moving:** stopped within 0.3 s, and held.
- **The guardrails:**
  - a drop at the wall's foot, or 0.05 to 0.4 m before it: stopped short of the edge;
  - a person stepping in 0.25 m behind mid-crawl: stopped at once;
  - the cliff line's reports gone mid-crawl: D20 stops the chair.
- **Each guard alone:** one test per guard, each failing with that guard taken out: the ring's wide-from-afar latch, the 3D camera's wall-long latch and its face in the window, the ring's face in the window, `_from_afar` and `_steady` for the ring, the all-round view needed, the core's level check, and the monitor's level check. A low thing the all-round view misses is stopped for by the ring's side echo alone.
- **From Gazebo's numbers:** missed ring scans and short camera frames; "obstacle" near the wall (a walker is not); the view at 0.27 rad.
- `src/mana_sim/test/test_go_to.py`: held at the D21 stop on the half landing, the trip takes the next flight.

`tools/verify_tree.py` stays clean.

**Limits:**
- **Groups of people.** A group standing still shoulder to shoulder wide enough for the rear camera to read a face of 1.6 m (about four people) reads as a wall. With no detector behind, nothing else tells them apart.
- **The monitor cannot see the mode.** It credits the ring pair on a fresh, level motion report alone, so on tracks on level floor (the back 0.46 m further out) it would let the crawl in. The core does not credit there, and the monitor only ever adds caution to the core. On SAHARA the reported slope takes out the stair lean, so the chassis IMU alone does not tell tracks from wheels.
- **Square faces only.** The face must be square to the ring within 0.2 rad, as a chair backing straight onto a wall is.
- **Glass behind** is seen by the ring, but not by the 3D camera's structure reader, so it keeps the full margin.
- **The ring's geometry is simulated:** three transducers 0.55 rad apart. A real ring needs its cones measured.
- **A held face lost from both sensors** is let go behind only by backing off or turning, since `_seen_past` needs a detector.
