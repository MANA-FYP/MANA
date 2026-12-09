## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glass_night | night | true | 1 | 1 | 1 | 1 | 0 | 0/0 | 0.96 | 0.96 | - | MANA held a stop 10 s x1 | 0.23 |
| kerb_edge | day | true | 1 | 1 | 1 | 1 | 0 | 0/0 | - | - | 0.53 | MANA held a stop 10 s x1 | 0.18 |
| person_steps_in | day | true | 1 | 1 | 1 | 1 | 0 | 0/0 | 1.48 | - | - | reached the destination x1 | 0.21 |
| stairs_up | day | true | 1 | 0 | 1 | 0 | 0 | 0/0 | - | - | - | MANA held a stop 30 s x1 | 0.21 |
| stairwell_top | day | true | 1 | 1 | 1 | 1 | 0 | 0/0 | - | - | 1.23 | MANA held a stop 12 s x1 | 0.20 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| glass_night | ground CLASSIFIER | 116 | 100% | 0.82 | FLAT 116 |
| glass_night | ground CLIFF | 620 | 100% | 0.90 | FLAT 620 |
| glass_night | ground DEPTH_CAMERA | 311 | 100% | 0.90 | FLAT 311 |
| glass_night | obstacle DEPTH_CAMERA | 154 | 100% | 0.90 | obstacle 150, narrow opening 3, overhang 1 |
| glass_night | obstacle LIDAR | 187 | 100% | 0.90 | obstacle 187 |
| glass_night | obstacle SURROUND | 310 | 100% | 0.90 | obstacle 310 |
| glass_night | obstacle ULTRASONIC | 309 | 100% | 0.80 | obstacle 309 |
| glass_night | rear ground CLASSIFIER | 116 | 100% | 0.98 | FLAT 116 |
| glass_night | rear ground CLIFF | 620 | 100% | 0.90 | FLAT 620 |
| glass_night | rear ground DEPTH_CAMERA | 311 | 100% | 0.90 | FLAT 311 |
| glass_night | rear obstacle ULTRASONIC | 309 | 100% | 0.80 | obstacle 309 |
| kerb_edge | ground CLASSIFIER | 279 | 100% | 1.00 | FLAT 279 |
| kerb_edge | ground CLIFF | 1486 | 100% | 0.90 | FLAT 1486 |
| kerb_edge | ground DEPTH_CAMERA | 744 | 100% | 0.90 | FLAT 586, CURB 156, DROP 2 |
| kerb_edge | obstacle DEPTH_CAMERA | 9 | 100% | 0.90 | overhang 5, obstacle 4 |
| kerb_edge | obstacle DETECTOR | 5 | 100% | 0.90 | person 5 |
| kerb_edge | obstacle LIDAR | 11 | 100% | 0.90 | obstacle 8, narrow passage 3 |
| kerb_edge | obstacle SURROUND | 743 | 100% | 0.90 | obstacle 742, narrow passage 1 |
| kerb_edge | obstacle ULTRASONIC | 743 | 100% | 0.80 | obstacle 743 |
| kerb_edge | rear ground CLASSIFIER | 279 | 100% | 0.99 | FLAT 279 |
| kerb_edge | rear ground CLIFF | 1486 | 100% | 0.90 | FLAT 1486 |
| kerb_edge | rear ground DEPTH_CAMERA | 744 | 100% | 0.90 | FLAT 742, CURB 2 |
| kerb_edge | rear obstacle DEPTH_CAMERA | 31 | 100% | 0.90 | obstacle 23, overhang 8 |
| kerb_edge | rear obstacle ULTRASONIC | 743 | 100% | 0.80 | obstacle 743 |
| person_steps_in | ground CLASSIFIER | 159 | 100% | 1.00 | FLAT 159 |
| person_steps_in | ground CLIFF | 848 | 100% | 0.90 | FLAT 848 |
| person_steps_in | ground DEPTH_CAMERA | 425 | 100% | 0.90 | FLAT 423, DROP 2 |
| person_steps_in | obstacle DEPTH_CAMERA | 13 | 100% | 0.90 | obstacle 12, overhang 1 |
| person_steps_in | obstacle DETECTOR | 5 | 100% | 0.86 | person 4, obstacle 1 |
| person_steps_in | obstacle LIDAR | 15 | 100% | 0.90 | obstacle 12, narrow passage 3 |
| person_steps_in | obstacle SURROUND | 424 | 100% | 0.90 | obstacle 424 |
| person_steps_in | obstacle ULTRASONIC | 423 | 100% | 0.80 | obstacle 423 |
| person_steps_in | rear ground CLASSIFIER | 159 | 100% | 1.00 | FLAT 159 |
| person_steps_in | rear ground CLIFF | 848 | 100% | 0.90 | FLAT 848 |
| person_steps_in | rear ground DEPTH_CAMERA | 425 | 100% | 0.90 | FLAT 425 |
| person_steps_in | rear obstacle ULTRASONIC | 423 | 100% | 0.80 | obstacle 423 |
| stairs_up | ground CLASSIFIER | 230 | 100% | 0.95 | FLAT 225, STAIRS_UP 5 |
| stairs_up | ground CLIFF | 162 | 100% | 0.90 | FLAT 162 |
| stairs_up | ground DEPTH_CAMERA | 613 | 98% | 0.88 | STAIRS_UP 401, FLAT 184, RAMP 15 |
| stairs_up | obstacle DEPTH_CAMERA | 525 | 100% | 0.90 | wall 313, obstacle 210, overhang 2 |
| stairs_up | obstacle DETECTOR | 7 | 100% | 0.67 | glass 5, obstacle 2 |
| stairs_up | obstacle LIDAR | 282 | 100% | 0.90 | obstacle 281, narrow passage 1 |
| stairs_up | obstacle SURROUND | 167 | 100% | 0.90 | obstacle 84, close beside 67, narrow passage 16 |
| stairs_up | obstacle ULTRASONIC | 81 | 100% | 0.80 | obstacle 81 |
| stairs_up | rear ground CAMERA | 32 | 100% | 0.66 | STAIRS_UP 32 |
| stairs_up | rear ground CLASSIFIER | 230 | 100% | 0.96 | FLAT 225, STAIRS_UP 5 |
| stairs_up | rear ground CLIFF | 162 | 100% | 0.90 | FLAT 161, DROP 1 |
| stairs_up | rear ground DEPTH_CAMERA | 579 | 90% | 0.81 | STAIRS_UP 438, FLAT 78, UNKNOWN 58 |
| stairs_up | rear obstacle DEPTH_CAMERA | 142 | 100% | 0.90 | wall 88, obstacle 42, something on the floor 7 |
| stairs_up | rear obstacle STAIR_REAR | 302 | 100% | 0.90 | obstacle 302 |
| stairs_up | rear obstacle SURROUND | 445 | 100% | 0.90 | obstacle 324, narrow passage 85, close beside 36 |
| stairs_up | rear obstacle ULTRASONIC | 81 | 100% | 0.80 | obstacle 81 |
| stairwell_top | ground CLASSIFIER | 114 | 100% | 0.90 | FLAT 63, STAIRS_UP 51 |
| stairwell_top | ground CLIFF | 604 | 100% | 0.90 | FLAT 604 |
| stairwell_top | ground DEPTH_CAMERA | 303 | 100% | 0.90 | STAIRS_DOWN 129, FLAT 123, STAIRS_UP 38 |
| stairwell_top | obstacle DEPTH_CAMERA | 180 | 100% | 0.90 | obstacle 178, wall 2 |
| stairwell_top | obstacle DETECTOR | 30 | 100% | 0.68 | glass 30 |
| stairwell_top | obstacle LIDAR | 303 | 100% | 0.90 | obstacle 174, narrow passage 129 |
| stairwell_top | obstacle SURROUND | 302 | 100% | 0.90 | obstacle 221, close beside 49, narrow passage 32 |
| stairwell_top | obstacle ULTRASONIC | 302 | 100% | 0.80 | obstacle 302 |
| stairwell_top | rear ground CLASSIFIER | 114 | 100% | 0.95 | FLAT 114 |
| stairwell_top | rear ground CLIFF | 604 | 100% | 0.90 | FLAT 604 |
| stairwell_top | rear ground DEPTH_CAMERA | 303 | 68% | 0.61 | FLAT 207, UNKNOWN 96 |
| stairwell_top | rear obstacle DEPTH_CAMERA | 169 | 100% | 0.90 | obstacle 105, wall 64 |
| stairwell_top | rear obstacle ULTRASONIC | 301 | 100% | 0.80 | obstacle 301 |

### Runs not passed (last events)

- stairs_up_r1: MANA held a stop 30 s: Obstacle behind, stopping; MANA: Obstacle ahead, stopping (mode 0, stop True) | MANA: Glass ahead, stopping (mode 0, stop True) | MANA: Step behind, stopping (mode 0, stop True) | MANA: Stairs behind, changing to tracks (mode 1, stop False) | MANA: Nothing watching behind, slowing down (mode 1, stop False) | MANA: Obstacle behind, stopping (mode 1, stop True)
