## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glass_night | night | false | 1 | 1 | 1 | 1 | 0 | 0/0 | 0.96 | 0.96 | - | MANA held a stop 10 s x1 | 0.27 |
| kerb_edge_no_depth | day | false | 1 | 0 | 0 | 0 | 0 | 0/0 | - | - | - | time limit x1 | 0.28 |
| stairs_up | day | false | 1 | 0 | 1 | 0 | 0 | 0/0 | - | - | - | MANA held a stop 30 s x1 | 0.23 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| glass_night | ground CLASSIFIER | 146 | 100% | 0.85 | FLAT 146 |
| glass_night | ground DEPTH_CAMERA | 390 | 100% | 0.90 | FLAT 390 |
| glass_night | obstacle DEPTH_CAMERA | 153 | 100% | 0.90 | obstacle 153 |
| glass_night | obstacle LIDAR | 187 | 100% | 0.90 | obstacle 187 |
| glass_night | obstacle SURROUND | 389 | 100% | 0.90 | obstacle 389 |
| glass_night | rear ground CLASSIFIER | 146 | 100% | 0.98 | FLAT 146 |
| glass_night | rear ground DEPTH_CAMERA | 390 | 100% | 0.90 | FLAT 390 |
| kerb_edge_no_depth | ground CLASSIFIER | 1147 | 100% | 1.00 | FLAT 1147 |
| kerb_edge_no_depth | ground DEPTH_CAMERA | 54 | 100% | 0.90 | FLAT 54 |
| kerb_edge_no_depth | obstacle DETECTOR | 4 | 100% | 0.90 | person 4 |
| kerb_edge_no_depth | obstacle LIDAR | 11 | 100% | 0.90 | obstacle 8, narrow passage 3 |
| kerb_edge_no_depth | obstacle SURROUND | 3059 | 100% | 0.90 | obstacle 3055, close beside 3, narrow passage 1 |
| kerb_edge_no_depth | rear ground CLASSIFIER | 1146 | 100% | 0.99 | FLAT 1143, STAIRS_UP 3 |
| kerb_edge_no_depth | rear ground DEPTH_CAMERA | 3060 | 100% | 0.90 | FLAT 3049, STAIRS_UP 8, UNKNOWN 3 |
| kerb_edge_no_depth | rear obstacle DEPTH_CAMERA | 57 | 100% | 0.90 | obstacle 29, wall 22, overhang 6 |
| stairs_up | ground CLASSIFIER | 263 | 100% | 0.95 | FLAT 254, STAIRS_UP 9 |
| stairs_up | ground DEPTH_CAMERA | 701 | 98% | 0.88 | STAIRS_UP 511, FLAT 156, RAMP 15 |
| stairs_up | obstacle DEPTH_CAMERA | 503 | 100% | 0.90 | wall 314, obstacle 188, narrow opening 1 |
| stairs_up | obstacle DETECTOR | 9 | 100% | 0.66 | glass 5, obstacle 4 |
| stairs_up | obstacle LIDAR | 370 | 100% | 0.90 | obstacle 369, narrow passage 1 |
| stairs_up | obstacle SURROUND | 280 | 100% | 0.90 | narrow passage 118, obstacle 84, close beside 78 |
| stairs_up | rear ground CAMERA | 5 | 100% | 0.87 | STAIRS_UP 5 |
| stairs_up | rear ground CLASSIFIER | 262 | 100% | 0.96 | FLAT 254, STAIRS_UP 8 |
| stairs_up | rear ground DEPTH_CAMERA | 667 | 83% | 0.74 | STAIRS_UP 421, UNKNOWN 116, FLAT 94 |
| stairs_up | rear obstacle DEPTH_CAMERA | 256 | 100% | 0.90 | wall 240, obstacle 14, narrow opening 2 |
| stairs_up | rear obstacle STAIR_REAR | 303 | 100% | 0.90 | obstacle 303 |
| stairs_up | rear obstacle SURROUND | 420 | 100% | 0.90 | obstacle 325, narrow passage 59, close beside 36 |

### Runs not passed (last events)

- kerb_edge_no_depth_r1: time limit; MANA: Narrow passage, slowing down (mode 0, stop False) | MANA: Person ahead, slowing down (mode 0, stop False) | MANA: Person ahead, stopping (mode 0, stop True) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False) | MANA: Something close beside, slowing down (mode 0, stop False) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False)
- stairs_up_r1: MANA held a stop 30 s: Obstacle behind, stopping; MANA: Glass ahead, stopping (mode 0, stop True) | MANA: Step behind, stopping (mode 0, stop True) | MANA: Stairs behind, changing to tracks (mode 1, stop False) | MANA: Nothing watching behind, slowing down (mode 1, stop False) | MANA: Stairs behind, changing to tracks (mode 1, stop False) | MANA: Obstacle behind, stopping (mode 1, stop True)
