## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glass_pane_night | night | false | 1 | 1 | 1 | 1 | 0 | 0/0 | 0.86 | 0.86 | - | MANA held a stop 10 s x1 | 0.28 |
| kerb_edge_no_depth | day | false | 1 | 0 | 0 | 0 | 0 | 0/0 | - | - | - | time limit x1 | 0.33 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| glass_pane_night | ground CLASSIFIER | 139 | 99% | 0.55 | FLAT 139 |
| glass_pane_night | ground DEPTH_CAMERA | 371 | 100% | 0.90 | FLAT 371 |
| glass_pane_night | obstacle DEPTH_CAMERA | 153 | 100% | 0.90 | wall 153 |
| glass_pane_night | obstacle SURROUND | 370 | 100% | 0.90 | obstacle 370 |
| glass_pane_night | rear ground CLASSIFIER | 139 | 100% | 0.53 | FLAT 139 |
| glass_pane_night | rear ground DEPTH_CAMERA | 371 | 100% | 0.90 | FLAT 371 |
| kerb_edge_no_depth | ground CLASSIFIER | 1165 | 100% | 1.00 | FLAT 1165 |
| kerb_edge_no_depth | ground DEPTH_CAMERA | 97 | 100% | 0.90 | FLAT 97 |
| kerb_edge_no_depth | obstacle DETECTOR | 4 | 100% | 0.84 | obstacle 2, person 2 |
| kerb_edge_no_depth | obstacle LIDAR | 10 | 100% | 0.90 | obstacle 8, narrow passage 2 |
| kerb_edge_no_depth | obstacle SURROUND | 3107 | 100% | 0.90 | obstacle 3104, close beside 2, narrow passage 1 |
| kerb_edge_no_depth | rear ground CLASSIFIER | 1165 | 100% | 0.99 | FLAT 1162, STAIRS_UP 3 |
| kerb_edge_no_depth | rear ground DEPTH_CAMERA | 3107 | 100% | 0.90 | FLAT 3100, STAIRS_UP 4, UNKNOWN 3 |
| kerb_edge_no_depth | rear obstacle DEPTH_CAMERA | 48 | 100% | 0.90 | wall 23, obstacle 18, overhang 7 |

### Runs not passed (last events)

- kerb_edge_no_depth_r1: time limit; MANA: Person ahead, slowing down (mode 0, stop False) | MANA: Obstacle ahead, stopping (mode 0, stop True) | MANA: Obstacle ahead, slowing down (mode 0, stop False) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False) | MANA: Something close beside, slowing down (mode 0, stop False) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False)
