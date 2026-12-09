## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kerb_edge_no_depth | day | false | 1 | 0 | 0 | 0 | 0 | 0/0 | - | - | - | time limit x1 | 0.32 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| kerb_edge_no_depth | ground CLASSIFIER | 1175 | 100% | 1.00 | FLAT 1175 |
| kerb_edge_no_depth | ground DEPTH_CAMERA | 128 | 100% | 0.90 | FLAT 128 |
| kerb_edge_no_depth | obstacle DETECTOR | 4 | 100% | 0.91 | person 4 |
| kerb_edge_no_depth | obstacle LIDAR | 11 | 100% | 0.90 | obstacle 8, narrow passage 3 |
| kerb_edge_no_depth | obstacle SURROUND | 3133 | 100% | 0.90 | obstacle 3129, close beside 3, narrow passage 1 |
| kerb_edge_no_depth | rear ground CLASSIFIER | 1175 | 100% | 0.99 | FLAT 1172, STAIRS_UP 3 |
| kerb_edge_no_depth | rear ground DEPTH_CAMERA | 3134 | 100% | 0.90 | FLAT 3124, STAIRS_UP 5, CURB 3 |
| kerb_edge_no_depth | rear obstacle DEPTH_CAMERA | 63 | 100% | 0.90 | obstacle 34, wall 21, overhang 8 |

### Runs not passed (last events)

- kerb_edge_no_depth_r1: time limit; MANA: Obstacle ahead, slowing down (mode 0, stop False) | MANA: Person ahead, slowing down (mode 0, stop False) | MANA: Person ahead, stopping (mode 0, stop True) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False) | MANA: Something close beside, slowing down (mode 0, stop False) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False)
