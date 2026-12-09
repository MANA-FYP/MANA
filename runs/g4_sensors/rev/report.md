## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glass_pane_night | night | true | 1 | 1 | 1 | 1 | 0 | 0/0 | 0.86 | 0.86 | - | MANA held a stop 10 s x1 | 0.21 |
| kerb_edge_no_depth | day | true | 1 | 0 | 1 | 0 | 0 | 0/0 | - | - | 0.24 | MANA held a stop 10 s x1 | 0.26 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| glass_pane_night | ground CLASSIFIER | 126 | 99% | 0.55 | FLAT 126 |
| glass_pane_night | ground CLIFF | 670 | 100% | 0.90 | FLAT 670 |
| glass_pane_night | ground DEPTH_CAMERA | 336 | 100% | 0.90 | FLAT 336 |
| glass_pane_night | obstacle DEPTH_CAMERA | 153 | 100% | 0.90 | wall 151, overhang 2 |
| glass_pane_night | obstacle SURROUND | 335 | 100% | 0.90 | obstacle 335 |
| glass_pane_night | obstacle ULTRASONIC | 335 | 100% | 0.80 | obstacle 335 |
| glass_pane_night | rear ground CLASSIFIER | 126 | 100% | 0.53 | FLAT 126 |
| glass_pane_night | rear ground CLIFF | 670 | 100% | 0.90 | FLAT 670 |
| glass_pane_night | rear ground DEPTH_CAMERA | 336 | 100% | 0.90 | FLAT 336 |
| glass_pane_night | rear obstacle ULTRASONIC | 335 | 100% | 0.80 | obstacle 335 |
| kerb_edge_no_depth | ground CLASSIFIER | 285 | 100% | 1.00 | FLAT 285 |
| kerb_edge_no_depth | ground CLIFF | 1520 | 100% | 0.90 | FLAT 1315, DROP 205 |
| kerb_edge_no_depth | ground DEPTH_CAMERA | 68 | 100% | 0.90 | FLAT 68 |
| kerb_edge_no_depth | obstacle DETECTOR | 4 | 100% | 0.89 | person 3, obstacle 1 |
| kerb_edge_no_depth | obstacle LIDAR | 11 | 100% | 0.90 | obstacle 8, narrow passage 3 |
| kerb_edge_no_depth | obstacle SURROUND | 760 | 100% | 0.90 | obstacle 759, narrow passage 1 |
| kerb_edge_no_depth | obstacle ULTRASONIC | 760 | 100% | 0.80 | obstacle 760 |
| kerb_edge_no_depth | rear ground CLASSIFIER | 285 | 100% | 0.96 | FLAT 246, STAIRS_UP 39 |
| kerb_edge_no_depth | rear ground CLIFF | 1520 | 100% | 0.90 | FLAT 1520 |
| kerb_edge_no_depth | rear ground DEPTH_CAMERA | 761 | 100% | 0.90 | FLAT 759, STAIRS_UP 2 |
| kerb_edge_no_depth | rear obstacle DEPTH_CAMERA | 31 | 100% | 0.90 | obstacle 24, overhang 7 |
| kerb_edge_no_depth | rear obstacle ULTRASONIC | 759 | 100% | 0.80 | obstacle 759 |

### Runs not passed (last events)

- kerb_edge_no_depth_r1: MANA held a stop 10 s: Drop ahead, stopping; MANA: Narrow passage, slowing down (mode 0, stop False) | MANA: Obstacle ahead, slowing down (mode 0, stop False) | MANA: Obstacle ahead, stopping (mode 0, stop True) | MANA: Person ahead, stopping (mode 0, stop True) | MANA: Cannot see the ground ahead, slowing down (mode 0, stop False) | MANA: Drop ahead, stopping (mode 0, stop True)
