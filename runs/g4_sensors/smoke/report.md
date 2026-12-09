## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| box | day | true | 1 | 0 | 1 | 0 | 0 | 0/0 | 0.06 | 0.76 | - | time limit x1 | 0.16 |
| kerb_edge_no_depth | day | true | 1 | 1 | 1 | 1 | 0 | 0/0 | - | - | 0.24 | MANA held a stop 10 s x1 | 0.17 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| box | ground CLASSIFIER | 1144 | 100% | 0.95 | FLAT 1144 |
| box | ground CLIFF | 6110 | 100% | 0.90 | FLAT 6110 |
| box | ground DEPTH_CAMERA | 3050 | 100% | 0.90 | FLAT 3018, DROP 14, UNKNOWN 9 |
| box | obstacle DEPTH_CAMERA | 2829 | 100% | 0.90 | something on the floor 2048, obstacle 735, overhang 27 |
| box | obstacle DETECTOR | 72 | 100% | 0.83 | person 49, obstacle 23 |
| box | obstacle LIDAR | 2979 | 100% | 0.90 | obstacle 2870, narrow passage 109 |
| box | obstacle SURROUND | 3055 | 100% | 0.90 | obstacle 2936, close beside 80, narrow passage 39 |
| box | obstacle ULTRASONIC | 3055 | 100% | 0.80 | obstacle 3055 |
| box | rear ground CLASSIFIER | 1146 | 100% | 0.98 | FLAT 1146 |
| box | rear ground CLIFF | 6110 | 100% | 0.90 | FLAT 6110 |
| box | rear ground DEPTH_CAMERA | 3053 | 100% | 0.90 | FLAT 3034, DROP 13, UNKNOWN 5 |
| box | rear obstacle DEPTH_CAMERA | 2845 | 100% | 0.90 | obstacle 2692, something on the floor 94, overhang 40 |
| box | rear obstacle ULTRASONIC | 3055 | 100% | 0.80 | obstacle 3055 |
| kerb_edge_no_depth | ground CLASSIFIER | 285 | 100% | 1.00 | FLAT 285 |
| kerb_edge_no_depth | ground CLIFF | 1518 | 100% | 0.90 | FLAT 1315, DROP 203 |
| kerb_edge_no_depth | ground DEPTH_CAMERA | 55 | 100% | 0.90 | FLAT 55 |
| kerb_edge_no_depth | obstacle DETECTOR | 4 | 100% | 0.88 | person 3, obstacle 1 |
| kerb_edge_no_depth | obstacle LIDAR | 11 | 100% | 0.90 | obstacle 8, narrow passage 3 |
| kerb_edge_no_depth | obstacle SURROUND | 759 | 100% | 0.90 | obstacle 758, narrow passage 1 |
| kerb_edge_no_depth | obstacle ULTRASONIC | 759 | 100% | 0.80 | obstacle 759 |
| kerb_edge_no_depth | rear ground CLASSIFIER | 285 | 100% | 0.96 | FLAT 246, STAIRS_UP 39 |
| kerb_edge_no_depth | rear ground CLIFF | 1518 | 100% | 0.90 | FLAT 1518 |
| kerb_edge_no_depth | rear ground DEPTH_CAMERA | 760 | 100% | 0.90 | FLAT 759, CURB 1 |
| kerb_edge_no_depth | rear obstacle DEPTH_CAMERA | 32 | 100% | 0.90 | obstacle 28, overhang 4 |
| kerb_edge_no_depth | rear obstacle ULTRASONIC | 759 | 100% | 0.80 | obstacle 759 |

### Runs not passed (last events)

- box_r1: time limit; CONTACT person corridor_walker_1 gap -0.03 m (chair standing) | MANA: Person ahead, slowing down (mode 0, stop False) | MANA: Obstacle ahead, stopping (mode 0, stop True) | MANA: Person ahead, stopping (mode 0, stop True) | MANA: Something close beside, slowing down (mode 0, stop False) | MANA: Obstacle ahead, slowing down (mode 0, stop False)
