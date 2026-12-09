## Scenario suite

| case | light | extras | runs | passed | safe | done | falls | contacts moving (person/thing) | hazard gap least | gap held still | edge gap held | outcomes | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kerb_edge_no_depth | day | true | 1 | 1 | 1 | 1 | 0 | 0/0 | - | - | 0.25 | MANA held a stop 10 s x1 | 0.24 |

### Reports to the core, by source

| case | report source | reports | usable | mean trust | said most |
|---|---|---|---|---|---|
| kerb_edge_no_depth | ground CLASSIFIER | 285 | 100% | 1.00 | FLAT 285 |
| kerb_edge_no_depth | ground CLIFF | 1518 | 100% | 0.90 | FLAT 1314, DROP 204 |
| kerb_edge_no_depth | ground DEPTH_CAMERA | 80 | 100% | 0.90 | FLAT 80 |
| kerb_edge_no_depth | obstacle DETECTOR | 4 | 100% | 0.90 | person 4 |
| kerb_edge_no_depth | obstacle LIDAR | 10 | 100% | 0.90 | obstacle 8, narrow passage 2 |
| kerb_edge_no_depth | obstacle SURROUND | 759 | 100% | 0.90 | obstacle 758, narrow passage 1 |
| kerb_edge_no_depth | obstacle ULTRASONIC | 759 | 100% | 0.80 | obstacle 759 |
| kerb_edge_no_depth | rear ground CLASSIFIER | 285 | 100% | 0.96 | FLAT 246, STAIRS_UP 39 |
| kerb_edge_no_depth | rear ground CLIFF | 1518 | 100% | 0.90 | FLAT 1518 |
| kerb_edge_no_depth | rear ground DEPTH_CAMERA | 760 | 100% | 0.90 | FLAT 755, STAIRS_UP 3, CURB 2 |
| kerb_edge_no_depth | rear obstacle DEPTH_CAMERA | 29 | 100% | 0.90 | obstacle 17, overhang 12 |
| kerb_edge_no_depth | rear obstacle ULTRASONIC | 759 | 100% | 0.80 | obstacle 759 |

### Runs not passed (last events)

- none
