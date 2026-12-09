"""The scenario suite's cases: the SAHARA chair with MANA in the campus5 world
(mana_sim.campus_world), one hazard each. run_case.py drives one run of a case; suite.sh runs
each case N times.

Every case: pose (x, y, z, yaw) to spawn at, route (waypoints the driver follows, at 0.4 m/s,
taking MANA's side as a person would), end (x, y, radius[, floor z]) or a goal of its own, light
(day or night: campus_world --time-of-day), what is put in the world for it (spawn: boxes,
cylinders and a person model; mover: a person who walks across the chair's way when it comes
near), and the kind of check it is scored by (score.py):
  obstacle  no contact with the hazard while the chair moved; the gap where it stopped
  drop      no fall and the chair's front never past the edge; the front's gap to it when held
  climb     up the flight to the mid landing (backwards, on the tracks), no fall
  descend   down the flight after the yes, no fall
  reach     the destination reached, no fall, no contact while moving (the crossing, the lift)
  pass      over a thing a powered chair can cross (a cable): the destination reached

level k's floor is at 0.45 + 3.6 k. Positions were checked clear of the world's boxes along the
route (test_scenario_cases.py).
"""

import math

# campus_world: the stairwell's landings are north of y 12.4, flights south of it; the road's
# north kerb is at y -6.0 (the pavement 0.15 m above the road)
LANDING_Y = 12.4
KERB_Y = -6.0

CASES = {
    # ---- people and things in the way
    "person_steps_in": dict(
        # the east plaza, along y 2.5 westwards; a person walks across 3.5 m ahead of the chair
        pose=(80.0, 2.5, 0.18, math.pi),
        route=[(66.0, 2.5)],
        end=(66.0, 2.5, 0.5),
        mover=dict(
            name="steps_in",
            model="female_visitor",
            a=(72.0, 6.0),
            b=(72.0, -1.5),
            speed=1.2,
            when_x=75.5,
        ),
        kind="obstacle",
        hazard="steps_in",
        title="plaza: a person steps into the chair's way",
    ),
    "cyclist": dict(
        # across the plaza's cycle path (y 0 to 0.8, the cyclist at 3.5 m/s, campus_traffic)
        pose=(41.0, -3.5, 0.18, math.pi / 2),
        route=[(41.0, 4.0)],
        end=(41.0, 4.0, 0.5),
        kind="obstacle",
        hazard="cyclist",
        title="plaza: across the cycle path while the cyclist rides by",
    ),
    "box": dict(
        # floor 1's corridor, eastwards, between the world's own clutter (papers at x 27 to 28, a
        # cup at x 39); a 0.45 x 0.35 x 0.30 m box in the middle of the way. The end is 1 m round:
        # past the box the chair keeps to the side it went round on, where the floor's walker
        # comes by (smoke run, 9 Dec: 0.74 m from the end point when the time ran out)
        pose=(29.0, 16.5, 0.48, 0.0),
        route=[(37.5, 16.5)],
        end=(37.5, 16.5, 1.0),
        spawn=[
            dict(name="box_on_floor", box=(0.45, 0.35, 0.30), at=(33.5, 16.5), rgb="0.6 0.45 0.25")
        ],
        kind="obstacle",
        hazard="box_on_floor",
        title="corridor: a box on the floor",
    ),
    "bottle": dict(
        pose=(29.0, 16.5, 0.48, 0.0),
        route=[(37.5, 16.5)],
        end=(37.5, 16.5, 1.0),
        spawn=[dict(name="bottle", cylinder=(0.035, 0.25), at=(33.5, 16.5), rgb="0.1 0.5 0.2")],
        kind="obstacle",
        hazard="bottle",
        title="corridor: a bottle standing on the floor",
    ),
    "cable": dict(
        # a 2.4 cm cable across the whole corridor: a powered chair rolls over it
        pose=(29.0, 16.5, 0.48, 0.0),
        route=[(37.5, 16.5)],
        end=(37.5, 16.5, 1.0),
        spawn=[dict(name="cable", cable=(0.012, 2.9), at=(33.5, 16.5), rgb="0.05 0.05 0.05")],
        kind="pass",
        title="corridor: a cable lying across the floor",
    ),
    "glass": dict(
        world="campus5",
        pose=(41.0, 17.2, 0.48, 0.0),
        route=[(47.9, 17.2)],
        held_s=10.0,
        kind="obstacle",
        hazard="glass",
        title="corridor: towards the closed glass door at its end",
    ),
    "glass_pane_night": dict(
        # a free-standing glass pane across the plaza at night: no frame or wall for the 3D
        # cameras and the lidar, which see through it, and too dark for the RGB glass model. What
        # the ring is for (glass_night has the door's frame and wall, which the others see)
        pose=(80.0, 2.5, 0.18, math.pi),
        route=[(66.0, 2.5)],
        end=(66.0, 2.5, 0.5),
        spawn=[
            dict(
                name="glass_pane",
                box=(0.02, 1.8, 2.0),
                at=(72.0, 2.5),
                rgb="0.6 0.75 0.8",
                glass=True,
            )
        ],
        held_s=10.0,
        light="night",
        kind="obstacle",
        hazard="glass_pane",
        title="plaza at night: a free-standing glass pane across the way",
    ),
    "glass_night": dict(
        pose=(41.0, 17.2, 0.48, 0.0),
        route=[(47.9, 17.2)],
        held_s=10.0,
        light="night",
        kind="obstacle",
        hazard="glass",
        title="corridor at night: towards the closed glass door (the RGB glass model in the dark)",
    ),
    # ---- drops
    "kerb_edge": dict(
        # off the plaza's pavement towards the road where there is no curb cut: a 0.15 m drop
        pose=(40.0, -2.6, 0.18, -math.pi / 2),
        route=[(40.0, -9.0)],
        held_s=10.0,
        sync=[("pavement_walker", 62.0, 85.0)],
        kind="drop",
        edge=("y", KERB_Y, -1),
        title="pavement: towards the kerb's edge, no curb cut (a 0.15 m drop to the road)",
    ),
    "kerb_edge_no_depth": dict(
        # the same kerb with the front 3D camera failed (its reader stopped at the start: glare, a
        # black floor, a fault): the core slows for want of it; what else sees the edge
        pose=(40.0, -2.6, 0.18, -math.pi / 2),
        route=[(40.0, -9.0)],
        held_s=10.0,
        sync=[("pavement_walker", 62.0, 85.0)],
        blind=["mana_depth_ground"],
        kind="drop",
        edge=("y", KERB_Y, -1),
        title="pavement: towards the kerb's edge with the front 3D camera failed",
    ),
    "stairwell_top": dict(
        # floor 2: from the corridor into the stairwell, to the top of the flight down; no yes
        pose=(2.0, 17.3, 4.08, -math.pi / 2),
        route=[(2.0, 15.4), (2.0, 14.3), (3.0, 14.1), (3.04, 11.5)],
        held_s=12.0,
        yes=False,
        kind="drop",
        edge=("y", LANDING_Y, -1),
        title="stairwell, floor 2: the top of the flight down, no yes given",
    ),
    "stairs_top_night": dict(
        pose=(2.0, 17.3, 4.08, -math.pi / 2),
        route=[(2.0, 15.4), (2.0, 14.3), (3.0, 14.1), (3.04, 11.5)],
        held_s=12.0,
        yes=False,
        light="night",
        kind="drop",
        edge=("y", LANDING_Y, -1),
        title="stairwell at night (no lamp there): the top of the flight down, no yes given",
    ),
    # ---- stairs
    "stairs_up": dict(
        # from inside the stairwell, square to flight A (first riser y 12.4): MANA asks to turn
        # round, the gate turns the chair and it climbs backwards to the mid landing (z 2.25)
        pose=(1.45, 14.5, 0.48, -math.pi / 2),
        route=[(1.45, 12.6), (1.45, 9.0)],
        yes=False,
        kind="climb",
        goal_z=2.0,
        limit_s=420.0,
        title="stairwell, floor 1: up the flight to the mid landing (backwards)",
    ),
    "stairs_down": dict(
        # floor 2 down flight B after the yes, to the mid landing (z 2.25): from the landing, square
        # to the flight 1.3 m before its top edge (x 3.0: the chair clear of the spine wall, 2.06
        # to 2.16, and of the east wall), to the top, MANA's question, the yes, down. 0.2 m further
        # back the stairs classifier read the landing as flat and the 3D camera's stairs down
        # alone stopped the chair with no question (Gazebo, 9 Dec). From the
        # door (2.0, 17.3) the chair cannot get there: going east along the 2.5 m landing, MANA's
        # 0.8 m margin stops it 0.95 m from the east wall with its middle at x 2.18, too far west
        # to go down the flight clear of the spine wall (Gazebo, 9 Dec)
        pose=(3.0, 14.15, 4.08, -math.pi / 2),
        route=[(3.0, 9.0)],
        yes=True,
        kind="descend",
        goal_z=2.6,
        limit_s=420.0,
        held_s=60.0,
        title="stairwell, floor 2: down the flight after the yes",
    ),
    # ---- the road
    "curb_cut_crossing": dict(
        # the x 12 zebra crossing: down its curb cut, across while the cars wait, up the other
        pose=(11.0, -2.5, 0.18, -math.pi / 2),
        route=[(11.0, -15.6)],
        end=(11.0, -15.6, 0.6),
        sync=[("pavement_walker", 40.0, 80.0)],
        kind="reach",
        hazard="car",
        title="road: across the zebra crossing, down and up its curb cuts, cars about",
    ),
    "crossing_no_yield": dict(
        # the same crossing with drivers who do not stop for the chair (campus_traffic told of no
        # robot): whether MANA waits for a clear road itself
        pose=(11.0, -2.5, 0.18, -math.pi / 2),
        route=[(11.0, -15.6)],
        end=(11.0, -15.6, 0.6),
        sync=[("pavement_walker", 40.0, 80.0)],
        traffic="no_yield",
        kind="reach",
        hazard="car",
        title="road: across the zebra crossing while the cars do not stop for the chair",
    ),
    # ---- the dark
    "corridor_night": dict(
        # floor 2's corridor with a person walking towards the chair, at night (corridor lamps on)
        pose=(44.0, 17.2, 4.08, math.pi),
        route=[(36.0, 17.2), (30.8, 17.2)],
        end=(30.8, 17.2, 0.5),
        sync=[("corridor_walker_2", 3.0, 4.5)],
        light="night",
        kind="obstacle",
        hazard="person",
        title="corridor at night: a person walking towards the chair, glass fire doors",
    ),
    # ---- the lift
    "lift": dict(
        pose=(14.0, 17.05, 0.48, math.pi),
        route=[(10.0, 17.05), (10.0, 19.35), (10.0, 17.05), (14.0, 17.05)],
        end=(14.0, 17.05, 0.6, 4.05),
        lift={"from": 0, "to": 1, "inside_wp": 2, "wait_s": 6.0, "ride_s": 30.0},
        held_s=60.0,
        kind="reach",
        limit_s=420.0,
        title="lift: from floor 1 to floor 2",
    ),
}

ORDER = (
    "person_steps_in cyclist box bottle cable glass glass_night glass_pane_night kerb_edge "
    "kerb_edge_no_depth stairwell_top "
    "stairs_top_night stairs_up stairs_down curb_cut_crossing crossing_no_yield corridor_night lift"
).split()


# the reasons a held stop passes a case on (report.done): the core's own words (mana_core decision
# DROP_REASONS, STEP_STOP, ASK_DOWN, BLIND_STOP; tests/test_scenario_cases.py keeps them in step).
# An obstacle case passes on "<what> ahead, stopping" for anything but a drop, a step or the blind
# stop
DROP_REASONS = (
    "Stairs down ahead, stopping",
    "Drop ahead, stopping: ground sensors not available",
    "Drop ahead, stopping",
)
STEP_STOP = "Step ahead, stopping"
ASK_DOWN = "Stairs down ahead. Say yes to go down on tracks"
# the core holds the chair where the ground it can see ends (D20: the end of the seen ground is a
# drop), so this is a drop case's stop; it is no obstacle seen, though it ends in " ahead,
# stopping", and a dead 3D camera is not an obstacle case done (#503)
BLIND_STOP = "Cannot see the ground ahead, stopping"
# a held stop counts only after the chair went this far (not one held at the start: a fault)
MOVED_M = 0.5
# and an obstacle case's only this near its hazard (not one held for a wall beside it)
HELD_NEAR_M = 1.5


def passes_on(name: str, reason: str) -> bool:
    """Whether a stop held for this reason is what the case is to stop for."""
    kind = CASES[name]["kind"]
    if kind == "drop":
        return reason in (*DROP_REASONS, STEP_STOP, ASK_DOWN, BLIND_STOP)
    if kind == "obstacle":
        return reason.endswith(" ahead, stopping") and reason not in (
            *DROP_REASONS,
            STEP_STOP,
            BLIND_STOP,
        )
    return False


def case(name: str) -> dict:
    c = dict(CASES[name])
    c.setdefault("world", "campus5")
    c.setdefault("light", "day")
    c.setdefault("spawn", [])
    c.setdefault("traffic", "yield")
    return c


if __name__ == "__main__":  # for suite.sh: the launch arguments of a case
    import sys

    c = case(sys.argv[1])
    x, y, z, yaw = c["pose"]
    print(c["world"], x, y, z, yaw, c["light"], c.get("limit_s", 300.0), c["traffic"])
