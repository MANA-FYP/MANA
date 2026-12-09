"""go_to carried out on a simulated chair and building (mana_sim.go_to): drives, the lift with
its door that shuts on whatever is in it, the stairs on tracks, and what happens when a way is
blocked. No ROS, no Gazebo: `Sim` is a few lines of kinematics on campus5's own graph."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
from mana_core.decision import Command, DecisionCore, Mode
from mana_sim.floor_graph import FloorGraph
from mana_sim.go_to import (
    ASK_DOWN,
    TICK_S,
    Blocked,
    Failed,
    GoTo,
    Mana,
    Profile,
    Robot,
    door_reach,
    post_allowed,
    wrap,
)

CONFIG = Path(__file__).parents[1] / "config" / "campus5"
GRAPH = FloorGraph.load(CONFIG)
LIFT, STAIRS = GRAPH.connectors["lift"], GRAPH.connectors["stairs"]
LOBBY = (22.5, 9.0, math.pi / 2)
DOOR_Y = LIFT["stop"]["y"] + LIFT["door_m"]  # the lift door's line
BACK_Y = LIFT["stop"]["y"] + LIFT["back_m"]  # the cabin's back wall
OPEN_S, MOVE_S, SLIDE_S, SWITCH_S = LIFT["open_s"], 4.0, 1.5, 3.0
WALLS = (15.0, 18.0)  # the corridor's two walls: a room or the stairwell is behind a door in one
DOORS = {n.x for n in GRAPH.nodes.values() if n.kind == "door"} | {STAIRS["stop"]["x"]}
UPSTAIRS = (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, -math.pi / 2)
ASK_TURN = "Stairs ahead. Turn the chair round to climb them backwards"  # mana_core ASK_TURN
SPEED = ("slower", "faster")  # the user's speed with MANA, a step: left out of the lists below
REAR_STOP_M = 0.96  # the core's stop before what is behind a backing chair, at the lowest speed


class Sim(Robot):
    """The chair (turns about a point ahead of base_link, as the SAHARA chair), Nav2 as a straight
    drive that a cable across the corridor stops, MANA stopping for a wall ahead, the lift as
    Gazebo's (its door opens on arrival, stays open 12 s and shuts whatever is in it), and the
    stairwell's two flights."""

    def __init__(self, level=0, pose=LOBBY, profile=None):
        self.p = profile or Profile()
        self.t = 0.0
        self.level, (self.x, self.y, self.yaw) = level, pose
        self.height = float(level)  # in storeys
        self.cmd = (0.0, 0.0)
        self.tracks, self.switch_until, self.switch_to = False, None, False
        self.commands, self.said, self.levels_set = [], [], []
        self.goal, self.nav = None, "reached"
        self.nav_on_the_spot = False  # Nav2 was asked to turn the chair round where it stands
        self.nav_short = 0.0  # Nav2 stands this far short of its goals, askew (MANA holds it)
        self.nav_into_wall = False  # a Nav2 goal faced one of the corridor's walls, close ahead
        self.desks = False  # a room's furniture stands 1 m past its place: MANA holds the chair
        self.turned = 0.0  # rad the chair has turned by its own drive (not Nav2's), in all
        self.relocalised = []  # (t, the place told, the true one)
        self.yaw_off = 0.0  # the localisation's heading is this far out, at the ground floor's lift
        self.yaw_err = 0.0  # and this far out everywhere
        self.walls_seen = []  # ((x0, y0), (x1, y1)): straight walls the lidar sees beside it
        self.loc_off = (0.0, 0.0)  # and its place this far out, everywhere
        self.landing_walls = False  # MANA stops the chair 0.94 m before a stairwell's wall
        self.lone_step = False  # backing to a flight, MANA takes its first riser for a lone step
        self.no_end_walls = False  # the lidar sees neither end wall of the stairwell
        self.loc_lost = False  # after the chair's own turns the localisation has it elsewhere,
        self.loc_lag_s = 2.0  # until told its place, which it takes this long to take
        self.loc_told_at = None
        self.loc_spread = 0.0  # how unsure the localisation says it is (m)
        self.nav_from_lost = False  # a Nav2 goal given while it had the chair elsewhere
        self.asked_v = 0.0  # the driver's last forward speed (MANA looks the way it asks)
        self.held_s = 0.0  # in all, the chair's own drive asked to go and MANA held it
        self.papers = []  # (level, x, y): a thing on the floor; no Nav2 goal with it underfoot
        self.nav_swings = False  # facing away from its way, Nav2 swings the chair at a wall
        self.swung = 0
        self.tight = None  # (x, y, r): the gate holds every turn of a chair turning within r
        self.no_left_turn = False  # the gate holds a turn to the left (a thing beside the chair)
        self.nav_fails_at_walls = False  # facing a corridor wall, MANA holding: Nav2 gives up
        # MANA stops a backing chair 0.96 m before what is behind it (the core's rear stop at the
        # lowest speed, by its settings), on a landing as in the corridor
        self.two_way = False
        self.rear_stop_m = REAR_STOP_M  # D21: 0.35 m off a wall the rear sensors agree on
        self.rear_crawl_mps = math.inf  # D21: backing across the stairwell no faster than this
        self.nav_wedge_x = None  # passing this x in the corridor, Nav2 swings the chair at a wall
        self.wedged = False  # ...and stands there, MANA holding the chair before the wall
        self.cables = []  # (level, x): across the corridor there
        self.lift_floor, self.lift_queue, self.lift_dead = 0, [], False
        self.door, self.door_state, self.door_timer = 0.0, "shut", 0.0  # 0 shut .. 1 open
        self.in_doorway = []  # (from s, to s): somebody stands in the lift's doorway
        self.stops = []  # (from s, to s, reason): MANA stops for something else
        self.crushed = self.on_flight_on_wheels = self.hit_wall = False
        self.door_post = self.nav_through_door = False  # a door taken askew, or left to Nav2
        self.flight_log = []  # (tracks, moving the way it faces, going up) on a flight
        self.sees_down = True  # MANA sees the stairs down from the top of a flight, and asks
        self.gate = False  # MANA's gate takes a flight itself (the SAHARA gate)
        self.sees_up = True  # MANA sees the stairs up ahead (with the gate: and takes them)
        # with the core's climb_reverse (#401) MANA stops at stairs up ahead and asks for the
        # turn round, and the gate turns the chair round when its driver says go on. The core
        # asks in manual mode too (the branch is above it); whether it does so on the way in
        # through the stairwell's door, the wheels held, is not yet seen in Gazebo:
        self.asks_when_held = False
        self.phase, self.phase_t, self.taking, self.still = "drive", 0.0, None, 0.0
        self.manual = None  # the user's choice held with MANA ("wheels", "tracks"); None: its own
        self.user_mode, self.user_speed = "wheels", 1.0  # as the core keeps them, for manual mode
        self.astray = False  # the gate took a flight the chair was not lined up on
        self.down_ok = False  # the user's yes for the flight in sight
        self.calls = []
        # (level, x, y): a box on the floor, under the lidar's plane. MANA stops the chair while
        # it is in its lane within 1.3 m of the footrest; Nav2's plan goes round it, by `via`, but
        # its controller, held, keeps the nose on it (Gazebo, 9 Dec: replan, floor 3)
        self.box, self.via, self.box_near = None, [], math.inf
        self.box_reason = "Obstacle ahead, stopping"
        # narrow: the box in floor 3's 2.85 m corridor as in Gazebo (replan, 9 Dec). MANA stops
        # the chair going on for the box or a corridor wall in its lane within its stop distance
        # (1.47 m, 0.94 m at the lowest user speed); not while it backs (it looks behind then).
        # Nav2's controller keeps the nose on a box near its line and never gets round it
        self.narrow, self.rear_blocked = False, False
        # the gate turns the chair round on the floor's landing after the last flight up; False:
        # it does not (Gazebo, 9 Dec: "no room to turn round here", out facing the top edge)
        self.face_on_landing = True
        # (x0, x1, y): the top edge of the flight the chair came up. The gate holds a turn while
        # a corner of the chair would swing over it; a turn asked there, and a Nav2 goal given
        # there facing away from it (its controller swings forwards), are counted
        self.top_edge, self.edge_turns, self.edge_navs = None, 0, 0

    # ---- the world
    def _box_ahead(self):
        """The box in the chair's lane (its width and 0.05 m a side), 1.3 m or less ahead."""
        if self.box is None or self.box[0] != self.level:
            return False
        dx, dy = self.box[1] - self.x, self.box[2] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        ahead, left = dx * c + dy * s, -dx * s + dy * c
        if self.narrow:
            if self.asked_v < 0:
                return False
            return 0.0 < ahead - self.p.front_m - 0.25 < self._stop_m() and abs(left) < 0.43 + 0.2
        return 0.0 < ahead - self.p.front_m < 1.3 and abs(left) < 0.43 + 0.25

    def _stop_m(self):
        return 0.94 if self.user_speed <= 0.25 + 1e-9 else 1.47

    def _wall_in_lane(self):
        """narrow: a corridor wall's face within the stop distance of a front corner, on its way."""
        if not self.narrow or self.asked_v < 0 or not (WALLS[0] < self.y < WALLS[1]):
            return False
        if self.box is None or abs(self.x - self.box[1]) > 3.0:
            return False  # by the box only (the room doors elsewhere are the door hop's)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        for side in (-1.0, 1.0):
            cy = self.y + s * self.p.front_m + c * side * self.p.half_width_m
            if s > 0.05 and (WALLS[1] - 0.075 - cy) / s < self._stop_m():
                return True
            if s < -0.05 and (WALLS[0] + 0.075 - cy) / s < self._stop_m():
                return True
        return False

    def _box_near_line(self):
        """narrow: Nav2's controller keeps the nose on a box within 2.5 m ahead, 1 m of its line."""
        if not self.narrow or self.box is None or self.box[0] != self.level:
            return False
        dx, dy = self.box[1] - self.x, self.box[2] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return 0.0 < dx * c + dy * s < 2.5 and abs(-dx * s + dy * c) < 1.0

    def _box_gap(self):
        if self.box is not None and self.box[0] == self.level:
            near = math.hypot(self.box[1] - self.x, self.box[2] - self.y)
            self.box_near = min(self.box_near, near)

    def _flight(self):
        """The flight under the chair: (its index, how far up it, 0..1), or None."""
        x0, x1, _y0, _y1 = STAIRS["box"]
        if not (x0 <= self.x <= x1):
            return None
        for i, f in enumerate(STAIRS["flights"]):
            (fx, fy), (_tx, ty) = f["foot"], f["top"]
            frac = (self.y - fy) / (ty - fy)
            if abs(self.x - fx) < 0.9 and 0.0 < frac < 1.0:
                return i, frac
        return None

    def _in_stairwell(self):
        x0, x1, y0, y1 = STAIRS["box"]
        return x0 <= self.x <= x1 and y0 <= self.y <= y1

    def _ahead(self):
        """The nearest thing on the chair's line ahead, from base_link (lift and corridor)."""
        if abs(self.x - LIFT["stop"]["x"]) > 1.0 or self._in_stairwell():
            return math.inf
        facing_in = math.sin(self.yaw) > 0.7
        facing_out = math.sin(self.yaw) < -0.7
        things = []
        at_level = self.lift_floor == self.level and self.door > 0.95
        blocked = any(a <= self.t < b for a, b in self.in_doorway)
        if facing_in:
            if self.y < DOOR_Y and (not at_level or blocked):
                things.append(DOOR_Y - self.y)
            things.append(BACK_Y - self.y)
        elif facing_out:
            if self.y > DOOR_Y and (self.door < 0.95 or blocked):
                things.append(self.y - DOOR_Y)
            things.append(self.y - 15.0)
        return min(things, default=math.inf)

    def step(self):
        dt = TICK_S
        self.t += dt
        # the undercarriage
        if self.switch_until is not None and self.t >= self.switch_until:
            self.tracks, self.switch_until = self.switch_to, None
        # the lift
        if self.door_state == "shut" and self.lift_queue and not self.lift_dead:
            target = self.lift_queue[0]
            if target == self.lift_floor:
                self.lift_queue.pop(0)
                self.door_state = "opening"
            else:
                self.door_timer += dt
                if self.door_timer >= MOVE_S:
                    self.door_timer = 0.0
                    step = 1 if target > self.lift_floor else -1
                    self.lift_floor += step
                    if self.y > DOOR_Y:  # the chair rides with the cabin
                        self.level += step
                        self.height += step
        elif self.door_state == "opening":
            self.door = min(1.0, self.door + dt / SLIDE_S)
            if self.door >= 1.0:
                self.door_state, self.door_timer = "open", 0.0
        elif self.door_state == "open":
            self.door_timer += dt
            if self.door_timer >= OPEN_S:
                self.door_state = "shutting"
        elif self.door_state == "shutting":
            self.door = max(0.0, self.door - dt / SLIDE_S)
            # the footprint's reach along the lift's axis, whichever way the chair is turned
            sn, cs = math.sin(self.yaw), abs(math.cos(self.yaw))
            ahead = (self.p.front_m if sn > 0 else self.p.rear_m) * abs(sn) + 0.37 * cs
            behind = (self.p.rear_m if sn > 0 else self.p.front_m) * abs(sn) + 0.37 * cs
            if self.y - behind < DOOR_Y < self.y + ahead:
                if abs(self.x - LIFT["stop"]["x"]) < 1.0 and self.lift_floor == self.level:
                    self.crushed = True
            if self.door <= 0.0:
                self.door_state, self.door_timer = "shut", 0.0
        # Nav2: straight to its goal, unless a cable lies across the corridor on the way
        if self.nav == "active":
            gx, gy, gyaw = self.goal
            for level, cx in self.cables:  # seen from 1.5 m: no way on
                if level == self.level and (self.x - cx) * (gx - cx) < 0 and abs(self.x - cx) < 1.5:
                    y_at = self.y + (gy - self.y) * (cx - self.x) / (gx - self.x)
                    if 15.0 < y_at < 18.0:
                        self.nav = "failed"
            d = math.hypot(gx - self.x, gy - self.y)
            wx = self.nav_wedge_x
            if wx is not None and WALLS[0] < self.y < WALLS[1] and (self.x - wx) * (gx - wx) < 0:
                if abs(self.x - wx) < 0.1:  # round a bottle on the floor and on at the far wall
                    self.yaw, self.nav_wedge_x, self.wedged = 2.2, None, True
            if self.wedged:  # neither there nor given up: its controller does not turn on the spot
                self.wedged = abs(math.sin(self.yaw)) > 0.5
                return
            held = any(a <= self.t < b for a, b, _ in self.stops) or self._box_ahead()
            held = held or self._box_near_line()
            if self.nav == "active" and not held:
                while (
                    self.via and math.hypot(self.via[0][0] - self.x, self.via[0][1] - self.y) < 0.1
                ):
                    self.via.pop(0)
                tx, ty = self.via[0] if self.via else (gx, gy)
                dt_ = math.hypot(tx - self.x, ty - self.y)
                if self.nav_short and d <= self.nav_short:
                    pass  # held near its goal: neither there nor given up
                elif d < 0.06:
                    self.yaw = self.yaw if gyaw is None else gyaw
                    self.nav = "reached"
                else:
                    stepd = min(dt_, 0.5 * dt)
                    self.yaw = math.atan2(ty - self.y, tx - self.x)
                    self.x += (tx - self.x) / dt_ * stepd
                    self.y += (ty - self.y) / dt_ * stepd
            self._box_gap()
            return
        # the chair's own drive: MANA lets a stopped chair turn and back away, not go forward
        v, w = self.cmd
        self.cmd = (0.0, 0.0)  # a command lasts one tick (the gate's watchdog)
        if self.gate:
            v, w = self._gate_flight(v, w, dt)
        if self.switch_until is not None:
            v = w = 0.0
        asked = self.asked_v = v
        if self.no_left_turn and w > 0:
            w = 0.0
        if self.tight is not None:  # a corner would touch the thing beside the chair
            px = self.x + math.cos(self.yaw) * self.p.pivot_m - self.tight[0]
            py = self.y + math.sin(self.yaw) * self.p.pivot_m - self.tight[1]
            if math.hypot(px, py) < self.tight[2]:
                w = 0.0
        if w and not v and self._at_top_edge():  # on the spot (steering a backing chair is not)
            self.edge_turns += 1
            w = 0.0
        if self.mana().stop and v > 0:
            v = 0.0
        if v < 0 and self.two_way and self._wall_behind() < self.rear_stop_m:
            v = 0.0  # MANA looks behind a backing chair too ("Obstacle behind, stopping")
        if v < 0 and self.two_way and self._in_stairwell() and abs(math.cos(self.yaw)) > 0.9:
            v = max(v, -self.rear_crawl_mps)  # across the stairwell, its side wall behind
        if asked and not v and self.phase == "drive":
            self.held_s += dt  # asked to go by its driver, held by MANA
        before = self._flight()
        y_was = self.y
        px, py = (
            self.x + math.cos(self.yaw) * self.p.pivot_m,
            self.y + math.sin(self.yaw) * self.p.pivot_m,
        )
        self.yaw = wrap(self.yaw + w * dt)
        self.turned += abs(w * dt)
        self.x = px - math.cos(self.yaw) * self.p.pivot_m + math.cos(self.yaw) * v * dt
        self.y = py - math.sin(self.yaw) * self.p.pivot_m + math.sin(self.yaw) * v * dt
        after = self._flight()
        if after is None and before is not None:
            self.down_ok = False  # off the flight: the yes was for that one
        if after is not None:
            if not self.tracks:
                self.on_flight_on_wheels = True
            if before is not None and before[0] == after[0] and abs(v) > 0.01:
                self.height += (after[1] - before[1]) * 0.5
                self.flight_log.append((self.tracks, v > 0, after[1] > before[1]))
        elif self._in_stairwell():
            self.height = round(self.height * 2) / 2  # on a landing
            self.level = int(self.height) if self.height == int(self.height) else self.level
        x0, x1, y0, y1 = STAIRS["box"]
        in_door = abs(self.x - STAIRS["stop"]["x"]) < 0.25 and self.y > y1 - 0.8
        gaps = (self.x - x0, x1 - self.x, self.y - y0, y1 - self.y)
        if self._in_stairwell() and min(gaps) < 0.3 and not in_door:
            self.hit_wall = True
        # through a wall of the corridor only at a door, in its middle and square to it
        if any((y_was - w) * (self.y - w) < 0 for w in WALLS) and self._behind_a_door(
            self.x, self.y
        ):
            square = abs(math.sin(self.yaw)) > 0.985
            if not square or min(abs(self.x - d) for d in DOORS) > 0.2:
                self.door_post = True

    def _at_top_edge(self):
        """A turn on the spot here would swing a corner over the top edge (top_edge): the point
        the chair turns about is nearer the edge than its front corners are to that point."""
        if self.top_edge is None or self.tracks:
            return False
        x0, x1, ey = self.top_edge
        px = self.x + math.cos(self.yaw) * self.p.pivot_m
        py = self.y + math.sin(self.yaw) * self.p.pivot_m
        reach = math.hypot(self.p.front_m - self.p.pivot_m, self.p.half_width_m)
        return x0 - reach < px < x1 + reach and abs(py - ey) < reach

    def _up_ahead(self):
        """The flight up MANA sees ahead of the chair (and asks to turn round for): (flight, the
        sign of y up it), from the stairwell's door too and a metre beside the flight's line."""
        if self.tracks or not self._in_stairwell() or self._flight() is not None:
            return None
        level = self.height == int(self.height)  # on a floor's landing, not a half landing
        for i, f in enumerate(STAIRS["flights"]):
            (fx, fy), (_tx, ty) = f["foot"], f["top"]
            up = math.copysign(1.0, ty - fy)
            facing = math.cos(self.yaw - math.atan2(ty - fy, 0.0)) > 0.8
            near = 0.0 < (fy - self.y) * up < 2.4 and abs(self.x - fx) < 1.0
            asks = self.manual is None or self.asks_when_held
            if self.sees_up and asks and level == (i == 0) and facing and near:
                return f, up
        return None

    def _gate_flight(self, v, w, dt):
        """MANA's gate taking a flight, as sahara_flight does. Up: the stairs seen ahead (from
        the stairwell's door too, and a metre to the side of the flight's line), MANA choosing
        the undercarriage itself (not held by the user), the driver saying go on: round where
        it stands, back to the first riser, tracks, up, wheels 0.8 m past the top, round again.
        Down, after the yes: tracks, down, wheels past the foot. The driver's forward is "go
        on"; its turn is not followed; backing away while it turns round calls the flight off."""
        on = v > 0.02
        if self.phase == "drive":
            if on and not self.tracks and self._in_stairwell() and self._flight() is None:
                ahead = self._up_ahead()
                if ahead is not None:
                    f, up = ahead
                    self.phase, self.taking = "turn", (f, up, wrap(self.yaw + math.pi))
                    # its tracks less than 0.15 m from the wall or the spine
                    self.astray = self.astray or abs(self.x - f["foot"][0]) > 0.36
                top = self._top_ahead()
                if self.phase == "drive" and self.down_ok and top is not None:
                    self.phase, self.phase_t, self.taking = "deploy down", self.t, (top, 0.0, 0.0)
                    self.switch_to, self.switch_until = True, self.t + SWITCH_S
                    return 0.0, 0.0
            return v, w
        f, up, back = self.taking
        (_fx, fy), (_tx, ty) = f["foot"], f["top"]
        if self.phase in ("deploy down", "foot"):
            if self.t - self.phase_t >= SWITCH_S + 0.2:
                self.phase = "descend" if self.phase == "deploy down" else "drive"
            return 0.0, 0.0
        if self.phase == "descend":
            past = (self.y - fy) * math.copysign(1.0, fy - ty)
            self.still = 0.0 if on else self.still + dt
            if past >= 1.5 or (past > 0.7 and self.still >= 1.5):  # parked, or stood past it
                self.phase, self.phase_t, self.switch_to = "foot", self.t, False
                self.switch_until = self.t + SWITCH_S
                return 0.0, 0.0
            return min(max(v, 0.0), 0.15), 0.0
        if not on:
            if self.phase == "turn" and v < -0.02:  # the driver backs away: not this flight
                self.phase = "drive"
                return v, w
            return 0.0, 0.0
        if self.phase in ("turn", "face"):
            want = back if self.phase == "turn" else wrap(back + math.pi)
            err = wrap(want - self.yaw)
            if abs(err) < 0.05:
                self.phase = "back" if self.phase == "turn" else "drive"
                return 0.0, 0.0
            return 0.0, math.copysign(0.4, err)
        if self.phase == "back":
            if self.mana().stop:
                return 0.0, 0.0  # stopped by the core: it stands, and is not at the riser
            if (fy - self.y) * up <= self.p.riser_gap_m:
                self.phase, self.phase_t, self.switch_to = "deploy", self.t, True
                self.switch_until = self.t + SWITCH_S
            return -0.08, 0.0
        if self.phase in ("deploy", "top"):
            if self.t - self.phase_t >= SWITCH_S + 0.2:
                last = f is STAIRS["flights"][-1]
                face = "face" if self.face_on_landing or not last else "drive"
                self.phase = "climb" if self.phase == "deploy" else face
            return 0.0, 0.0
        if (self.y - ty) * up >= 0.8:  # climb: 0.8 m past the top edge, then the wheels
            self.phase, self.phase_t, self.switch_to = "top", self.t, False
            self.switch_until = self.t + SWITCH_S
            return 0.0, 0.0
        return -min(v, 0.15), 0.0

    # ---- Robot
    def now(self):
        return self.t

    def flight(self):
        return self.phase

    def _lost(self):
        """The localisation has the chair elsewhere (Gazebo, t14: 5.6 m off after the turns in
        the stairwell, and for 0.8 s after it was told the place)."""
        told = self.loc_told_at is not None and self.t >= self.loc_told_at + self.loc_lag_s
        return self.loc_lost and self.turned > 1.0 and not told

    def pose(self):
        if self._lost():
            return self.x + 0.12, self.y - 5.6, wrap(self.yaw + 3.0)
        near_lift = abs(self.x - LIFT["stop"]["x"]) < 3.0 and self.level == 0
        x, y = self.x + self.loc_off[0], self.y + self.loc_off[1]
        return x, y, wrap(self.yaw + (self.yaw_off if near_lift else 0.0) + self.yaw_err)

    def odom(self):  # another frame than the map's: turned 0.7 rad and shifted
        c, s = math.cos(0.7), math.sin(0.7)
        return c * self.x - s * self.y + 5.0, s * self.x + c * self.y - 3.0, wrap(self.yaw + 0.7)

    def pitch(self):
        if self._flight() is not None:
            return -0.24
        return -0.8 if self.tracks else 0.0

    def _top_ahead(self):
        """The flight the chair faces down, within 1.2 m of its top edge and not yet on it."""
        if not self._in_stairwell() or self._flight() is not None:
            return None
        for f in STAIRS["flights"]:
            (fx, fy), (tx, ty) = f["foot"], f["top"]
            down = math.copysign(1.0, fy - ty)
            facing = math.cos(self.yaw - math.atan2(fy - ty, fx - tx)) > 0.9
            if facing and abs(self.x - tx) < 0.5 and 0.0 < (ty - self.y) * down < 1.2:
                return f
        return None

    def _at_top(self):
        return self._top_ahead() is not None

    def _desk_ahead(self):
        """In a room, facing on past its place and within 0.12 m of it: the furniture ahead is
        inside MANA's stop distance (Gazebo, 5 Dec: the teacher's desk 1.0 m past room 105's)."""
        for n in GRAPH.nodes.values():
            if n.level == self.level and n.kind in ("classroom", "lab", "staff", "toilets"):
                along = (n.x - self.x) * math.cos(self.yaw) + (n.y - self.y) * math.sin(self.yaw)
                if abs(n.x - self.x) < 0.5 and abs(n.y - self.y) < 0.5 and 0.0 < along < 0.12:
                    return math.cos(self.yaw - n.yaw) > 0.7
        return False

    def _stairwell_wall_ahead(self, back=False):
        """On a landing, on wheels: metres from the nose (back: from the rear, the way a backing
        chair goes) to the stairwell wall it points at (the north one's door and the flights are
        not walls)."""
        if not self._in_stairwell() or self._flight() is not None or self.tracks:
            return math.inf
        x0, x1, y0, y1 = STAIRS["box"]
        h, reach = (self.yaw + math.pi, self.p.rear_m) if back else (self.yaw, self.p.front_m)
        c, s = math.cos(h), math.sin(h)
        nx, ny = self.x + c * reach, self.y + s * reach
        out = [math.inf]
        if c > 0.5:
            out.append((x1 - nx) / c)
        if c < -0.5:
            out.append((x0 - nx) / c)
        on_line = abs(self.x - STAIRS["stop"]["x"]) < 0.13 and abs(c) < 0.1
        if s > 0.5 and not on_line:  # its lane (0.84 m) is not all in the 1.1 m door
            out.append((y1 - ny) / s)
        if s < -0.5 and self.height != int(self.height):  # a half landing: its end wall
            out.append((y0 - ny) / s)
        return min(out)

    def _wall_behind(self):
        """In the corridor, across it: metres from the chair's rear to the wall behind it. On
        the stairwell's landing, its back to the door: to that wall (Gazebo, t14: held 0.33 m
        from it, the door open behind the chair)."""
        if self._in_stairwell() and math.sin(self.yaw) < -0.9 and self._flight() is None:
            return STAIRS["box"][3] - (self.y + self.p.rear_m)
        if self._in_stairwell():  # its side walls, and a half landing's end wall
            return self._stairwell_wall_ahead(back=True)
        if not (WALLS[0] < self.y < WALLS[1]) or abs(math.sin(self.yaw)) < 0.9:
            return math.inf
        if math.sin(self.yaw) > 0:
            return self.y - self.p.rear_m - WALLS[0]
        return WALLS[1] - (self.y + self.p.rear_m)

    def _riser_near(self):
        """On a landing, the chair's nose or rear within 0.7 m of a flight's first riser."""
        if not self._in_stairwell() or self._flight() is not None:
            return False
        level = self.height == int(self.height)
        for i, f in enumerate(STAIRS["flights"]):
            (fx, fy), (_tx, ty) = f["foot"], f["top"]
            up = math.copysign(1.0, ty - fy)
            if level != (i == 0) or abs(self.x - fx) > 0.6 or abs(math.sin(self.yaw)) < 0.9:
                continue
            reach = self.p.front_m if math.sin(self.yaw) * up > 0 else self.p.rear_m
            if -0.1 < (fy - self.y) * up - reach < 0.7:  # up to the riser itself
                return True
        return False

    def mana(self):  # and the user's own choices, as the core publishes them with its decision
        tracks = self.user_mode == "tracks"
        auto = self.manual is None
        return replace(
            self._decision(), automatic=auto, user_speed=self.user_speed, user_tracks=tracks
        )

    def _decision(self):
        if self.lone_step and self.gate and self.phase == "back" and self.manual != "tracks":
            f, up, _back = self.taking
            if (f["foot"][1] - self.y) * up < 1.15:  # as in Gazebo: 0.67 m from riser to rear
                return Mana(True, "Step ahead, stopping", self.tracks)
        if self.lone_step and not self.tracks and self.manual != "tracks" and self._riser_near():
            return Mana(True, "Step ahead, stopping", self.tracks)
        if self.two_way and self.asked_v < 0 and self._wall_behind() < self.rear_stop_m:
            return Mana(True, "Obstacle behind, stopping", self.tracks)
        if self.gate and self.phase == "drive" and self._up_ahead() is not None:
            return Mana(True, ASK_TURN, False)  # the core's climb_reverse: a stop and a question
        backing = self.phase in ("back", "deploy", "climb", "top")  # MANA looks behind then
        if self.landing_walls and not backing and self._stairwell_wall_ahead() < 0.94:
            return Mana(True, "Obstacle ahead, stopping", self.tracks)  # at its lowest user speed
        if self.wedged and abs(math.sin(self.yaw)) > 0.5:
            return Mana(True, "Obstacle ahead, stopping", self.tracks)  # the wall 1 m ahead
        if self.rear_blocked and self.asked_v < 0:
            return Mana(True, "Obstacle behind, stopping", self.tracks, behind=True)
        if self._box_ahead():
            return Mana(True, self.box_reason, self.tracks)
        if self._wall_in_lane() or (self.nav == "active" and self._box_near_line()):
            return Mana(True, "Obstacle ahead, stopping", self.tracks)  # the nose swung at it
        if self.desks and self._desk_ahead():
            return Mana(True, "Obstacle ahead, stopping", self.tracks)
        for a, b, reason in self.stops:
            if a <= self.t < b:
                return Mana(True, reason, self.tracks)
        if self.sees_down and self._at_top() and not self.down_ok:
            return Mana(True, ASK_DOWN, self.tracks)  # as MANA's core at stairs down
        if not self.tracks and self._ahead() - self.p.front_m < 0.8:
            return Mana(True, "Obstacle ahead, stopping", False)
        return Mana(False, "Level ground", self.tracks)

    def drive(self, v, w):
        self.cmd = (v, w)

    def command(self, name):
        self.commands.append((round(self.t, 1), name))
        if name in ("tracks", "wheels"):  # the user's choice: MANA's manual mode
            self.manual = self.user_mode = name
            if (name == "tracks") != self.tracks and self.phase == "drive":
                self.switch_to, self.switch_until = name == "tracks", self.t + SWITCH_S
        if name == "automatic":
            self.manual = None
        if name in SPEED:  # as the core: a quarter of the top speed a step, in manual mode
            step = 0.25 if name == "faster" else -0.25
            self.user_speed = min(1.0, max(0.25, self.user_speed + step))
            self.manual = self.user_mode
        if name == "yes" and self.sees_down and self._at_top():
            self.down_ok = True  # MANA's yes holds for the flight in sight: the tracks come
            if not self.gate:  # down (with the gate: when the driver says go on)
                self.switch_to, self.switch_until = True, self.t + SWITCH_S

    def on_tracks(self):
        return None if self.switch_until is not None else self.tracks

    def nav_start(self, x, y, yaw):
        self.goal, self.nav = (x, y, yaw), "active"
        self.asked_v = 0.0  # Nav2 drives forwards: MANA looks ahead
        # a new plan from here: a way-round point the chair has passed is not in it
        here, goal = (self.x, self.y), (x, y)
        self.via = [q for q in self.via if math.dist(q, goal) < math.dist(here, goal)]
        if self._lost():  # its planner starts from where the localisation has the chair
            self.nav_from_lost, self.nav = True, "failed"  # "Start occupied"
            return
        for level, px, py in self.papers:  # the goal's footprint in its costmap's lethal cells
            if level == self.level and abs(px - x) < 0.9 and abs(py - y) < 0.45:
                self.nav = "failed"  # "no valid path found"
                return
        in_corridor = WALLS[0] < self.y < WALLS[1]
        off = wrap(math.atan2(y - self.y, x - self.x) - self.yaw)
        if self._at_top_edge() and abs(off) > math.pi / 2:
            self.edge_navs += 1  # its controller would swing the nose round over the edge
        if self.nav_swings and in_corridor and abs(off) > 1.0 and abs(x - self.x) > 1.0:
            # its controller does not turn on the spot: round forwards, nose to the wall, where
            # MANA stops the chair (Gazebo, t14: the stairwell is west, the chair faced east)
            self.swung += 1
            self.yaw, self.wedged = wrap(self.yaw + math.copysign(0.8, off)), True
        if self.nav_fails_at_walls and in_corridor and abs(math.sin(self.yaw)) > 0.7:
            self.wedged, self.nav = True, "failed"  # MANA holds the chair before the wall
            return
        if yaw is not None and WALLS[0] < y < WALLS[1] and abs(math.sin(yaw)) > 0.7:
            # from the corridor's middle the nose is 0.7 m from the wall (or door) it faces: MANA
            # holds the chair there, and Nav2 stood short of such a goal for 25 s (Gazebo, 5 Dec)
            self.nav_into_wall = self.level != max(GRAPH.levels)
        if (
            math.hypot(x - self.x, y - self.y) < 0.3
            and abs(wrap((yaw or self.yaw) - self.yaw)) > 0.5
        ):
            # round on the spot is not Nav2's to do with this chair: in a room MANA holds it
            # before the furniture and the controller never gets it round (Gazebo, 5 Dec)
            self.nav_on_the_spot, self.nav = True, "failed"
        if any((self.y - w) * (y - w) < 0 for w in WALLS) and self._behind_a_door(x, y):
            self.nav_through_door = True  # a room's door is go_to's to take, square on

    def _behind_a_door(self, x, y):
        """(x, y), or where the chair is, lies in a room or the stairwell (not the lobby)."""

        def inside(px, py):
            if self.level == max(GRAPH.levels):
                return False  # the roof: no corridor, no rooms
            lobby = self.level == 0 and 12.0 < px < 28.0 and py < WALLS[0]
            lift = abs(px - LIFT["stop"]["x"]) < 1.0 and py > WALLS[1]
            return not (WALLS[0] < py < WALLS[1]) and not lobby and not lift

        return inside(x, y) or inside(self.x, self.y)

    def nav_state(self):
        return self.nav

    def nav_path(self):  # the plan only where a test gives its way round something (via)
        if self.nav != "active" or self.goal is None or not self.via:
            return []
        return [(self.x, self.y), *self.via, self.goal[:2]]

    def nav_cancel(self):
        if self.nav == "active":
            self.nav = "failed"

    def pose_spread(self):
        return self.loc_spread

    def relocalise(self, x, y, yaw):
        self.loc_told_at = self.t
        self.relocalised.append((round(self.t, 1), x, y, yaw, self.x, self.y, self.yaw))

    def set_level(self, level, x, y, yaw):
        self.levels_set.append((level, x, y, yaw))

    def lift_call(self, connector, level):
        self.calls.append((round(self.t, 1), level))
        if level not in self.lift_queue:
            self.lift_queue.append(level)

    def lift_level(self, connector):  # as Gazebo's: the next level 2 s before the cabin is there
        moving = self.door_state == "shut" and self.lift_queue and not self.lift_dead
        if moving and self.lift_queue[0] != self.lift_floor and self.door_timer > MOVE_S - 2.0:
            return self.lift_floor + (1 if self.lift_queue[0] > self.lift_floor else -1)
        return self.lift_floor

    def way_clear(self, depth_m, half_width_m, left_m=0.0):
        at_lift = abs(self.x - LIFT["stop"]["x"]) < 1.0 and WALLS[0] < self.y < DOOR_Y
        if at_lift and abs(wrap(self.yaw - math.pi / 2)) > 0.06 and math.sin(self.yaw) > 0:
            return False  # askew before the lift, the look through the doorway meets its jamb
        if at_lift and math.sin(self.yaw) > 0.7:  # the doorway's jambs, in the lane or not
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            for side in (-1.0, 1.0):
                dx = LIFT["stop"]["x"] + side * LIFT["width_m"] / 2 - self.x
                dy = DOOR_Y - self.y
                ahead, left = dx * c + dy * s, -dx * s + dy * c
                if self.p.front_m < ahead < depth_m and abs(left - left_m) < half_width_m:
                    return False
        return self._ahead() > depth_m

    def sees_past(self, depth_m, half_width_m):
        """Before the lift or in its cabin, facing the door: the lidar sees past the door's
        plane when the door is open, whoever stands in the doorway."""
        at_lift = abs(self.x - LIFT["stop"]["x"]) < 1.0 and WALLS[0] < self.y < BACK_Y
        if not at_lift or abs(math.sin(self.yaw)) < 0.7:
            return None
        return self.lift_floor == self.level and self.door > 0.95

    def door_ahead(self, near_m, far_m):
        """The doorway in the corridor's wall the chair faces, as the lidar finds it."""
        if self._in_stairwell() and self._flight() is not None:
            return None
        facing = math.copysign(math.pi / 2, math.sin(self.yaw))
        if abs(wrap(self.yaw - facing)) > 0.4:
            return None
        walls = [w for w in WALLS if 0.5 < (w - self.y) * math.sin(facing) < far_m]
        doors = [d for d in DOORS if abs(d - self.x) < 0.8]
        if not walls or not doors or self.level == max(GRAPH.levels):
            return None
        d = min(doors, key=lambda d: abs(d - self.x))
        left = -(d - self.x) if facing > 0 else d - self.x
        return wrap(self.yaw - facing), left, 1.2

    def wall_beside(self, left, near_m, far_m):
        """A wall of walls_seen with at least 1 m of it between near_m and far_m ahead, on that
        side within 1.6 m: (its direction from the heading, its face's distance, left +)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        for (x0, y0), (x1, y1) in self.walls_seen:
            ends = [
                ((x - self.x) * c + (y - self.y) * s, -(x - self.x) * s + (y - self.y) * c)
                for x, y in ((x0, y0), (x1, y1))
            ]
            (ax, ay), (bx, by) = sorted(ends)
            if min(bx, far_m) - max(ax, near_m) < 1.0 or abs(bx - ax) < 1e-9:
                continue
            a = (by - ay) / (bx - ax)
            off = (ay - a * ax) / math.sqrt(1.0 + a * a)
            if (off > 0) == left and 0.3 < abs(off) < 1.6:
                return math.atan(a), off
        return None

    def wall_turn(self, near_m, far_m, half_width_m):
        at_lift = abs(self.x - LIFT["stop"]["x"]) < 1.0 and WALLS[0] < self.y < DOOR_Y
        if at_lift and math.sin(self.yaw) > 0.7 and self.door < 0.05:
            return wrap(self.yaw - math.pi / 2)  # from the wall the lift's door is in
        return None

    def box_fix(self, box, guess):
        gx, gy, gyaw = guess
        assert math.hypot(gx - self.x, gy - self.y) < 0.6 and abs(wrap(gyaw - self.yaw)) < 0.35
        if self.tracks or self._flight() is not None or not self._in_stairwell():
            return None
        # no_end_walls: the lidar looks ahead only and sees neither end wall of the stairwell
        return self.x, (None if self.no_end_walls else self.y), self.yaw

    def say(self, text, urgent=False):
        self.said.append(text)


def run(go: GoTo, sim: Sim, seconds=3000.0, each=None):
    while go.state in ("running", "asking") and sim.t < seconds:
        go.tick()
        sim.step()
        if each is not None:
            each()
    return go.state


def trip(goal, level=0, pose=LOBBY, gate=False, **kw):
    """gate: MANA's gate takes a flight up itself (the SAHARA chair's); else go_to does."""
    sim = Sim(level, pose)
    sim.gate = gate
    go = GoTo(GRAPH, sim, level=level, profile=Profile(gate_flights=gate), **kw)
    assert go.start(goal)
    return go, sim


def at(sim: Sim, name: str, within=0.2):
    n = GRAPH.nodes[name]
    return sim.level == n.level and math.hypot(sim.x - n.x, sim.y - n.y) < within


def safe(sim: Sim):
    doors = sim.door_post or sim.nav_through_door
    return not (sim.crushed or sim.on_flight_on_wheels or sim.hit_wall or doors or sim.astray)


def test_a_room_on_the_same_floor():
    go, sim = trip("room 101")
    assert run(go, sim) == "arrived" and at(sim, "room_101") and safe(sim)
    # Nav2 to the point before the door, along the corridor; round by itself, then straight in
    door = GRAPH.nodes["door:room_101"]
    assert math.hypot(sim.goal[0] - door.x, sim.goal[1] - door.y) < 0.3
    assert abs(math.sin(sim.goal[2])) < 0.1 and not sim.nav_into_wall
    assert abs(wrap(sim.yaw + math.pi / 2)) < 0.05
    assert sim.said[0] == "Going to room 101" and sim.said[-1] == "You have arrived at room 101"
    assert go.reroutes == 0 and not sim.calls


def test_leaving_a_room_the_chair_turns_round_itself():
    """In a room the chair faces the furniture, MANA holding it there; Nav2 is not asked to turn
    it round on the spot (it never did): go_to turns it and drives out through the door."""
    room = GRAPH.nodes["room_205"]
    go, sim = trip("lift 2", level=1, pose=(room.x, room.y, -math.pi / 2))
    # (the lift's place is 0.4 m before its door: as near as MANA lets the chair go)
    assert run(go, sim) == "arrived" and at(sim, "lift_2", 0.45) and safe(sim)
    assert not sim.nav_on_the_spot and go.reroutes == 0
    # out in the corridor, before Nav2 drives on, the localisation is told where the chair is
    (told,) = sim.relocalised
    assert math.hypot(told[1] - told[4], told[2] - told[5]) < 0.05 and abs(told[3] - told[6]) < 0.05
    assert WALLS[0] < told[2] < WALLS[1]


def test_an_unsure_localisations_own_place_is_not_told_back_to_it_after_a_turn():
    """Gazebo, 9 Dec: by the lift the localisation jumped 2.3 m off the chair, unsure (spread
    1 m); go_to took its place for a turn on the spot and told it back, sure: the wrong place
    stayed and Nav2 planned from it until the way was given up. Unsure, it is not told."""
    go, sim = trip("lift 1", pose=(24.65, 16.4, 0.1))  # facing east, the lift west
    sim.loc_spread = 1.0
    assert run(go, sim, seconds=600) == "arrived" and at(sim, "lift_1", 0.45) and safe(sim)
    assert sim.relocalised == [] and sim.turned > 2.5  # turned round itself, not told


def test_a_sure_localisation_is_told_the_place_after_go_tos_turn():
    go, sim = trip("lift 1", pose=(24.65, 16.4, 0.1))
    sim.loc_spread = 0.1
    assert run(go, sim, seconds=600) == "arrived" and at(sim, "lift_1", 0.45)
    assert len(sim.relocalised) == 1


def test_with_no_room_to_turn_round_in_a_room_the_chair_goes_out_rear_first():
    """Gazebo, t16: at its place in room 105 the open door's leaf ends 0.7 m from the point
    the chair turns about (its corners swing 0.78 m). MANA's gate held the turn round to the
    door both ways ("turn held: a corner would touch") and the chair stood in the room. It
    goes out as it came in, its back to the door, and turns in the corridor."""
    room = GRAPH.nodes["room_205"]
    go, sim = trip("lift 2", level=1, pose=(room.x, room.y, -math.pi / 2))
    sim.tight = (room.x - 0.6, room.y + 0.3, 0.9)
    seen = {"low": room.y, "y": room.y, "out": None}

    def each():
        seen["low"] = min(seen["low"], sim.y)
        if seen["y"] < WALLS[0] <= sim.y:  # through the door's wall
            seen["out"] = math.sin(sim.yaw)
        seen["y"] = sim.y

    assert run(go, sim, each=each) == "arrived" and at(sim, "lift_2", 0.45) and safe(sim)
    assert go.reroutes == 0 and seen["out"] is not None and seen["out"] < -0.98
    assert seen["low"] > room.y - 0.05  # and not on into the room, nose first, to get round


def test_nav2_is_given_its_goal_once_the_localisation_has_taken_the_place_told():
    """Gazebo, t14: out of the stairwell the localisation still had the chair 5.6 m away 0.8 s
    after it was told the place; Nav2 planned from there ("Start occupied") and the way was
    waited on for 90 s and given up."""
    room = GRAPH.nodes["room_205"]
    go, sim = trip("lift 2", level=1, pose=(room.x, room.y, -math.pi / 2))
    sim.loc_lost = True
    assert run(go, sim) == "arrived" and at(sim, "lift_2", 0.45) and safe(sim)
    assert not sim.nav_from_lost and go.reroutes == 0


def test_held_before_a_wall_it_faces_the_chair_is_turned_along_its_way_for_nav2():
    """A Nav2 goal that fails while MANA holds the chair is given again once the stop is over.
    A stop for the wall the chair faces is not over by waiting: go_to turns the chair along
    its way (MANA lets a stopped chair turn) and gives the goal again."""
    room = GRAPH.nodes["room_205"]
    go, sim = trip("lift 2", level=1, pose=(room.x, room.y, -math.pi / 2))
    sim.nav_fails_at_walls = True
    assert run(go, sim) == "arrived" and at(sim, "lift_2", 0.45) and safe(sim)
    assert go.reroutes == 0 and not any(text.startswith("Waiting") for text in sim.said)


def test_out_of_the_stairwell_no_move_is_tried_that_mana_does_not_allow():
    """Gazebo, t14: on the landing 0.19 m past its place, nose to the flights, go_to backed for
    the place (MANA: obstacle behind, 20 s), turned and went for the door's line at a slant
    (MANA: the wall beside the door, 110 s). The chair turns where it is and goes out."""
    stop = STAIRS["stop"]
    go, sim = trip("room 104", pose=(stop["x"] + 0.01, stop["y"] + 0.19, -math.pi / 2))
    sim.landing_walls = sim.two_way = True
    assert run(go, sim) == "arrived" and at(sim, "room_104") and safe(sim)
    assert go.reroutes == 0 and sim.held_s < 8.0


@pytest.mark.parametrize("goal", ["room 101", "lift 1", "room 305", "room 204 by stairs"])
def test_nav2_is_never_asked_to_end_facing_a_wall(goal):
    """Nav2's goals lie along the way it comes; facing a door, the lift or a wall at the end
    is go_to's own turn (MANA lets a stopped chair turn; Nav2's controller does not)."""
    go, sim = trip(
        goal.replace(" by stairs", ""), use=("stairs",) if "stairs" in goal else ("lift",)
    )
    assert run(go, sim, seconds=6000) == "arrived" and safe(sim)
    assert not sim.nav_into_wall and not sim.nav_on_the_spot


@pytest.mark.parametrize("goal", ["room 101", "lift 1", "room 205"])
def test_a_goal_nav2_stands_short_of_is_finished_by_go_to(goal):
    """Near its goal Nav2 can stand for good, a little short and askew, MANA holding the chair
    before a wall: go_to takes the last step itself (round, straight, round)."""
    go, sim = trip(goal)
    sim.nav_short = 0.3
    name = GRAPH.find(goal)
    # the lift's place is 0.4 m before its door: as near as MANA lets the chair go
    within = 0.45 if name == "lift_1" else 0.2
    assert run(go, sim) == "arrived" and at(sim, name, within) and safe(sim) and go.reroutes == 0


def test_a_room_whose_furniture_holds_the_chair_a_step_short_of_its_place():
    """MANA stops the chair for the desk ahead 0.1 m before the room's place: that is arrived
    (as near as MANA lets the chair go), not a blocked way (Gazebo, 5 Dec, room 105)."""
    go, sim = trip("room 105")
    sim.desks = True
    assert run(go, sim) == "arrived" and at(sim, "room_105") and safe(sim) and go.reroutes == 0
    assert go.start("room 107")  # and out again, and into the next room
    assert run(go, sim, seconds=sim.t + 1000) == "arrived" and at(sim, "room_107") and safe(sim)


def test_nav2_standing_at_a_wall_is_turned_back_along_the_way():
    """Gazebo, 5 Dec (run t8): round a water bottle on the corridor's floor Nav2 swung the chair
    at the far wall; MANA held it 1 m before the wall, Nav2's controller does not turn on the
    spot, and the chair stood. go_to turns it along its way and gives Nav2 the goal again."""
    go, sim = trip("lift 1", pose=(30.0, 16.5, math.pi))
    sim.nav_wedge_x = 17.3
    assert run(go, sim, seconds=600) == "arrived" and at(sim, "lift_1", 0.45) and safe(sim)
    assert go.reroutes == 0 and sim.t < 200 and sim.nav_wedge_x is None and not sim.wedged


def test_a_chair_facing_away_from_its_way_is_turned_on_the_spot_before_nav2_drives():
    """Gazebo, t14: in the corridor facing east, the stairwell to the west. Nav2 swung the chair
    round forwards at the north wall, MANA stopped it there, and a coke can beside it kept the
    gate from letting it turn on. go_to turns the chair along its way first, where it stands."""
    go, sim = trip("lift 1", pose=(24.65, 16.4, 0.1))
    sim.nav_swings = True
    assert run(go, sim, seconds=600) == "arrived" and at(sim, "lift_1", 0.45) and safe(sim)
    assert sim.swung == 0 and go.reroutes == 0


def test_a_turn_the_gate_holds_is_made_the_other_way_round():
    """The gate holds a turn that would take a corner of the chair into something beside it
    ("turn held"); the other way round is free."""
    go, sim = trip("lift 1", pose=(24.65, 16.4, -1.0))  # the way west: to the right is nearer
    sim.no_left_turn = True
    sim.yaw = 1.0  # ...and from here to the left, which is held
    assert run(go, sim, seconds=600) == "arrived" and at(sim, "lift_1", 0.45) and safe(sim)
    assert go.reroutes == 0 and sim.t < 120 and sim.turned > 3.0  # the long way round


def test_junction_by_junction_a_junction_with_something_lying_on_it_is_passed():
    """Gazebo, t14: the ground floor driven junction by junction, a stack of paper (5 cm, the
    world's clutter) 0.2 m from the junction before room 104's. MANA's floor finder had put it
    in Nav2's costmap, the goal on that junction had "no valid path", and the piece before it
    was given up as blocked: no way to room 104. A junction is a point to pass, not a place to
    stand: the next one is the goal."""
    go, sim = trip("room 104", pose=(21.2, 16.5, 0.0))
    go.stepwise.add(0)
    c27 = GRAPH.nodes["c27@0"]
    sim.papers = [(0, c27.x + 0.26, c27.y - 0.05)]
    assert run(go, sim, seconds=600) == "arrived" and at(sim, "room_104") and safe(sim)
    assert go.reroutes == 0 and not go.blocked


def test_the_way_on_is_towards_the_next_point_of_the_route():
    c = [GRAPH.nodes[f"c{x}@0"] for x in (21, 13, 10)]  # westwards along the corridor
    goal = (10.2, 16.2)
    # between c21 and c13, off the line and facing the wall: on to c13, not back to c21
    assert abs(wrap(GoTo._way_on((17.3, 16.25, 2.2), c, goal) - math.pi)) < 0.1
    # before the first point: to it; past the last: to the goal
    assert abs(wrap(GoTo._way_on((25.0, 16.5, 0.0), c, goal) - math.pi)) < 0.1
    assert abs(GoTo._way_on((8.0, 16.2, 2.0), c, goal)) < 0.1
    # no points between: straight to the goal
    assert abs(GoTo._way_on((20.0, 12.0, 0.0), (), (20.0, 16.0)) - math.pi / 2) < 1e-6


def test_a_step_back_to_the_lifts_stop_is_backed_not_turned_round_for():
    """Gazebo, 5 Dec (run t10): Nav2 left the chair 0.15 m past the lift's stop; go_to turned
    it right round to face the corridor's wall for that step, and MANA held it there. A place a
    step behind the chair is backed to."""
    stop = LIFT["stop"]
    go, sim = trip("room 205", pose=(stop["x"] + 0.08, stop["y"] + 0.15, 1.91))
    while "Calling the lift" not in sim.said and sim.t < 120:
        go.tick()
        sim.step()
    assert "Calling the lift" in sim.said and sim.turned < 1.2
    assert abs(sim.x - stop["x"]) < 0.1 and abs(wrap(sim.yaw - stop["yaw"])) < 0.1
    assert run(go, sim) == "arrived" and safe(sim)


def test_before_the_lift_the_chair_squares_itself_to_the_wall():
    """Gazebo, 5 Dec (run t10): the chair stood 0.09 rad off square before the lift (its place
    taken from the localisation after a turn on the spot); its look through the doorway met
    the jamb, the door never counted as open, and the lift was given up. The wall the door is
    in gives the heading."""
    go, sim = trip("room 205")
    sim.yaw_off = 0.15
    assert run(go, sim) == "arrived" and at(sim, "room_205", 0.3) and safe(sim)
    assert go.reroutes == 0 and "The lift is here. Going in" in sim.said


@pytest.mark.parametrize("off", [(0.3, 0.0), (-0.25, 0.1)])
@pytest.mark.parametrize("goal", ["room 101", "room 204 by stairs"])
def test_a_door_is_taken_on_its_own_line_wherever_the_localisation_has_the_chair(goal, off):
    """Gazebo, 5 Dec (run t10): the localisation was 0.37 m out at the stairwell's door; the
    chair lined up beside the door's axis and MANA held it before the door's post. Before a
    door the chair finds the opening in the wall ahead with the lidar and lines up on that."""
    use = ("stairs",) if "stairs" in goal else ("lift", "stairs")
    go, sim = trip(goal.replace(" by stairs", ""), use=use)
    sim.loc_off = off
    assert run(go, sim, seconds=3000) == "arrived" and safe(sim)
    assert not sim.door_post and go.reroutes == 0


def test_another_floor_by_the_lift():
    go, sim = trip("room 305")
    assert run(go, sim) == "arrived" and at(sim, "room_305") and safe(sim)
    assert sim.said[0] == "Going to room 305 by the lift to floor 3"
    for line in ("Calling the lift", "The lift is here. Going in", "In the lift. Going to floor 3"):
        assert line in sim.said
    assert "Floor 3. Going out" in sim.said
    # the map is changed in the cabin, with the chair's place there, facing the door
    ((level, x, y, yaw),) = sim.levels_set
    assert level == 2 and abs(x - LIFT["stop"]["x"]) < 0.15 and DOOR_Y < y < BACK_Y
    assert abs(wrap(yaw + math.pi / 2)) < 0.1
    assert go.level == 2 and go.reroutes == 0


def test_the_lift_is_entered_only_through_a_door_seen_to_open():
    """A door found open is not trusted (it may shut at any moment): the chair waits for it to
    shut, calls again and goes in when it opens."""
    go, sim = trip("room 205", pose=(LIFT["stop"]["x"], LIFT["stop"]["y"], math.pi / 2))
    sim.door, sim.door_state, sim.door_timer = 1.0, "open", OPEN_S - 5.0  # open for 5 s more
    assert run(go, sim) == "arrived" and safe(sim)
    going_in = next(t for t, text in go.events if text == "The lift is here. Going in")
    assert going_in > 5.0 + 2 * SLIDE_S  # not through the opening it found: shut, then open


@pytest.mark.parametrize("until", [58.0, 64.0, 70.0, 76.0, 82.0])
def test_somebody_in_the_doorway_is_waited_for(until):
    """The door opens, stays open its 12 s and shuts while somebody stands in the doorway, and
    is called again. Whenever they step away, the chair knows how long the door has been open
    (it sees the cabin past them) and goes in only with time for it."""
    go, sim = trip("room 205")
    sim.in_doorway = [(0.0, until)]
    assert run(go, sim) == "arrived" and safe(sim)
    going_in = [t for t, text in go.events if text == "The lift is here. Going in"]
    assert going_in[-1] > until and go.reroutes == 0


def test_held_in_the_doorway_the_chair_backs_out_and_tries_again():
    """MANA stops the chair with its nose in the doorway (somebody steps in front): it does not
    stay there for the door to shut on it."""
    go, sim = trip("room 205", pose=(LIFT["stop"]["x"], LIFT["stop"]["y"], math.pi / 2))
    hold = {}

    def each():
        nose = sim.y + sim.p.front_m
        if "t" not in hold and sim.level == 0 and DOOR_Y - 0.1 < nose and sim.y < DOOR_Y:
            hold["t"] = sim.t
            sim.stops = [(sim.t, sim.t + 14.0, "Obstacle ahead, stopping")]

    assert run(go, sim, each=each) == "arrived" and safe(sim)
    assert "Not in the lift in time. Backing out" in sim.said
    assert "Calling the lift again" in sim.said
    assert at(sim, "room_205")


@pytest.mark.parametrize("every,held", [(2, 1.0), (3, 1.0), (3, 2.0), (4, 2.0), (5, 3.5)])
def test_stopped_again_and_again_the_chair_is_never_in_the_doorway_as_the_door_shuts(every, held):
    """MANA stopping the chair every few seconds (Gazebo, 5 Dec: for a second or two, again and
    again, on its lidar tracker's reports): the lift's door has no sensors and shuts 12 s after
    it opened. The chair starts through only with time for it, and backs out while it still can
    rather than at a fixed time (it once began to back out 0.25 m from being in)."""
    for shift in (0.0, 0.7, 1.4):
        go, sim = trip("room 205")
        sim.stops = [
            (a + shift, a + shift + held, "Obstacle ahead, stopping") for a in range(0, 3000, every)
        ]
        state = run(go, sim, seconds=3000)
        assert not sim.crushed, (every, held, shift, round(sim.t))
        assert state == "arrived" and at(sim, "room_205") and safe(sim), (every, held, shift)


def test_a_lift_not_gone_into_is_called_again_from_where_the_chair_stands():
    """Gazebo, 5 Dec (run t14): the chair gave the doorway up 0.2 m before it and tried to back
    1 m to its stop in the corridor's middle; MANA, which looks behind a backing chair too,
    held it ("Obstacle behind, stopping": the far wall 1.3 m behind), and the chair pushed
    back against that for 35 s before it called again. Not in the doorway, it stays where it
    is; in it, it backs just clear of the door."""
    go, sim = trip("room 205", pose=(LIFT["stop"]["x"], LIFT["stop"]["y"], math.pi / 2))
    sim.two_way = True
    hold = {}

    def each():  # MANA holds the chair for 14 s just before the doorway, once
        if "t" not in hold and sim.level == 0 and DOOR_Y - 0.45 < sim.y + sim.p.front_m:
            hold["t"] = sim.t
            sim.stops = [(sim.t, sim.t + 14.0, "Obstacle ahead, stopping")]

    assert run(go, sim, each=each) == "arrived" and safe(sim) and at(sim, "room_205")
    first = next(t for t, text in go.events if text == "The lift is here. Going in")
    again = next(t for t, text in go.events if text == "Calling the lift again")
    assert again - first < 20.0 and go.reroutes == 0


CABIN = (LIFT["stop"]["x"], LIFT["stop"]["y"] + LIFT["cabin_m"] + Profile().pivot_m, 0.3)


def test_a_turn_held_in_the_lift_is_made_again_once_it_is_there():
    """Review of #387: in the cabin the chair turns round to face the door while the lift goes,
    and a turn MANA's gate holds (something beside the chair) went unnoticed: it then made for
    the way out facing the cabin's back wall. Held while the lift goes, it is made again there."""
    go, sim = trip("room 205")
    sim.tight = CABIN

    def each():
        if sim.lift_floor == 1 and sim.door > 0.0:
            sim.tight = None  # whatever held it has moved by the time the door opens

    assert run(go, sim, each=each) == "arrived" and at(sim, "room_205") and safe(sim)


@pytest.mark.parametrize("delay", [4.5, 5.0, 6.0])
def test_a_turn_made_again_in_the_lift_is_not_taken_for_time_the_door_stays_open(delay):
    """#512: the lift's arrival was timed only after the turn made again there, and the door
    taken to have opened 3 s after that: the seconds of that turn were taken for time it still
    stood open, and with the turn held until 4.5 to 6 s after the door began to open the chair
    drove out as it shut on it."""
    go, sim = trip("room 205")
    sim.tight = CABIN
    seen = {}

    def each():
        if sim.lift_floor == 1 and sim.door_state != "shut" and "open" not in seen:
            seen["open"] = sim.t
        if "open" in seen and sim.t >= seen["open"] + delay:
            sim.tight = None  # whatever held the turn moves `delay` s after the door opened

    assert run(go, sim, each=each) == "arrived" and at(sim, "room_205") and safe(sim)


def _board_from(dx, yaw=1.55, in_doorway=()):
    """go_to's boarding (_board) from dx beside the lift's stop (east positive), the chair's
    heading yaw (1.55: the logged 0.02 rad askew of Gazebo, 9 Dec, auto_plaza). (inside, the
    furthest the chair reached from the doorway's middle while in it, the sim); inside None:
    blocked."""
    stop = GRAPH.nodes["lift@0"]
    sim = Sim(0, (stop.x + dx, stop.y, yaw))
    sim.in_doorway = list(in_doorway)
    go = GoTo(GRAPH, sim, level=0)
    p = go.profile
    go._place(*sim.pose())
    steps, most = go._board("lift", LIFT, stop, 0), 0.0
    try:
        while sim.t < 400.0:
            next(steps)
            sim.step()
            th = wrap(sim.yaw - math.pi / 2)
            if sim.y - p.rear_m <= DOOR_Y <= sim.y + p.front_m:
                reach = p.half_width_m * math.cos(th) + p.front_m * abs(math.sin(th))
                most = max(most, abs(sim.x - stop.x) + reach)
    except StopIteration as done:
        return done.value, most, sim
    except Blocked:
        return None, most, sim
    raise AssertionError("still boarding")


def test_beside_the_lifts_stop_the_look_through_the_door_is_along_the_line_driven_in_on():
    """Gazebo, 9 Dec (auto_plaza): 0.21 m east of the stop's line, 0.02 rad askew, the east
    jamb was 0.449 m off the chair's own line, inside its 0.46 m lane: the door opened three
    times and go_to never went in. _line brings the chair back onto the stop's line before
    the doorway; the doorway is looked through along that line, and the chair goes in with
    its own lane's margin (0.08 m) to the jambs."""
    inside, most, sim = _board_from(0.21)
    assert inside is True and not sim.crushed
    assert most + 0.08 <= LIFT["width_m"] / 2


def test_too_far_beside_the_stop_to_come_back_before_the_door_the_chair_waits():
    """0.3 m off, _line does not bring the chair back with that margin before the doorway
    (door_reach): the look stays along its own line, which meets the jamb, and it waits."""
    assert door_reach(0.3, LIFT["door_m"], Profile()) + 0.08 > LIFT["width_m"] / 2
    inside, _most, sim = _board_from(0.3)
    assert inside is None and sim.y < DOOR_Y - Profile().front_m + 0.05


def test_beside_the_stop_somebody_in_the_doorway_is_still_waited_for():
    inside, _most, sim = _board_from(0.21, in_doorway=[(0.0, 1e9)])
    assert inside is None and sim.y < DOOR_Y - Profile().front_m + 0.05


def test_a_turn_held_for_good_in_the_lift_is_said_and_nothing_driven():
    go, sim = trip("room 205")
    sim.tight = CABIN
    assert run(go, sim) == "failed" and safe(sim)
    assert sim.said[-1] == "I could not turn round in the lift. I am in the lift"
    assert sim.y > DOOR_Y + 0.5 and sim.level == 1


RAMP = ((26.0, 5.4), (29.6, 5.4))  # the entrance ramp's side wall (floor_graph.yaml guide)


def _over_the_ramp(pose, goal, err, walls):
    """A trip over the entrance ramp (x 26 to 29.6, its middle y 4.5) with the localisation's
    heading err out; walls: what the lidar sees beside the way. The furthest off the ramp's
    middle while on it, the trip's end."""
    go, sim = trip(goal, pose=pose)
    sim.yaw_err, sim.walls_seen = err, walls
    most = [0.0]

    def each():
        if RAMP[0][0] <= sim.x <= RAMP[1][0]:
            most[0] = max(most[0], abs(sim.y - 4.5))

    return run(go, sim, seconds=900, each=each), most[0], sim


WAYS = [((20.5, 4.5, 0.0), "plaza"), ((40.0, 1.5, math.pi), "lobby")]  # down it, up it


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("err", [math.radians(3), -math.radians(3)])
def test_the_ramp_hop_is_steered_by_the_ramps_side_wall(way, err):
    """The 9.9 m hop over the entrance ramp is driven straight by odometry from one placement:
    the localisation's heading 3 degrees out there took the chair 0.48 m off the ramp's middle
    on it (down) and 0.52 m off at the hop's end (up), at the ramp's open side. The side wall
    along it (the graph's guide) places the chair again as the lidar sees it."""
    end, off, sim = _over_the_ramp(*way, err, [RAMP])
    assert end == "arrived" and safe(sim)
    assert off < 0.1


def test_a_wall_not_where_the_guide_is_does_not_place_the_chair():
    """A straight wall 1.5 m north of the ramp's middle (where the guide's is 0.9 m) is not the
    guide: the chair is not placed by it (as with no wall seen, 3 degrees out)."""
    far = ((26.0, 6.0), (29.6, 6.0))
    end, off, sim = _over_the_ramp(*WAYS[0], math.radians(3), [far])
    _end, alone, _sim = _over_the_ramp(*WAYS[0], math.radians(3), [])
    assert end == "arrived" and off == pytest.approx(alone) and off > 0.3


def test_a_lift_that_does_not_come_is_left_for_the_stairs():
    go, sim = trip("room 205")
    sim.lift_dead = True
    assert run(go, sim) == "arrived" and at(sim, "room_205") and safe(sim)
    assert go.blocked == {"lift"} and go.reroutes == 1
    assert "The lift did not come, or its doorway is not clear. Looking for another way" in sim.said
    assert "Taking the stairs up on tracks" in sim.said


def test_up_the_stairs_backwards_on_tracks_and_on_wheels_on_the_landings():
    go, sim = trip("room 205", use=("stairs",))
    assert run(go, sim) == "arrived" and at(sim, "room_205") and safe(sim)
    assert sim.flight_log and all(tracks for tracks, _f, _u in sim.flight_log)
    assert all(up and not forwards for _t, forwards, up in sim.flight_log)  # rear first, upwards
    names = [name for _t, name in sim.commands if name not in SPEED]
    # the choice of undercarriage held from the stairwell's door on, two flights, given back
    assert names == ["wheels", "tracks", "wheels", "tracks", "wheels", "automatic"]
    assert "yes" not in names  # nothing to ask on the way up
    assert sim.levels_set[-1][0] == 1 and go.level == 1
    assert "Floor 2. On wheels again" in sim.said


def test_up_the_stairs_as_manas_gate_takes_each_flight():
    """The SAHARA gate: go_to puts the chair nose to the flight and says go on; MANA turns it
    round, brings the tracks down and climbs. go_to asks for no tracks itself."""
    go, sim = trip("room 205", use=("stairs",), gate=True)
    assert run(go, sim) == "arrived" and at(sim, "room_205") and safe(sim)
    assert sim.flight_log and all(tracks for tracks, _f, _u in sim.flight_log)
    assert all(up and not forwards for _t, forwards, up in sim.flight_log)  # rear first
    # the wheels held on the landings (MANA starts no flight while the chair is lined up),
    # MANA's own choice at each flight's foot; no tracks asked for
    names = [name for _t, name in sim.commands if name not in SPEED]
    assert names == ["wheels", "automatic", "wheels", "automatic", "wheels", "automatic"]
    assert go.level == 1 and sim.phase == "drive" and sim.manual is None


def _out_facing_the_top_edge(goal_xy):
    """Up both flights from floor 2's landing (the game's stairs_up start) to a point on floor
    3's landing, the gate not turning the chair round at the top (Gazebo, 9 Dec)."""
    graph = FloorGraph.load(CONFIG)
    graph.set_point("map_point", 2, *goal_xy)
    sim = Sim(1, (1.2, 13.9, -math.pi / 2))
    sim.gate, sim.face_on_landing = True, False
    (x0, x1, _y0, _y1), top = STAIRS["box"], STAIRS["flights"][-1]["top"][1]
    sim.top_edge = (x0, x1, top)
    go = GoTo(graph, sim, level=1, profile=Profile(gate_flights=True), use=("stairs",))
    assert go.start("map_point")
    return go, sim


@pytest.mark.parametrize("goal_xy", [(2.0, 13.6), (3.0, 14.0)])
def test_out_of_a_climb_facing_the_top_edge_the_chair_backs_to_the_point_behind(goal_xy):
    """Gazebo, 9 Dec (stairs_up, c5s1 and g9's run): out of flight B at (2.14, 12.81) facing
    its top edge, the point (2.0, 13.6) 0.8 m behind. go_to turned round on the spot first,
    MANA rightly held the turn ("a corner would go over an edge", "Drop ahead"), and the trip
    ended "no way". After a climb a point behind is backed to, clear of the edge before any
    turn; no turn is asked, and no Nav2 goal given, while a corner would swing over it."""
    go, sim = _out_facing_the_top_edge(goal_xy)
    assert run(go, sim) == "arrived" and safe(sim) and sim.level == 2
    assert math.hypot(sim.x - goal_xy[0], sim.y - goal_xy[1]) < go.near_m
    assert sim.edge_turns == 0 and sim.edge_navs == 0


@pytest.mark.parametrize("goal, level, pose", [("room 205", 0, LOBBY), ("lobby", 1, UPSTAIRS)])
def test_the_stairwells_end_walls_out_of_sight_the_chair_keeps_its_place_along_by_odometry(
    goal, level, pose
):
    """Gazebo, run t14: nose to the flight the SAHARA lidar (ahead of the chair, 240 degrees)
    sees the side walls and the risers, not the wall behind it: "I cannot find my place in
    the stairwell". The walls it does see place it across and give its heading."""
    go, sim = trip(goal, level=level, pose=pose, use=("stairs",), gate=True, auto_yes=True)
    sim.no_end_walls = True
    assert run(go, sim) == "arrived" and safe(sim)
    assert go.reroutes == 0 and sim.flight_log


def test_on_the_landing_before_a_flight_the_chair_takes_it_on_its_own_line():
    """A chair standing on the landing, nose to the flight, 0.27 m beside its middle (its
    tracks clear of the wall and the spine): no move across, no Nav2 goal in the stairwell,
    and up the flight on the line it stands on."""
    go, sim = trip("room 205", pose=(1.45, 13.85, -math.pi / 2), use=("stairs",), gate=True)
    seen = {"x": [], "nav": False}

    def each():
        if sim.level == 0 and sim.height < 0.5:  # until the half landing
            seen["nav"] = seen["nav"] or sim.nav == "active"
            if sim._flight() is not None:
                seen["x"].append(sim.x)

    assert run(go, sim, each=each) == "arrived" and at(sim, "room_205") and safe(sim)
    # (the gate turns round to within 0.05 rad: up to 0.13 m off over the flight)
    assert seen["x"] and max(abs(x - 1.45) for x in seen["x"]) < 0.13 and not seen["nav"]
    assert go.reroutes == 0


def test_in_the_stairwell_manas_user_speed_is_at_its_lowest_and_put_back_after():
    """Holding the wheels with MANA is its manual mode, whose speed is the user's: 1.0 until
    told otherwise, and MANA's stop distance for that is 1.47 m, more than a landing has."""
    go, sim = trip("room 205", use=("stairs",), gate=True)
    assert run(go, sim) == "arrived"
    names = [name for _t, name in sim.commands]
    assert names[:4] == ["wheels", "slower", "slower", "slower"]
    assert names[-4:] == ["faster", "faster", "faster", "automatic"]
    assert names.count("slower") == names.count("faster")
    assert sim.manual is None and sim.user_speed == 1.0


@pytest.mark.parametrize("gate", [False, True])
def test_a_user_in_manual_mode_at_half_speed_has_both_back_after_the_stairs(gate):
    """Review of #387: three steps down and three up gave a user who had chosen 0.5 the full
    speed after the stairs (the core stops at 0.25 on the way down), and AUTOMATIC took a user
    in manual mode out of it. The steps sent are those that change the speed, the same number
    goes back, and AUTOMATIC only to a user who was in it (MANA's gate, which takes a flight
    in automatic mode only, is lent it for the flight)."""
    go, sim = trip("room 205", use=("stairs",), gate=gate)
    sim.manual, sim.user_speed = "wheels", 0.5
    held = []
    each = lambda: held.append(sim.user_speed) if sim._in_stairwell() and sim.manual else None  # noqa: E731
    assert run(go, sim, each=each) == "arrived" and at(sim, "room_205") and safe(sim)
    assert sim.manual == "wheels" and sim.user_speed == 0.5
    assert held and set(held) == {0.25}  # at the lowest in the stairwell all the same
    names = [name for _t, name in sim.commands]
    assert names[:2] == ["wheels", "slower"] and names[-1] == "faster"
    assert names.count("slower") == names.count("faster")


NAMES = {  # go_to's commands as go_to_node sends them to MANA
    "tracks": Command.TRACKS,
    "wheels": Command.WHEELS,
    "automatic": Command.AUTOMATIC,
    "yes": Command.YES,
    "no": Command.NO,
    "slower": Command.SLOW_DOWN,
    "faster": Command.SPEED_UP,
}


class Wired(Robot):
    """go_to's commands to MANA's own core at trust 1.0, as go_to_node sends them; the user's
    choices back as the core publishes them (core_node: DriveRequest automatic, user_mode,
    user_speed) and go_to_node reads them."""

    def __init__(self, *before):
        self.core, self.sent = DecisionCore(), []
        for command in before:
            self.core.on_command(command, 1.0)

    def command(self, name):
        self.sent.append(name)
        self.core.on_command(NAMES[name], 1.0)

    def mana(self):
        c = self.core
        tracks = c.user_mode == Mode.TRACKS
        return Mana(automatic=c.automatic, user_speed=c.user_speed, user_tracks=tracks)

    def user(self):
        return self.core.automatic, self.core.user_speed, self.core.user_mode


SLOWER = Command.SLOW_DOWN


@pytest.mark.parametrize(
    "before",
    [
        (),  # automatic, full speed
        (SLOWER, SLOWER),  # manual at 0.5
        (SLOWER, SLOWER, SLOWER),  # manual at 0.25: nothing to take off
        (Command.MANUAL,),  # manual at full speed
        (Command.TRACKS, SLOWER),  # manual on tracks at 0.75
        (SLOWER, Command.AUTOMATIC),  # automatic, 0.75 kept for manual mode
    ],
)
def test_on_manas_own_core_the_users_speed_and_mode_are_put_back_as_they_were(before):
    """Review of #387: _hold then _release wired to the real DecisionCore.on_command."""
    robot = Wired(*before)
    was = robot.user()
    go = GoTo(GRAPH, robot)
    go._hold()
    assert robot.user() == (False, 0.25, Mode.WHEELS)  # held: manual, on wheels, the lowest
    go._release(automatic=True)  # a flight for MANA's gate: its own choice, the speed back
    assert robot.core.automatic and robot.core.user_speed == was[1]
    go._hold()
    assert robot.user() == (False, 0.25, Mode.WHEELS)
    go._release()
    assert robot.user() == was
    steps = round((was[1] - 0.25) / 0.25)
    assert robot.sent.count("slower") == robot.sent.count("faster") == 2 * steps


def test_a_speed_the_user_chooses_between_two_holds_is_the_one_put_back():
    """#513: the user's choices were read at a trip's first hold only, so a speed chosen
    between two stairwells of the trip was undone at the next release (the steps of the old
    speed given back): 0.5 chosen, 1.0 after the stairwell."""
    robot = Wired(Command.MANUAL)  # manual, full speed
    go = GoTo(GRAPH, robot)
    go._hold()
    go._release()
    robot.core.on_command(SLOWER, 1.0)
    robot.core.on_command(SLOWER, 1.0)  # the user: 0.5
    go._hold()
    assert robot.user() == (False, 0.25, Mode.WHEELS)
    go._release()
    assert robot.user() == (False, 0.5, Mode.WHEELS)


def test_after_a_flight_lent_to_manas_gate_the_users_manual_mode_and_new_speed_come_back():
    """#513: the mode lent to MANA's gate for a flight (AUTOMATIC) is not the user's and is not
    read as theirs at the next hold; the speed is, as the user has it then."""
    robot = Wired(Command.TRACKS)  # manual on tracks, full speed
    go = GoTo(GRAPH, robot)
    go._hold()
    go._release(automatic=True)  # a flight for MANA's gate
    assert robot.core.automatic
    robot.core.on_command(SLOWER, 1.0)  # the user: 0.75
    go._hold()
    go._release()
    assert robot.user() == (False, 0.75, Mode.TRACKS)


def test_a_mode_the_user_chooses_between_two_holds_is_the_one_put_back():
    """#513, the mode: once a release has put everything back, the next hold reads the user's
    choices afresh, so tracks chosen in manual mode between two stairwells are not undone into
    the automatic mode of before the first."""
    robot = Wired()  # automatic, full speed
    go = GoTo(GRAPH, robot)
    go._hold()
    go._release()
    assert robot.user() == (True, 1.0, Mode.WHEELS)
    robot.core.on_command(Command.TRACKS, 1.0)  # the user: manual, on tracks
    go._hold()
    go._release()
    assert robot.user() == (False, 1.0, Mode.TRACKS)


def _placed_then(end) -> tuple[GoTo, Sim]:
    """A trip to room 101 placed by go_to's odometry (_frame), ended by end(go), then the chair
    moved 4 m east without its wheels' odometry seeing it (pushed with the motors free)."""
    go, sim = trip("room 101")
    while go._frame is None and sim.t < 600:
        go.tick()
        sim.step()
    assert go._frame is not None
    end(go)
    frozen = sim.odom()
    sim.x += 4.0
    sim.odom = lambda: frozen
    return go, sim


def _fail(go: GoTo) -> None:
    def failing():
        raise Failed("The way is gone")
        yield

    go._run = failing()
    go.tick()
    assert go.state == "failed"


@pytest.mark.parametrize("end", [GoTo.cancel, _fail, lambda go: None], ids=["cancel", "fail", "on"])
def test_a_trip_cancelled_failed_or_started_over_leaves_no_placement_to_the_next(end):
    """#514: go_to's placement of the chair (_frame) was cleared on arrival only: after a
    cancelled or failed trip the next one took the old placement, carried on by odometry, for
    the chair's place, planned its route from there and relocalised the chair to it."""
    go, sim = _placed_then(end)
    if go.state != "running":
        assert go._frame is None
    told, where = [], [round(v, 2) for v in sim.pose()[:2]]
    sim.relocalise = lambda x, y, yaw: told.append((x, y))
    assert go.start("room 104")  # a trip still running is cancelled by the start
    assert go._frame is None
    for _ in range(600):
        go.tick()
        sim.step()
    assert go.status()["route"][0]["pts"][0] == where  # where the localisation has it
    assert not any(abs(x - 22.5) < 0.5 for x, _y in told)  # never the old placement


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("goal,level", [("room 205", 0), ("lobby", 1)])
def test_on_a_landing_the_chair_goes_across_rear_first(goal, level, gate):
    """A landing is 2.5 m deep and a flight's line 0.9 m from the side wall: nose first MANA
    stops the chair 0.94 m before that wall (its stop distance, from the front), short of the
    line. Backing, it lets the chair as near as its footprint check does. So across a landing
    the chair goes rear first."""
    start = LOBBY if level == 0 else (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, 0.0)
    go, sim = trip(goal, level=level, pose=start, use=("stairs",), gate=gate, auto_yes=True)
    sim.landing_walls = True
    assert run(go, sim, seconds=3000) == "arrived" and safe(sim) and go.reroutes == 0


@pytest.mark.parametrize("gate", [False, True])
def test_held_behind_as_ahead_on_a_landing_the_stairs_are_given_up_and_said_so(gate):
    """The failure seen in Gazebo (5 Dec), until the core has a rule for walls at a crawl: MANA
    holds a backing chair 0.96 m before what is behind it, as it holds one 0.94 m before what
    is ahead, and on a landing 2.5 m deep with a flight's line 0.9 m from the side wall no move
    onto the line is left. The chair is not taken up a flight off its line: the stairs are
    given up, the trip says so, and it stands on the landing on its wheels."""
    go, sim = trip("room 205", use=("stairs",), gate=gate)
    sim.two_way = sim.landing_walls = True
    assert run(go, sim) == "failed" and safe(sim)
    assert not sim.flight_log and not sim.tracks and sim.level == 0 and sim._in_stairwell()
    assert go.blocked == {"stairs"}
    assert "I could not get onto the stairs. Looking for another way" in sim.said
    assert sim.said[-1] == "There is no way to room 205 (stairs blocked)"


@pytest.mark.parametrize("gate", [False, True])
def test_held_behind_at_the_d21_stop_on_a_landing_the_chair_takes_the_next_flight(gate):
    """D21: MANA lets a backing chair crawl to 0.3 m off a wall its rear 3D camera and ring agree
    on; in Gazebo it stood 0.35 m off campus5's east wall, 0.11 m short of go_to's place past
    the line (9 Dec), and the trip gave the flight up. On the line within its tolerance, less
    the turn about the pivot, it is on the line: the flight is taken."""
    go, sim = trip("room 205", use=("stairs",), gate=gate)
    sim.two_way = sim.landing_walls = True
    sim.rear_stop_m = 0.35
    assert run(go, sim) == "arrived" and safe(sim)
    assert sim.level == 1 and go.blocked == set()


@pytest.mark.parametrize("gate", [False, True])
def test_a_slow_crawl_to_the_d21_stop_is_not_given_up(gate):
    """g9, 9 Dec (affbdf4, a slow lab): backing across the half landing at about 0.03 m/s, the
    chair was 0.3 m short of flight B's line when go_to's 40 s ran out, and the trip gave the
    flight up. While the chair still gains on the line, the time is not up."""
    go, sim = trip("room 205", use=("stairs",), gate=gate)
    sim.two_way = sim.landing_walls = True
    sim.rear_stop_m, sim.rear_crawl_mps = 0.35, 0.03
    assert run(go, sim, seconds=3000) == "arrived" and safe(sim)
    assert sim.level == 1 and go.blocked == set()


def test_a_stop_of_manas_before_a_flight_is_not_overridden():
    """Gazebo, 5 Dec (run t11): MANA's gate was backing the chair to the flight when the core
    took the first riser for a lone step ("Step ahead, stopping") and held the chair for good.
    go_to could ask MANA for the tracks there, which lets the chair over a step MANA has stopped
    for: it does not. The stop stands, the chair stays on the landing on its wheels, and the
    trip says so."""
    go, sim = trip("room 205", use=("stairs",), gate=True)
    sim.lone_step = True
    assert run(go, sim, seconds=1500) == "failed" and safe(sim)
    assert "tracks" not in [name for _t, name in sim.commands]
    assert not sim.flight_log and not sim.tracks and sim.level == 0 and sim.manual is None
    assert sim.said[-1] == "There is no way to room 205 (stairs blocked)"


@pytest.mark.parametrize("gate", [False, True])
def test_the_tracks_are_not_asked_for_where_mana_stops_the_chair_for_the_step(gate):
    """Where MANA's gate does not take a flight, go_to asks MANA for the tracks itself. Not
    where MANA is stopping the chair for the step ("Step ahead, stopping"): the tracks would
    take the chair over what MANA stopped it for."""
    go, sim = trip("room 205", use=("stairs",), gate=gate)
    sim.lone_step, sim.sees_up = True, False
    assert run(go, sim, seconds=1500) == "failed" and safe(sim)
    assert "tracks" not in [name for _t, name in sim.commands]
    assert not sim.flight_log and not sim.tracks and sim.level == 0 and sim.manual is None


def test_mana_is_not_left_to_start_a_flight_from_the_stairwells_door():
    """MANA sees the stairs from the door and its gate would turn the chair round there and back
    it onto the flight askew: through the door and on the landings the wheels are held."""
    go, sim = trip("room 205", use=("stairs",), gate=True)
    held_at_the_door = []

    def each():
        if not sim._in_stairwell() and sim.y < 15.6 and abs(sim.x - STAIRS["stop"]["x"]) < 0.5:
            held_at_the_door.append(sim.manual)

    assert run(go, sim, each=each) == "arrived" and not sim.astray
    assert held_at_the_door and set(held_at_the_door) == {"wheels"}


def test_a_flight_starts_from_manas_question_to_turn_the_chair_round():
    """The core's climb_reverse: at stairs up ahead MANA stops the chair and asks for the turn
    round ("Stairs ahead. Turn the chair round to climb them backwards"); the gate turns it
    when its driver says go on. Lined up nose to the flight, that is where go_to says it."""
    go, sim = trip("room 205", pose=(1.18, 13.85, -math.pi / 2), use=("stairs",), gate=True)
    turned = []
    each = lambda: turned.append(sim.t) if sim.phase == "turn" and not turned else None  # noqa: E731
    assert run(go, sim, each=each) == "arrived" and at(sim, "room_205") and safe(sim)
    given_back = next(t for t, name in sim.commands if name == "automatic")
    assert turned and turned[0] - given_back < 1.0  # answered at once: no 3 s wait for the tracks


def test_manas_question_is_not_answered_where_the_chair_is_not_lined_up():
    """Should MANA ask for the turn round while the chair is still coming through the
    stairwell's door (the wheels held): go on there, and the gate turns the chair round where
    it stands and backs it at the wall between the flights. go_to does not say go on: the
    stairs are given up, and said so, with the chair standing where MANA stopped it."""
    go, sim = trip("room 205", use=("stairs",), gate=True)
    sim.asks_when_held = True
    assert run(go, sim) == "failed" and safe(sim) and not sim.astray
    assert not sim.flight_log and sim.phase == "drive" and go.blocked


def test_where_manas_gate_does_not_take_a_flight_go_to_asks_for_the_tracks():
    go, sim = trip("room 205", use=("stairs",), gate=True)
    sim.sees_up = False  # nothing happens when the chair goes up to these stairs
    assert run(go, sim) == "arrived" and at(sim, "room_205") and safe(sim)
    names = [name for _t, name in sim.commands if name not in SPEED]
    assert names.count("tracks") == 2 and names[-1] == "automatic" and sim.manual is None
    assert sim.flight_log and all(up and not forwards for _t, forwards, up in sim.flight_log)


def test_down_the_stairs_only_after_a_yes_and_nose_first():
    start = (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, 0.0)
    go, sim = trip("lobby", level=1, pose=start, use=("stairs",))
    sim.lift_floor = 1
    while go.state == "running" and sim.t < 600:
        go.tick()
        sim.step()
    assert go.state == "asking" and go.text == ASK_DOWN
    waited_at = (sim.x, sim.y)
    for _ in range(300):  # 30 s with no answer: it stands still, on wheels, on the landing
        go.tick()
        sim.step()
    assert (sim.x, sim.y) == waited_at and not sim.tracks and not sim.flight_log
    go.answer(True)
    assert run(go, sim) == "arrived" and at(sim, "lobby") and safe(sim)
    # MANA asked at the top of each flight and got the user's yes; its gate brought the tracks
    names = [name for _t, name in sim.commands if name not in SPEED]
    assert names == ["wheels", "yes", "wheels", "yes", "wheels", "automatic"]
    assert all(t and forwards and not up for t, forwards, up in sim.flight_log)  # nose first
    assert go.level == 0


def test_down_the_stairs_as_manas_gate_takes_each_flight_after_the_yes():
    start = (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, 0.0)
    go, sim = trip("lobby", level=1, pose=start, use=("stairs",), gate=True, auto_yes=True)
    assert run(go, sim) == "arrived" and at(sim, "lobby") and safe(sim)
    names = [name for _t, name in sim.commands if name not in SPEED]
    assert names.count("yes") == 2 and "tracks" not in names and names[-1] == "automatic"
    assert sim.flight_log and all(t and f and not up for t, f, up in sim.flight_log)
    assert go.level == 0 and sim.phase == "drive" and sim.manual is None


def test_down_the_stairs_where_mana_does_not_see_them_the_tracks_are_asked_for():
    start = (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, 0.0)
    go, sim = trip("lobby", level=1, pose=start, use=("stairs",), auto_yes=True)
    sim.sees_down = False
    assert run(go, sim) == "arrived" and at(sim, "lobby") and safe(sim)
    names = [name for _t, name in sim.commands if name not in SPEED]
    assert names == ["wheels", "tracks", "wheels", "tracks", "wheels", "automatic"]


def test_on_a_flight_up_manas_question_before_stairs_down_is_not_answered():
    """Review of #387: the user's yes was passed on whenever the chair went forward on a
    flight, taken for down. Nose first up a flight (a chair that does not climb backwards)
    that is forward too: with MANA asking "Stairs down ahead", go_to answered it though the
    user was never asked. A yes goes to MANA only on the way down, after the user's own."""
    (fx, fy), (_tx, ty) = STAIRS["flights"][0]["foot"], STAIRS["flights"][0]["top"]
    up = math.atan2(ty - fy, 0.0)
    sim = Sim(pose=(fx, fy + 0.3, up))
    sim.tracks = True
    sim.stops = [(0.0, math.inf, ASK_DOWN)]
    go = GoTo(GRAPH, sim, profile=Profile(climbs_backwards=False, gate_flights=False))
    go._place(*sim.pose())
    flight = go._flight(fx, ty - 0.55, up, go.profile.stair_mps, abs(ty - fy))
    for _ in range(40):
        next(flight)
        sim.step()
    go._yes()  # nor at any other time before the user's yes
    assert "yes" not in [name for _t, name in sim.commands] and go.state == "idle"


def test_a_no_at_the_stairs_is_obeyed():
    start = (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, 0.0)
    go, sim = trip("lobby", level=1, pose=start, use=("stairs",))
    while go.state == "running" and sim.t < 600:
        go.tick()
        sim.step()
    go.answer(False)
    assert run(go, sim) == "failed" and safe(sim)
    assert not sim.flight_log and sim.level == 1
    assert "Not going down the stairs. Looking for another way" in sim.said
    assert sim.manual is None  # MANA's own choice of undercarriage given back
    assert sim.said[-1] == "There is no way to lobby (stairs blocked)"


def test_an_unanswered_question_is_a_no():
    start = (GRAPH.nodes["room_205"].x, GRAPH.nodes["room_205"].y, 0.0)
    go, sim = trip("lobby", level=1, pose=start, use=("stairs",), answer_wait_s=20.0)
    assert run(go, sim) == "failed" and not sim.flight_log and sim.level == 1


def test_a_cable_across_the_corridor_is_passed_through_the_classrooms():
    stop = (LIFT["stop"]["x"], LIFT["stop"]["y"], 0.0)
    go, sim = trip("room 205", level=1, pose=stop)
    sim.cables = [(1, 20.75)]
    assert run(go, sim) == "arrived" and at(sim, "room_205")
    # the straight drive fails, then junction by junction the piece with the cable is found
    assert go.blocked == {"c13@1-c21@1"} and go.stepwise == {1} and go.reroutes == 2
    assert "The way to room 205 is blocked. Looking for another way" in sim.said


def test_a_cable_across_a_dead_end_is_said_not_driven_over():
    stop = (LIFT["stop"]["x"], LIFT["stop"]["y"], 0.0)
    go, sim = trip("corridor east 4", level=3, pose=stop)
    sim.cables = [(3, 44.35)]
    assert run(go, sim) == "failed"
    assert sim.x < 44.35 and sim.level == 3
    assert sim.said[-1] == "There is no way to corridor east 4 (c42@3-c46@3 blocked)"


def test_a_stop_of_manas_on_the_way_is_waited_out_not_taken_for_a_blocked_way():
    go, sim = trip("room 105")
    sim.stops = [(5.0, 40.0, "Obstacle ahead, stopping")]
    fails = {"n": 0}
    real = sim.nav_state

    def nav_state():  # Nav2 gives up once while MANA holds the chair (no progress)
        if 20.0 < sim.t < 21.0 and sim.nav == "active" and fails["n"] == 0:
            fails["n"], sim.nav = 1, "failed"
        return real()

    sim.nav_state = nav_state
    assert run(go, sim) == "arrived" and at(sim, "room_105")
    assert "Waiting: Obstacle ahead, stopping" in sim.said and go.reroutes == 0


@pytest.mark.parametrize(
    "kind, origin, ok",
    [
        ("application/json", None, True),  # not from a browser (curl, a script)
        ("application/json", "http://127.0.0.1:8095", True),  # the page itself
        ("application/json; charset=utf-8", "http://localhost:8095", True),
        ("Application/JSON", "http://localhost:8095", True),
        ("text/plain", None, False),  # a POST a page elsewhere can send without asking
        ("text/plain", "http://127.0.0.1:8095", False),
        ("application/x-www-form-urlencoded", None, False),
        ("multipart/form-data; boundary=x", None, False),
        (None, None, False),
        ("application/json", "http://evil.example", False),
        ("application/json", "http://127.0.0.1:8096", False),  # another port: another page
        ("application/json", "https://localhost:8095", False),
        ("application/json", "http://localhost:8095.evil.example", False),
        ("application/json", "null", False),  # a sandboxed frame, a file
    ],
)
def test_the_pages_post_is_taken_only_as_json_and_only_from_the_page(kind, origin, ok):
    """Review of #387: /api/go took {"to": "yes"} from any web page in the same browser, and a
    yes answers the question before stairs down. JSON makes a browser ask first (CORS), which
    the server never answers; an Origin other than the page's own is refused."""
    assert post_allowed(kind, origin, 8095) is ok


def test_a_place_nobody_knows_and_a_cancelled_trip():
    sim = Sim()
    go = GoTo(GRAPH, sim)
    assert not go.start("the moon") and go.state == "failed"
    assert sim.said == ["I do not know a place called the moon"]
    assert go.start("room 305")
    for _ in range(100):
        go.tick()
        sim.step()
    go.cancel()
    assert go.state == "cancelled" and sim.nav != "active"
    before = (sim.x, sim.y)
    for _ in range(50):
        go.tick()
        sim.step()
    assert (sim.x, sim.y) == before


def test_wheels_only_and_no_lift_is_no_way():
    go, sim = trip("room 205", use=("lift",))
    sim.lift_dead = True
    assert run(go, sim) == "failed" and sim.level == 0
    assert sim.said[-1] == "There is no way to room 205 (lift blocked)"


def test_the_roof_and_back_down_by_the_lift():
    go, sim = trip("roof")
    assert run(go, sim) == "arrived" and at(sim, "roof") and go.level == 5 and safe(sim)
    assert go.start("lobby")
    assert run(go, sim, seconds=sim.t + 3000) == "arrived" and at(sim, "lobby") and go.level == 0
    assert safe(sim) and [s[0] for s in sim.levels_set] == [5, 0]


@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("floor", [2, 3, 4, 5])
def test_every_floor_by_the_stairs(floor, gate):
    go, sim = trip(f"room {floor}01", use=("stairs",), gate=gate)
    assert run(go, sim, seconds=6000) == "arrived" and at(sim, f"room_{floor}01") and safe(sim)
    assert go.level == floor - 1


def test_a_nav2_goal_mana_holds_for_wait_s_ends_and_another_way_is_taken():
    # a box Nav2 does not see (under the lidar's plane): Nav2 drives on into MANA's stop for good
    go, sim = trip("room 105", wait_s=10.0)
    sim.stops = [(5.0, math.inf, "Obstacle ahead, stopping")]
    cancels = []
    real = sim.nav_cancel
    sim.nav_cancel = lambda: (cancels.append(sim.t), real())[1]
    run(go, sim, seconds=200.0)
    assert cancels and cancels[0] < 5.0 + 10.0 + 1.0  # not Nav2's own 60 s progress check
    assert go.state == "failed" or go.reroutes >= 1


def test_a_long_stop_for_people_in_the_way_does_not_end_the_trip():
    # MANA holds the chair for 75 s (people passing) with wait_s 10: other ways, then on
    go, sim = trip("room 105", wait_s=10.0)
    sim.stops = [(5.0, 80.0, "Obstacle ahead, stopping")]
    assert run(go, sim) == "arrived" and at(sim, "room_105")
    assert any("blocked" in t for t in sim.said)


FLOOR3 = (8.0, 16.5, 0.0)  # the game's start on floor 3, facing along the corridor


def test_a_box_mana_stops_for_is_gone_round_the_way_nav2_plans():
    """Gazebo, 9 Dec (replan): a box 2 m ahead in floor 3's corridor; MANA stopped the chair,
    Nav2's plan went round it, its controller kept the nose on the box and go_to turned the chair
    back along the corridor, at the box again, until the way was given up. Now go_to turns it the
    way the plan goes, as far as MANA lets it go, and Nav2 drives on round the box."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    sim.box, sim.via = (2, 10.0, 16.5), [(10.0, 17.4)]
    assert run(go, sim) == "arrived" and at(sim, "room_305") and safe(sim)
    assert any("Finding a way round" in t for t in sim.said)
    assert go.reroutes == 0 and not go.blocked
    assert sim.box_near > 0.74  # the footrest never reached the box


def test_held_whichever_way_it_turns_the_chair_backs_off_then_the_old_waiting():
    """Nav2's plan goes round something, and MANA holds the chair whatever its heading: each
    unstick turns it and backs it off a little (never on); then the wait and the other way as
    before."""
    go, sim = trip("room 305", level=2, pose=FLOOR3, wait_s=30.0)
    sim.stops, sim.via = [(2.0, 1e9, "Obstacle ahead, stopping")], [(10.0, 17.4)]
    backs = []
    real = sim.drive
    sim.drive = lambda v, w: (backs.append(v) if v < 0 else None, real(v, w))[1]
    run(go, sim, seconds=400.0)
    assert sum("Finding a way round" in t for t in sim.said) >= 2 and backs
    assert go.state == "failed" or go.reroutes >= 1


def test_someone_in_the_way_nav2_plans_straight_through_is_waited_for():
    """People are not in Nav2's costmaps (they move): its plan goes straight on, and a stop of
    MANA's for them is waited out, no turning away."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    sim.stops, sim.via = [(2.0, 20.0, "Obstacle ahead, stopping")], [(20.0, 16.5)]
    assert run(go, sim) == "arrived" and at(sim, "room_305")
    assert not any("Finding a way round" in t for t in sim.said) and go.reroutes == 0


def test_the_way_round_is_taken_from_nav2s_plan_a_look_ahead_on():
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    sim.nav, sim.goal, sim.via = "active", (12.0, 16.5, 0.0), [(10.0, 17.4)]
    way = go._plan_way((8.0, 16.5, 0.0))
    assert way == pytest.approx(
        math.atan2(0.9 * 1.5 / math.hypot(2.0, 0.9), 1.5 * 2.0 / math.hypot(2.0, 0.9)), abs=0.35
    )
    assert way > 0.3  # left, round the box's north side
    sim.nav = "failed"
    assert go._plan_way((8.0, 16.5, 0.0)) is None  # no goal driven: no plan


def test_up_the_entrance_ramp_from_the_plaza_straight_with_no_doorway_looked_for():
    """The ramp (and a zebra crossing) is go_to's own straight hop: onto its line at the foot,
    up along it; out of doors there is no doorway for the lidar to find (a gap between two
    things would move the chair off the ramp's middle)."""
    go, sim = trip("room 101", pose=(40.0, 1.5, math.pi))
    looked = []
    real = sim.door_ahead
    sim.door_ahead = lambda near, far: (
        looked.append((round(sim.x, 1), round(sim.y, 1))),
        real(near, far),
    )[1]
    ys = []
    assert run(go, sim, each=lambda: ys.append(sim.y) if 26.0 < sim.x < 29.6 else None) == "arrived"
    assert at(sim, "room_101") and safe(sim)
    assert ys and max(abs(y - 4.5) for y in ys) < 0.1  # along the ramp's middle
    assert not any(y < 6.0 for _x, y in looked)  # no doorway looked for outside


def test_a_stop_for_what_is_behind_the_chair_is_not_waited_for_going_on():
    """After a back-off MANA keeps its stop for the wall behind while the chair stands (the way
    last asked); Nav2 asking to go forward lets it go. go_to does not wait for it to end."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    sim.stops = [(2.0, 200.0, "Obstacle behind, stopping")]
    real = sim._decision

    def decision():
        if sim.nav == "active":
            return Mana(False, "Level ground", sim.tracks)
        m = real()
        return replace(m, behind=m.stop)  # decided for the way behind, standing after backing

    sim._decision = decision
    assert run(go, sim) == "arrived" and at(sim, "room_305")
    assert not any(t.startswith("Waiting") for t in sim.said) and go.reroutes == 0


def test_after_nav2_finds_no_way_what_it_marked_under_the_chair_is_cleared_first():
    """Gazebo, 9 Dec: a walker went through the chair (an actor), the lidar marked it under the
    footprint where the lidar, ahead, never clears it, and Nav2 had "no valid path" from there
    ten times. Each goal Nav2 gives up is followed by a clearing round the chair, then again."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    cleared, fails = [], {"n": 0}
    sim.clear_near = lambda size: cleared.append((round(sim.t, 1), size))
    sim.clear_costmaps = lambda: cleared.append((round(sim.t, 1), math.inf))  # the last try's
    real = sim.nav_state

    def nav_state():
        if sim.nav == "active" and fails["n"] < 2:
            fails["n"] += 1
            sim.nav = "failed"
        return real()

    sim.nav_state = nav_state
    assert run(go, sim) == "arrived" and at(sim, "room_305")
    assert len(cleared) >= 2 and all(size >= 1.6 for _t, size in cleared)


def test_a_box_ahead_whose_stop_reads_behind_is_still_gone_round():
    """The core says "Obstacle behind, stopping" for a thing ahead while something behind is
    near too (review of #415): go_to goes by the request's behind flag, not the words."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    sim.box, sim.via = (2, 10.0, 16.5), [(10.0, 17.4)]
    sim.box_reason = "Obstacle behind, stopping"
    assert run(go, sim) == "arrived" and at(sim, "room_305") and safe(sim)
    assert any("Finding a way round" in t for t in sim.said) and go.reroutes == 0


def test_before_a_way_is_given_up_the_costmaps_are_cleared_once():
    """Nav2 finds no way again and again (walkers' marks across the lobby): the last try comes
    after all the costmaps are cleared, then the way is given up as before."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    whole = []
    sim.clear_costmaps = lambda: whole.append(round(sim.t, 1))
    real = sim.nav_state

    def nav_state():
        if sim.nav == "active" and sim.t < 30.0:
            sim.nav = "failed"
        return real()

    sim.nav_state = nav_state
    assert run(go, sim) == "arrived"
    assert whole and whole[0] < 30.0


# ---- review of #415 (r1, N1): guards pinned


def test_a_stop_decided_for_behind_is_not_gone_round_as_if_ahead():
    """Pins _stopped_ahead's `not m.behind`: MANA holds the chair for what is behind it (the
    request's behind flag) while Nav2's plan goes round something: no turning away for it."""
    go, sim = trip("room 305", level=2, pose=FLOOR3, wait_s=120.0)
    sim.stops, sim.via = [(2.0, 60.0, "Obstacle behind, stopping")], [(10.0, 17.4)]
    real = sim._decision
    sim._decision = lambda: (lambda m: replace(m, behind=m.stop))(real())
    assert run(go, sim) == "arrived" and at(sim, "room_305")
    assert not any("Finding a way round" in t for t in sim.said)


def test_held_whenever_nav2_drives_the_way_is_given_up_after_a_few_turns():
    """MANA holds the chair only while Nav2 drives it, so each sweep frees it and the goal,
    given again, is held again (review of #415). The way is given up after a few turns, never
    turned for ever. (This bounds it through nav_retries: each turn ends its goal. The unsticks
    limit itself is not reached in this path; with it removed this still passes.)"""
    go, sim = trip("room 305", level=2, pose=FLOOR3, wait_s=40.0)
    sim.via = [(10.0, 17.4)]
    sim._box_ahead = lambda: sim.nav == "active"  # held whenever Nav2 drives, free otherwise
    run(go, sim, seconds=400.0)
    gave_up = next(
        (i for i, t in enumerate(sim.said) if "blocked" in t or t.startswith("Wait")), None
    )
    assert gave_up is not None
    assert 1 <= sum("Finding a way round" in t for t in sim.said[:gave_up]) <= go.unsticks


BOX = (9.75, 10.25, 16.3, 16.7)  # the cardboard box (0.5 by 0.4 m) at x 10, floor 3's middle
FACES = (WALLS[0] + 0.075, WALLS[1] - 0.075)  # the corridor walls' faces


def _gap(sim):
    """The chair's footprint's clearance to the box and to the corridor's walls (m)."""
    p, c, s = sim.p, math.cos(sim.yaw), math.sin(sim.yaw)
    chair = [
        (sim.x + a * c - b * s, sim.y + a * s + b * c)
        for a, b in ((p.front_m, p.half_width_m), (p.front_m, -p.half_width_m))
        + ((-p.rear_m, -p.half_width_m), (-p.rear_m, p.half_width_m))
    ]
    x0, x1, y0, y1 = BOX
    box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def seg(px, py, a, b):
        (ax, ay), (bx, by) = a, b
        ex, ey = bx - ax, by - ay
        u = max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey)))
        return math.hypot(px - ax - u * ex, py - ay - u * ey)

    def inside(px, py, poly):
        return all(
            (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0
            for a, b in zip(poly, poly[1:] + poly[:1], strict=True)
        )

    ring = list(zip(chair, chair[1:] + chair[:1], strict=True))
    boxring = list(zip(box, box[1:] + box[:1], strict=True))
    if any(inside(x, y, chair) for x, y in box) or any(inside(x, y, box) for x, y in chair):
        to_box = 0.0
    else:
        to_box = min(
            [seg(x, y, a, b) for x, y in box for a, b in ring]
            + [seg(x, y, a, b) for x, y in chair for a, b in boxring]
        )
    to_wall = min(min(y - FACES[0], FACES[1] - y) for _x, y in chair)
    return to_box, to_wall


def _narrow_box(**kw):
    """Gazebo, 9 Dec (replan): the box 2 m ahead in floor 3's corridor, Nav2's plan round its
    north side down that lane's middle (y 17.31)."""
    go, sim = trip("room 305", level=2, pose=FLOOR3, **kw)
    sim.box, sim.via, sim.narrow = (2, 10.0, 16.5), [(10.0, 17.31)], True
    gaps = []
    return (
        go,
        sim,
        gaps,
        lambda: gaps.append(_gap(sim)) if sim.level == 2 and 6 < sim.x < 13 else None,
    )


def test_in_a_narrow_corridor_the_box_is_passed_down_the_lane_beside_it():
    """Gazebo, 9 Dec (replan): the box in the corridor's middle leaves 1.2 m lanes; turned
    towards Nav2's way round, the nose met the wall within MANA's stop distance, and Nav2's
    controller kept the nose on the box: never past it. go_to passes it itself at the lowest
    user speed, down the middle of the lane Nav2's plan takes, every move through MANA's gate;
    the chair keeps 0.1 m and more off the box and the walls."""
    go, sim, gaps, each = _narrow_box()
    assert run(go, sim, each=each) == "arrived" and at(sim, "room_305") and safe(sim)
    assert "Passing it in the lane beside it" in sim.said and go.reroutes == 0
    assert min(g[0] for g in gaps) >= 0.1 and min(g[1] for g in gaps) >= 0.1
    assert sim.user_speed == 1.0 and sim.manual is None  # the user's speed and mode given back


def test_with_no_room_behind_for_the_lane_pass_the_chair_waits_as_before():
    """MANA stops the backing (something behind): no lane pass from too near the box; the
    chair is never driven at the box, and the wait and another way follow as before."""
    go, sim, gaps, each = _narrow_box(wait_s=30.0)
    sim.rear_blocked = True
    run(go, sim, seconds=600.0, each=each)
    said = sim.said
    assert "Passing it in the lane beside it" in said
    assert any(t.startswith("Waiting") or "blocked" in t for t in said)
    assert min(g[0] for g in gaps) >= 0.1 and sim.box_near > 0.74
    assert sim.user_speed == 1.0 and sim.manual is None


def test_somebody_stepping_into_the_lane_during_the_pass_stops_the_chair():
    """MANA's stop holds the pass where it is (no move on while it stops), and it goes on
    once the way is clear."""
    go, sim, gaps, each = _narrow_box()
    seen = {}

    def each_and_person():
        each()
        if "Passing it in the lane beside it" in sim.said and "t" not in seen:
            seen["t"] = sim.t + 6.0  # half way across
            sim.stops = [(seen["t"], seen["t"] + 10.0, "Obstacle ahead, stopping")]
        if "t" in seen and seen["t"] + 0.5 <= sim.t < seen["t"] + 10.0:
            seen.setdefault("x", (sim.x, sim.y))
            seen["moved"] = math.hypot(sim.x - seen["x"][0], sim.y - seen["x"][1])

    assert run(go, sim, each=each_and_person) == "arrived" and at(sim, "room_305")
    assert seen["moved"] < 0.02
    assert min(g[0] for g in gaps) >= 0.1 and min(g[1] for g in gaps) >= 0.1


def test_a_sweep_that_frees_the_chair_is_not_followed_by_a_back_off():
    """Pins the back-off only when the sweep did not free the chair: the box is passed by
    turning the way the plan goes, never by backing."""
    go, sim = trip("room 305", level=2, pose=FLOOR3)
    sim.box, sim.via = (2, 10.0, 16.5), [(10.0, 17.4)]
    backs = []
    real = sim.drive
    sim.drive = lambda v, w: (backs.append(v) if v < 0 else None, real(v, w))[1]
    assert run(go, sim) == "arrived" and any("Finding a way round" in t for t in sim.said)
    assert not backs
