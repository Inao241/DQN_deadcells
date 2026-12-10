"""Kinematic model of the hero, fitted to measurements (nav/physics.py, 2026-12-08, PrisonStart 1 BC).

The game moves the hero at 30 Hz: one tick here = 2 game frames. Units are cells; X = cx + xr is
the body centre, Y = cy + yr the feet (y grows downwards; standing on row r means Y = r).

Measured (physics.json and the ledge / door tests):
- walking: 0 (one tick late), 0.23, 0.30, 0.32, then 0.33 cells per tick; released: 0.10, 0.03, then stop (on the
  ground and in the air alike)
- jump: rises by RISE per tick (held >= 6 frames = full jump, apex 1.95 cells at tick 8), then
  falls like a fall from rest (FALL); a second press in the air restarts RISE (double jump)
- body: 0.45 cells to each side of X (stops at xr 0.55 against a wall), 2.25 cells tall
  (radius 16.8 px, height 54 px, 24 px per cell); the floor under the centre column carries him
- walls 1 cell high are walked up; in the air, a wall whose top is at most GRAB cells above the
  head is climbed (seen up to 5 cells with a single jump)
"""
import math

ACCEL = (0.0, 0.23, 0.30, 0.32, 0.33)   # from rest he starts moving one tick late
RELEASE = (0.10, 0.03)
RISE = (-0.36, -0.36, -0.36, -0.35, -0.26, -0.17, -0.08, -0.01)
FALL = (0.06, 0.13, 0.17, 0.23, 0.26, 0.31, 0.34, 0.37, 0.40, 0.42, 0.45, 0.46, 0.49, 0.50, 0.51,
        0.53, 0.55, 0.55, 0.56, 0.57, 0.58)
FALL_MAX = 0.60
HALF_W = 0.45
BODY_H = 2.25
GRAB = 0.8            # how far above the head a wall's ledge can be and still be climbed
GRAB_ONEWAY = 0.3     # the same for a one-way floor (a single jump 0.8 below one failed)
CLIMB_TICKS = 8
MAX_TICKS = 150
EPS = 1e-6


class Terrain:
    """Row lists of the collision layers, for fast lookups (numpy scalar indexing is slow)."""

    def __init__(self, layers, door_cells=()):
        solid = layers["solid"].copy()
        for (cx, cy) in door_cells:          # openable doors: the controller opens them
            solid[cy, cx] = False
        self.hei, self.wid = solid.shape
        self.solid = [bytes(r) for r in solid.astype("u1")]
        self.oneway = [bytes(r) for r in layers["oneway"].astype("u1")]
        self.door = set(door_cells)

    def is_solid(self, cx, cy):
        if cx < 0 or cy < 0 or cx >= self.wid or cy >= self.hei:
            return True
        return self.solid[cy][cx] == 1

    def is_floor(self, cx, cy, ignore_oneway_row=None):
        if cx < 0 or cy < 0 or cx >= self.wid or cy >= self.hei:
            return True
        return self.solid[cy][cx] == 1 or (self.oneway[cy][cx] == 1 and cy != ignore_oneway_row)

    def standable(self, cx, cy):
        """Can the hero stand with his feet on row cy + 1 in column cx?"""
        return (self.is_floor(cx, cy + 1) and not self.is_solid(cx, cy) and not self.is_solid(cx, cy - 1)
                and not self.is_solid(cx, cy - 2))


def simulate(t, cx, cy, schedule, trace=False):
    """Run the hero from standing at rest on cell (cx, cy) (X = cx + 0.5, Y = cy + 1).

    schedule(tick, airborne_ticks) -> (dir, jump, drop): dir -1 / 0 / +1 held, jump = a new jump
    press this tick, drop = down + jump (through a one-way floor). airborne_ticks counts ticks since
    he last left the ground (-1 while on it). The run ends when he is on the ground and at rest
    after the schedule returns None.

    Returns dict(cx, cy, ticks, climbed, doors, hazard, path) or None (left the map / too long)."""
    X, Y = cx + 0.5, float(cy + 1)
    ground, mode, i = True, None, 0          # mode in the air: "rise" / "fall", i = index in it
    jumps = 0
    hold, rel, vx, last_dir = 0, 99, 0.0, 0
    ignore_row = None
    air = -1
    climbed = False
    doors = set()
    path = [(X, Y)] if trace else None
    done_input = False
    extra = 0
    for tick in range(MAX_TICKS):
        cmd = None if done_input else schedule(tick, air)
        if cmd is None:
            done_input = True
            d, jump, drop = 0, False, False
        else:
            d, jump, drop = cmd
        # horizontal speed
        if d:
            if d != last_dir:
                hold = 0
            vx = d * ACCEL[min(hold, 4)]
            hold += 1
            rel = 0
            last_dir = d
        else:
            hold = 0
            if rel < len(RELEASE) and vx != 0:
                vx = math.copysign(RELEASE[rel], vx)
            else:
                vx = 0.0
            rel += 1
        # jumps
        if drop and ground and t.oneway[int(Y)][int(X)] == 1 if 0 <= int(Y) < t.hei and 0 <= int(X) < t.wid else False:
            ground, mode, i, ignore_row = False, "fall", 0, int(Y)
            jumps = 1
        elif jump and (ground or jumps < 2):
            jumps = 1 if ground else 2
            ground, mode, i = False, "rise", 0
        # horizontal move
        if vx:
            nx = X + vx
            edge = nx + HALF_W if vx > 0 else nx - HALF_W
            c = math.floor(edge - EPS) if vx > 0 else math.floor(edge + EPS)
            r_top, r_bot = math.floor(Y - BODY_H + EPS), math.floor(Y - EPS)
            blocked = [r for r in range(r_top, r_bot + 1) if t.is_solid(c, r)]
            if not blocked:
                X = nx
            else:
                top = min(blocked)
                while top > 0 and t.is_solid(c, top - 1):   # out of the map counts as solid
                    top -= 1
                free_above = not (t.is_solid(c, top - 1) or t.is_solid(c, top - 2) or t.is_solid(c, top - 3))
                if ground and blocked == [r_bot] and top == r_bot and free_above:
                    X, Y = nx, float(top)                       # walk up a 1-cell step
                elif not ground and free_above and top >= Y - BODY_H - GRAB:
                    X, Y = c + 0.5, float(top)                  # ledge grab, climbed up
                    ground, mode, jumps, climbed = True, None, 0, True
                    vx, hold = 0.0, 0
                    if trace:
                        path.extend([(X, Y)] * CLIMB_TICKS)
                    extra += CLIMB_TICKS
                else:
                    X = (c - HALF_W - EPS) if vx > 0 else (c + 1 + HALF_W + EPS)
                    vx = 0.0
        ccx = math.floor(X)
        if (ccx, math.floor(Y - EPS)) in t.door or (ccx, math.floor(Y - 1 - EPS)) in t.door:
            doors.add((ccx, math.floor(Y - EPS)))
        # vertical move
        if ground:
            if not t.is_floor(ccx, int(Y)):
                ground, mode, i = False, "fall", 0
                jumps = max(jumps, 1)
        if not ground:
            air = air + 1 if air >= 0 else 0
            if mode == "rise":
                dy = RISE[i]
                i += 1
                if i >= len(RISE):
                    mode, i = "fall", 0
                ny = Y + dy
                head = math.floor(ny - BODY_H + EPS)
                if head < math.floor(Y - BODY_H + EPS) and t.is_solid(ccx, head):
                    ny = head + 1 + BODY_H
                    mode, i = "fall", 0
                Y = ny
                # one-way floor in reach above the head while rising: climbed onto (measured:
                # a double jump from 6 cells below a one-way ends standing on it, a single not)
                j = _oneway_in_reach(t, ccx, Y, ignore_row)
                if j is not None:
                    Y, ground, mode, jumps, climbed = float(j), True, None, 0, True
                    vx, hold = 0.0, 0
                    extra += CLIMB_TICKS
            else:
                dy = FALL[i] if i < len(FALL) else FALL_MAX
                i += 1
                ny = Y + dy
                landed = None
                for r in range(math.ceil(Y - EPS), math.floor(ny + EPS) + 1):
                    if r >= Y - EPS and t.is_floor(ccx, r, ignore_row):
                        landed = r
                        break
                if landed is not None:
                    Y, ground, mode, jumps, ignore_row = float(landed), True, None, 0, None
                else:
                    Y = ny
                if Y > t.hei + 2:
                    return None
        else:
            air = -1
        if trace:
            path.append((X, Y))
        if done_input and ground and vx == 0:
            return dict(cx=math.floor(X), cy=int(Y) - 1, ticks=tick + 1 + extra, climbed=climbed, doors=doors,
                        x=X, path=path)
    return None


def _oneway_in_reach(t, cx, Y, ignore_row):
    """Row of a one-way floor in column cx between GRAB_ONEWAY above the head and the feet, with room to
    stand on it, or None."""
    lo = math.ceil(Y - BODY_H - GRAB_ONEWAY - EPS)
    for j in range(max(lo, 3), math.floor(Y - EPS) + 1):
        if j != ignore_row and 0 <= cx < t.wid and j < t.hei and t.oneway[j][cx] == 1 \
                and not (t.is_solid(cx, j - 1) or t.is_solid(cx, j - 2) or t.is_solid(cx, j - 3)):
            return j
    return None


# ------------------------------------------------------------------ maneuvers
# A maneuver is (kind, dir, k, t): kind "walkoff" / "jump" / "double" / "drop"; dir -1 / +1;
# k = ticks the direction is held after take-off (None = until landing); t = tick of the second
# jump press (double). The controller replays the same timing in frames (see controller.py).
JUMP_HOLD_TICKS = 6       # jump key held 12 frames: a full jump (>= 6 frames is full)


def schedule_for(kind, d, k, t=None):
    if kind == "walkoff":
        def s(tick, air):
            if air < 0:
                return (d, False, False) if tick < 12 else None    # walk until off the edge
            if k is not None and air >= k:
                return None if air > 60 else (0, False, False)
            return (d, False, False)
        return s

    def s(tick, air):
        jump = (tick == 0) or (kind == "double" and tick == t)
        drop = kind == "drop" and tick == 0
        if tick > 0 and air < 0:
            return None                                             # landed
        held = d if (k is None or tick < k) else 0
        if tick > 80:
            return None
        return (held, jump and kind != "drop", drop)
    return s


MANEUVERS = (
    [("walkoff", d, k, None) for d in (-1, 1) for k in (0, 1, 2, 4, 7, None)]
    + [("jump", d, k, None) for d in (-1, 1) for k in (0, 2, 4, 6, 9, 13, None)]
    + [("double", d, k, t) for d in (-1, 1) for t in (4, 7) for k in (0, 3, 6, 10, None)]
    + [("drop", d, k, None) for d in (-1, 1) for k in (0, 2, 5, None)]
)


def run_maneuver(t, cx, cy, m, trace=False):
    kind, d, k, tt = m
    return simulate(t, cx, cy, schedule_for(kind, d, k, tt), trace=trace)
