"""Path -> keys, closed loop. Runs one segment of a planned path (a run of walk edges, one maneuver,
one ladder or one roll), then the caller replans from wherever the hero really is.

Timing: the game moves the hero at 30 Hz; a maneuver's tick t of sim.py is frames 2t, 2t+1 here.
"""
from bridge import DOWN, JUMP, LEFT, RIGHT, ROLL, UP
from nav.sim import JUMP_HOLD_TICKS

DIRKEY = {-1: LEFT, 1: RIGHT}
JUMP_FRAMES = 2 * JUMP_HOLD_TICKS     # 12: a full jump
STOP_SLIDE = 0.13                     # cells slid after the key is released


class Hero:
    """Hero state with feet / centre in cells."""

    def __init__(self, h):
        if "ground" not in h:
            raise RuntimeError("hero state without dx / dy / ground: the mod's fullstate is off")
        self.h = h
        self.cx, self.cy = h["cx"], h["cy"]
        self.x = h["cx"] + h["xr"]
        self.y = h["cy"] + h["yr"]
        # (Hero.climbPhase is no "climbing" flag: it reads true standing still too)
        self.ground = h["ground"] < 0.05 and abs(h["dy"]) < 1e-6
        self.dx = h["dx"]
        self.life = h["life"]
        self.locked = h.get("locked", False)    # e.g. the landing stun after a long fall


STOP_EVERY = 6
WAIT_DOOR_FRAMES = 30                        # frames between two stop() checks


class Interrupted(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class Controller:
    def __init__(self, b, doors=(), log=None, stop=None, waits=()):
        """doors: [(entity index, cx, cy)] of the openable doors of the level.
        stop(hero) -> reason or None: checked every STOP_EVERY frames; a reason raises Interrupted."""
        self.b = b
        self.stop = stop
        self._next_check = 0
        b.call(cmd="fullstate", on=True)          # dx, dy, ground: without them he always "stands"
        self.doors = list(doors)
        self.waits = list(waits)        # proximity doors [(i, cx, cy)]: wait for them to open
        self.frames = 0
        self.log = log if log is not None else []

    def open_door(self, h, d):
        """Open the door next to the hero in direction d (the interact key would take whatever
        interactive is nearest: next to a door that was an item altar). True if one was opened."""
        for (i, cx, cy) in self.waits:
            if 0 <= (cx - h.cx) * d <= 2 and h.cy - 1 <= cy <= h.cy + 4:
                self.log.append(dict(f=self.frames, ev="wait_door", i=i))
                self.step(frames=WAIT_DOOR_FRAMES)       # a proximity door: it opens by itself
                return True
        for (i, cx, cy) in self.doors:
            if 0 <= (cx - h.cx) * d <= 2 and h.cy - 1 <= cy <= h.cy + 4:
                r = self.b.call(cmd="interact", i=i)
                self.log.append(dict(f=self.frames, ev="door", i=i, done=r["done"]))
                if r["done"]:
                    return True
        return False

    # ------------------------------------------------------------------ primitives
    def step(self, keys=(), frames=1):
        s = self.b.step(down=list(keys), frames=frames)
        self.frames += frames
        h = Hero(s["hero"])
        if self.stop is not None and self.frames >= self._next_check:
            self._next_check = self.frames + STOP_EVERY
            reason = self.stop(h)
            if reason:
                raise Interrupted(reason)
        return h

    def hero(self):
        return Hero(self.b.call(cmd="state")["hero"])

    def settle(self, max_frames=240):
        """No keys until the hero stands still on the ground and can move."""
        h = self.hero()
        n = hang = 0
        while not (h.ground and abs(h.dx) < 1e-3 and not h.locked):
            if n >= max_frames:
                break
            # in the air but not moving: hanging on a ladder; climb down to its foot
            hang = hang + 2 if not h.ground and abs(h.h.get("dy", 0)) < 1e-6 else 0
            h = self.step([DOWN] if hang >= 10 else [], frames=2)
            n += 2
        return h

    # ------------------------------------------------------------------ segments
    def walk_to(self, tx, max_frames=900, stop=True):
        """Walk until the centre is within reach of tx (a float x); opens doors on the way (a door
        is whatever stops him on the ground while the key is held)."""
        h = self.hero()
        n, still, opened = 0, 0, 0
        tol = 0.2 if stop else 0.5
        while abs(h.x - tx) > tol:
            if n >= max_frames:
                return h, "timeout"
            d = 1 if tx > h.x else -1
            if stop and abs(h.x - tx) <= STOP_SLIDE + 0.17:
                h = self.step(frames=1)        # release: the slide covers the rest
                n += 1
                if abs(h.dx) < 1e-3:
                    break
                continue
            x0 = h.x
            h = self.step([DIRKEY[d]], frames=2)
            n += 2
            still = still + 2 if abs(h.x - x0) < 1e-3 and h.ground and not h.locked else 0
            if still >= 10:
                if opened >= 4 or not self.open_door(h, d):
                    return h, "blocked"
                self.step(frames=14)                # the door swings open
                n += 14
                opened += 1
                still = 0
        if stop:
            h = self.settle(60)
        return h, "ok"

    def maneuver(self, mv, max_frames=400):
        """Replay a sim.py maneuver from standing at rest; returns the hero once he is on the
        ground again."""
        kind, d, k, t = mv
        dk = DIRKEY[d]
        n = 0
        air = -1            # frames since he left the ground
        h = self.hero()
        while True:
            keys = []
            if kind == "walkoff":
                if air < 0 or k is None or air < 2 * k:
                    keys.append(dk)
            else:
                if k is None or n < 2 * k + 2:     # + 2: from rest he starts moving a tick late
                    keys.append(dk)
                if kind in ("jump", "double"):
                    first = JUMP_FRAMES if kind == "jump" else min(JUMP_FRAMES, 2 * t - 1)
                    if n < first or (kind == "double" and 2 * t <= n < 2 * t + JUMP_FRAMES):
                        keys.append(JUMP)
                if kind == "drop" and n < 3:
                    keys += [DOWN, JUMP]
            h = self.step(keys, frames=1)
            n += 1
            if not h.ground:
                air = air + 1 if air >= 0 else 0
            elif air >= 0:
                break                                   # landed (or climbed up)
            elif n > (60 if kind == "walkoff" else 30):
                break                                   # never left the ground
            if n >= max_frames:
                return h, "timeout"
        return self.settle(120), "ok"

    def ladder(self, d, cx, target_cy, max_frames=600):
        """Climb (d = -1 up, +1 down) the ladder in column cx until standing on row target_cy."""
        h, st = self.walk_to(cx + 0.5, stop=True)
        key = UP if d < 0 else DOWN
        n = 0
        while h.cy != target_cy or not (h.ground or d > 0):
            if n >= max_frames:
                return h, "timeout"
            h = self.step([key], frames=2)
            n += 2
            if d > 0 and h.cy > target_cy:
                break                          # past the foot (another ladder below): stop
        return self.settle(120), "ok"          # key released: no sliding on down the next ladder

    def roll(self, d, cx, max_frames=240):
        """Roll in direction d (through a RollZone gap) until the centre is in column cx; a roll
        lasts about 22 frames, so press again while he is not through yet."""
        dk = DIRKEY[d]
        h = self.hero()
        n = 0
        while (h.x - (cx + 0.5)) * d < -0.3:
            if n >= max_frames:
                return h, "timeout"
            h = self.step([dk, ROLL] if n % 24 < 4 else [dk], frames=2)
            n += 2
        return self.settle(120), "ok"

    def vine(self, i, cx, ty):
        """Grow the VineLadder entity i (interact; once grown it says no, which is fine) and climb
        it to row ty like a ladder."""
        h, st = self.walk_to(cx + 0.5, stop=True)
        r = self.b.call(cmd="interact", i=i)
        self.log.append(dict(f=self.frames, ev="vine", i=i, done=r["done"]))
        if r["done"]:
            self.step(frames=20)                       # it grows
        return self.ladder(-1 if ty < h.cy else 1, cx, ty)

    def _elevator(self, i):
        return next(e for e in self.b.call(cmd="entities")["entities"] if e["i"] == i)

    def elevator(self, i, ty, land_x, max_wait=900):
        """Ride elevator entity i to row ty and step off at column land_x. Standing beside the
        shaft, he is on the pressure plate that calls it; wait until it is here and stopped, walk
        onto the platform, activate it (interact), wait for the stop, walk off."""
        e = self._elevator(i)
        el = e["elev"]
        h = self.hero()
        n = 0
        while e["cy"] != h.cy or el["moving"]:
            if n >= max_wait:
                return h, "timeout"
            h = self.step(frames=10)
            n += 10
            e = self._elevator(i)
            el = e["elev"]
        h, st = self.walk_to((el["xLeft"] + el["xRight"] + 1) / 2, stop=True)
        r = self.b.call(cmd="interact", i=i)
        self.log.append(dict(f=self.frames, ev="elevator", i=i, done=r["done"]))
        if not r["done"]:
            return h, "blocked"
        n = 0
        while True:
            h = self.step(frames=10)
            n += 10
            e = self._elevator(i)
            if n >= 60 and not e["elev"]["moving"]:
                break
            if n >= max_wait:
                return h, "timeout"
        if h.cy != ty:
            return h, "missed"
        h, st = self.walk_to(land_x + 0.5, stop=True)
        return h, st

    def run_segment(self, path):
        """Execute the first segment of a planned path [(node, action), ...]. Returns
        (hero, status, number of path steps the segment covered)."""
        node, act = path[0]
        if act[0] == "walk":
            j = 0
            while j + 1 < len(path) and path[j + 1][1][0] == "walk" and path[j + 1][1][1] == act[1]:
                j += 1
            nxt = path[j + 1][1] if j + 1 < len(path) else None
            # stop exactly on the last node if a maneuver / ladder follows, or at the goal
            tx = path[j][0][0] + 0.5
            h, st = self.walk_to(tx, stop=True)
            return h, st, j + 1
        if act[0] == "ladder":
            h, st = self.ladder(act[1], act[2], node[1])
            return h, st, 1
        if act[0] == "roll":
            h, st = self.roll(act[1], act[2])
            return h, st, 1
        if act[0] == "vine":
            h, st = self.vine(act[1], act[2], act[3])
            return h, st, 1
        if act[0] == "elevator":
            h, st = self.elevator(act[1], act[2], act[3])
            return h, st, 1
        h, st = self.maneuver(act)
        return h, st, 1

    def align(self, cx):
        """Stand still at the centre of column cx (before a maneuver)."""
        return self.walk_to(cx + 0.5, stop=True)
