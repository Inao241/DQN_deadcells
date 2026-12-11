"""RLBridge client for the full-run agent (protocol: top of ../dcmod/RLBridge/RLBridgeMod.cs).

Kept separate from lib/mod_env.py, which imports torch and is tied to the boss-fight env.
"""
import base64
import hashlib
import json
import socket

import numpy as np

# hxd key codes (= Windows VK codes), as bound in the game (see lib/mod_env.py)
LEFT, UP, RIGHT, DOWN = 37, 38, 39, 40
JUMP = 32               # Space
ROLL = 16               # Shift
ATTACK, SECONDARY = 49, 50   # "1", "2": the weapons in slots 0 / 1
SKILL1, SKILL2 = 51, 52      # "3", "4" (also E / Q): the skills in slots 0 / 1 (bindings command)
INTERACT = 82           # "R": opens doors (measured 2026-12-08), picks up, uses exits


class Bridge:
    """One JSON line per request and per reply, over TCP on 127.0.0.1."""

    def __init__(self, port=5555, timeout=60.0):
        try:
            self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        except OSError as e:
            raise RuntimeError(f"RLBridge not reachable on port {port} (is the modded game running?): {e}")
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb")

    def call(self, **msg):
        self.f.write((json.dumps(msg) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise RuntimeError("RLBridge closed the connection (did the game exit?)")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError("RLBridge: " + reply["error"].splitlines()[0])
        return reply

    def step(self, down=(), frames=1):
        return self.call(cmd="step", down=list(down), frames=frames)

    def close(self):
        try:
            self.call(cmd="release")
        finally:
            self.sock.close()


def run_until(b, cond, chunk=10, max_frames=6000, what=""):
    """Step with no keys held until cond(state); returns (state, frames run)."""
    s = b.call(cmd="state")
    n = 0
    while not cond(s):
        if n >= max_frames:
            raise RuntimeError(f"{what}: not reached after {n} frames, state {s}")
        s = b.step(frames=chunk)
        n += chunk
    return s, n


BOSS_CELLS = 1   # difficulty of the full-run agent (the profile's own value comes back on disconnect)


def ensure_game(b, bc=BOSS_CELLS, vsync=False):
    """Be inside a game (training mode if we have to start one: it does not touch the run save),
    with `bc` active boss cells for the levels loaded from now on (None = the profile's).
    vsync=False (the mod turns it back on when the client disconnects): with vsync a level load
    takes 12-44 s instead of 1.5-3 s (measured 2026-12-08; the load runs inside one frame)."""
    b.call(cmd="vsync", on=vsync)
    s = b.call(cmd="state")
    if s["hero"] is None:
        b.step(frames=300)                      # let the main menu come up
        b.call(cmd="train")
        s, _ = run_until(b, lambda s: s["hero"] is not None and s["level"], chunk=30, what="training game")
        b.step(frames=600)                      # the level transition re-inits the hero
        s = b.call(cmd="state")
    if bc is not None:
        d = b.call(cmd="difficulty", bc=bc)
        print(f"difficulty: {d['bc']} boss cell(s) (profile: {d['saved']})")
    return s


def goto(b, level, seed=None, settle=60, max_frames=6000, clock=False):
    """Load `level` with `seed` as run seed and level seed (None = the game's own; the run seed
    alone does not fix the level), wait until the hero can move, put him on the level's entrance
    if the load left him at (0, 0) (training mode does that), then `settle` more frames.
    clock=True: lockstep wall clock, needed for identical replays (see the mod's SysTimeHook).
    Returns (state, frames run)."""
    b.call(cmd="seed", seed=seed, level=seed, clock=clock)
    b.call(cmd="goto", level=level)
    # 1-frame steps: the hero is free in the very frame the level is built, but the transition
    # before it takes a varying number of frames; with bigger steps the mobs would have run
    # 0..chunk-1 extra frames before the replay anchor, and their AI timers would differ.
    s, n = run_until(b, lambda s: s["level"] == level and s["hero"] is not None and not s["hero"]["locked"],
                     chunk=1, max_frames=max_frames, what=f"goto {level}")
    if (s["hero"]["cx"], s["hero"]["cy"]) == (0, 0):
        e = entrance(get_map(b))
        if e is None:
            raise RuntimeError(f"goto {level}: hero at (0, 0) and no entrance marker found")
        s = b.call(cmd="place", cx=e[0], cy=e[1])
    if settle:
        s = b.step(frames=settle)
    if seed is not None:
        # the load takes a varying number of frames: anchor the random generator and the clocks here
        s = b.call(cmd="reseed", seed=seed)
    return s, n + settle


# Marker kinds where a level puts the hero, most specific first (PrisonStart: TubeSpawn; the others
# are guesses until seen in a level).
ENTRANCE_KINDS = ("TubeSpawn", "Entrance", "HeroStart", "Start", "EntranceDoor")


def markers(m):
    """All room markers of a map with absolute cell coordinates (the mod gives them room-relative)."""
    out = []
    for r in m["rooms"]:
        for k in r["markers"]:
            out.append(dict(k, cx=r["x"] + k["cx"], cy=r["y"] + k["cy"], room=r["id"], rtype=r["type"]))
    return out


def entrance(m):
    """(cx, cy) where the hero enters the level, or None."""
    mk = markers(m)
    for kind in ENTRANCE_KINDS:
        for k in mk:
            if k["kind"] == kind:
                return k["cx"], k["cy"]
    return None


def _ints(b64, hei, wid):
    if b64 is None:
        return None
    a = np.frombuffer(base64.b64decode(b64), dtype="<i4")
    return a.reshape(hei, wid) if a.size == hei * wid else a


def get_map(b):
    """The current level's map; "coll" and "room" as (hei, wid) int32 arrays, [cy, cx]."""
    m = b.call(cmd="map")
    m["coll"] = _ints(m["coll"], m["hei"], m["wid"])
    m["room"] = _ints(m["room"], m["hei"], m["wid"])
    return m


def grid_digest(m):
    """Short digest of a map's collision grid, for comparing two level loads."""
    return hashlib.sha1(np.ascontiguousarray(m["coll"]).tobytes()).hexdigest()[:16]
