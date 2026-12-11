"""Mob-fighting environment for a pixel policy (BTR): the FightMobs module learned instead of ruled.

    env = MobEnv(b, seed=0)
    obs = env.reset()                       # {"frames": uint8 (4, 128, 128), "hp": float32 (2,)}
    obs, r, terminated, truncated, info = env.step(a)      # a: joint action in [0, 21)

Observation and step timing are the boss env's (lib/mod_env.ModSession, baselines/game_env.py), so a
boss net's weights carry over (train_mobs.py --init): 4 consecutive gray 128x128 frames of the same
crop, 12 game frames per step with the same key timeline; hp = [what is left of the encounter's mob
life, hero life / max life].

Actions: 3 moves (left / right / none) x 7: the boss env's 5 (attack = weapon slot 0, weapon slot 1
(a shield: parry / block), roll, jump, nothing) + skill slot 0 + skill slot 1. joint = move * 7 + action.

An episode is one encounter, set up the way the run meets mobs: a real level (PrisonStart, Promenade,
Ramparts) of a random seed, random early-game gear (what the LLM may have picked: planner/loot.py)
with as many scrolls as a run has there (SCROLLS_BY_LEVEL),
the hero put on the same floor as a live mob, ENGAGE cells from it, fully healed. It ends when no mob
that came within RADIUS was killed and none is near (cleared),
when the hero dies (the mod turns a lethal hit into 1 HP and counts a death), when no mob was within
RADIUS for APART_STEPS steps (apart, truncated) or after MAX_STEPS (truncated). A level serves EPISODES_PER_LEVEL encounters, then
another level / seed / gear is loaded.

Reward per step: damage dealt (each mob's life lost / its max life: a kill adds up to 1) minus
HP_WEIGHT x the hero's life lost / max life, minus STEP_COST; DEATH_COST more on a death, CLEAR_BONUS
when the encounter is cleared. A mob that vanishes close by counts as killed (dead mobs leave the
"mobs" list).
"""
import base64

import numpy as np

from bridge import get_map, goto, grid_digest
from lib import mod_env as M
from modules.fight_boss import calibrate
from nav.graph import door_cells
from nav.grid import classify
from nav.sim import Terrain

SKILL1, SKILL2 = 51, 52
N_MOVES, N_ACT = 3, 7
N_JOINT = N_MOVES * N_ACT
ACTION_NAMES = ("attack", "weapon2", "roll", "jump", "none", "skill1", "skill2")

LEVELS = (("PrisonStart", 0.3), ("PrisonCourtyard", 0.4), ("PrisonRoof", 0.3))
MELEE = ("StartSword", "BroadSword", "DualDaggers", "PerfectHalberd", "StunMace", "Bleeder")
SHIELDS = ("StartShield", "HoldShield", "BumpShield", None)
SKILLS = ("IceBomb", "FastGrenade", "StandardTurret", "CeilTurret", "ClusterBomb", "RootBomb", "DamageAura",
          "Hook", "PolloPower")
RADIUS = 10                  # cells (each axis): the encounter (fight_mobs' default radius)
TRACK_R = RADIUS + 6         # mobs tracked for the reward
ENGAGE = (4, 9)              # cells between the hero and the mob at the start
MAX_STEPS = 300              # 60 s of game time
APART_STEPS = 25             # no mob within RADIUS for this many steps (5 s): the fight is over
                             # without a clear (a mob that walks off / keeps away: Grenaders)
EPISODES_PER_LEVEL = 8
HP_WEIGHT = 2.0
DEATH_COST = 2.0
CLEAR_BONUS = 1.0
STEP_COST = 0.002


def segments(move, action):
    """Key timeline of one step (12 frames), the boss env's for actions 0-4; a skill key like the
    attack key (pressed 6 frames)."""
    if action < 5:
        return M.ModSession.segments(move, action)
    arrows = [M.LEFT] if move == 0 else [M.RIGHT] if move == 1 else []
    key = SKILL1 if action == 5 else SKILL2
    rest = M.STEP_FRAMES - M.MOVE_FRAMES - M.ACTION_FRAMES
    return [dict(down=arrows, frames=M.MOVE_FRAMES), dict(down=[key], frames=M.ACTION_FRAMES),
            dict(down=[], frames=rest)]


def boss_to_mob_action(j):
    """Joint boss action (move * 5 + action) -> the same action here."""
    m, a = divmod(int(j), 5)
    return m * N_ACT + a


def frames_u8(reply):
    n = reply["nobs"]
    return np.frombuffer(base64.b64decode(reply["obs"]), dtype=np.uint8).reshape(n, 128, 128).copy()


# extra scrolls (beyond the base 1 / 1 / 1) a run has when it reaches the level (min, max), and how
# they are spread over brutality / tactics / survival (the LLM mostly takes survival: planner/loot.py).
# Max life comes from survival alone (+ an amulet): 1 / 2 / 3 = 100 / 170 / 239 (2026-12-10).
SCROLLS_BY_LEVEL = {"PrisonStart": (0, 1), "PrisonCourtyard": (1, 3), "PrisonRoof": (2, 5)}
SCROLL_SPLIT = (0.3, 0.2, 0.5)


def random_gear(rng, level="PrisonCourtyard"):
    items = [str(rng.choice(MELEE))]
    sh = SHIELDS[rng.integers(len(SHIELDS))]
    if sh:
        items.append(sh)
    for s in rng.choice(SKILLS, size=int(rng.integers(0, 3)), replace=False):
        items.append(str(s))
    lo, hi = SCROLLS_BY_LEVEL.get(level, (0, 4))
    extra = rng.multinomial(int(rng.integers(lo, hi + 1)), SCROLL_SPLIT)
    return dict(items=items, brutality=1 + int(extra[0]), tactics=1 + int(extra[1]), survival=1 + int(extra[2]),
                maxlife=True)


_floors_cache = {}


def floors(m, ents):
    """{standable cell: floor id}, {floor id: [cells]}: the cells joined by walking (a neighbour on
    the same row, or a 1-cell step up / down). Cached per collision grid: computed once per level
    load, not per encounter (no maneuvers simulated: a floor is all a placement needs)."""
    key = grid_digest(m)
    if key not in _floors_cache:
        t = Terrain(classify(m["coll"]), door_cells(m, ents))
        nodes = {(cx, cy) for cy in range(2, t.hei - 1) for cx in range(t.wid) if t.standable(cx, cy)}
        fid, groups = {}, {}
        for n in nodes:
            if n in fid:
                continue
            k = len(groups)
            stack, groups[k] = [n], []
            fid[n] = k
            while stack:
                cx, cy = stack.pop()
                groups[k].append((cx, cy))
                for d in (-1, 1):
                    for nb in ((cx + d, cy), (cx + d, cy - 1), (cx + d, cy + 1)):
                        if nb in nodes and nb not in fid:
                            fid[nb] = k
                            stack.append(nb)
        _floors_cache[key] = (fid, groups)
    return _floors_cache[key]


class Encounter:
    """Bookkeeping of one fight: tracked mobs, reward terms, stats. Shared by the env and the module."""

    def __init__(self, b, radius=RADIUS):
        self.b, self.radius = b, radius
        s = b.call(cmd="state")
        self.deaths0 = s["deaths"]
        self.max_life = max(1, s["hero"]["maxLife"])
        self.life = s["hero"]["life"]
        self.life0 = self.life
        self.mobs = self._read()
        self.n0 = max(1, sum(1 for m in self.mobs.values() if m["near"]))
        self.kills = 0
        self.dealt = 0.0
        self.apart = 0                           # steps in a row with no mob within radius
        self.engaged = {u for u, m in self.mobs.items() if m["near"]}   # mobs that came within radius
        self.killed = set()

    def _read(self):
        r = self.b.call(cmd="mobs", r=TRACK_R)
        hx, hy = r["hx"], r["hy"]
        return {m["uid"]: dict(life=m["life"], max=max(1, m["maxLife"]), cls=m["cls"],
                               near=abs(m["x"] - hx) <= self.radius and abs(m["y"] - hy) <= self.radius)
                for m in r["mobs"]}

    def hp_obs(self):
        left = sum(m["life"] / m["max"] for m in self.mobs.values() if m["near"])
        return np.array([min(1.0, left / self.n0), self.life / self.max_life], dtype=np.float32)

    def update(self, reply):
        """After an act: (dealt, hp_lost fraction, died, cleared)."""
        now = self._read()
        dealt = 0.0
        for uid, m in self.mobs.items():
            if uid in now:
                dealt += max(0, m["life"] - now[uid]["life"]) / m["max"]
            elif m["near"]:                      # gone from close by: killed
                dealt += m["life"] / m["max"]
                self.kills += 1
                self.killed.add(uid)
        self.mobs = now
        life = reply["hero"]["life"] if reply.get("hero") else 1
        died = reply["deaths"] != self.deaths0 or life <= 1
        lost = max(0, self.life - (0 if died else life)) / self.max_life
        self.life = 1 if died else life
        self.dealt += dealt
        self.engaged |= {u for u, m in now.items() if m["near"]}
        self.apart = 0 if any(m["near"] for m in now.values()) else self.apart + 1
        # cleared: every mob that came within radius was killed and none is near (one that only
        # walked off is not a clear: with "nobody within TRACK_R" a random policy "cleared" 9 of 20
        # encounters with 7 kills, and running away earned the bonus)
        cleared = not died and bool(self.engaged) and self.engaged <= self.killed and self.apart > 0
        return dealt, lost, died, cleared


class MobEnv:
    def __init__(self, b, seed=0, levels=LEVELS, max_steps=MAX_STEPS, episodes_per_level=EPISODES_PER_LEVEL,
                 verbose=True):
        self.b = b
        self.rng = np.random.default_rng(seed)
        self.levels = levels
        self.max_steps, self.episodes_per_level = max_steps, episodes_per_level
        self.apart_steps = APART_STEPS
        self.verbose = verbose
        self.level = None
        self.left_here = 0
        self.tried = set()
        self.fid = self.groups = None
        self.calibrated = False          # the crop is the same in every level: calibrated once
        self.enc = None
        self.steps = 0
        self.ep_info = {}

    # ------------------------------------------------------------------ level / placement
    def _new_level(self):
        names, w = zip(*self.levels)
        self.level = str(self.rng.choice(names, p=np.array(w) / sum(w)))
        self.level_seed = int(self.rng.integers(1, 1_000_000))
        goto(self.b, self.level, self.level_seed)
        self.gear = random_gear(self.rng, self.level)
        r = self.b.call(cmd="loadout", **self.gear)
        if r["failed"]:
            print("loadout:", r["failed"])
        m, ents = get_map(self.b), self.b.call(cmd="entities")["entities"]
        self.fid, self.groups = floors(m, ents)
        self._on_new_level(m, ents)
        self.left_here = self.episodes_per_level
        self.tried = set()
        if not self.calibrated and self.needs_crop:
            calibrate(self.b)
            self.calibrated = True

    # hooks for other observations (modules/state_env.py): pixels here
    needs_crop = True

    def _on_new_level(self, m, ents):
        pass

    def _first_obs(self):
        r = self.b.call(cmd="act", segments=[dict(down=[], frames=M.OBS_FRAMES)], capture=M.OBS_FRAMES)
        return r, lambda: dict(frames=frames_u8(r), hp=self.enc.hp_obs())

    def _act(self, a):
        move, action = divmod(int(a), N_ACT)
        r = self.b.call(cmd="act", segments=segments(move, action), capture=M.OBS_FRAMES)
        return r, lambda: dict(frames=frames_u8(r), hp=self.enc.hp_obs())

    def _spot(self):
        """(cx, cy) on the floor of an untried live mob, ENGAGE cells away, or None."""
        mobs = self.b.call(cmd="mobs", r=10000)["mobs"]
        self.rng.shuffle(mobs)
        for m in mobs:
            if m["uid"] in self.tried:
                continue
            self.tried.add(m["uid"])
            mx, my = int(m["x"]), int(m["y"] - 0.01)
            f = next((self.fid[c] for c in ((mx, my), (mx - 1, my), (mx + 1, my), (mx, my + 1)) if c in self.fid), None)
            if f is None:                        # flying, or not on a floor
                continue
            cand = [c for c in self.groups[f] if ENGAGE[0] <= abs(c[0] - mx) <= ENGAGE[1] and abs(c[1] - my) <= 2]
            if cand:
                return cand[int(self.rng.integers(len(cand)))], m
        return None

    # ------------------------------------------------------------------ gym-like API
    def reset(self):
        b = self.b
        b.call(cmd="release")
        for _ in range(20):
            if self.level is None or self.left_here <= 0:
                self._new_level()
            found = self._spot()
            if found is not None:
                break
            self.left_here = 0
        else:
            raise RuntimeError("mob env: no mob to fight in 20 levels")
        (cx, cy), mob = found
        self.left_here -= 1
        b.call(cmd="place", cx=cx, cy=cy)
        h = b.call(cmd="state")["hero"]
        b.call(cmd="heal", v=h["maxLife"])
        b.step(frames=8)
        r, make_obs = self._first_obs()
        self.enc = Encounter(b)
        self.steps = 0
        self.ep_info = dict(level=self.level, level_seed=self.level_seed, gear=self.gear["items"],
                            scrolls=(self.gear["brutality"], self.gear["tactics"], self.gear["survival"]),
                            target=mob["cls"], n_mobs=self.enc.n0)
        return make_obs()

    def step(self, a):
        r, make_obs = self._act(a)
        self.steps += 1
        dealt, lost, died, cleared = self.enc.update(r)
        rew = dealt - HP_WEIGHT * lost - STEP_COST - (DEATH_COST if died else 0.0) + (CLEAR_BONUS if cleared else 0.0)
        term = died or cleared
        apart = not term and self.enc.apart >= self.apart_steps
        trunc = not term and (apart or self.steps >= self.max_steps)
        info = {}
        if term or trunc:
            self.b.call(cmd="release")
            info = dict(self.ep_info, outcome="dead" if died else "cleared" if cleared else "apart" if apart else "timeout",
                        steps=self.steps, kills=self.enc.kills, dealt=round(self.enc.dealt, 3),
                        hp_lost=round((self.enc.life0 - self.enc.life) / self.enc.max_life, 3))
        return make_obs(), float(rew), term, trunc, info
