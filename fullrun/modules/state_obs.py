"""Structured observation for the fight policies: what the mod knows, instead of pixels.

    feat = StateFeaturizer(m)                       # m: the level's map (bridge.get_map), once per level
    obs = feat(hero, mobs_reply, skills, prev_action)   # dict of float32 arrays (fixed shapes below)

hero: the "state" / "act" reply's hero with fullstate on; mobs_reply: the "mobs" command's reply (mobs
and shots around the hero); skills: SkillClock (time since each skill key was pressed, over its
cooldown); prev_action: the joint action of the last step (or -1).

    "hero"   (HERO_DIM,)              life, facing, speed, ground, locked, climbing, sub-cell position,
                                      skills (equipped, ready estimate), weapon 2 equipped
    "mobs"   (N_MOBS, MOB_DIM)        nearest first: present, dx, dy, facing toward us, speed, life,
                                      max life (log), elite, attack charging, frames left, progress,
                                      class one-hot (MOB_CLASSES + other)
    "shots"  (N_SHOTS, SHOT_DIM)      nearest first: present, dx, dy, speed, grenade / bullet / other
    "grid"   (4, GRID_H, GRID_W)      solid, one-way, ladder, spikes around the hero's cell
    "prev"   (N_ACTIONS,)             one-hot of the previous action
Positions are relative to the hero, in cells / SCALE; speeds in cells per frame x 10.
"""
import math

import numpy as np

from nav.grid import classify

N_MOBS, N_SHOTS = 8, 6
SCALE = 16.0                 # cells: relative positions divided by this
MOB_R = 16                   # cells: what the "mobs" command is asked for
GRID_W, GRID_H = 21, 11      # cells around the hero (x: -10..10, y: -7..3)
GRID_UP = 7
MOB_CLASSES = ("Zombie", "Rat", "Shield", "Shielder", "Grenader", "KunaiMaster", "Runner", "BatKamikaze",
               "BatDasher", "Bat", "S_HeroWorm", "Worm", "Archer", "Fly", "Lancer", "Inquisitor", "Undead",
               "Cannibal", "Bomber", "Hammer")
N_CLASS = len(MOB_CLASSES) + 1
HERO_DIM = 16
MOB_DIM = 12 + N_CLASS
SHOT_DIM = 8
N_ACTIONS = 21


def _cls_index(name):
    try:
        return MOB_CLASSES.index(name)
    except ValueError:
        return len(MOB_CLASSES)


class SkillClock:
    """Frames since each skill key was pressed, over that skill's cooldown (frames): 1 = ready.
    The mod gives no cooldown read-out (they sit in an int-keyed Cooldown table); a press during the
    cooldown does nothing in the game, so a press only restarts the clock if the skill was ready."""

    def __init__(self, equipped=(False, False), cooldown_s=(10.0, 10.0)):
        self.equipped = list(equipped)
        self.cd = [max(1.0, 60.0 * s) for s in cooldown_s]
        self.since = [1e9, 1e9]

    def ready(self, i):
        return min(1.0, self.since[i] / self.cd[i]) if self.equipped[i] else 0.0

    def tick(self, frames, pressed=None):
        for i in (0, 1):
            self.since[i] += frames
        if pressed is not None and self.equipped[pressed] and self.ready(pressed) >= 1.0:
            self.since[pressed] = 0.0


class StateFeaturizer:
    def __init__(self, m, spikes=()):
        layers = classify(m["coll"])
        self.solid, self.oneway, self.ladder = layers["solid"], layers["oneway"], layers["ladder"]
        self.spikes = np.zeros_like(self.solid, dtype=bool)
        for cx, cy in spikes:
            if 0 <= cy < self.spikes.shape[0] and 0 <= cx < self.spikes.shape[1]:
                self.spikes[cy, cx] = True
        self.hei, self.wid = self.solid.shape

    def grid(self, cx, cy):
        out = np.zeros((4, GRID_H, GRID_W), np.float32)
        y0, x0 = cy - GRID_UP, cx - GRID_W // 2
        ys = slice(max(0, y0), min(self.hei, y0 + GRID_H))
        xs = slice(max(0, x0), min(self.wid, x0 + GRID_W))
        oy, ox = ys.start - y0, xs.start - x0
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if h > 0 and w > 0:
            for k, layer in enumerate((self.solid, self.oneway, self.ladder, self.spikes)):
                out[k, oy:oy + h, ox:ox + w] = layer[ys, xs]
        if oy > 0:
            out[0, :oy] = 1                     # outside the map: solid
        if oy + h < GRID_H:
            out[0, oy + h:] = 1
        if ox > 0:
            out[0, :, :ox] = 1
        if ox + w < GRID_W:
            out[0, :, ox + w:] = 1
        return out

    def __call__(self, hero, mobs_reply, skills, prev_action=-1, weapon2=True):
        hx, hy = hero["cx"] + hero["xr"], hero["cy"] + hero["yr"]
        ml = max(1, hero["maxLife"])
        g = hero.get("ground", 0)
        h = np.array([hero["life"] / ml, hero["dir"], hero.get("dx", 0) * 10, hero.get("dy", 0) * 10,
                      min(g if g >= 0 else 5, 5) / 5, float(hero.get("locked", False)), float(bool(hero.get("climb"))),
                      hero["xr"], hero["yr"], float(skills.equipped[0]), skills.ready(0), float(skills.equipped[1]),
                      skills.ready(1), float(weapon2), math.log1p(ml) / 8, 1.0], np.float32)
        mobs = sorted(mobs_reply.get("mobs", []), key=lambda m: abs(m["x"] - hx) + abs(m["y"] - hy))[:N_MOBS]
        M = np.zeros((N_MOBS, MOB_DIM), np.float32)
        for k, m in enumerate(mobs):
            dx, dy = m["x"] - hx, m["y"] - hy
            a = m.get("atk")
            f = a.get("f") if a else None
            mx = a.get("max") if a else None
            M[k, :12] = (1.0, dx / SCALE, dy / SCALE, float(m["dir"] == (-1 if dx > 0 else 1)), m.get("dx", 0) * 10,
                         m.get("dy", 0) * 10, m["life"] / max(1, m["maxLife"]), math.log1p(m["maxLife"]) / 8,
                         float(bool(m.get("elite"))), float(a is not None),
                         (min(f, 120) / 120) if f is not None else 0.0,
                         (1 - f / mx) if (f is not None and mx) else 0.0)
            M[k, 12 + _cls_index(m["cls"])] = 1.0
        shots = sorted(mobs_reply.get("shots", []), key=lambda s: abs(s["x"] - hx) + abs(s["y"] - hy))[:N_SHOTS]
        S = np.zeros((N_SHOTS, SHOT_DIM), np.float32)
        for k, s in enumerate(shots):
            c = s["cls"]
            S[k] = (1.0, (s["x"] - hx) / SCALE, (s["y"] - hy) / SCALE, s.get("dx", 0) * 10, s.get("dy", 0) * 10,
                    float(c.endswith("Grenade")), float(c.endswith("Bullet")),
                    float(not (c.endswith("Grenade") or c.endswith("Bullet"))))
        prev = np.zeros(N_ACTIONS, np.float32)
        if prev_action >= 0:
            prev[prev_action] = 1.0
        return dict(hero=h, mobs=M, shots=S, grid=self.grid(hero["cx"], hero["cy"]), prev=prev)
