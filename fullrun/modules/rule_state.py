"""The rule FightMobs (modules/fight_mobs.py) as a policy of the state env: one of its 21 actions
every STEP_FRAMES = 6 frames, from the same raw replies (StateMobEnv.raw_hero / raw_mobs).

    pol = RuleStatePolicy(env)       # after env.reset(); pol.reset() at every new episode
    a = pol(env)                     # -> action in [0, 21); pol.idle: steps with no mob at our height

Same rules and constants as fight_mobs (dodge roll, Shield roll-through, walk in / hold off a
wind-up, attack in reach, skills in SKILL_RANGE), at 6-frame resolution: the attack is tapped every
step in reach (ATTACK_PERIOD 12 there; a 6-frame tap rhythm keeps the combo going), the roll is
held ROLL_HOLD frames as plain moves. It is the demonstrator for behaviour cloning (train_mobs_bc.py).
"""
import math

from modules.fight_mobs import (ATTACKS, DEFAULT_REACH, DODGE_AT, FRONT_BLOCKERS, GRENADE_R, REACH, ROLL_CD,
                                ROLL_HOLD, SAME_LEVEL, SKILL_PERIOD, SKILL_RANGE, _id, _left, _winding)
from modules.mob_env import N_ACT
from modules.state_env import STEP_FRAMES
from nav.controller import Hero

RADIUS = 10
L, R, STAY = 0, 1, 2                       # moves
ATK, W2, ROLL, JUMP, NONE, SK1, SK2 = range(7)


def act(move, action):
    return move * N_ACT + action


class RuleStatePolicy:
    def __init__(self, env):
        self.reset(env)

    def reset(self, env):
        self.frames, self.last_roll, self.roll_d, self.idle = 0, -ROLL_CD, 1, 0
        self.last_atk = {}
        clock = env.clock
        self.skills = [k for k in (0, 1) if clock.equipped[k]]
        self.last_skill = {k: -SKILL_PERIOD for k in self.skills}

    def __call__(self, env):
        """The rule's action. Its timers (last roll / skill) assume the action is taken: when another
        policy acts (DAgger: the rule only labels), call executed(a) after the step."""
        self._snap = (self.frames, self.last_roll, self.roll_d, dict(self.last_skill))
        a = self._decide(env)
        self._chosen = a
        self.frames += STEP_FRAMES
        return a

    def executed(self, a):
        """Sync the timers with the action actually taken (a may differ from the rule's)."""
        if a == self._chosen:
            return
        f, self.last_roll, self.roll_d, self.last_skill = self._snap
        move, action = divmod(int(a), N_ACT)
        if action == ROLL:
            self.last_roll = f
            self.roll_d = -1 if move == L else 1 if move == R else self.roll_d
        elif action in (SK1, SK2) and (action - SK1) in self.last_skill:
            self.last_skill[action - SK1] = f

    def _decide(self, env):
        h = Hero(env.raw_hero)
        hx, hy = h.x, h.y
        mobs = [m for m in env.raw_mobs.get("mobs", []) if math.hypot(m["x"] - hx, m["y"] - hy) <= RADIUS]
        shots = env.raw_mobs.get("shots", [])
        f = self.frames
        for m in mobs:
            if m.get("atk"):
                self.last_atk[_id(m)] = (m["atk"]["id"], f)
        if f - self.last_roll < ROLL_HOLD:
            return act(L if self.roll_d < 0 else R, NONE)            # let the roll run
        can_roll = f - self.last_roll >= ROLL_CD and h.ground
        danger = None
        for m in mobs:
            at = m.get("atk")
            reach = at and ATTACKS.get((m["cls"], at["id"]), DEFAULT_REACH)
            lft = _left(m)
            # one step is 6 frames: roll when the release is within DODGE_AT + a step's worth
            if reach and lft is not None and abs(m["y"] - hy) <= SAME_LEVEL and abs(m["x"] - hx) <= reach \
                    and lft <= DODGE_AT + STEP_FRAMES // 2:
                danger = ("toward", m["x"])
                break
        if danger is None:
            for g in shots:
                if g["cls"].endswith("Grenade") and abs(g["x"] - hx) <= GRENADE_R and abs(g["y"] - hy) <= 3:
                    danger = ("away", g["x"])
                    break
        near = sorted((m for m in mobs if abs(m["y"] - hy) <= SAME_LEVEL), key=lambda m: abs(m["x"] - hx))
        if danger is not None and can_roll:
            how, x = danger
            d = 1 if x >= hx else -1
            if how == "away":
                d = -d
            self.last_roll, self.roll_d = f, d
            return act(R if d > 0 else L, ROLL)
        if not near:
            self.idle += 1
            return act(STAY, NONE)
        self.idle = 0
        m = near[0]
        d = 1 if m["x"] >= hx else -1
        toward, back = (R, L) if d > 0 else (L, R)
        dist = abs(m["x"] - hx)
        facing = h.h.get("dir") == d
        if m["cls"] in FRONT_BLOCKERS and m["dir"] == -d and dist <= 3.0:
            if can_roll and not m.get("atk"):
                self.last_roll, self.roll_d = f, d
                return act(toward, ROLL)
            return act(back, NONE)
        if dist <= SKILL_RANGE and facing:
            k = next((k for k in self.skills if f - self.last_skill[k] >= SKILL_PERIOD), None)
            if k is not None:
                self.last_skill[k] = f
                return act(STAY if dist <= REACH else toward, SK1 if k == 0 else SK2)
        if dist > REACH and _winding(m, f, self.last_atk, dist):
            leap = m["cls"] == "Zombie"
            return act(back if dist < 3.5 and not leap else STAY, NONE)
        if dist > REACH:
            return act(toward, NONE)
        return act(STAY if facing else toward, ATK)
