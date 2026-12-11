"""The mob env with the structured observation (modules/state_obs.py) instead of pixels.

    env = StateMobEnv(b, seed=0)
    obs = env.reset()          # {"hero", "mobs", "shots", "grid", "prev"}: float32 arrays
    obs, r, terminated, truncated, info = env.step(a)      # a in [0, 21)

Same encounters, episode ends and reward as modules/mob_env.MobEnv. Differences:
  - a step is STEP_FRAMES = 6 game frames (finer control than the pixel env's 12, which matched the
    old screen-grab env), with no frame captured: only the step's last frame is rendered, so the game
    runs much faster;
  - key timeline (KEYS): the arrow of the move is held the whole step; attack and skills are tapped
    (TAP frames down, then up: consecutive attack steps are a tap every 6 frames, a held key swings
    once); weapon 2 (a shield) and jump are held the whole step (held over steps: a block / a full
    jump; a single step: a parry / a short hop); roll = Shift for TAP frames with the arrow;
  - time limits in steps are doubled (same game time);
  - unreachable_steps (optional): the episode is truncated ("unreachable") when mobs are within
    RADIUS but none at our height for that many steps, as the FightMobs modules give up there.
"""
import math

import numpy as np

from modules.fight_mobs import SAME_LEVEL
from modules.mob_env import APART_STEPS, MAX_STEPS, N_ACT, RADIUS, MobEnv
from modules.state_obs import MOB_R, SkillClock, StateFeaturizer

STEP_FRAMES = 6
TAP = 3
LEFT, RIGHT = 37, 39
ATTACK, WEAPON2, SKILL1, SKILL2 = 49, 50, 51, 52
ROLL, JUMP = 16, 32
DEFAULT_SKILL_CD_S = 10.0


def keys(move, action):
    """[(keys held, frames)] of one step."""
    arrows = [LEFT] if move == 0 else [RIGHT] if move == 1 else []
    if action in (0, 5, 6):                                    # attack / skill 1 / skill 2: a tap
        k = {0: ATTACK, 5: SKILL1, 6: SKILL2}[action]
        return [dict(down=arrows + [k], frames=TAP), dict(down=arrows, frames=STEP_FRAMES - TAP)]
    if action == 1:                                            # weapon 2 (shield): held
        return [dict(down=arrows + [WEAPON2], frames=STEP_FRAMES)]
    if action == 2:                                            # roll
        return [dict(down=arrows + [ROLL], frames=TAP), dict(down=arrows, frames=STEP_FRAMES - TAP)]
    if action == 3:                                            # jump: held
        return [dict(down=arrows + [JUMP], frames=STEP_FRAMES)]
    return [dict(down=arrows, frames=STEP_FRAMES)]


class StateMobEnv(MobEnv):
    needs_crop = False

    def __init__(self, b, seed=0, unreachable_steps=None, **kw):
        kw.setdefault("max_steps", MAX_STEPS * 12 // STEP_FRAMES)
        self.unreachable_steps = unreachable_steps
        self.away = 0
        super().__init__(b, seed=seed, **kw)
        self.apart_steps = APART_STEPS * 12 // STEP_FRAMES
        self.feat = None
        self.prev = -1
        self.clock = None
        self.weapon2 = True

    def _on_new_level(self, m, ents):
        self.feat = StateFeaturizer(m, spikes=[(e["cx"], e["cy"]) for e in ents if e["cls"] == "Spikes"])

    def _gear_info(self):
        inv = self.b.call(cmd="inventory")
        cds = {g.get("kind"): g.get("cooldown") for g in inv.get("gear", [])}
        sk = inv.get("skills") or [None, None]
        self.clock = SkillClock([bool(sk[0]), bool(sk[1])],
                                [cds.get(k) or DEFAULT_SKILL_CD_S for k in sk])
        self.weapon2 = bool((inv.get("weapons") or [None, None])[1])

    def _obs(self, hero):
        self.raw_hero, self.raw_mobs = hero, self.b.call(cmd="mobs", r=MOB_R)     # kept for rule_state
        return self.feat(hero, self.raw_mobs, self.clock, self.prev, self.weapon2)

    def _first_obs(self):
        self._gear_info()
        self.prev = -1
        self.away = 0
        r = self.b.call(cmd="act", segments=[dict(down=[], frames=1)], capture=0)
        return r, lambda: self._obs(r["hero"])

    def _act(self, a):
        move, action = divmod(int(a), N_ACT)
        r = self.b.call(cmd="act", segments=keys(move, action), capture=0)
        self.clock.tick(STEP_FRAMES, pressed={5: 0, 6: 1}.get(action))
        self.prev = int(a)
        return r, lambda: self._obs(r["hero"])

    def _unreachable(self):
        """Mobs within RADIUS, none at our height (the FightMobs modules' unreachable test)."""
        h = self.raw_hero
        hx, hy = h["cx"] + h["xr"], h["cy"] + h["yr"]
        near = [m for m in self.raw_mobs.get("mobs", []) if math.hypot(m["x"] - hx, m["y"] - hy) <= RADIUS]
        return bool(near) and not any(abs(m["y"] - hy) <= SAME_LEVEL for m in near)

    def step(self, a):
        obs, r, term, trunc, info = super().step(a)
        if self.unreachable_steps and not (term or trunc):
            self.away = self.away + 1 if self._unreachable() else 0
            if self.away >= self.unreachable_steps:
                self.b.call(cmd="release")
                trunc, enc = True, self.enc
                info = dict(self.ep_info, outcome="unreachable", steps=self.steps, kills=enc.kills,
                            dealt=round(enc.dealt, 3), hp_lost=round((enc.life0 - enc.life) / enc.max_life, 3))
        return obs, r, term, trunc, info


def stack(obs_list):
    """Batch a list of observations: dict of arrays with a leading batch axis."""
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}

