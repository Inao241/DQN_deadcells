"""Option-level environment for the high-level policy, in the shape verl-agent expects.

One environment step = one L1 option (Navigate, later FightMobs / Interact / FightBoss), run to its
end on the game (lockstep: however long the policy thinks, the game waits). The policy sees text and
answers with text; verl-agent trains it with GiGPO on the lab server, this runs next to the game.

    env = DeadCellsEnv(Bridge(timeout=120))
    obs, info = env.reset(level="PrisonStart", seed=7)
    obs, reward, done, info = env.step('<think>...</think><action>navigate(exit="T_Courtyard")</action>')

obs = {"text": prompt for the policy, "anchor": anchor state}. GiGPO groups steps of different
rollouts that start from the same anchor state; ours is "level|room of the hero", so steps taken in
the same room of the same seed are compared with each other.

Actions (function-call syntax, inside <action>...</action>):
    navigate(exit="T_Courtyard")      walk to the exit leading to that level
    navigate(entity=37)               walk to an entity of the observation's list
An action that does not parse or names something that is not there is invalid: the game does not
move, the step gets INVALID_PENALTY and info["is_action_valid"] = False (verl-agent's convention).
"""
import ast
import re

from bridge import ensure_game, get_map, goto
from modules.navigate import _entities, navigate

INVALID_PENALTY = -0.1
FRAME_COST = 1 / 36000       # reward per frame spent (-0.1 per game minute; an exit takes ~1.4 min)
HP_COST = 1.0                # reward per max-life fraction lost
EXIT_REWARD = 1.0            # reaching an exit onward (the episode ends there until Interact exists)
MAX_STEPS = 20

_ACTION = re.compile(r"<action>(.*?)</action>", re.S)


def projection(text):
    """Policy text -> (option dict, valid). Option: {"kind": "navigate", "target": {...}}."""
    m = _ACTION.findall(text)
    if len(m) != 1:
        return None, False
    try:
        call = ast.parse(m[0].strip(), mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            return None, False
        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    except (SyntaxError, ValueError):
        return None, False
    if call.func.id == "navigate" and len(kw) == 1:
        if isinstance(kw.get("exit"), str):
            return {"kind": "navigate", "target": {"exit": kw["exit"]}}, True
        if isinstance(kw.get("entity"), int):
            return {"kind": "navigate", "target": {"entity": kw["entity"]}}, True
    return None, False


class DeadCellsEnv:
    def __init__(self, bridge, max_steps=MAX_STEPS, clear_mobs=True, option_frames=7200):
        self.b = bridge
        self.max_steps = max_steps
        self.clear_mobs = clear_mobs    # until FightMobs exists (M2)
        self.option_frames = option_frames
        ensure_game(self.b)

    # ---- verl-agent interface ----------------------------------------------------------------

    def reset(self, level="PrisonStart", seed=None):
        goto(self.b, level, seed)
        if self.clear_mobs:
            self.b.call(cmd="clearmobs")
        self.level, self.seed, self.steps, self.history = level, seed, 0, []
        self.map = get_map(self.b)
        self.deaths0 = self.b.call(cmd="state")["deaths"]
        return self._obs(), {"anchor": self._anchor(), "is_action_valid": True}

    def step(self, text):
        self.steps += 1
        opt, valid = projection(text)
        if valid:
            valid = self._available(opt)
        if not valid:
            self.history.append(("invalid", text[-200:], None))
            done = self.steps >= self.max_steps
            return self._obs(), INVALID_PENALTY, done, self._info(False, None, done)

        res = navigate(self.b, opt["target"], max_frames=self.option_frames)
        reward = -FRAME_COST * res["frames"] - HP_COST * res["hp_lost"]
        s = self.b.call(cmd="state")
        dead = s["hero"] is None or s["deaths"] > self.deaths0     # the mod leaves him at 1 HP
        at_exit = res["status"] == "success" and "exit" in opt["target"]
        if at_exit:
            reward += EXIT_REWARD
        if s["level"] != self.level:                     # an option carried us into another level
            self.level, self.map = s["level"], get_map(self.b)
        self.history.append((self._describe(opt), res["status"], res))
        done = dead or at_exit or self.steps >= self.max_steps
        return self._obs(), reward, done, self._info(True, res, done, won=at_exit)

    # ---- observation -------------------------------------------------------------------------

    def _anchor(self):
        h = self.b.call(cmd="state")["hero"]
        room = int(self.map["room"][h["cy"], h["cx"]]) if h else -1
        return f"{self.level}|room{room}"

    def _exits(self, ents=None):
        ents = ents if ents is not None else _entities(self.b)
        return [e for e in ents if e.get("dest")]

    def _available(self, opt):
        t = opt["target"]
        ents = _entities(self.b)
        if "exit" in t:
            return any(e["dest"] == t["exit"] for e in self._exits(ents))
        return any(e["i"] == t["entity"] for e in ents)

    def _obs(self):
        s = self.b.call(cmd="state")
        h = s["hero"]
        lines = [f"Level: {self.level} (step {self.steps}/{self.max_steps})"]
        if h:
            lines.append(f"Hero: cell ({h['cx']}, {h['cy']}), life {h['life']}/{h['maxLife']}")
            gates = {n["level"]: n["gates"] for n in self.map.get("next") or []}
            exits = self._exits()
            if exits:
                lines.append("Exits:")
                for e in exits:
                    g = gates.get(e["dest"])
                    lines.append(f"  - to {e['dest']}: cell ({e['cx']}, {e['cy']}), "
                                 f"{abs(e['cx'] - h['cx']) + abs(e['cy'] - h['cy'])} cells away"
                                 + (f", gates {g}" if g else ""))
        if self.history:
            lines.append("Last options:")
            for what, status, res in self.history[-5:]:
                extra = f", {res['frames']} frames, life lost {res['hp_lost']:.0%}" if res else ""
                why = f" ({res['reason']})" if res and res.get("reason") else ""
                lines.append(f"  - {what}: {status}{extra}{why}")
        lines.append('Options: navigate(exit="<level>"), navigate(entity=<i>). '
                     "Answer with <think>...</think><action>option</action>.")
        return {"text": "\n".join(lines), "anchor": self._anchor()}

    @staticmethod
    def _describe(opt):
        (k, v), = opt["target"].items()
        return f"{opt['kind']}({k}={v!r})"

    def _info(self, valid, res, done, won=False):
        return {"anchor": self._anchor(), "is_action_valid": valid, "won": won and done,
                "option": res and {k: res[k] for k in ("status", "frames", "hp_lost", "replans", "reason")}}
