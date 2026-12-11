"""FightMobs option (L1), state-based learned version: a StatePolicy trained by train_mobs_ppo.py.

    pol = load_state_policy("fullrun/runs/mobs_ppo/seed0")
    res = fight_mobs_state(b, pol, radius=10)

Same result as modules/fight_mobs.py (planner/rules.run_level takes either). Each step is the
state env's (modules/state_env.py: 6 frames, the same key timeline and observation); the
observation's terrain comes from the level's map, read once per level (cached by grid digest).
Success: no mob within radius for DONE_FRAMES. Unreachable (as the rule module): no mob within
radius at our height (|dy| <= SAME_LEVEL) for UNREACHABLE_AFTER frames: the planner goes on.
"""
import math
import time

from bridge import get_map, grid_digest
from modules.fight_mobs import SAME_LEVEL, UNREACHABLE_AFTER
from modules.mob_env import N_ACT, Encounter
from modules.state_env import DEFAULT_SKILL_CD_S, STEP_FRAMES, keys
from modules.state_obs import MOB_R, SkillClock, StateFeaturizer

DONE_FRAMES = 36
_feat = {}


def featurizer(b):
    m = get_map(b)
    k = grid_digest(m)
    if k not in _feat:
        ents = b.call(cmd="entities")["entities"]
        _feat.clear()                                    # one level at a time
        _feat[k] = StateFeaturizer(m, spikes=[(e["cx"], e["cy"]) for e in ents if e["cls"] == "Spikes"])
    return _feat[k]


def fight_mobs_state(b, policy, radius=10, max_frames=1800, verbose=False, trace=None, **_):
    t0 = time.perf_counter()
    feat = featurizer(b)
    inv = b.call(cmd="inventory")
    cds = {g.get("kind"): g.get("cooldown") for g in inv.get("gear", [])}
    sk = inv.get("skills") or [None, None]
    clock = SkillClock([bool(sk[0]), bool(sk[1])], [cds.get(k) or DEFAULT_SKILL_CD_S for k in sk])
    weapon2 = bool((inv.get("weapons") or [None, None])[1])
    b.call(cmd="release")
    r = b.call(cmd="act", segments=[dict(down=[], frames=1)], capture=0)
    enc = Encounter(b, radius)
    frames, steps, prev, log, away = 1, 0, -1, [], 0
    status, reason = "timeout", ""
    while frames < max_frames:
        mr = b.call(cmd="mobs", r=MOB_R)
        hx, hy = r["hero"]["cx"] + r["hero"]["xr"], r["hero"]["cy"] + r["hero"]["yr"]
        if any(abs(m["y"] - hy) <= SAME_LEVEL and math.hypot(m["x"] - hx, m["y"] - hy) <= radius for m in mr["mobs"]):
            away = 0
        else:
            away += STEP_FRAMES
            if away >= UNREACHABLE_AFTER and any(math.hypot(m["x"] - hx, m["y"] - hy) <= radius for m in mr["mobs"]):
                status, reason = "unreachable", "no mob within radius at our height"
                break
        obs = feat(r["hero"], mr, clock, prev, weapon2)
        a = policy.greedy(obs)
        move, action = divmod(a, N_ACT)
        r = b.call(cmd="act", segments=keys(move, action), capture=0)
        clock.tick(STEP_FRAMES, pressed={5: 0, 6: 1}.get(action))
        prev = a
        frames += STEP_FRAMES
        steps += 1
        dealt, lost, died, cleared = enc.update(r)
        if trace is not None:
            trace.append((frames, a, round(dealt, 3), round(lost, 3)))
        if lost > 0:
            log.append(dict(f=frames, ev="hit", dmg=round(lost * enc.max_life), action=a))
        if died:
            status = "dead"
            break
        if cleared or enc.apart * STEP_FRAMES >= DONE_FRAMES:
            status = "success"
            break
    else:
        reason = f"{sum(m['near'] for m in enc.mobs.values())} mobs left"
    b.call(cmd="release")
    h = b.call(cmd="state")["hero"]
    if verbose:
        print(f"    state fight: {status} {steps} steps, kills {enc.kills}, hp {enc.life0} -> {enc.life}")
    return dict(status=status, frames=frames, hp_lost=round(max(0, enc.life0 - enc.life) / enc.max_life, 3),
                kills=enc.kills, left=[u for u, m in enc.mobs.items() if m["near"]], reason=reason,
                end=[h["cx"], h["cy"]], log=log, wall_s=round(time.perf_counter() - t0, 1))
