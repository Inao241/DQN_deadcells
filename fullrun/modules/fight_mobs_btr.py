"""FightMobs option (L1), learned version: a BTR policy trained in modules/mob_env.py (train_mobs.py).

    pol = load_btr("fullrun/runs/mobs_btr/seed0")
    res = fight_mobs_btr(b, pol, radius=10)

Same result as the rule version (modules/fight_mobs.py), so planner/rules.run_level takes either:
{"status": "success" | "dead" | "timeout", "frames", "hp_lost", "kills", "left" (uids of the mobs still
within radius), "reason", "end", "log"}. Each step is the mob env's: the policy sees the last 4
frames of the step and [mob life left, hero life / max life], picks one of 21 joint actions, and
the keys are held for 12 frames. Success: no mob within radius for DONE_STEPS steps in a row.
"""
import math
import time

from lib import mod_env as M
from modules.fight_boss import calibrate
from modules.fight_mobs import SAME_LEVEL, UNREACHABLE_AFTER
from modules.mob_env import N_ACT, Encounter, frames_u8, segments

DONE_STEPS = 3               # steps in a row with no mob within radius: the fight is over


def fight_mobs_btr(b, policy, radius=10, max_frames=1800, verbose=False, trace=None, **_):
    t0 = time.perf_counter()
    if not getattr(b, "obs_calibrated", False):        # the crop is the same in every level
        calibrate(b)
        b.obs_calibrated = True
    b.call(cmd="release")
    r = b.call(cmd="act", segments=[dict(down=[], frames=M.OBS_FRAMES)], capture=M.OBS_FRAMES)
    enc = Encounter(b, radius)
    frames, steps, log, away = M.OBS_FRAMES, 0, [], 0
    obs = frames_u8(r)
    status, reason = "timeout", ""
    while frames < max_frames:
        a = policy.greedy(obs, enc.hp_obs())
        move, action = divmod(a, N_ACT)
        r = b.call(cmd="act", segments=segments(move, action), capture=M.OBS_FRAMES)
        frames += M.STEP_FRAMES
        steps += 1
        obs = frames_u8(r)
        dealt, lost, died, cleared = enc.update(r)
        if trace is not None:
            trace.append((frames, a, round(dealt, 3), round(lost, 3)))
        if lost > 0:
            log.append(dict(f=frames, ev="hit", dmg=round(lost * enc.max_life), action=a))
        if died:
            status = "dead"
            break
        if cleared or enc.apart >= DONE_STEPS:
            status = "success"
            break
        # as the rule module: mobs near but none at our height for a while -> unreachable
        hx, hy = r["hero"]["cx"] + r["hero"]["xr"], r["hero"]["cy"] + r["hero"]["yr"]
        mobs = [m for m in b.call(cmd="mobs", r=radius)["mobs"] if math.hypot(m["x"] - hx, m["y"] - hy) <= radius]
        away = 0 if any(abs(m["y"] - hy) <= SAME_LEVEL for m in mobs) else away + M.STEP_FRAMES
        if mobs and away >= UNREACHABLE_AFTER:
            status, reason = "unreachable", "no mob within radius at our height"
            break
    else:
        reason = f"{sum(m['near'] for m in enc.mobs.values())} mobs left"
    b.call(cmd="release")
    h = b.call(cmd="state")["hero"]
    left = [uid for uid, m in enc.mobs.items() if m["near"]]
    if verbose:
        print(f"    btr fight: {status} {steps} steps, kills {enc.kills}, hp {enc.life0} -> {enc.life}")
    return dict(status=status, frames=frames, hp_lost=round(max(0, enc.life0 - enc.life) / enc.max_life, 3),
                kills=enc.kills, left=left, reason=reason, end=[h["cx"], h["cy"]], log=log,
                wall_s=round(time.perf_counter() - t0, 1))
