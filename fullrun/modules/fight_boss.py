"""FightBoss option (L1): the Concierge (level Bridge) with an existing boss policy.

    res = fight_boss(b)        # the hero is in Bridge (came in through T_Bridge's exit)

Default policy: BTR (Clark et al. 2025, baselines/agents.BTRAgent), train.py run
../runs_baselines_mod/btr/seed1, final.pt (20/20 greedy wins in its final eval). algo="ablation"
uses a run of the ablation instead (../runs_mod/, e.g. Double+PER seed 2 best.pt, 20/20).
Either is driven exactly as lib/mod_env.ModSession does in training, over the full-run agent's
connection:
  - same key timeline per agent step (ModSession.segments: 12 frames), same observation (the mod
    crops the 960x540 window's view the way the old screen grab did, 4 frames of 128x128 gray);
  - same walk-in: hold right until the hero is past x 48 (the boss intro is over there);
  - boss_frac / player_frac: life over the life each had when the fight started (training: both
    full at that point).
It was trained in training mode with a fixed loadout (lib/mod_env.LOADOUT: NunchuckPan,
WarriorShield, P_DmgKill, scrolls 15/7/7). `loadout` (default: that one) is put on before the
fight; the mod's "loadout" command also heals the hero fully. loadout=None keeps the run's gear
and life.

Result: {"status": "success" | "dead" | "timeout" | "fail", "frames", "steps", "hp_lost",
"boss_left" (fraction), "reason"}.
"""
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

BOSS_LEVEL = "Bridge"
DEFAULT_RUN = os.path.join(ROOT, "runs_baselines_mod", "btr", "seed1")
DEFAULT_CKPT = "final.pt"
DEFAULT_ALGO = "btr"
ABLATION_RUN = os.path.join(ROOT, "runs_mod", "double_per", "seed2")     # algo="ablation", best.pt
MAX_STEPS = 5000            # the training episodes' cap

_policies = {}


def load_policy(run_dir=DEFAULT_RUN, checkpoint=DEFAULT_CKPT):
    """The run's Learner with its online nets loaded, in eval mode (cached)."""
    key = (run_dir, checkpoint)
    if key not in _policies:
        import json
        import ablation_common as C
        from lib.mod_env import DEVICE
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
        learner = C.Learner(cfg, DEVICE)
        learner.load(os.path.join(run_dir, checkpoint))
        learner.action_net.eval()
        learner.move_net.eval()
        _policies[key] = learner
    return _policies[key]


def calibrate(b):
    """Set the mod's observation crop: the old env's crop inside the game view of a 960x540
    window (lib/mod_env.ModSession.calibrate). Returns the crop."""
    from lib import mod_env as M
    if M.set_window_size():
        b.step(frames=10)                       # the engine picks the new size up at its next frame
    path = os.path.join(tempfile.gettempdir(), "fullrun_boss.rgba")
    client = M.game_client_size()
    for _ in range(10):
        r = b.call(cmd="rawshot", path=path)
        w, h = r["w"], r["h"]
        if client == (w, h):
            break
    rgba = np.fromfile(path, dtype=np.uint8).reshape(h, w, 4)
    os.remove(path)
    if client != (w, h):
        raise RuntimeError(f"fight_boss: back buffer {w}x{h} is not the game window's client area {client}")
    vx0, vy0, vx1, vy1 = M.find_game_view(rgba)
    vw, vh = vx1 - vx0, vy1 - vy0
    cx0, cy0, cx1, cy1 = M.CROP_VIEW
    crop = dict(x0=vx0 + cx0 * vw, y0=vy0 + cy0 * vh, x1=vx0 + cx1 * vw, y1=vy0 + cy1 * vh, size=128)
    b.call(cmd="obs", **crop)
    return crop


def _frames(reply):
    import base64
    import torch
    from lib.mod_env import DEVICE
    n = reply["nobs"]
    a = np.frombuffer(base64.b64decode(reply["obs"]), dtype=np.uint8).reshape(n, 128, 128)
    return torch.from_numpy(a.astype(np.float32) / 255.0).to(DEVICE)


def _policy(algo, run_dir, checkpoint):
    """act(state float tensor (4, 128, 128), boss_frac, player_frac) -> (move, action)."""
    if algo == "btr":
        from modules.btr_policy import load_btr
        pol = load_btr(run_dir, checkpoint)

        def act(state, boss_frac, player_frac):
            import torch
            # baselines/game_env._obs: uint8 frames = round(255 * state), hp = [boss, player]
            f = torch.round(state.float() * 255).clamp_(0, 255).to(torch.uint8).cpu().numpy()
            return divmod(pol.greedy(f, [boss_frac, player_frac]), 5)
        return act
    learner = load_policy(run_dir, checkpoint)
    return learner.act


def fight_boss(b, run_dir=None, checkpoint=None, loadout="training", max_steps=MAX_STEPS,
               verbose=False, algo=DEFAULT_ALGO):
    from lib import mod_env as M
    t0 = time.perf_counter()
    if run_dir is None:
        run_dir = DEFAULT_RUN if algo == "btr" else ABLATION_RUN
    checkpoint = checkpoint or ("final.pt" if algo == "btr" else "best.pt")
    act = _policy(algo, run_dir, checkpoint)
    s = b.call(cmd="state")
    if s["level"] != BOSS_LEVEL:
        return dict(status="fail", frames=0, steps=0, hp_lost=0.0, boss_left=1.0,
                    reason=f"not in {BOSS_LEVEL} (in {s['level']})")
    b.call(cmd="release")
    if loadout == "training":
        loadout = M.LOADOUT
    if loadout:
        r = b.call(cmd="loadout", **loadout)
        if r.get("failed"):
            return dict(status="fail", frames=0, steps=0, hp_lost=0.0, boss_left=1.0,
                        reason=f"loadout failed: {r['failed']}")
    frames = 0
    while s["boss"] is None:                    # the boss spawns a little after the load
        if frames > 3000:
            return dict(status="fail", frames=frames, steps=0, hp_lost=0.0, boss_left=1.0, reason="no boss")
        s = b.step(frames=10)
        frames += 10
    calibrate(b)
    # walk in (ModSession._walk_in): past x 48 the intro is over and the boss engages
    s = b.call(cmd="state")
    while s["hero"]["cx"] + s["hero"]["xr"] < M.WALK_PAST_X:
        if frames > M.WALK_MAX_FRAMES:
            return dict(status="fail", frames=frames, steps=0, hp_lost=0.0, boss_left=1.0,
                        reason=f"walk-in: hero at x {s['hero']['cx']}")
        s = b.step(down=[M.RIGHT], frames=10)
        frames += 10
    r = b.call(cmd="act", segments=[dict(down=[], frames=M.OBS_FRAMES)], capture=M.OBS_FRAMES)
    frames += M.OBS_FRAMES
    deaths0 = r["deaths"]
    life0, max_life = r["hero"]["life"], r["hero"]["maxLife"]
    boss0 = max(r["boss"]["life"], 1)
    player0 = max(life0, 1)
    state = _frames(r)
    life, boss_life = life0, boss0
    status, steps = "timeout", 0
    while steps < max_steps:
        move, action = act(state, boss_life / boss0, life / player0)
        r = b.call(cmd="act", segments=M.ModSession.segments(move, action), capture=M.OBS_FRAMES)
        steps += 1
        frames += M.STEP_FRAMES
        state = _frames(r)
        if r["deaths"] != deaths0 or r["hero"]["life"] <= 1:
            life, status = 1, "dead"
            break
        life = r["hero"]["life"]
        if r["boss"] is None or r["boss"]["life"] <= 0:
            boss_life, status = 0, "success"
            break
        boss_life = r["boss"]["life"]
        if verbose and steps % 100 == 0:
            print(f"  boss step {steps}: hero {life}/{max_life}, boss {boss_life / boss0:.0%}")
    b.call(cmd="release")
    return dict(status=status, frames=frames, steps=steps, hp_lost=(life0 - life) / max(max_life, 1),
                boss_left=boss_life / boss0, reason="", wall_s=time.perf_counter() - t0)
