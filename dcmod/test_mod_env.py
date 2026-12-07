"""End-to-end check of lib/mod_env.ModSession: reset, observation images, key effects, speed.

    python dcmod/test_mod_env.py [--steps 300] [--out dcmod/obs_check]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib import mod_env  # noqa: E402


def save_frames(state, path):
    import cv2
    a = (state.cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(path, np.concatenate(list(a), axis=1))


def key_effects(s):
    """What each action does once the intro is over: hero motion / boss HP over 12 frames."""
    b = s.bridge
    s.reset()
    b.call(cmd="step", down=[], frames=60)
    names = ["attack", "shield", "roll", "jump", "nothing"]
    for move in (1, 2):
        for action in range(5):
            b.call(cmd="step", down=[], frames=40)
            a = b.call(cmd="state")
            r = s._act(s.segments(move, action))
            print("move %-5s %-8s dx %+5.2f dy %+5.2f boss dHP %d" % (
                ["left", "right", "none"][move], names[action],
                r["hero"]["cx"] + r["hero"]["xr"] - a["hero"]["cx"] - a["hero"]["xr"],
                r["hero"]["cy"] + r["hero"]["yr"] - a["hero"]["cy"] - a["hero"]["yr"],
                r["boss"]["life"] - a["boss"]["life"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=os.path.join("dcmod", "obs_check"))
    ap.add_argument("--keys", action="store_true", help="also test what each key does")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = mod_env.ModSession()
    t = time.perf_counter()
    s.reset()
    print("reset %.2f s (walk %d frames): player %d/%d boss %d/%d" % (time.perf_counter() - t, s.walk_frames, s.player_hp, s.player_max_hp,
                                                    s.boss_hp, s.boss_max_hp))
    save_frames(s.state, os.path.join(args.out, "reset.png"))
    if args.keys:
        key_effects(s)
        s.reset()
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    t_env = 0.0
    eps, ret, n_ep_steps = 0, 0.0, 0
    for i in range(args.steps):
        res = s.step(int(rng.integers(3)), int(rng.integers(5)))
        t_env += res.t_env
        ret += res.reward
        n_ep_steps += 1
        if i in (20, 100):
            save_frames(res.new_state, os.path.join(args.out, "step%d.png" % i))
        if res.done:
            print("episode end after %d steps: %s, return %.1f, player %d boss %d (%.1f%% left)" % (
                n_ep_steps, "WIN" if res.win else "loss", ret, res.new_player_hp, res.new_boss_hp,
                100 * res.new_boss_hp / res.boss_max_hp))
            eps += 1
            ret, n_ep_steps = 0.0, 0
            s.reset()
            print("  reset: walked %d frames" % s.walk_frames)
    wall = time.perf_counter() - t
    print("%d steps (%d episodes) in %.1f s: %.1f ms/step (bridge %.1f ms), %.0f steps/s = %.0fx real time" % (
        args.steps, eps, wall, 1000 * wall / args.steps, 1000 * t_env / args.steps, args.steps / wall,
        args.steps * mod_env.STEP_FRAMES / 60 / wall))
    print("boss now %d/%d, player %d/%d" % (s.boss_hp, s.boss_max_hp, s.player_hp, s.player_max_hp))
    s.bridge.close()


if __name__ == "__main__":
    main()
