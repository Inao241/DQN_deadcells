"""Reproduce the 2026-12-02 queue failure: an eval ends with the hero killed, the client
disconnects, the game free-runs a few seconds, then a new client resets (goto + walk-in).
Each round prints whether the new client's walk-in worked and the controller state.

    python dcmod/test_disconnect_reset.py [--rounds 5] [--gap 4]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib.mod_env import BOSS_LEVEL, RIGHT, Bridge, ensure_training_loadout, run_until  # noqa: E402


def x(s):
    return s["hero"]["cx"] + s["hero"]["xr"]


def walk(b, limit=3000):
    b.call(cmd="release")
    b.call(cmd="goto", level=BOSS_LEVEL)
    s, _ = run_until(b, lambda s: s["level"] == BOSS_LEVEL and s["boss"] is not None and s["hero"] is not None)
    n = 0
    while x(s) < 48 and n < limit:
        s = b.call(cmd="step", down=[RIGHT], frames=10)
        n += 10
    return s, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--gap", type=float, default=4.0, help="seconds of free run between clients")
    args = ap.parse_args()
    for r in range(args.rounds):
        b = Bridge()
        ensure_training_loadout(b, verbose=False)
        b.call(cmd="vsync", on=False)
        s, n = walk(b)
        print("round %d: client A walk-in %s after %d frames; %s" % (r, "ok" if x(s) >= 48 else "STUCK", n, b.call(cmd="controller")), flush=True)
        d0 = s["deaths"]
        while s["deaths"] == d0:   # idle next to the boss until it kills the hero
            s = b.call(cmd="step", down=[], frames=60)
        b.close()
        time.sleep(args.gap)
        b = Bridge()
        ensure_training_loadout(b, verbose=False)
        b.call(cmd="vsync", on=False)
        s, n = walk(b)
        ok = x(s) >= 48
        print("round %d: client B walk-in %s after %d frames; state %s; %s" % (
            r, "ok" if ok else "STUCK", n, s, b.call(cmd="controller")), flush=True)
        if not ok:
            return 1
        b.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
