"""Reset stress test: many goto + walk-in cycles (half of them after a death), logging how long the
hero stays locked after the load, in frames and wall time, and what holds him when it is long.

    python dcmod/test_walkin.py [--n 30]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib.mod_env import BOSS_LEVEL, RIGHT, Bridge, ensure_training_loadout, run_until  # noqa: E402


def x(s):
    return s["hero"]["cx"] + s["hero"]["xr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=3000)
    args = ap.parse_args()
    b = Bridge()
    ensure_training_loadout(b)
    b.call(cmd="vsync", on=False)
    for i in range(args.n):
        if i % 2:   # die first: idle next to the boss until it kills the hero
            d0 = b.call(cmd="state")["deaths"]
            s = b.call(cmd="step", down=[RIGHT], frames=600)
            while s["deaths"] == d0:
                s = b.call(cmd="step", down=[], frames=60)
        t = time.perf_counter()
        b.call(cmd="goto", level=BOSS_LEVEL)
        s, n_load = run_until(b, lambda s: s["level"] == BOSS_LEVEL and s["boss"] is not None and s["hero"] is not None)
        x0, n, first_move, seen = x(s), 0, None, []
        while x(s) < 48 and n < args.max_frames:
            s = b.call(cmd="step", down=[RIGHT], frames=10)
            n += 10
            if first_move is None and x(s) > x0 + 0.05:
                first_move = (n, time.perf_counter() - t)
            st = (s["cine"], s["hero"]["locked"])
            if not seen or seen[-1][0] != st:
                seen.append((st, n))
        wall = time.perf_counter() - t
        print("%2d %s load %3d f | first move %s | past 48 after %4d f, %.2f s | %s" % (
            i, "after death" if i % 2 else "           ", n_load,
            "%d f %.2f s" % first_move if first_move else "never", n, wall,
            " -> ".join("%s/%s@%d" % (c, "L" if lk else "-", f) for (c, lk), f in seen)))
        if x(s) < 48:
            print("   STUCK: state", s)
            for k in range(20):   # does wall time unstick it?
                time.sleep(0.25)
                s = b.call(cmd="step", down=[RIGHT], frames=10)
                if x(s) > x0 + 0.05:
                    print("   moved after %.2f s more wall time" % (0.25 * (k + 1)))
                    break
            else:
                print("   still stuck after 5 s wall:", s)


if __name__ == "__main__":
    main()
