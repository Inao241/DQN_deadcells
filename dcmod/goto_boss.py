"""Load the Concierge room ("Bridge") from wherever the hero is, wait for the boss, report timing.

    python dcmod/goto_boss.py [--shot out.png] [--repeat N]
"""
import argparse
import json
import time

from probe_bridge import Bridge
from setup_fight import run_until


def goto_boss(b, level="Bridge"):
    t = time.perf_counter()
    b.call(cmd="goto", level=level)
    s, n = run_until(b, lambda s: s["level"] == level and s["boss"] is not None,
                     chunk=10, max_frames=3000, what="boss room")
    return s, n, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    b = Bridge()
    print("perks:", b.call(cmd="inventory")["perks"])
    for i in range(args.repeat):
        s, n, wall = goto_boss(b)
        print(f"#{i}: boss up after {n} frames, {wall:.2f} s wall:", json.dumps(s))
    if args.shot:
        b.call(cmd="step", down=[], frames=60)
        from drive import shot
        shot(args.shot)
        print(json.dumps(b.call(cmd="state")))


if __name__ == "__main__":
    main()
