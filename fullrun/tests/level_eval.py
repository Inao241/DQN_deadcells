"""M2 acceptance (README section 7): clear a level with its mobs, rule planner (Navigate + FightMobs).

    python fullrun/tests/level_eval.py [--seeds 1-20] [--level PrisonStart] [--exit T_Courtyard]
                                       [--loadout RustySword,...] [--verbose]

A run succeeds when the hero reaches the exit without dying (the mod turns a lethal hit into
1 HP + a death count). Writes fullrun/out/level_eval_<level>.json.
"""
import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bridge import Bridge, ensure_game, goto  # noqa: E402
from planner.rules import run_level  # noqa: E402
from tests.nav_eval import seed_list  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--level", default="PrisonStart")
    ap.add_argument("--exit", default="T_Courtyard")
    ap.add_argument("--loadout", default="", help="comma-separated item ids (empty: keep the hero's)")
    ap.add_argument("--max-frames", type=int, default=36000)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    b = Bridge(args.port, timeout=120)
    runs = []
    try:
        ensure_game(b)
        b.call(cmd="fullstate", on=True)
        for seed in seed_list(args.seeds):
            goto(b, args.level, seed)
            if args.loadout:
                r = b.call(cmd="loadout", items=args.loadout.split(","))
                if r["failed"]:
                    raise SystemExit(f"loadout: {r['failed']}")
            t = time.perf_counter()
            try:
                r = run_level(b, args.exit, max_frames=args.max_frames, verbose=args.verbose)
            except Exception as e:            # one bad level must not end the evaluation
                r = dict(status="error", reason=f"{type(e).__name__}: {e}", frames=0, options=0, hp_lost=0,
                         life=0, trace=[])
            r["seed"] = seed
            runs.append(r)
            fights = sum(1 for o in r["trace"] if o[0] == "fight")
            print(f"seed {seed:>3}: {r['status']:<8} {r['frames']:>6} frames, {r['options']:>3} options, "
                  f"{fights:>2} fights, hp lost {r['hp_lost']:.0%}, {time.perf_counter() - t:.0f} s"
                  + (f"  ({r['reason']})" if r["reason"] else ""), flush=True)
    finally:
        b.close()
    ok = [r for r in runs if r["status"] == "success"]
    rate = len(ok) / len(runs) if runs else 0.0
    print(f"\n{args.level} -> {args.exit} with mobs: {len(ok)}/{len(runs)} reached ({rate:.0%}); "
          f"outcomes {dict(collections.Counter(r['status'] for r in runs))}")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"level_eval_{args.level}.json")
    with open(path, "w") as f:
        json.dump(dict(args=vars(args), rate=rate, runs=runs), f, default=str)
    print("->", path)


if __name__ == "__main__":
    main()
