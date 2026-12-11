"""M1 acceptance (README section 7): Navigate from the start of a level to its exit, over seeds.

    python fullrun/tests/nav_eval.py [--seeds 1-20] [--level PrisonStart] [--exit T_Courtyard]
                                     [--mobs] [--max-frames 12000]

By default every mob is removed first (clearmobs): this measures navigation alone. With --mobs they
stay, and a run in which the hero loses HP counts as "met mobs" (the README's rule: such runs are
left out of the success rate).

Writes fullrun/out/nav_eval_<level>[_mobs].json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bridge import Bridge, ensure_game, goto  # noqa: E402
from modules.navigate import navigate  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "out")


def seed_list(s):
    out = []
    for part in s.split(","):
        a, _, z = part.partition("-")
        out += list(range(int(a), int(z or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--level", default="PrisonStart")
    ap.add_argument("--exit", default="T_Courtyard")
    ap.add_argument("--mobs", action="store_true", help="keep the mobs")
    ap.add_argument("--max-frames", type=int, default=12000)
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
            if not args.mobs:
                b.call(cmd="clearmobs")
            b.call(cmd="perkdoor")            # passage levels: stand-in for picking a mutation
            t = time.perf_counter()
            try:
                r = navigate(b, {"exit": args.exit}, max_frames=args.max_frames, verbose=args.verbose)
            except Exception as e:            # one bad level must not end the evaluation
                r = dict(status="error", reason=f"{type(e).__name__}: {e}", frames=0, hp_lost=0, replans=0,
                         segments=0, log=[])
            r["seed"] = seed
            r["met_mobs"] = args.mobs and r.get("hp_lost", 0) > 0
            runs.append(r)
            print(f"seed {seed:>3}: {r['status']:<8} {r['frames']:>6} frames, {r['segments']:>3} segments, "
                  f"{r['replans']:>3} replans, hp lost {r['hp_lost']:.0%}, {time.perf_counter() - t:.0f} s"
                  + (f"  ({r['reason']})" if r["reason"] else ""), flush=True)
    finally:
        b.close()
    counted = [r for r in runs if not r["met_mobs"]]
    ok = [r for r in counted if r["status"] == "success"]
    rate = len(ok) / len(counted) if counted else 0.0
    print(f"\n{args.level} -> {args.exit}: {len(ok)}/{len(counted)} reached ({rate:.0%})"
          + (f", {len(runs) - len(counted)} runs met mobs (left out)" if args.mobs else ", mobs removed")
          + (f"; mean frames of successes {sum(r['frames'] for r in ok) / len(ok):.0f}" if ok else ""))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"nav_eval_{args.level}{'_mobs' if args.mobs else ''}.json")
    with open(path, "w") as f:
        json.dump(dict(args=vars(args), rate=rate, runs=runs), f, default=str)
    print("->", path)


if __name__ == "__main__":
    main()
