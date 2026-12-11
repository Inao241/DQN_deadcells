"""M3 acceptance (README section 7): whole route PrisonStart -> ... -> the Concierge, over seeds.

    python fullrun/tests/run_eval.py [--seeds 1-20] [--no-boss] [--boss-loadout training|run]
                                     [--from PrisonCourtyard] [--verbose] [--llm gemma4:e4b | none] [--tag x]
                                     [--mobs rule | fullrun/runs/mobs_btr/seed0]

Rule planner (planner/route.py). Prints the success rate and where runs ended (deaths per level).
--from LEVEL starts the route at that level (goto, full life): to test the later levels alone.
--llm: the local model (Ollama) that chooses items and mutations (planner/loot.py); none: start gear only.
Writes fullrun/out/run_eval[_from_LEVEL].json.
"""
import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bridge import Bridge, ensure_game  # noqa: E402
from llm import MODEL, LocalLLM  # noqa: E402
from planner.route import ROUTE, run_route  # noqa: E402
from tests.nav_eval import seed_list  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--from", dest="start", default=None, help="start the route at this level")
    ap.add_argument("--to", default=None, help="stop after taking the exit of this level")
    ap.add_argument("--no-boss", action="store_true")
    ap.add_argument("--boss-loadout", default="training", choices=["training", "run"],
                    help="training: the DQN's training gear (heals fully); run: keep the run's gear and life")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--llm", default=MODEL, help="Ollama model choosing items and mutations; none: no loot")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    ap.add_argument("--mobs", default="rule", help="FightMobs: rule, or a train_mobs.py (BTR) / train_mobs_ppo.py (state) run dir")
    ap.add_argument("--mobs-ckpt", default="final.pt")
    args = ap.parse_args()
    route = ROUTE
    if args.start:
        route = route[[l for l, _ in route].index(args.start):]
    if args.to:
        route = route[:[l for l, _ in route].index(args.to) + 1]
    llm = None if args.llm == "none" else LocalLLM(model=args.llm)
    fight = None
    if args.mobs != "rule":
        from modules.btr_policy import fight_module
        fight = fight_module(args.mobs, args.mobs_ckpt)
    b = Bridge(args.port, timeout=120)
    runs = []
    try:
        ensure_game(b)
        b.call(cmd="fullstate", on=True)
        for seed in seed_list(args.seeds):
            t = time.perf_counter()
            try:
                r = run_route(b, seed, route=route, boss=not args.no_boss,
                              boss_loadout="training" if args.boss_loadout == "training" else None,
                              verbose=args.verbose, llm=llm, fight=fight)
            except Exception as e:
                r = dict(status="error", level="?", levels=[], boss=None, frames=0,
                         reason=f"{type(e).__name__}: {e}")
            r["seed"] = seed
            runs.append(r)
            path = " > ".join(f"{e['level']}:{e['status']}({100 * e['life_out'] // max(e['max_life'], 1)}%)"
                              for e in r["levels"])
            boss = r.get("boss")
            print(f"seed {seed:>3}: {r['status']:<8} at {r['level']:<16} {r['frames']:>6} frames, "
                  f"{time.perf_counter() - t:.0f} s  [{path}]"
                  + (f"  boss {boss['status']}, boss left {boss['boss_left']:.0%}" if boss else "")
                  + (f"  ({r['reason']})" if r.get("reason") else ""), flush=True)
    finally:
        b.call(cmd="seed", seed=None)
        b.close()
    ok = [r for r in runs if r["status"] == "success"]
    rate = len(ok) / len(runs) if runs else 0.0
    ends = collections.Counter((r["level"], r["status"]) for r in runs if r["status"] != "success")
    print(f"\nroute {route[0][0]} -> {route[-1][1]}{' + boss' if not args.no_boss else ''}: "
          f"{len(ok)}/{len(runs)} ({rate:.0%}); failures by level: {dict(ends)}")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "run_eval" + (f"_from_{args.start}" if args.start else "")
                        + (f"_{args.tag}" if args.tag else "") + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), rate=rate, runs=runs, llm_log=llm.log if llm else []), f,
                  default=str, ensure_ascii=False)
    print("->", path)


if __name__ == "__main__":
    main()
