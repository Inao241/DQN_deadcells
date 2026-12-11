"""FightMobs modules on the same encounters: the rule one vs BTR checkpoints.

    python fullrun/tests/mob_eval.py --episodes 40 rule fullrun/runs/mobs_btr/seed0:final.pt fullrun/runs/mobs_ppo/seed0

Each policy plays the same --episodes encounters of modules/mob_env.MobEnv (seed --seed: the same
levels, gear, mobs and placements, as far as the levels regenerate the same) through its module
interface (fight_mobs / fight_mobs_btr / fight_mobs_state), with the same time limit. Prints, per policy: success /
dead / timeout counts, mean HP lost, kills. Writes fullrun/out/mob_eval.json.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from bridge import Bridge, ensure_game  # noqa: E402
from modules.fight_mobs import fight_mobs  # noqa: E402
from modules.mob_env import MAX_STEPS, MobEnv  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "out")


def module_for(spec):
    if spec == "rule":
        return fight_mobs
    from modules.btr_policy import fight_module
    run_dir, _, ckpt = spec.rpartition(":") if spec.endswith(".pt") else (spec, "", "")
    return fight_module(run_dir, ckpt or "final.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+", help="rule, or RUN_DIR[:CHECKPOINT]")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--tag", default="", help="output suffix: out/mob_eval_<tag>.json")
    args = ap.parse_args()
    b = Bridge(args.port, timeout=120)
    ensure_game(b)
    b.call(cmd="fullstate", on=True)
    out = {}
    try:
        for spec in args.policies:
            fight = module_for(spec)
            env = MobEnv(b, seed=args.seed, verbose=False)
            env.needs_crop = False       # only pixel modules need it: fight_mobs_btr calibrates itself
            rows = []
            for k in range(args.episodes):
                env.reset()
                f = fight(b, radius=10, max_frames=MAX_STEPS * 12)
                rows.append(dict(env.ep_info, status=f["status"], hp_lost=f["hp_lost"], kills=f["kills"],
                                 frames=f["frames"]))
                print(f"{spec} {k}: {f['status']:<11} hp lost {f['hp_lost']:.2f} kills {f['kills']} "
                      f"{env.ep_info['level']} {env.ep_info['target']} x{env.ep_info['n_mobs']}", flush=True)
            n = len(rows)
            summ = {s: sum(r["status"] == s for r in rows) for s in ("success", "dead", "timeout", "unreachable", "flee")}
            summ.update(hp_lost=round(sum(r["hp_lost"] for r in rows) / n, 3), kills=sum(r["kills"] for r in rows))
            out[spec] = dict(summary=summ, rows=rows)
            print(f"== {spec}: {summ}", flush=True)
    finally:
        b.call(cmd="seed", seed=None)
        b.close()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"mob_eval{'_' + args.tag if args.tag else ''}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, default=str)
    for spec, v in out.items():
        print(f"{spec:<50} {v['summary']}")


if __name__ == "__main__":
    main()
