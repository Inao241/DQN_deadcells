"""Record the rule FightMobs (modules/rule_state.py) playing the state mob env: demonstrations for
behaviour cloning (train_mobs_bc.py).

    python fullrun/collect_rule_demos.py --ports 5556,5557,5558,5559 --steps 200000 [--seed 0]
    python fullrun/collect_rule_demos.py --ports 5559 --episodes 40 --seed 777 --eval   # no file
    python fullrun/collect_rule_demos.py --ports ... --steps 50000 --seed 1 --policy fullrun/runs/mobs_bc/seed0 \
        --beta 0.3 --name dagger1                                                    # DAgger round

With --policy a trained state policy acts (the rule acts instead with probability --beta per
step) and the rule labels every step with what it would do (its timers synced to what was done):
the states the cloned policy reaches itself, for DAgger (train_mobs_bc.py on all the files).

One thread per game instance. An episode ends like the env's (dead / cleared / apart / timeout), or
"unreachable" after IDLE_STEPS steps with no mob at our height (the rule module gives up there too).
Writes fullrun/runs/demos/rule_s<seed>.npz: obs arrays (hero, mobs, shots, grid, prev), action,
reward, done (episode end after this step), cut (ended by us / truncated: no terminal value),
episode outcomes in episodes.json next to it.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from bridge import Bridge, ensure_game  # noqa: E402
from modules.rule_state import RuleStatePolicy  # noqa: E402
from modules.state_env import StateMobEnv, stack  # noqa: E402

IDLE_STEPS = 4          # 24 frames (fight_mobs' UNREACHABLE_AFTER is 20)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", default="5556")
    ap.add_argument("--steps", type=int, default=200_000, help="total, over all instances")
    ap.add_argument("--episodes", type=int, default=0, help="per instance, instead of --steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true", help="only print outcomes, write nothing")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "demos"))
    ap.add_argument("--policy", default=None, help="state policy run dir that acts (DAgger); the rule labels")
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--beta", type=float, default=0.0, help="with --policy: probability the rule acts in a step")
    ap.add_argument("--name", default=None, help="output file name (default rule_s<seed>)")
    args = ap.parse_args()
    ports = [int(p) for p in args.ports.split(",")]
    lock = threading.Lock()
    net = None
    if args.policy:
        from modules.state_policy import load_state_policy
        net = load_state_policy(args.policy, args.ckpt)
    total = [0]
    eps_all = []

    def run(k, port):
        b = Bridge(port, timeout=120)
        ensure_game(b)
        b.call(cmd="fullstate", on=True)
        b.call(cmd="vsync", on=False)
        env = StateMobEnv(b, seed=args.seed + 100 * k if args.eval else args.seed * 1000 + 100 * k, verbose=False)
        rng = np.random.default_rng(args.seed * 1000 + k)
        buf = dict(obs=[], a=[], r=[], done=[], cut=[])
        n_ep = 0
        try:
            while True:
                if args.episodes and n_ep >= args.episodes:
                    break
                if not args.episodes and total[0] >= args.steps:
                    break
                obs = env.reset()
                pol = RuleStatePolicy(env)
                ret = 0.0
                while True:
                    a = label = pol(env)
                    if net is not None and rng.random() >= args.beta:
                        with lock:
                            a = net.greedy(obs)
                        pol.executed(a)
                    if not args.eval:
                        buf["obs"].append(obs)
                        buf["a"].append(label)
                    obs, r, term, trunc, info = env.step(a)
                    ret += r
                    idle = not (term or trunc) and pol.idle >= IDLE_STEPS
                    if not args.eval:
                        buf["r"].append(r)
                        buf["done"].append(term or trunc or idle)
                        buf["cut"].append((trunc or idle) and not term)
                    with lock:
                        total[0] += 1
                    if term or trunc or idle:
                        if idle:
                            b.call(cmd="release")
                            info = dict(env.ep_info, outcome="unreachable", steps=env.steps, kills=env.enc.kills,
                                        dealt=round(env.enc.dealt, 3),
                                        hp_lost=round((env.enc.life0 - env.enc.life) / env.enc.max_life, 3))
                        info["return"] = round(ret, 3)
                        info["port"] = port
                        n_ep += 1
                        with lock:
                            eps_all.append(info)
                            print(f"[{port}] {len(eps_all)} {info['outcome']:<11} {info['steps']:>4} steps "
                                  f"kills {info['kills']} hp lost {info['hp_lost']:.2f} R {ret:+.2f} "
                                  f"{info['level']} {info['target']} x{info['n_mobs']}  total {total[0]}", flush=True)
                        break
        finally:
            try:
                b.call(cmd="seed", seed=None)
                b.close()
            except Exception:
                pass
        return buf

    t0 = time.time()
    with cf.ThreadPoolExecutor(len(ports)) as ex:
        bufs = list(ex.map(lambda kp: run(*kp), enumerate(ports)))
    dt = time.time() - t0
    outc = {}
    for e in eps_all:
        outc[e["outcome"]] = outc.get(e["outcome"], 0) + 1
    n = max(1, len(eps_all))
    print(f"== {len(eps_all)} episodes, {total[0]} steps in {dt:.0f} s ({total[0] / dt:.0f}/s): {outc}, "
          f"kills {sum(e['kills'] for e in eps_all)}, hp lost {sum(e['hp_lost'] for e in eps_all) / n:.3f}")
    if args.eval:
        return
    os.makedirs(args.out, exist_ok=True)
    obs = stack([o for bf in bufs for o in bf["obs"]])
    name = args.name or f"rule_s{args.seed}"
    path = os.path.join(args.out, f"{name}.npz")
    np.savez_compressed(path, **{f"obs_{k}": v for k, v in obs.items()},
                        a=np.array([a for bf in bufs for a in bf["a"]], np.int64),
                        r=np.array([r for bf in bufs for r in bf["r"]], np.float32),
                        done=np.array([d for bf in bufs for d in bf["done"]], bool),
                        cut=np.array([c for bf in bufs for c in bf["cut"]], bool))
    with open(os.path.join(args.out, f"{name}_episodes.json"), "w", encoding="utf-8") as f:
        json.dump(eps_all, f, ensure_ascii=False, default=str)
    print("wrote", path)


if __name__ == "__main__":
    main()
