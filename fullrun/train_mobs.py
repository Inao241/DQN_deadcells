"""Train the mob-fighting BTR (FightMobs as a learned module) in modules/mob_env.MobEnv.

    python fullrun/train_mobs.py [--seed 0] [--budget 150000] [--init boss | scratch]

--init boss (default): start from the boss BTR (../runs_baselines_mod/btr/seed1/final.pt, 20/20 on
the Concierge), fine-tuned here: the same observation and step timing, so its conv features and Q
head carry over; the 15 boss actions keep their output rows (move * 5 + a -> move * 7 + a), the two
skill actions start as copies of "attack". Exploration then starts at FINETUNE_EPS, not 1.0.
Agent: baselines/agents.BTRAgent with configs/btr.yaml (the boss runs' hyperparameters) and 21 actions.

Run dir (default fullrun/runs/mobs_btr/seed<S>): config.json, episodes.csv (training and eval
episodes), resume.pt (continue: run the same command again), final.pt, eval_<step>.pt snapshots.
Eval: every --eval-every training steps, --eval-episodes greedy encounters of a fixed set (MobEnv
seeded EVAL_SEED: the same levels, gear and mobs at every eval point).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from bridge import Bridge, ensure_game  # noqa: E402
from modules.mob_env import N_ACT, N_JOINT, MobEnv  # noqa: E402

BOSS_RUN = os.path.join(ROOT, "runs_baselines_mod", "btr", "seed1")
FINETUNE_EPS = 0.2
EVAL_SEED = 777
FIELDS = ["env_step", "episode", "is_eval", "eval_point", "outcome", "steps", "return", "kills", "dealt", "hp_lost",
          "n_mobs", "target", "level", "level_seed", "gear", "scrolls", "wall_s"]


def transfer_boss(agent, path=os.path.join(BOSS_RUN, "final.pt")):
    """Boss BTR weights into the 21-action net (online and target)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)["net"]
    own = {k: v.cpu() for k, v in agent.net.state_dict().items()}
    rows = [m * 5 + a for m in range(3) for a in range(5)]            # boss joint index of ...
    new = [m * N_ACT + a for m in range(3) for a in range(5)]        # ... this joint index
    for k, v in sd.items():
        if k.startswith("head.advantage_branch.2."):
            w = own[k].clone()
            w[new] = v[rows]
            for m in range(3):                                         # skills start as "attack"
                w[m * N_ACT + 5] = v[m * 5]
                w[m * N_ACT + 6] = v[m * 5]
            own[k] = w
        else:
            own[k] = v
    agent.net.load_state_dict(own)
    agent.tgt.load_state_dict(own)


class Log:
    def __init__(self, path):
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()


def run_episode(env, policy, agent=None, step0=0, learn=False):
    """One encounter. policy(obs) -> action. With learn: transitions stored, agent.update per step.
    Returns (info, return, steps)."""
    obs = env.reset()
    ret, n = 0.0, 0
    while True:
        a = policy(obs, step0 + n)
        obs2, r, term, trunc, info = env.step(a)
        ret += r
        n += 1
        if learn:
            agent.observe(obs, None, a, r, term, trunc, obs2, None)
            agent.update(step0 + n)
        obs = obs2
        if term or trunc:
            return info, ret, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=150000)
    ap.add_argument("--init", default="boss", choices=["boss", "scratch"])
    ap.add_argument("--eval-every", type=int, default=15000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100, help="episodes between resume.pt saves")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()
    run_dir = args.run_dir or os.path.join(HERE, "runs", "mobs_btr", f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(ROOT, "configs", "btr.yaml")) as f:
        acfg = yaml.safe_load(f)
    acfg["n_actions"] = N_JOINT
    if args.init == "boss":
        acfg["eps_start"] = FINETUNE_EPS
    cfg = dict(algo="btr", task="mobs", seed=args.seed, budget=args.budget, init=args.init,
               init_from=BOSS_RUN if args.init == "boss" else None, algo_cfg=acfg)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from baselines.agents import BTRAgent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = BTRAgent(acfg, args.budget, device, args.seed)
    step, episode, next_eval, wall0 = 0, 0, 0, 0.0
    rp = os.path.join(run_dir, "resume.pt")
    if os.path.exists(rp):
        ck = torch.load(rp, map_location="cpu", weights_only=False)
        agent.load_state_dict(ck["agent"])
        step, episode, next_eval, wall0 = ck["step"], ck["episode"], ck["next_eval"], ck["wall_s"]
        print(f"resumed at step {step}, episode {episode}")
    elif args.init == "boss":
        transfer_boss(agent)
        print("initialised from the boss BTR", BOSS_RUN)
    agent.warmup()

    b = Bridge(args.port, timeout=120)
    ensure_game(b)
    b.call(cmd="fullstate", on=True)
    b.call(cmd="vsync", on=False)
    env = MobEnv(b, seed=args.seed * 1000 + episode)     # a resumed run does not replay the same encounters
    log = Log(os.path.join(run_dir, "episodes.csv"))
    t0 = time.time()

    def wall():
        return round(wall0 + time.time() - t0, 1)

    def save():
        ts = time.time()
        torch.save(dict(agent=agent.state_dict(), step=step, episode=episode, next_eval=next_eval, wall_s=wall()),
                   rp + ".tmp")
        os.replace(rp + ".tmp", rp)
        print(f"saved resume.pt at step {step} ({time.time() - ts:.0f} s)")

    def evaluate(point):
        ev = MobEnv(b, seed=EVAL_SEED, verbose=False)
        res = []
        for k in range(args.eval_episodes):
            info, ret, n = run_episode(ev, lambda o, s: agent.greedy(o, None))
            res.append(info)
            log.write(dict(info, env_step=step, episode=k, is_eval=1, eval_point=point, steps=n,
                           **{"return": round(ret, 3)}, wall_s=wall()))
        env.level = None                                  # the eval loaded other levels
        out = {o: sum(r["outcome"] == o for r in res) for o in ("cleared", "dead", "apart", "timeout")}
        print(f"=== eval at {step}: {out}, kills {sum(r['kills'] for r in res)}, "
              f"hp lost {np.mean([r['hp_lost'] for r in res]):.2f}")
        snap = agent.state_dict()
        snap.pop("buf", None)
        torch.save(snap, os.path.join(run_dir, f"eval_{point}.pt"))
        return out

    try:
        while step < args.budget:
            if step >= next_eval:
                evaluate(next_eval)
                next_eval += args.eval_every
            info, ret, n = run_episode(env, lambda o, s: agent.act(o, None, s), agent, step, learn=True)
            step += n
            episode += 1
            log.write(dict(info, env_step=step, episode=episode, is_eval=0, steps=n, **{"return": round(ret, 3)},
                           wall_s=wall()))
            print(f"ep {episode} step {step}: {info['outcome']:<8} {n:>3} steps R {ret:+.2f} kills {info['kills']} "
                  f"hp lost {info['hp_lost']:.2f} {info['level']} {info['target']} x{info['n_mobs']} eps {agent.eps:.3f}")
            if episode % args.save_every == 0:
                save()
        evaluate(args.budget)
        st = agent.state_dict()
        st.pop("buf", None)
        torch.save(st, os.path.join(run_dir, "final.pt"))
        if os.path.exists(rp):
            os.remove(rp)
        print("done:", run_dir)
    except KeyboardInterrupt:
        save()
    finally:
        try:
            b.call(cmd="seed", seed=None)
            b.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
