"""Behaviour cloning of the rule FightMobs into the state policy (modules/state_policy.py): the
start for PPO (train_mobs_ppo.py --init).

    python fullrun/train_mobs_bc.py [--demos fullrun/runs/demos/rule_s0.npz] [--epochs 20]

The policy head learns the rule's action (cross-entropy, class-weighted: --balance), the value head the discounted return of
the demonstrations (gamma as in PPO; an episode cut by us or truncated is bootstrapped with 0, a
small bias the PPO value fit removes). 5 % of the episodes are held out (accuracy, value loss).
Run dir (default fullrun/runs/mobs_bc/seed<S>): config.json (obs "state": modules/btr_policy
.fight_module loads it as a FightMobs module), final.pt, log.csv.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from modules.state_policy import KEYS, StatePolicy  # noqa: E402


def returns(r, done, gamma):
    g, out = 0.0, np.zeros_like(r)
    for t in range(len(r) - 1, -1, -1):
        if done[t]:
            g = 0.0
        g = r[t] + gamma * g
        out[t] = g
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", nargs="+", default=[os.path.join(HERE, "runs", "demos", "rule_s0.npz")])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--balance", type=float, default=0.5,
                    help="class weight (count / mean count) ** -balance, clipped to [0.2, 10]: the rare dodge roll "
                         "(2.5 %% of the steps) is what keeps the rule alive; 0 = plain cross-entropy")
    ap.add_argument("--no-prev", action="store_true", help="the previous action is no input (StatePolicy use_prev)")
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()
    run_dir = args.run_dir or os.path.join(HERE, "runs", "mobs_bc", f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(vars(args), algo="bc", task="mobs", obs="state"), f, indent=1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    obs, A, RET, EP = {k: [] for k in KEYS}, [], [], []
    n_ep = 0
    for p in args.demos:
        d = np.load(p)
        for k in KEYS:
            obs[k].append(d[f"obs_{k}"])
        A.append(d["a"])
        RET.append(returns(d["r"], d["done"], args.gamma))
        ep = np.concatenate([[0], np.cumsum(d["done"])[:-1]]) + n_ep
        EP.append(ep)
        n_ep = int(ep[-1]) + 1
    obs = {k: np.concatenate(v) for k, v in obs.items()}
    A, RET, EP = np.concatenate(A), np.concatenate(RET).astype(np.float32), np.concatenate(EP)
    val_eps = rng.random(n_ep) < 0.05
    val = val_eps[EP]
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    counts = np.bincount(A, minlength=21)
    print(f"{len(A)} steps, {n_ep} episodes ({len(va_idx)} val steps); action counts {counts.tolist()}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    O = {k: torch.from_numpy(v.astype(np.float32)).to(dev) for k, v in obs.items()}
    At, Rt = torch.from_numpy(A).to(dev), torch.from_numpy(RET).to(dev)
    w = np.where(counts > 0, (counts / counts[counts > 0].mean()) ** -args.balance, 0.0).clip(0.2, 10.0)
    W = torch.tensor(w, dtype=torch.float32, device=dev)
    print("class weights", np.round(w, 2).tolist(), flush=True)
    net = StatePolicy(width=args.width, use_prev=not args.no_prev).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    logf = open(os.path.join(run_dir, "log.csv"), "w", encoding="utf-8")
    logf.write("epoch,train_ce,train_acc,val_ce,val_acc,val_vl\n")
    t0 = time.time()

    def batch(idx):
        it = torch.from_numpy(idx).to(dev)
        return {k: O[k][it] for k in KEYS}, At[it], Rt[it]

    for ep in range(args.epochs):
        net.train()
        perm = rng.permutation(tr_idx)
        s = []
        for i in range(0, len(perm), args.batch):
            o, a, ret = batch(perm[i:i + args.batch])
            logits, v = net(o)
            ce = F.cross_entropy(logits, a, weight=W)
            loss = ce + args.vf * F.mse_loss(v, ret)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            s.append((ce.item(), (logits.argmax(1) == a).float().mean().item()))
        sched.step()
        net.eval()
        vs = []
        with torch.no_grad():
            for i in range(0, len(va_idx), 4096):
                o, a, ret = batch(va_idx[i:i + 4096])
                logits, v = net(o)
                vs.append((F.cross_entropy(logits, a, reduction="sum").item(),
                           (logits.argmax(1) == a).float().sum().item(), F.mse_loss(v, ret, reduction="sum").item()))
        tr = np.mean(s, axis=0)
        va = np.sum(vs, axis=0) / max(1, len(va_idx))
        print(f"epoch {ep + 1}: train ce {tr[0]:.3f} acc {tr[1]:.3f} | val ce {va[0]:.3f} acc {va[1]:.3f} "
              f"vl {va[2]:.3f} ({time.time() - t0:.0f} s)", flush=True)
        logf.write(f"{ep + 1},{tr[0]:.4f},{tr[1]:.4f},{va[0]:.4f},{va[1]:.4f},{va[2]:.4f}\n")
        logf.flush()
    torch.save(dict(net=net.state_dict()), os.path.join(run_dir, "final.pt"))
    print("wrote", os.path.join(run_dir, "final.pt"))


if __name__ == "__main__":
    main()
