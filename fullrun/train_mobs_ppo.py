"""Train the state-based FightMobs policy (modules/state_policy.py) with PPO on several games at once.

    python fullrun/train_mobs_ppo.py --ports 5555,5556,5557,5558 [--seed 0] [--steps 3000000]

One StateMobEnv (modules/state_env.py) per game instance (dcmod/launch_instance.ps1 starts more: port
5555 + k), each in its own process with a CPU copy of the net (the weights are sent at the start of
each rollout). Threads in one process stopped scaling at ~160 steps/s from 4 games on (the GIL: env
resets and observation building are Python); processes scaled ~linearly to 6 games (282 steps/s,
measured 2026-12-12). Each update collects --rollout x games steps from a shared budget (a game that
steps faster takes more of them, so none waits for the slowest), then runs PPO (clipped objective, GAE
per game segment, entropy bonus) on the batch on the GPU. A truncated episode (time limit, mobs apart) bootstraps
with the value of its last observation.

Run dir (default fullrun/runs/mobs_ppo/seed<S>): config.json, episodes.csv (training + eval
episodes), resume.pt (continue: the same command), ckpt_<update>.pt at each eval, final.pt.
Eval: every --eval-every updates, --eval-episodes greedy encounters of a fixed set (seed 777) on the
first game.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from bridge import Bridge, ensure_game  # noqa: E402
from modules.state_env import StateMobEnv, stack  # noqa: E402
from modules.state_policy import KEYS, StatePolicy, to_tensors  # noqa: E402

EVAL_SEED = 777
FIELDS = ["update", "env_step", "worker", "is_eval", "outcome", "steps", "return", "kills", "dealt", "hp_lost",
          "n_mobs", "target", "level", "level_seed", "gear", "scrolls", "wall_s"]


class Worker:
    def __init__(self, port, seed, unreachable_steps=None):
        self.port = port
        self.b = Bridge(port, timeout=120)
        ensure_game(self.b)
        self.b.call(cmd="fullstate", on=True)
        self.b.call(cmd="vsync", on=False)
        self.env = StateMobEnv(self.b, seed=seed, verbose=False, unreachable_steps=unreachable_steps)
        self.obs = None
        self.ep_ret = 0.0

    def close(self):
        try:
            self.b.call(cmd="seed", seed=None)
            self.b.close()
        except Exception:
            pass


# ---- worker process: owns one game connection and a CPU copy of the net ----

def _act(net, obs, greedy=False):
    with torch.no_grad():
        logits, v = net(to_tensors(obs, "cpu"))
        if greedy:
            return int(logits.argmax(1)[0]), 0.0, 0.0
        d = torch.distributions.Categorical(logits=logits)
        a = d.sample()
        return int(a[0]), float(d.log_prob(a)[0]), float(v[0])


def _value(net, obs):
    with torch.no_grad():
        return float(net(to_tensors(obs, "cpu"))[1][0])


def _take_step(counter, total):
    """Claim one step of the update's shared budget; False once all `total` are taken."""
    with counter.get_lock():
        if counter.value >= total:
            return False
        counter.value += 1
        return True


def _collect(w, net, k, counter, total, gamma):
    """Step until the workers together have taken `total` steps (a fast game takes more of them than
    a slow one, so none waits for the slowest: resets take 15-70 % of a game's time, unevenly)."""
    keys = ("a", "logp", "v", "r", "done")
    buf = {key: [] for key in ("obs",) + keys}
    eps = []
    t_start, t_reset = time.time(), 0.0
    if w.obs is None:
        tr = time.time()
        w.obs, w.ep_ret = w.env.reset(), 0.0
        t_reset += time.time() - tr
    while _take_step(counter, total):
        a, lp, v = _act(net, w.obs)
        o2, r, term, trunc, info = w.env.step(a)
        buf["obs"].append(w.obs)
        buf["a"].append(a), buf["logp"].append(lp), buf["v"].append(v)
        w.ep_ret += r
        if trunc and not term:
            r += gamma * _value(net, o2)             # bootstrap a cut episode
        buf["r"].append(r)
        buf["done"].append(float(term or trunc))
        if term or trunc:
            eps.append(dict(info, worker=k, **{"return": round(w.ep_ret, 3)}))
            if counter.value >= total:               # budget used up: reset at the next rollout's start
                w.obs = None                         # (a level load takes seconds; the others would wait)
                break
            tr = time.time()
            w.obs, w.ep_ret = w.env.reset(), 0.0
            t_reset += time.time() - tr
        else:
            w.obs = o2
    buf["last_v"] = 0.0 if w.obs is None else _value(net, w.obs)   # done[-1] = 1 when None: unused
    buf["time"], buf["reset_time"] = time.time() - t_start, t_reset
    for key, dt in zip(keys, (np.int64, np.float32, np.float32, np.float32, np.float32)):
        buf[key] = np.asarray(buf[key], dt)
    # one array per key: cheaper to send than T dicts (None: this worker got no step this time)
    buf["obs"] = stack(buf["obs"]) if buf["obs"] else None
    return buf, eps


def _evaluate(w, net, n, unreachable_steps):
    """n greedy encounters of the fixed eval set; returns [(info, return, end time)]."""
    ev = StateMobEnv(w.b, seed=EVAL_SEED, verbose=False, unreachable_steps=unreachable_steps)
    res = []
    for _ in range(n):
        o, ret = ev.reset(), 0.0
        while True:
            a, _, _ = _act(net, o, greedy=True)
            o, r, term, trunc, info = ev.step(a)
            ret += r
            if term or trunc:
                break
        res.append((info, ret, time.time()))
    w.env.level, w.obs = None, None                  # the eval loaded other levels
    return res


def _worker_main(conn, k, port, seed, cfg, counter):
    """Commands from the trainer: ("collect" | "eval", {net: state dict, ...}) or ("close", None).
    Every reply is ("ok", result) or ("err", traceback)."""
    torch.set_num_threads(1)                         # one core per game; the net is small
    torch.manual_seed(seed)
    w = None
    try:
        w = Worker(port, seed, cfg["unreachable_steps"])
        net = StatePolicy(width=cfg["width"], use_prev=cfg["use_prev"])
        net.eval()
        conn.send(("ok", None))
        while True:
            cmd, p = conn.recv()
            if cmd == "close":
                break
            net.load_state_dict(p["net"])
            if cmd == "collect":
                conn.send(("ok", _collect(w, net, k, counter, p["total"], p["gamma"])))
            elif cmd == "eval":
                conn.send(("ok", _evaluate(w, net, p["n"], cfg["unreachable_steps"])))
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass                                         # the trainer is gone
    except Exception:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if w is not None:
            w.close()


class Workers:
    """One process per game port, driven over pipes."""

    def __init__(self, ports, seeds, cfg):
        ctx = mp.get_context("spawn")
        self.ports, self.conns, self.procs = ports, [], []
        self.counter = ctx.Value("q", 0)                 # steps taken in the current rollout, all workers
        for k, (port, seed) in enumerate(zip(ports, seeds)):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=_worker_main, args=(b, k, port, seed, cfg, self.counter), daemon=True)
            pr.start()
            b.close()
            self.conns.append(a)
            self.procs.append(pr)
        for k in range(len(ports)):                  # connected and in a game
            self._recv(k)

    def _recv(self, k):
        try:
            tag, val = self.conns[k].recv()
        except EOFError:
            raise RuntimeError(f"worker {k} (port {self.ports[k]}) died") from None
        if tag == "err":
            raise RuntimeError(f"worker {k} (port {self.ports[k]}) failed:\n{val}")
        return val

    def collect(self, net_state, total, gamma):
        """`total` steps shared by all workers; returns [(buf, episodes)] of the workers that took any."""
        self.counter.value = 0
        for c in self.conns:
            c.send(("collect", dict(net=net_state, total=total, gamma=gamma)))
        res = [self._recv(k) for k in range(len(self.conns))]
        return [(buf, eps) for buf, eps in res if buf["obs"] is not None]

    def evaluate(self, net_state, n):
        self.conns[0].send(("eval", dict(net=net_state, n=n)))
        return self._recv(0)

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for pr in self.procs:
            pr.join(timeout=10)
            if pr.is_alive():
                pr.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", default="5555")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--rollout", type=int, default=256,
                    help="steps per game on average: an update's batch is rollout x games, shared out to the "
                         "games by how fast they step")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=50, help="updates")
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--unreachable-steps", type=int, default=4,
                    help="truncate when no mob within reach height for this many steps (the modules give up "
                         "there: 24 frames); 0 = off")
    ap.add_argument("--vf-warmup", type=int, default=0,
                    help="first updates fit only the value head (policy frozen): an --init value fitted to "
                         "another policy's returns gives noisy advantages that pull the policy off")
    ap.add_argument("--no-prev", action="store_true", help="the previous action is no input (StatePolicy use_prev)")
    ap.add_argument("--init", default=None, help="checkpoint to start from (e.g. the BC policy), ignored on resume")
    ap.add_argument("--kl-init", type=float, default=0.0,
                    help="coef of KL(init policy || policy) on the batch states: stay near the demonstrator")
    args = ap.parse_args()
    ports = [int(p) for p in args.ports.split(",")]
    run_dir = args.run_dir or os.path.join(HERE, "runs", "mobs_ppo", f"seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(vars(args), algo="ppo", task="mobs", obs="state"), f, indent=1)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = StatePolicy(width=args.width, use_prev=not args.no_prev).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    update, env_steps, wall0 = 0, 0, 0.0
    rp = os.path.join(run_dir, "resume.pt")
    if os.path.exists(rp):
        ck = torch.load(rp, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        update, env_steps, wall0 = ck["update"], ck["env_steps"], ck["wall_s"]
        print(f"resumed at update {update}, {env_steps} steps")
    elif args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["net"])
        print("initialised from", args.init)
    ref = None
    if args.kl_init > 0:
        if not args.init:
            raise SystemExit("--kl-init needs --init")
        ref = StatePolicy(width=args.width, use_prev=not args.no_prev).to(dev)
        ref.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["net"])
        ref.eval()
    cfg = dict(unreachable_steps=args.unreachable_steps, width=args.width, use_prev=not args.no_prev)
    workers = Workers(ports, [args.seed * 1000 + 100 * i + update for i in range(len(ports))], cfg)
    new = not os.path.exists(os.path.join(run_dir, "episodes.csv"))
    logf = open(os.path.join(run_dir, "episodes.csv"), "a", newline="", encoding="utf-8")
    log = csv.DictWriter(logf, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        log.writeheader()
    t0 = time.time()

    def wall(t=None):
        return round(wall0 + (time.time() if t is None else t) - t0, 1)

    def net_state():
        return {k: v.detach().cpu() for k, v in net.state_dict().items()}

    def gae(buf):
        T = len(buf["r"])
        adv = np.zeros(T, np.float32)
        last = 0.0
        for t in reversed(range(T)):
            nv = buf["last_v"] if t == T - 1 else buf["v"][t + 1]
            nonterm = 1.0 - buf["done"][t]
            delta = buf["r"][t] + args.gamma * nv * nonterm - buf["v"][t]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[t] = last
        return adv, adv + buf["v"]

    def evaluate():
        res = []
        for info, ret, t_end in workers.evaluate(net_state(), args.eval_episodes):
            res.append(info)
            log.writerow(dict(info, update=update, env_step=env_steps, worker=0, is_eval=1, wall_s=wall(t_end),
                              **{"return": round(ret, 3)}))
        logf.flush()
        out = {o: sum(r["outcome"] == o for r in res) for o in ("cleared", "dead", "apart", "timeout", "unreachable")}
        print(f"=== eval at update {update} ({env_steps} steps): {out}, kills {sum(r['kills'] for r in res)}, "
              f"hp lost {np.mean([r['hp_lost'] for r in res]):.2f}", flush=True)
        torch.save(dict(net=net.state_dict()), os.path.join(run_dir, f"ckpt_{update}.pt"))

    try:
        while env_steps < args.steps:
            if update % args.eval_every == 0:
                evaluate()
            tc = time.time()
            results = workers.collect(net_state(), args.rollout * len(ports), args.gamma)
            t_collect = time.time() - tc
            obs_all, a_all, lp_all, adv_all, ret_all = [], [], [], [], []
            n_ep, ep_ret, ep_out = 0, [], {}
            for buf, eps in results:
                adv, ret = gae(buf)
                obs_all.append(buf["obs"])
                a_all.append(buf["a"]), lp_all.append(buf["logp"]), adv_all.append(adv), ret_all.append(ret)
                for e in eps:
                    log.writerow(dict(e, update=update, env_step=env_steps, is_eval=0, wall_s=wall()))
                    n_ep += 1
                    ep_ret.append(e["return"])
                    ep_out[e["outcome"]] = ep_out.get(e["outcome"], 0) + 1
            logf.flush()
            O = {k: torch.from_numpy(np.concatenate([o[k] for o in obs_all])).to(dev) for k in obs_all[0]}
            A = torch.from_numpy(np.concatenate(a_all)).to(dev)
            LP = torch.from_numpy(np.concatenate(lp_all)).to(dev)
            ADV = torch.from_numpy(np.concatenate(adv_all)).to(dev)
            RET = torch.from_numpy(np.concatenate(ret_all)).to(dev)
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            N = len(A)
            env_steps += N
            stats = []
            for _ in range(args.epochs):
                perm = torch.randperm(N, device=dev)
                for i in range(0, N, args.minibatch):
                    idx = perm[i:i + args.minibatch]
                    logits, v = net({k: O[k][idx] for k in KEYS})
                    d = torch.distributions.Categorical(logits=logits)
                    lp = d.log_prob(A[idx])
                    ratio = (lp - LP[idx]).exp()
                    pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * ADV[idx]).mean()
                    vl = F.mse_loss(v, RET[idx])
                    ent = d.entropy().mean()
                    loss = pg + args.vf * vl - args.ent * ent
                    warm = update < args.vf_warmup
                    if warm:
                        loss = args.vf * vl              # the trunk is shared: the KL below (x10) holds the policy
                    if ref is not None:
                        with torch.no_grad():
                            lref = F.log_softmax(ref({k: O[k][idx] for k in KEYS})[0], 1)
                        kl = (lref.exp() * (lref - F.log_softmax(logits, 1))).sum(1).mean()
                        loss = loss + args.kl_init * (10.0 if warm else 1.0) * kl
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    stats.append((pg.item(), vl.item(), ent.item(), ((ratio - 1).abs() > args.clip).float().mean().item()))
            update += 1
            s = np.mean(stats, axis=0)
            tw = [buf["time"] for buf, _ in results]
            reset_share = sum(buf["reset_time"] for buf, _ in results) / sum(tw)
            print(f"update {update} steps {env_steps} ({N / t_collect:.0f}/s; workers {min(tw):.0f}-{max(tw):.0f} s, "
                  f"resets {reset_share:.0%}): {n_ep} eps {ep_out} "
                  f"R {np.mean(ep_ret) if ep_ret else float('nan'):+.2f} | pg {s[0]:+.3f} vf {s[1]:.3f} "
                  f"ent {s[2]:.2f} clip {s[3]:.2f}", flush=True)
            if update % 10 == 0:
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), update=update, env_steps=env_steps,
                                wall_s=wall()), rp + ".tmp")
                os.replace(rp + ".tmp", rp)
        evaluate()
        torch.save(dict(net=net.state_dict()), os.path.join(run_dir, "final.pt"))
        print("done:", run_dir)
    finally:
        workers.close()
        logf.close()


if __name__ == "__main__":
    main()
