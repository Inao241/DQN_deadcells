"""Train the route-segment policy (modules/segment_env.py: get past mobs to a point further along the
route, fighting or not as it sees fit) with BTR's learner (IQN + Munchausen + dueling + noisy nets
+ n-step + PER; baselines/agents.BTRAgent) on the structured observation (modules/state_iqn.py),
with several game instances.

    python fullrun/train_segment_btr.py --ports 5556,5557,5558,5559 [--seed 0] [--steps 2000000]
        [--init-encoders fullrun/runs/mobs_bc/dagger3]

One actor thread per instance (SegmentEnv; actions from a copy of the online net, synced every
SYNC_EVERY gradient steps), n-step returns computed per stream and stored as (s, a, R, s', done,
gamma^k) in one prioritized buffer; the main thread learns, one gradient step per REPLAY_PERIOD
environment steps (all instances together). An instance that stops answering is relaunched
(dcmod/launch_instance.ps1, copies only) and its actor goes on.

Eval: every --eval-every environment steps, each instance runs --eval-episodes greedy segments of a
fixed set (SegmentEnv seeded EVAL_SEED + 100 k, a fresh level load per segment: the same segments
whatever the policy did before; tests/segment_eval.py runs the rule pipeline on them).

Run dir (default fullrun/runs/segment_btr/seed<S>): config.json, episodes.csv, train.log,
resume.pt (net, target, optimizer, counters; not the buffer: run the same command again to go on,
the buffer refills), eval_<step>.pt, final.pt.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from baselines.agents import munchausen_iqn_target, quantile_huber_loss  # noqa: E402
from baselines.networks import noisy_modules  # noqa: E402
from baselines.replay import SumTree  # noqa: E402
from bridge import Bridge, ensure_game  # noqa: E402
from modules.segment_env import SegmentEnv  # noqa: E402
from modules.state_iqn import KEYS, StateIQN, load_encoders, to_tensors  # noqa: E402
from modules.state_obs import N_ACTIONS  # noqa: E402

EVAL_SEED = 777
CFG = dict(lr=1e-4, batch_size=64, adam_eps=0.005 / 64, gamma=0.99, n_step=3, grad_clip=10,
           replay_period=2, target_replace=1000, munch_tau=0.03, munch_alpha=0.9, munch_lo=-1.0,
           capacity=200_000, per_alpha=0.2, per_is=0.2, min_sampling=20_000,
           eps_start=1.0, eps_final=0.01, eps_steps=100_000, eps_off=1_000_000, sync_every=100,
           net=dict(feat=512, hidden=256, num_tau=8, n_cos=64, noisy=True, use_prev=True))
FIELDS = ["env_step", "port", "is_eval", "eval_point", "outcome", "steps", "return", "progress", "kills", "dealt",
          "hp_lost", "d0", "target", "level", "level_seed", "gear", "scrolls", "wall_s"]
LAUNCH = os.path.join(ROOT, "dcmod", "launch_instance.ps1")


class Replay:
    """(s, a, R, s', done, discount) with s and s' stored, proportional PER."""

    def __init__(self, cap, alpha, is_exp, obs, seed=0):
        self.cap, self.alpha, self.is_exp = cap, alpha, is_exp
        self.s = {k: np.zeros((cap,) + np.shape(v), np.uint8 if k == "grid" else np.float32) for k, v in obs.items()}
        self.s2 = {k: np.zeros_like(v) for k, v in self.s.items()}
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, bool)
        self.g = np.zeros(cap, np.float32)
        self.tree = SumTree(cap)
        self.t = 0
        self.max_prio = 1.0
        self.rng = np.random.default_rng(seed)
        self.lock = threading.Lock()

    def __len__(self):
        return min(self.t, self.cap)

    def add(self, s, a, R, s2, done, disc):
        with self.lock:
            i = self.t % self.cap
            for k in KEYS:
                self.s[k][i] = s[k]
                self.s2[k][i] = s2[k]
            self.a[i], self.r[i], self.d[i], self.g[i] = a, R, done, disc
            self.tree.update([i], [self.max_prio ** self.alpha])
            self.t += 1

    def sample(self, B):
        with self.lock:
            total = self.tree.total()
            vals = (np.arange(B) + self.rng.uniform(0, 1, B)) * total / B
            idx = self.tree.find(np.minimum(vals, np.nextafter(total, 0)))
            pr = self.tree.get(idx)
            bad = pr <= 0
            if bad.any():
                idx[bad] = self.rng.integers(0, len(self), int(bad.sum()))
                pr = np.maximum(self.tree.get(idx), 1e-12)
            w = (len(self) * pr / total) ** (-self.is_exp)
            out = dict(idx=idx, s={k: v[idx] for k, v in self.s.items()}, s2={k: v[idx] for k, v in self.s2.items()},
                       a=self.a[idx], r=self.r[idx], d=self.d[idx], g=self.g[idx], w=(w / w.max()).astype(np.float32))
        return out

    def update(self, idx, prios):
        with self.lock:
            prios = np.asarray(prios, np.float64) + 1e-6
            self.max_prio = max(self.max_prio, float(prios.max()))
            self.tree.update(idx, prios ** self.alpha)


class NStep:
    """Per-stream n-step returns."""

    def __init__(self, n, gamma, replay):
        self.n, self.gamma, self.rep = n, gamma, replay
        self.q = deque()

    def add(self, s, a, r, s2, term, trunc):
        self.q.append((s, a, r))
        if len(self.q) == self.n:
            self._emit(s2, False)
        if term or trunc:
            while self.q:
                self._emit(s2, term)

    def _emit(self, s_last, term):
        R, g = 0.0, 1.0
        for (_, _, r) in self.q:
            R += g * r
            g *= self.gamma
        s, a, _ = self.q.popleft()
        self.rep.add(s, a, R, s_last, term, g)


class Learner:
    def __init__(self, cfg, device, seed):
        self.cfg, self.device = cfg, device
        torch.manual_seed(seed)
        self.net = StateIQN(**cfg["net"]).to(device)
        self.tgt = StateIQN(**cfg["net"]).to(device)
        self.actor = StateIQN(**cfg["net"]).to(device)
        self.tgt.load_state_dict(self.net.state_dict())
        self.actor.load_state_dict(self.net.state_dict())
        for p in list(self.tgt.parameters()) + list(self.actor.parameters()):
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"])
        self.noisy, self.noisy_tgt, self.noisy_actor = noisy_modules(self.net), noisy_modules(self.tgt), noisy_modules(self.actor)
        self.act_lock = threading.Lock()
        self.grad_steps = 0
        self.rng = np.random.default_rng(seed)

    def eps(self, env_steps):
        c = self.cfg
        if env_steps >= c["eps_off"]:
            return 0.0
        f = min(1.0, env_steps / c["eps_steps"])
        return c["eps_start"] + f * (c["eps_final"] - c["eps_start"])

    @torch.no_grad()
    def act(self, obs, env_steps, greedy=False):
        with self.act_lock:
            for m in self.noisy_actor:
                (m.disable_noise if greedy else m.reset_noise)()
            q = self.actor.qvals(to_tensors(obs, self.device), advantages_only=True)
            a = int(q.argmax(1)[0])
            if not greedy and self.rng.random() < self.eps(env_steps):
                a = int(self.rng.integers(N_ACTIONS))
        return a

    def sync_actor(self):
        with self.act_lock:
            self.actor.load_state_dict(self.net.state_dict())

    def learn(self, b):
        c, d = self.cfg, self.device
        if self.grad_steps % c["target_replace"] == 0:
            self.tgt.load_state_dict(self.net.state_dict())
        for m in self.noisy_tgt:
            m.reset_noise()
        for m in self.noisy:
            m.reset_noise()
        s, s2 = to_tensors(b["s"], d), to_tensors(b["s2"], d)
        a = torch.as_tensor(b["a"], device=d)
        r, done = torch.as_tensor(b["r"], device=d), torch.as_tensor(b["d"], device=d)
        disc, w = torch.as_tensor(b["g"], device=d), torch.as_tensor(b["w"], device=d)
        B, T = a.shape[0], c["net"]["num_tau"]
        with torch.no_grad():
            q_next, _ = self.tgt(s2)
            q_s = self.net.qvals(s)
            targets = munchausen_iqn_target(q_next, q_s, a, r, done, disc, c["munch_tau"], c["munch_alpha"], c["munch_lo"])
        q_k, taus = self.net(s)
        q_exp = q_k.gather(2, a.view(B, 1, 1).expand(B, T, 1))
        td = targets - q_exp
        prios = td.detach().abs().sum(dim=1).mean(dim=1)
        loss = (quantile_huber_loss(td, taus, 1.0) * w.unsqueeze(1)).mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), c["grad_clip"])
        self.opt.step()
        self.grad_steps += 1
        if self.grad_steps % c["sync_every"] == 0:
            self.sync_actor()
        return loss.item(), prios.cpu().numpy(), float(q_s.mean())

    def state_dict(self):
        return dict(net=self.net.state_dict(), tgt=self.tgt.state_dict(), opt=self.opt.state_dict(),
                    grad_steps=self.grad_steps)

    def load_state_dict(self, st):
        self.net.load_state_dict(st["net"])
        self.tgt.load_state_dict(st["tgt"])
        self.opt.load_state_dict(st["opt"])
        self.grad_steps = st["grad_steps"]
        self.sync_actor()


class Shared:
    def __init__(self, env_steps):
        self.env_steps = env_steps
        self.lock = threading.Lock()
        self.stop = False
        self.eval_req = None          # eval point (env step) while an eval is due
        self.eval_done = set()
        self.recent = deque(maxlen=200)
        self.log_lock = threading.Lock()


def connect(port, seed, k, mod_dir, relaunch):
    for attempt in range(3):
        try:
            b = Bridge(port, timeout=120)
            ensure_game(b)
            b.call(cmd="fullstate", on=True)
            b.call(cmd="vsync", on=False)
            return b
        except Exception as e:
            if not relaunch or port == 5555:
                raise
            print(f"[{port}] not answering ({e}): relaunching", flush=True)
            subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", LAUNCH,
                            "-Index", str(port - 5555)] + (["-ModDir", mod_dir] if mod_dir else []), timeout=600)
            time.sleep(30)
    raise RuntimeError(f"[{port}] could not connect")


def actor(k, port, args, L, rep, sh, logw):
    seed = args.seed * 1000 + 100 * k
    b = connect(port, seed, k, args.mod_dir, args.relaunch)
    env = SegmentEnv(b, seed=seed, verbose=False)
    ns = NStep(L.cfg["n_step"], L.cfg["gamma"], rep)
    obs, ret, t0 = None, 0.0, time.perf_counter()
    while not sh.stop:
        try:
            if sh.eval_req is not None and (k, sh.eval_req) not in sh.eval_done:
                point = sh.eval_req
                ev = SegmentEnv(b, seed=EVAL_SEED + 100 * k, verbose=False, episodes_per_level=1)
                for _ in range(args.eval_episodes):
                    o, R, te0 = ev.reset(), 0.0, time.perf_counter()
                    while True:
                        o, r, te, tr, info = ev.step(L.act(o, 0, greedy=True))
                        R += r
                        if te or tr:
                            break
                    logw(dict(info, env_step=sh.env_steps, port=port, is_eval=1, eval_point=point, **{"return": round(R, 3)},
                              wall_s=round(time.perf_counter() - te0, 1)))
                with sh.lock:
                    sh.eval_done.add((k, point))
                env.level = None                  # the eval loaded other levels
                obs = None
                continue
            if obs is None:
                obs, ret, t0 = env.reset(), 0.0, time.perf_counter()
            with sh.lock:
                step = sh.env_steps
            a = L.act(obs, step)
            nxt, r, te, tr, info = env.step(a)
            ns.add(obs, a, r, nxt, te, tr)
            ret += r
            with sh.lock:
                sh.env_steps += 1
            obs = nxt
            if te or tr:
                row = dict(info, env_step=sh.env_steps, port=port, is_eval=0, **{"return": round(ret, 3)},
                           wall_s=round(time.perf_counter() - t0, 1))
                logw(row)
                sh.recent.append(row)
                obs = None
        except Exception as e:                                # the instance died: relaunch, go on
            print(f"[{port}] {type(e).__name__}: {e}", flush=True)
            if sh.stop:
                break
            try:
                b.close()
            except Exception:
                pass
            ns.q.clear()
            b = connect(port, seed, k, args.mod_dir, args.relaunch)
            env = SegmentEnv(b, seed=seed + 7, verbose=False)
            obs = None
    try:
        b.call(cmd="release")
        b.call(cmd="seed", seed=None)
        b.close()
    except Exception:
        pass


def summary(rows):
    if not rows:
        return "-"
    out = {}
    for r in rows:
        out[r["outcome"]] = out.get(r["outcome"], 0) + 1
    m = lambda k: np.mean([float(r[k]) for r in rows])  # noqa: E731
    return (f"n {len(rows)} {out} ret {m('return'):.2f} prog {m('progress'):.2f} kills {m('kills'):.2f} "
            f"hp {m('hp_lost'):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", default="5556,5557,5558,5559")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--init-encoders", default="", help="StatePolicy run dir (final.pt) for the encoders")
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--mod-dir", default=os.path.join(os.environ.get("TEMP", ""), "rlbridge_check"))
    ap.add_argument("--no-relaunch", dest="relaunch", action="store_false")
    ap.add_argument("--min-sampling", type=int, default=CFG["min_sampling"])
    args = ap.parse_args()
    run = args.run_dir or os.path.join(HERE, "runs", "segment_btr", f"seed{args.seed}")
    os.makedirs(run, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(CFG, min_sampling=args.min_sampling)
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(dict(cfg, args=vars(args)), f, indent=1)
    L = Learner(cfg, device, args.seed)
    resume = os.path.join(run, "resume.pt")
    env_steps = 0
    if os.path.exists(resume):
        st = torch.load(resume, map_location=device, weights_only=False)
        L.load_state_dict(st["learner"])
        env_steps = st["env_steps"]
        print(f"resumed at {env_steps} env steps, {L.grad_steps} grad steps", flush=True)
    elif args.init_encoders:
        sd = torch.load(os.path.join(args.init_encoders, "final.pt"), map_location=device, weights_only=False)
        n = load_encoders(L.net, sd.get("net", sd))
        L.tgt.load_state_dict(L.net.state_dict())
        L.sync_actor()
        print(f"encoders from {args.init_encoders}: {n} tensors", flush=True)
    sh = Shared(env_steps)
    ports = [int(p) for p in args.ports.split(",")]

    csv_path = os.path.join(run, "episodes.csv")
    new = not os.path.exists(csv_path)
    f_csv = open(csv_path, "a", newline="", encoding="utf-8")
    w_csv = csv.DictWriter(f_csv, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w_csv.writeheader()

    def logw(row):
        with sh.log_lock:
            w_csv.writerow(row)
            f_csv.flush()

    # buffer shapes from one observation
    probe = dict(hero=np.zeros(16), mobs=np.zeros((8, 33)), shots=np.zeros((6, 8)), grid=np.zeros((4, 11, 21)),
                 prev=np.zeros(N_ACTIONS), goal=np.zeros(L.net.goal[0].in_features))
    rep = Replay(cfg["capacity"], cfg["per_alpha"], cfg["per_is"], probe, seed=args.seed)
    threads = [threading.Thread(target=actor, args=(k, p, args, L, rep, sh, logw), daemon=True)
               for k, p in enumerate(ports)]
    for t in threads:
        t.start()
    t_start, last_print, losses, qs = time.perf_counter(), 0, deque(maxlen=200), deque(maxlen=200)
    next_eval = (env_steps // args.eval_every + 1) * args.eval_every
    learn_from = env_steps + cfg["min_sampling"]          # (re)fill the buffer first
    grad0, step0 = L.grad_steps, env_steps
    try:
        while sh.env_steps < args.steps:
            if not any(t.is_alive() for t in threads):
                raise RuntimeError("all actors died")
            n = sh.env_steps
            if sh.eval_req is not None:
                if all((k, sh.eval_req) in sh.eval_done for k in range(len(ports))):
                    ev = [r for r in _read_eval(csv_path, sh.eval_req)]
                    print(f"EVAL @{sh.eval_req}: {summary(ev)}", flush=True)
                    torch.save(dict(net=L.net.state_dict()), os.path.join(run, f"eval_{sh.eval_req}.pt"))
                    sh.eval_req = None
                else:
                    time.sleep(0.05)
                    continue
            if n >= next_eval:
                sh.eval_req = next_eval
                next_eval += args.eval_every
                torch.save(dict(learner=L.state_dict(), env_steps=n), resume)
                continue
            due = (n - learn_from) // cfg["replay_period"] - (L.grad_steps - grad0) if n >= learn_from else 0
            if due <= 0 or len(rep) < cfg["batch_size"]:
                time.sleep(0.002)
                continue
            b = rep.sample(cfg["batch_size"])
            loss, prios, q = L.learn(b)
            rep.update(b["idx"], prios)
            losses.append(loss)
            qs.append(q)
            if n - last_print >= 10_000:
                last_print = n
                el = time.perf_counter() - t_start
                print(f"step {n} grad {L.grad_steps} eps {L.eps(n):.3f} loss {np.mean(losses):.3f} q {np.mean(qs):.2f} "
                      f"sps {(n - step0) / el:.0f} | {summary(list(sh.recent)[-100:])}", flush=True)
            if L.grad_steps % 5000 == 0:
                torch.save(dict(learner=L.state_dict(), env_steps=n), resume)
    finally:
        sh.stop = True
        for t in threads:
            t.join(timeout=60)
        torch.save(dict(learner=L.state_dict(), env_steps=sh.env_steps), resume)
        torch.save(dict(net=L.net.state_dict()), os.path.join(run, "final.pt"))
        f_csv.close()


def _read_eval(path, point):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["is_eval"] == "1" and r["eval_point"] == str(point)]


if __name__ == "__main__":
    main()
