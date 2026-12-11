"""Off-policy agents driven by train.py's loop (PPO is SB3, see baselines/ppo_sb3.py).

Interface (all agents):
    act(obs, info, step)           -> joint action, with the agent's own exploration
    greedy(obs, info)              -> joint action for evaluation (no epsilon / noise)
    observe(obs, info, a, r, terminated, truncated, next_obs, next_info)   valid steps only
    cut(next_obs, next_info)       the episode ended on an invalid step / quit (no transition)
    update(step)                   called once after every training env step; learns if due
    state_dict() / load_state_dict()   everything needed to resume
"""
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ablation_common as C
from baselines.game_env import N_JOINT, from_joint, to_joint
from baselines.networks import ImpalaIQN, NatureQNet, noisy_modules
from baselines.replay import NStepReplay


def _t(x, device, dtype=None):
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


def _obs_batch(obs, device):
    return (_t(obs["frames"], device).unsqueeze(0), _t(obs["hp"], device, torch.float32).unsqueeze(0))


def fake_batch(batch):
    """A replay-sample-shaped batch of zeros (for warmup only)."""
    z = np.zeros
    return dict(idx=z(batch, dtype=np.int64), frames=z((batch, 4, 128, 128), np.uint8), hp=z((batch, 2), np.float32),
                action=z(batch, dtype=np.int64), reward=z(batch, np.float32), next_frames=z((batch, 4, 128, 128), np.uint8),
                next_hp=z((batch, 2), np.float32), done=z(batch, dtype=bool), discount=np.full(batch, 0.99, np.float32),
                weights=np.ones(batch, np.float32))


def dry_run(modules, fn, n=3):
    """Run fn() n times (real action selection + gradient steps on dummy data), then put
    every module / optimizer and all RNGs back exactly as they were. Every agent does this
    once before the game starts (train.py calls agent.warmup()), so CUDA / cuDNN / optimizer
    initialisation is not a latency spike in the first episodes."""
    import ablation_common as C
    snap = {k: copy.deepcopy(m.state_dict()) for k, m in modules.items()}
    rng = C.rng_state()
    for _ in range(n):
        fn()
    for k, m in modules.items():
        m.load_state_dict(snap[k])
    C.set_rng_state(rng)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def frac_of_budget(cfg, key, budget):
    """Schedules given as "<key>_frac" are a fraction of the env-step budget."""
    if key + "_frac" in cfg:
        return int(round(float(cfg[key + "_frac"]) * budget))
    return int(cfg[key])


# =========================================================================== random
class RandomAgent:
    """Uniform over the 15 joint actions (= uniform move x uniform action)."""

    def __init__(self, cfg, budget, device, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, info, step):
        return int(self.rng.integers(N_JOINT))

    greedy = lambda self, obs, info: self.act(obs, info, None)  # noqa: E731  (its "greedy" policy is itself)

    def observe(self, *a, **k):
        pass

    def cut(self, *a, **k):
        pass

    def update(self, step):
        return None

    def warmup(self):
        pass

    def state_dict(self):
        return dict(rng=self.rng.bit_generator.state)

    def load_state_dict(self, st):
        self.rng.bit_generator.state = st["rng"]


# =========================================================================== Nature DQN
def dqn_loss(q_net, tgt_net, b, device):
    """Huber(Q(s,a), r + gamma^k (1-done) max_a' Q_tgt(s',a')). Returns (loss, |td|)."""
    s, hp = _t(b["frames"], device), _t(b["hp"], device)
    s2, hp2 = _t(b["next_frames"], device), _t(b["next_hp"], device)
    a = _t(b["action"], device)
    r, done, disc = _t(b["reward"], device), _t(b["done"], device), _t(b["discount"], device)
    q = q_net(s, hp).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        y = r + disc * (~done).float() * tgt_net(s2, hp2).max(1).values
    return F.smooth_l1_loss(q, y), (y - q).abs().detach()


class DQNAgent:
    def __init__(self, cfg, budget, device, seed):
        self.cfg, self.device = cfg, device
        self.rng = np.random.default_rng(seed)
        self.q = NatureQNet(N_JOINT).to(device)
        self.tgt = NatureQNet(N_JOINT).to(device)
        self.tgt.load_state_dict(self.q.state_dict())
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        o = cfg["optimizer"]
        self.opt = torch.optim.RMSprop(self.q.parameters(), lr=o["lr"], alpha=o["alpha"], eps=o["eps"],
                                       centered=o["centered"], momentum=o.get("momentum", 0.0))
        self.buf = NStepReplay(cfg["replay_capacity"], n=1, gamma=cfg["gamma"], prioritized=False, seed=seed)
        self.learning_starts = max(frac_of_budget(cfg, "learning_starts", budget), cfg["batch_size"])
        self.eps_steps = max(1, frac_of_budget(cfg, "eps_decay_steps", budget))
        self.updates = 0

    def warmup(self):
        obs = fake_batch(1)
        o = dict(frames=obs["frames"][0], hp=obs["hp"][0])

        def fn():
            self.greedy(o, None)
            self._learn_on(fake_batch(self.cfg["batch_size"]))
        dry_run(dict(q=self.q, tgt=self.tgt, opt=self.opt), fn)

    def epsilon(self, step):
        c = self.cfg
        return max(c["eps_final"], c["eps_start"] + (c["eps_final"] - c["eps_start"]) * step / self.eps_steps)

    @torch.no_grad()
    def greedy(self, obs, info):
        return int(self.q(*_obs_batch(obs, self.device)).argmax(1)[0])

    def act(self, obs, info, step):
        if self.rng.random() < self.epsilon(step):
            return int(self.rng.integers(N_JOINT))
        return self.greedy(obs, info)

    def observe(self, obs, info, a, r, term, trunc, next_obs, next_info):
        self.buf.add(obs, a, r, term, trunc, next_obs)

    def cut(self, next_obs, next_info):
        self.buf.cut(next_obs)

    def update(self, step):
        c = self.cfg
        if step % c["target_update_steps"] == 0:      # hard copy, counted in env steps
            self.tgt.load_state_dict(self.q.state_dict())
        if step < self.learning_starts or step % c["train_freq"] != 0 or self.buf.n_sampleable() < c["batch_size"]:
            return None
        self.updates += 1
        return self._learn_on(self.buf.sample(c["batch_size"]))

    def _learn_on(self, b):
        loss, _ = dqn_loss(self.q, self.tgt, b, self.device)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return dict(loss=loss.item())

    def state_dict(self):
        return dict(q=self.q.state_dict(), tgt=self.tgt.state_dict(), opt=self.opt.state_dict(),
                    buf=self.buf.state_dict(), rng=self.rng.bit_generator.state, updates=self.updates)

    def load_state_dict(self, st):
        self.q.load_state_dict(st["q"])
        self.tgt.load_state_dict(st["tgt"])
        self.opt.load_state_dict(st["opt"])
        self.buf.load_state_dict(st["buf"])
        self.rng.bit_generator.state = st["rng"]
        self.updates = st["updates"]


# =========================================================================== paper agent ("rainbow")
class PaperAgent:
    """The paper's agent, unchanged: ablation_common.Learner (two factored heads, Double DQN,
    PER, Dueling switchable) + ablation_common.ReplayBuffer, with exactly train_ablation.py's
    exploration (epsilon_at, python `random`), beta schedule and train_every. It reads the
    original float GPU state from info["state"] (so the replay keeps sharing state tensors
    between consecutive transitions like train_ablation.py)."""

    def __init__(self, cfg, budget, device, seed):
        self.cfg = dict(cfg)
        self.learner = C.Learner(self.cfg, device)
        self.buf = C.ReplayBuffer(cfg["capacity"], bool(cfg["per"]), cfg["alpha"], cfg["min_prob"], device)

    def warmup(self):
        L, d = self.learner, self.learner.device
        tmp = C.ReplayBuffer(self.cfg["batch_size"], bool(self.cfg["per"]), self.cfg["alpha"], self.cfg["min_prob"], d)
        st = torch.zeros(4, 128, 128, device=d)
        for _ in range(self.cfg["batch_size"]):
            tmp.append(C.Experience(st, 0, 0, 0.0, False, st, 1.0, 1.0, 1.0, 1.0))
        updates = L.updates

        def fn():
            L.act(st, 1.0, 1.0)
            L.optimize(tmp, 0.4)
        dry_run(dict(action_net=L.action_net, action_tgt=L.action_tgt, move_net=L.move_net, move_tgt=L.move_tgt,
                     action_opt=L.action_opt, move_opt=L.move_opt), fn)
        L.updates = updates

    def greedy(self, obs, info):
        m, a = self.learner.act(info["state"], info["boss_frac"], info["player_frac"])
        return to_joint(m, a)

    def act(self, obs, info, step):
        if random.random() < C.epsilon_at(step, self.cfg):
            return to_joint(random.randint(0, C.N_MOVES - 1), random.randint(0, C.N_ACTIONS - 1))
        return self.greedy(obs, info)

    def observe(self, obs, info, a, r, term, trunc, next_obs, next_info):
        m, act = from_joint(a)
        self.buf.append(C.Experience(info["state"], m, act, r, bool(term), next_info["state"],
                                     info["boss_frac"], next_info["boss_frac"],
                                     info["player_frac"], next_info["player_frac"]))

    def cut(self, next_obs, next_info):
        pass  # 1-step targets: nothing to cut

    def update(self, step):
        if step % self.cfg["train_every"] != 0:
            return None
        return self.learner.optimize(self.buf, C.beta_at(step, self.cfg))

    def state_dict(self):
        return dict(learner=self.learner.full_state(), buf=C.buffer_state(self.buf))

    def load_state_dict(self, st):
        self.learner.load_full_state(st["learner"])
        C.restore_buffer(self.buf, st["buf"])


# =========================================================================== BTR
def quantile_huber_loss(td, taus, kappa=1.0):
    """td: (B, T_pred, T_target) = target_j - pred_i; taus: (B, T_pred, 1).
    Returns the per-sample loss (B, 1): sum over predicted quantiles, mean over targets
    (= BTR Agent.learn_call / Dabney et al. 2018)."""
    assert td.dim() == 3 and taus.shape == td.shape[:2] + (1,), (td.shape, taus.shape)
    huber = torch.where(td.abs() <= kappa, 0.5 * td.pow(2), kappa * (td.abs() - 0.5 * kappa))
    quant = (taus - (td.detach() < 0).float()).abs() * huber / kappa
    return quant.sum(dim=1).mean(dim=1, keepdim=True)


@torch.no_grad()
def munchausen_iqn_target(q_next_tgt, q_s_online, actions, rewards, dones, discount, ent_tau, m_alpha, lo):
    """BTR's Munchausen-IQN target (Agent.learn_call, iqn and munchausen branch).
    q_next_tgt: (B, T, A) target-net quantiles at s'; q_s_online: (B, A) online-net Q at s
    (BTR uses the ONLINE net here); actions (B,); rewards (B,) n-step sums; dones (B,) bool;
    discount (B,) gamma^k. Returns targets (B, 1, T)."""
    q_t_n = q_next_tgt.mean(dim=1)                                           # (B, A)
    logsum = torch.logsumexp((q_t_n - q_t_n.max(1)[0].unsqueeze(-1)) / ent_tau, 1).unsqueeze(-1)
    tau_log_pi_next = (q_t_n - q_t_n.max(1)[0].unsqueeze(-1) - ent_tau * logsum).unsqueeze(1)  # (B,1,A)
    pi_target = F.softmax(q_t_n / ent_tau, dim=1).unsqueeze(1)               # (B,1,A)
    not_done = (~dones).float().view(-1, 1, 1)
    q_target = (discount.view(-1, 1) * (pi_target * (q_next_tgt - tau_log_pi_next) * not_done).sum(2)).unsqueeze(1)
    v_k = q_s_online.max(1)[0].unsqueeze(-1)
    tau_log_pik = q_s_online - v_k - ent_tau * torch.logsumexp((q_s_online - v_k) / ent_tau, 1).unsqueeze(-1)
    addon = tau_log_pik.gather(1, actions.view(-1, 1))                       # (B,1)
    m_reward = (rewards.view(-1, 1) + m_alpha * torch.clamp(addon, min=lo, max=0)).unsqueeze(-1)  # (B,1,1)
    return m_reward + q_target                                               # (B,1,T)


class BTRAgent:
    """Beyond The Rainbow (Clark et al. 2025), ported from github.com/VIPTankz/BTR Agent.py:
    IMPALA(x2)+spectral norm+maxpool 6x6, IQN (8 taus), Munchausen, dueling, noisy nets,
    3-step returns, PER (alpha 0.2), epsilon-greedy for the first half of training,
    hard target copies, Adam(eps = 0.005 / batch), grad-norm clip 10. Non-vectorised: the
    repo's own `--vector 0` preset (lr 5e-5, batch 16, one gradient step per 4 env steps)."""

    def __init__(self, cfg, budget, device, seed):
        self.cfg, self.device, self.budget = cfg, device, budget
        self.rng = np.random.default_rng(seed)
        net_kw = dict(model_size=cfg["model_size"], spectral=cfg["spectral"], noisy=cfg["noisy"],
                      maxpool_size=cfg["maxpool_size"], num_tau=cfg["num_tau"], n_cos=cfg["n_cos"],
                      linear_size=cfg["linear_size"], dueling=cfg["dueling"])
        # n_actions: 15 (the boss env's joint actions) unless the config says otherwise (the
        # full-run agent's mob env, fullrun/modules/mob_env.py, adds two skill keys: 21)
        self.n_actions = int(cfg.get("n_actions", N_JOINT))
        self.net = ImpalaIQN(self.n_actions, **net_kw).to(device)
        self.tgt = ImpalaIQN(self.n_actions, **net_kw).to(device)
        self.tgt.load_state_dict(self.net.state_dict())
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=cfg["adam_eps_times_batch"] / cfg["batch_size"])
        self.buf = NStepReplay(cfg["replay_capacity"], n=cfg["n_step"], gamma=cfg["gamma"], prioritized=cfg["per"],
                               alpha=cfg["per_alpha"], is_exponent=cfg["per_is_exponent"], eps=1e-6, seed=seed)
        self.min_sampling = frac_of_budget(cfg, "min_sampling", budget)
        self.eps_steps = max(1, frac_of_budget(cfg, "eps_steps", budget))
        self.eps_disable_at = frac_of_budget(cfg, "eps_disable", budget)
        self.eps = cfg["eps_start"]
        self.env_steps = 0          # transitions stored (BTR counts env_steps in store_transition)
        self.grad_steps = 0
        self.noisy = noisy_modules(self.net)
        self.noisy_tgt = noisy_modules(self.tgt)

    def warmup(self):
        obs = fake_batch(1)
        o = dict(frames=obs["frames"][0], hp=obs["hp"][0])

        def fn():
            self.act(o, None, 0)
            self.greedy(o, None)
            self._learn_on(fake_batch(self.cfg["batch_size"]), update_prios=False)
        dry_run(dict(net=self.net, tgt=self.tgt, opt=self.opt), fn)

    def _reset_noise(self, mods):
        for m in mods:
            m.reset_noise()

    @torch.no_grad()
    def greedy(self, obs, info):
        for m in self.noisy:
            m.disable_noise()
        q = self.net.qvals(*_obs_batch(obs, self.device), advantages_only=True)
        return int(q.argmax(1)[0])

    @torch.no_grad()
    def act(self, obs, info, step):
        if self.cfg["noisy"]:
            self._reset_noise(self.noisy)
        a = int(self.net.qvals(*_obs_batch(obs, self.device), advantages_only=True).argmax(1)[0])
        c = self.cfg
        if self.env_steps < self.min_sampling or not c["noisy"] or (self.env_steps < self.eps_disable_at and c["eps_disable"]):
            if self.rng.random() < self.eps:
                a = int(self.rng.integers(self.n_actions))
        return a

    def observe(self, obs, info, a, r, term, trunc, next_obs, next_info):
        self.buf.add(obs, a, r, term, trunc, next_obs)
        # BTR's EpsilonGreedy.update_eps (per stored transition)
        c = self.cfg
        self.eps = max(self.eps - (self.eps - c["eps_final"]) / self.eps_steps, c["eps_final"])
        self.env_steps += 1

    def cut(self, next_obs, next_info):
        self.buf.cut(next_obs)

    def update(self, step):
        c = self.cfg
        if step % c["replay_period"] != 0:
            return None
        info = None
        for _ in range(int(c["replay_ratio"])):
            info = self._learn_call()
        return info

    def _learn_call(self):
        c = self.cfg
        if self.env_steps < self.min_sampling or self.buf.n_sampleable() < c["batch_size"]:
            return None
        if c["noisy"]:
            self._reset_noise(self.noisy_tgt)
        if self.grad_steps % c["target_replace_grad_steps"] == 0:
            self.tgt.load_state_dict(self.net.state_dict())
        out = self._learn_on(self.buf.sample(c["batch_size"]))
        self.grad_steps += 1
        return out

    def _learn_on(self, b, update_prios=True):
        c = self.cfg
        d = self.device
        s, hp = _t(b["frames"], d), _t(b["hp"], d)
        s2, hp2 = _t(b["next_frames"], d), _t(b["next_hp"], d)
        a, r = _t(b["action"], d), _t(b["reward"], d)
        done, disc, w = _t(b["done"], d), _t(b["discount"], d), _t(b["weights"], d)
        B, T = c["batch_size"], c["num_tau"]
        with torch.no_grad():
            q_next, _ = self.tgt(s2, hp2)
            q_s = self.net.qvals(s, hp)
            targets = munchausen_iqn_target(q_next, q_s, a, r, done, disc, c["munch_tau"], c["munch_alpha"], c["munch_lo"])
        q_k, taus = self.net(s, hp)
        q_exp = q_k.gather(2, a.view(B, 1, 1).expand(B, T, 1))                # (B, T, 1)
        td = targets - q_exp                                                  # (B, T, T)
        prios = td.detach().abs().sum(dim=1).mean(dim=1)
        loss = quantile_huber_loss(td, taus, 1.0)
        if c["per"]:
            loss = loss * w.unsqueeze(1)
        loss = loss.mean()
        if update_prios:
            self.buf.update_priorities(b["idx"], prios.cpu().numpy())
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), c["grad_clip"])
        self.opt.step()
        return dict(loss=loss.item())

    def state_dict(self):
        return dict(net=self.net.state_dict(), tgt=self.tgt.state_dict(), opt=self.opt.state_dict(),
                    buf=self.buf.state_dict(), rng=self.rng.bit_generator.state, eps=self.eps,
                    env_steps=self.env_steps, grad_steps=self.grad_steps)

    def load_state_dict(self, st):
        self.net.load_state_dict(st["net"])
        self.tgt.load_state_dict(st["tgt"])
        self.opt.load_state_dict(st["opt"])
        self.buf.load_state_dict(st["buf"])
        self.rng.bit_generator.state = st["rng"]
        self.eps, self.env_steps, self.grad_steps = st["eps"], st["env_steps"], st["grad_steps"]


AGENTS = dict(random=RandomAgent, dqn=DQNAgent, rainbow=PaperAgent, btr=BTRAgent)
