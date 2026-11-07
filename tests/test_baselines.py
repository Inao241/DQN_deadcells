"""Unit tests for the parts of the baselines that are easiest to get wrong.

    python -m pytest tests -q
"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import torch

from baselines.replay import NStepReplay, SumTree


def obs(v):
    return {"frames": np.full((4, 128, 128), v, np.uint8), "hp": np.array([v / 100, 1.0], np.float32)}


def sample_all(buf, idx):
    """n-step targets of the given ring indices (bypasses random sampling)."""
    out = {}
    for i in idx:
        R, j, done, disc, fin = buf._nstep(i)
        nxt = fin[0][0, 0, 0] if fin is not None else buf.frames[j][0, 0, 0]
        out[i] = (round(R, 6), bool(done), round(disc, 6), int(nxt))
    return out


# --------------------------------------------------------------------------- n-step returns
def test_nstep_middle_of_episode():
    g = 0.9
    buf = NStepReplay(100, n=3, gamma=g)
    for t in range(6):                                  # s_t frames = t, reward = t + 1
        buf.add(obs(t), 0, t + 1, False, False, obs(t + 1))
    # t=0: 1 + .9*2 + .81*3, bootstrap s_3 with gamma^3
    assert sample_all(buf, [0])[0] == (round(1 + g * 2 + g * g * 3, 6), False, round(g ** 3, 6), 3)
    # only t=0..2 are sampleable: t=3 needs s_6, which is not stored yet
    assert buf.n_sampleable() == 3
    assert buf.tree.get([3, 4, 5]).sum() == 0


def test_nstep_termination_inside_chain():
    g = 0.5
    buf = NStepReplay(100, n=3, gamma=g)
    buf.add(obs(0), 0, 1.0, False, False, obs(1))
    buf.add(obs(1), 0, 2.0, True, False, obs(2))         # dies at t=1
    r = sample_all(buf, [0, 1])
    assert r[0][:2] == (1 + g * 2, True)                 # no bootstrap past the terminal
    assert r[1][:2] == (2.0, True)
    assert buf.n_sampleable() == 2                       # episode end commits everything


def test_nstep_truncation_bootstraps_with_gamma_k():
    g = 0.5
    buf = NStepReplay(100, n=3, gamma=g)
    buf.add(obs(0), 0, 1.0, False, False, obs(1))
    buf.add(obs(1), 0, 2.0, False, True, obs(42))        # time limit / budget after t=1
    r = sample_all(buf, [0, 1])
    assert r[0] == (1 + g * 2, False, g ** 2, 42)         # bootstrap from the final state, gamma^2
    assert r[1] == (2.0, False, g, 42)


def test_nstep_cut_and_next_episode_not_mixed():
    g = 0.5
    buf = NStepReplay(100, n=3, gamma=g)
    buf.add(obs(0), 0, 1.0, False, False, obs(1))
    buf.add(obs(1), 0, 1.0, False, False, obs(2))
    buf.cut(obs(2))                                      # invalid step (glitch): not stored
    buf.add(obs(50), 0, 7.0, False, False, obs(51))      # next episode
    r = sample_all(buf, [0, 1])
    assert r[0] == (1.5, False, 0.25, 2)                 # stops at the cut, never reaches episode 2
    assert r[1] == (1.0, False, 0.5, 2)


def test_nstep_one_step_is_plain_td():
    buf = NStepReplay(10, n=1, gamma=0.99)
    buf.add(obs(0), 3, 1.0, False, False, obs(1))
    assert buf.n_sampleable() == 0                       # s_1 not stored yet
    buf.add(obs(1), 3, 2.0, False, False, obs(2))
    assert sample_all(buf, [0])[0] == (1.0, False, 0.99, 1)


def test_ring_overwrite():
    buf = NStepReplay(4, n=2, gamma=0.5)
    for t in range(10):
        buf.add(obs(t), 0, 1.0, t == 9, False, obs(t + 1))
    assert len(buf) == 4
    b = buf.sample(64)
    assert set(b["frames"][:, 0, 0, 0]) <= {6, 7, 8, 9}  # only the 4 newest transitions survive
    assert (buf.tree.get(np.arange(4)) > 0).all()


def test_sumtree_proportional():
    t = SumTree(5)
    t.update(np.arange(5), np.array([1, 0, 3, 0, 6], float))
    assert t.total() == 10
    rng = np.random.default_rng(0)
    idx = t.find(rng.uniform(0, 10, 20000))
    freq = np.bincount(idx, minlength=5) / 20000
    assert freq[1] == 0 and freq[3] == 0
    assert np.allclose(freq[[0, 2, 4]], [0.1, 0.3, 0.6], atol=0.02)


def test_per_weights_and_priority_update():
    buf = NStepReplay(16, n=1, gamma=0.9, prioritized=True, alpha=0.5, is_exponent=0.5, seed=0)
    for t in range(9):
        buf.add(obs(t), 0, 0.0, t == 8, False, obs(t + 1))
    buf.update_priorities(np.array([0]), np.array([99.0]))
    b = buf.sample(2000)
    assert (b["idx"] == 0).mean() > 0.5                   # high priority sampled most
    assert b["weights"].max() == pytest.approx(1.0)
    assert b["weights"][b["idx"] == 0].max() < b["weights"][b["idx"] != 0].min()


# --------------------------------------------------------------------------- IQN / quantile loss
def test_iqn_shapes():
    from baselines.networks import ImpalaIQN
    net = ImpalaIQN(15, num_tau=8)
    q, taus = net(torch.zeros(3, 4, 128, 128), torch.zeros(3, 2))
    assert q.shape == (3, 8, 15) and taus.shape == (3, 8, 1)
    assert ((taus >= 0) & (taus < 1)).all()
    assert net.qvals(torch.zeros(3, 4, 128, 128), torch.zeros(3, 2)).shape == (3, 15)


def test_quantile_huber_loss_matches_bruteforce():
    from baselines.agents import quantile_huber_loss
    torch.manual_seed(0)
    B, T = 4, 8
    pred = torch.randn(B, T, 1)
    target = torch.randn(B, 1, T) * 3
    taus = torch.rand(B, T, 1)
    td = target - pred                                    # (B, T, T)
    assert td.shape == (B, T, T)
    loss = quantile_huber_loss(td, taus)
    assert loss.shape == (B, 1)
    ref = torch.zeros(B, 1)
    for b in range(B):
        for i in range(T):
            for j in range(T):
                u = float(target[b, 0, j] - pred[b, i, 0])
                h = 0.5 * u * u if abs(u) <= 1 else abs(u) - 0.5
                ref[b, 0] += abs(float(taus[b, i, 0]) - (u < 0)) * h / T
    assert torch.allclose(loss, ref, atol=1e-5)
    with pytest.raises(AssertionError):
        quantile_huber_loss(td, taus.squeeze(-1))


def test_quantile_loss_minimised_at_quantile():
    """With one tau, the loss over samples is minimised at the tau-quantile (kappa -> 0 limit
    is the quantile; with kappa=1 and a wide distribution it is close)."""
    from baselines.agents import quantile_huber_loss
    torch.manual_seed(0)
    samples = torch.randn(1, 1, 4000) * 10
    tau = 0.8
    grid = torch.linspace(-20, 20, 801)
    losses = [float(quantile_huber_loss(samples - g.view(1, 1, 1), torch.full((1, 1, 1), tau))) for g in grid]
    best = float(grid[int(np.argmin(losses))])
    assert abs(best - float(torch.quantile(samples, tau))) < 0.8


# --------------------------------------------------------------------------- Munchausen target
def test_munchausen_target_matches_formula():
    from baselines.agents import munchausen_iqn_target
    torch.manual_seed(1)
    B, T, A = 5, 8, 4
    tau, alpha, lo = 0.03, 0.9, -1.0
    q_next = torch.randn(B, T, A)
    q_s = torch.randn(B, A)
    a = torch.randint(0, A, (B,))
    r = torch.randn(B)
    done = torch.tensor([False, True, False, False, True])
    disc = torch.tensor([0.99, 0.99, 0.5, 0.99 ** 3, 0.9])
    out = munchausen_iqn_target(q_next, q_s, a, r, done, disc, tau, alpha, lo)
    assert out.shape == (B, 1, T)
    for b in range(B):
        qs = q_s[b].double()
        log_pi = qs / tau - torch.logsumexp(qs / tau, 0)               # log softmax
        bonus = alpha * float(torch.clamp(tau * log_pi[a[b]], lo, 0))
        qn = q_next[b].mean(0).double()
        pi = torch.softmax(qn / tau, 0)
        log_pi_n = qn / tau - torch.logsumexp(qn / tau, 0)
        for j in range(T):
            soft_v = float((pi * (q_next[b, j].double() - tau * log_pi_n)).sum())
            ref = float(r[b]) + bonus + (0.0 if done[b] else float(disc[b]) * soft_v)
            assert abs(float(out[b, 0, j]) - ref) < 1e-4, (b, j)


def test_munchausen_reduces_to_q_learning():
    """alpha = 0 and a tiny temperature: target = r + gamma^k * Q_next(s', argmax a') per tau."""
    from baselines.agents import munchausen_iqn_target
    torch.manual_seed(2)
    B, T, A = 3, 8, 5
    q_next = torch.randn(B, T, A)
    q_s = torch.randn(B, A)
    a = torch.randint(0, A, (B,))
    r = torch.randn(B)
    done = torch.zeros(B, dtype=torch.bool)
    disc = torch.full((B,), 0.9)
    out = munchausen_iqn_target(q_next, q_s, a, r, done, disc, 1e-4, 0.0, -1.0)
    best = q_next.mean(1).argmax(1)
    ref = r.view(B, 1) + 0.9 * q_next[torch.arange(B), :, best]
    assert torch.allclose(out.squeeze(1), ref, atol=1e-3)


def test_munchausen_bonus_clipped():
    from baselines.agents import munchausen_iqn_target
    q_next = torch.zeros(1, 2, 3)
    q_s = torch.tensor([[100.0, 0.0, 0.0]])               # action 1 is very unlikely: log pi << lo
    out = munchausen_iqn_target(q_next, q_s, torch.tensor([1]), torch.tensor([0.0]),
                                torch.tensor([True]), torch.tensor([0.9]), 0.03, 0.9, -1.0)
    assert torch.allclose(out, torch.full((1, 1, 2), -0.9))   # alpha * lo


# --------------------------------------------------------------------------- misc
def test_joint_action_roundtrip():
    from baselines.game_env import from_joint, to_joint, N_JOINT
    assert N_JOINT == 15
    seen = set()
    for m in range(3):
        for a in range(5):
            j = to_joint(m, a)
            assert from_joint(j) == (m, a)
            seen.add(j)
    assert seen == set(range(15))


def test_dqn_loss_target():
    from baselines.agents import dqn_loss
    from baselines.networks import NatureQNet

    class Const(torch.nn.Module):
        def __init__(self, vals):
            super().__init__()
            self.v = torch.nn.Parameter(torch.tensor(vals))

        def forward(self, x, hp):
            return self.v.expand(x.shape[0], -1)
    q, tgt = Const([0.0, 0.0]), Const([1.0, 3.0])
    b = dict(frames=np.zeros((2, 4, 8, 8), np.uint8), hp=np.zeros((2, 2), np.float32), action=np.array([0, 1]),
             reward=np.array([1.0, 1.0], np.float32), next_frames=np.zeros((2, 4, 8, 8), np.uint8),
             next_hp=np.zeros((2, 2), np.float32), done=np.array([False, True]), discount=np.array([0.5, 0.5], np.float32))
    loss, td = dqn_loss(q, tgt, b, "cpu")
    assert torch.allclose(td, torch.tensor([2.5, 1.0]))   # 1 + .5 * max(1, 3); terminal: 1
    assert NatureQNet(15)(torch.zeros(2, 4, 128, 128), torch.zeros(2, 2)).shape == (2, 15)
