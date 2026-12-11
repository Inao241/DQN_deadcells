"""Policy / value network over the structured observation (modules/state_obs.py), and loading it.

Entities are encoded one by one with a shared MLP and pooled (masked max + mean: any number and
order of mobs / shots), the terrain patch with a small conv net, the hero and the previous action
with linear layers; a shared trunk feeds the policy logits (21 joint actions) and the value.

    pol = load_state_policy("fullrun/runs/mobs_ppo/seed0")       # config.json + final.pt
    a = pol.greedy(obs)                                           # obs: one observation dict
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn

from modules.state_obs import GRID_H, GRID_W, HERO_DIM, MOB_DIM, N_ACTIONS, SHOT_DIM

KEYS = ("hero", "mobs", "shots", "grid", "prev")


def _pool(x, mask):
    """x (B, N, D), mask (B, N) -> (B, 2D): max and mean over the present entities (0 if none)."""
    m = mask.unsqueeze(-1)
    mx = torch.where(m > 0, x, torch.full_like(x, -1e9)).max(dim=1).values
    mx = torch.where(mask.sum(1, keepdim=True) > 0, mx, torch.zeros_like(mx))
    mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
    return torch.cat([mx, mean], dim=1)


class StatePolicy(nn.Module):
    def __init__(self, n_actions=N_ACTIONS, width=256, use_prev=True):
        """use_prev=False: the previous action is not an input (zeroed). Cloned from the rule, the
        net otherwise learns "repeat the last action" (right 65 % of the time) and, acting itself,
        keeps walking one way."""
        super().__init__()
        self.use_prev = use_prev
        self.hero = nn.Sequential(nn.Linear(HERO_DIM, 64), nn.ReLU())
        self.mob = nn.Sequential(nn.Linear(MOB_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.shot = nn.Sequential(nn.Linear(SHOT_DIM, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.grid = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
                                  nn.Flatten())
        gdim = 32 * ((GRID_H - 3) // 2 + 1) * ((GRID_W - 3) // 2 + 1)
        self.grid_fc = nn.Sequential(nn.Linear(gdim, 128), nn.ReLU())
        din = 64 + 2 * 128 + 2 * 64 + 128 + n_actions
        self.trunk = nn.Sequential(nn.Linear(din, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.pi = nn.Linear(width, n_actions)
        self.v = nn.Linear(width, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, o):
        mobs, shots = o["mobs"], o["shots"]
        z = torch.cat([self.hero(o["hero"]), _pool(self.mob(mobs), mobs[..., 0]), _pool(self.shot(shots), shots[..., 0]),
                       self.grid_fc(self.grid(o["grid"])), o["prev"] if self.use_prev else torch.zeros_like(o["prev"])],
                      dim=1)
        h = self.trunk(z)
        return self.pi(h), self.v(h).squeeze(-1)


def to_tensors(obs, device):
    """One observation dict or a batched one -> dict of float tensors with a batch axis."""
    out = {}
    for k in KEYS:
        a = np.asarray(obs[k], dtype=np.float32)
        t = torch.from_numpy(a).to(device)
        out[k] = t.unsqueeze(0) if a.ndim == {"hero": 1, "mobs": 2, "shots": 2, "grid": 3, "prev": 1}[k] else t
    return out


class StatePolicyRunner:
    """Greedy / sampled actions of a StatePolicy, one observation at a time."""

    def __init__(self, net, device):
        self.net, self.device = net, device

    @torch.no_grad()
    def greedy(self, obs, *_):
        logits, _ = self.net(to_tensors(obs, self.device))
        return int(logits.argmax(1)[0])


_cache = {}


def load_state_policy(run_dir, checkpoint="final.pt", device=None):
    key = (run_dir, checkpoint)
    if key not in _cache:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
        net = StatePolicy(width=cfg.get("width", 256), use_prev=not cfg.get("no_prev", False)).to(device)
        st = torch.load(os.path.join(run_dir, checkpoint), map_location=device, weights_only=False)
        net.load_state_dict(st["net"] if "net" in st else st)
        net.eval()
        _cache[key] = StatePolicyRunner(net, device)
    return _cache[key]
