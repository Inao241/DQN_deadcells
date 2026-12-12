"""BTR's Q network (IQN quantiles, dueling, noisy heads) over the structured observation plus the
segment goal (modules/segment_env.py): the route-segment policy.

The encoders are modules/state_policy.StatePolicy's (entities one by one with a shared MLP, masked
max + mean pooled; the terrain patch with a small conv net) plus an MLP for the goal; their weights
can be taken from a StatePolicy (e.g. the cloned FightMobs rule: train_mobs_bc.py) with
load_encoders.

    net = StateIQN()
    q, taus = net(obs_tensors)            # (B, num_tau, A), (B, num_tau, 1)
    pol = load_segment_policy(run_dir)    # greedy actions: pol.greedy(obs)
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.networks import Dueling, FactorizedNoisyLinear, noisy_modules  # noqa: F401
from modules.segment_env import GOAL_DIM
from modules.state_obs import GRID_H, GRID_W, HERO_DIM, MOB_DIM, N_ACTIONS, SHOT_DIM
from modules.state_policy import _pool

KEYS = ("hero", "mobs", "shots", "grid", "prev", "goal")
NDIM = {"hero": 1, "mobs": 2, "shots": 2, "grid": 3, "prev": 1, "goal": 1}
SHAPES = {"hero": (HERO_DIM,), "mobs": None, "shots": None, "grid": (4, GRID_H, GRID_W), "prev": (N_ACTIONS,),
          "goal": (GOAL_DIM,)}


class StateIQN(nn.Module):
    def __init__(self, n_actions=N_ACTIONS, feat=512, hidden=256, num_tau=8, n_cos=64, noisy=True, use_prev=True):
        super().__init__()
        self.n_actions, self.num_tau, self.n_cos, self.feat = n_actions, num_tau, n_cos, feat
        self.use_prev = use_prev
        self.hero = nn.Sequential(nn.Linear(HERO_DIM, 64), nn.ReLU())
        self.mob = nn.Sequential(nn.Linear(MOB_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.shot = nn.Sequential(nn.Linear(SHOT_DIM, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.grid = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
                                  nn.Flatten())
        gdim = 32 * ((GRID_H - 3) // 2 + 1) * ((GRID_W - 3) // 2 + 1)
        self.grid_fc = nn.Sequential(nn.Linear(gdim, 128), nn.ReLU())
        self.goal = nn.Sequential(nn.Linear(GOAL_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        din = 64 + 2 * 128 + 2 * 64 + 128 + 128 + n_actions
        self.trunk = nn.Sequential(nn.Linear(din, feat), nn.ReLU())
        self.register_buffer("pis", torch.tensor([np.pi * i for i in range(n_cos)], dtype=torch.float32).view(1, 1, n_cos))
        self.cos_embedding = nn.Linear(n_cos, feat)
        lin = FactorizedNoisyLinear if noisy else nn.Linear
        self.head = Dueling(nn.Sequential(lin(feat, hidden), nn.ReLU(), lin(hidden, 1)),
                            nn.Sequential(lin(feat, hidden), nn.ReLU(), lin(hidden, n_actions)))

    def embed(self, o):
        mobs, shots = o["mobs"], o["shots"]
        prev = o["prev"] if self.use_prev else torch.zeros_like(o["prev"])
        z = torch.cat([self.hero(o["hero"]), _pool(self.mob(mobs), mobs[..., 0]), _pool(self.shot(shots), shots[..., 0]),
                       self.grid_fc(self.grid(o["grid"])), self.goal(o["goal"]), prev], dim=1)
        return self.trunk(z)

    def forward(self, o, advantages_only=False, num_tau=None):
        T = num_tau or self.num_tau
        x = self.embed(o)
        B = x.shape[0]
        taus = torch.rand(B, T, 1, device=x.device)
        cos = torch.cos(taus * self.pis).view(B * T, self.n_cos)
        cos_x = F.relu(self.cos_embedding(cos)).view(B, T, self.feat)
        x = (x.unsqueeze(1) * cos_x).view(B * T, self.feat)
        out = self.head(x, advantages_only=advantages_only)
        return out.view(B, T, self.n_actions), taus

    def qvals(self, o, advantages_only=False):
        q, _ = self.forward(o, advantages_only)
        return q.mean(dim=1)


def load_encoders(net, state_policy_sd):
    """Copy the hero / mob / shot / grid encoders of a StatePolicy state dict into net."""
    own = net.state_dict()
    n = 0
    for k, v in state_policy_sd.items():
        if k.split(".")[0] in ("hero", "mob", "shot", "grid", "grid_fc") and k in own and own[k].shape == v.shape:
            own[k] = v
            n += 1
    net.load_state_dict(own)
    return n


def to_tensors(obs, device):
    """One observation dict or a batched one -> dict of float tensors with a batch axis."""
    out = {}
    for k in KEYS:
        a = np.asarray(obs[k])
        t = torch.from_numpy(a).to(device).float()
        out[k] = t.unsqueeze(0) if a.ndim == NDIM[k] else t
    return out


class SegmentPolicy:
    """Greedy actions of a StateIQN (noise off)."""

    def __init__(self, net, device):
        self.net, self.device = net, device
        for m in noisy_modules(net):
            m.disable_noise()

    @torch.no_grad()
    def greedy(self, obs, *_):
        return int(self.net.qvals(to_tensors(obs, self.device), advantages_only=True).argmax(1)[0])


def load_segment_policy(run_dir, checkpoint="final.pt", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    net = StateIQN(**cfg.get("net", {})).to(device)
    st = torch.load(os.path.join(run_dir, checkpoint), map_location=device, weights_only=False)
    net.load_state_dict(st["net"] if "net" in st else st)
    net.eval()
    return SegmentPolicy(net, device)
