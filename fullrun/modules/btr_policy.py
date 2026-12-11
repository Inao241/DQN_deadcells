"""BTR policies (baselines/agents.BTRAgent nets) as L1 modules: load a checkpoint, act greedily.

    pol = load_btr(run_dir)                  # run_dir with config.json + final.pt (train.py layout)
    a = pol.greedy(frames_u8, hp)            # frames (4, 128, 128) uint8, hp (2,) float -> joint action

The observation is the boss env's (baselines/game_env.py): 4 consecutive 128x128 gray frames of the
mod's crop, as uint8, plus 2 floats; joint action = move * 5 + action (lib/mod_env.ModSession.segments,
plus the skill actions of the mob env, modules/mob_env.py). The number of actions is read from the
checkpoint, so boss (15) and mob (21) nets load the same way.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_cache = {}


def fight_module(run_dir, checkpoint="final.pt"):
    """The FightMobs module of a trained run: fight(b, **kw) -> result. A train_mobs_ppo.py run
    (config "obs": "state") -> fight_mobs_state; a train_mobs.py run (BTR, pixels) -> fight_mobs_btr."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("obs") == "state":
        from modules.fight_mobs_state import fight_mobs_state
        from modules.state_policy import load_state_policy
        pol = load_state_policy(run_dir, checkpoint)
        return lambda b, **kw: fight_mobs_state(b, pol, **kw)
    from modules.fight_mobs_btr import fight_mobs_btr
    pol = load_btr(run_dir, checkpoint)
    return lambda b, **kw: fight_mobs_btr(b, pol, **kw)


def net_kwargs(algo_cfg):
    keys = ("model_size", "spectral", "noisy", "maxpool_size", "num_tau", "n_cos", "linear_size", "dueling")
    return {k: algo_cfg[k] for k in keys}


def n_actions_of(state_dict):
    return state_dict["head.advantage.2.weight_mu"].shape[0] if "head.advantage.2.weight_mu" in state_dict \
        else [v for k, v in state_dict.items() if k.startswith("head.") and k.endswith("weight_mu")][-1].shape[0]


class BTRPolicy:
    def __init__(self, net, device):
        self.net, self.device = net, device

    def greedy(self, frames, hp):
        import torch
        from baselines.networks import noisy_modules
        with torch.no_grad():
            for m in noisy_modules(self.net):
                m.disable_noise()
            f = torch.as_tensor(np.asarray(frames), device=self.device).unsqueeze(0)
            h = torch.as_tensor(np.asarray(hp, dtype=np.float32), device=self.device).unsqueeze(0)
            return int(self.net.qvals(f, h, advantages_only=True).argmax(1)[0])


def load_btr(run_dir, checkpoint="final.pt", device=None):
    """BTRPolicy of a train.py run dir (config.json for the net's shape), cached."""
    import torch
    from baselines.networks import ImpalaIQN
    key = (run_dir, checkpoint)
    if key not in _cache:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
        st = torch.load(os.path.join(run_dir, checkpoint), map_location="cpu", weights_only=False)
        sd = st["net"] if "net" in st else st
        net = ImpalaIQN(n_actions_of(sd), **net_kwargs(cfg["algo_cfg"])).to(device)
        net.load_state_dict(sd)
        net.eval()
        _cache[key] = BTRPolicy(net, device)
    return _cache[key]
