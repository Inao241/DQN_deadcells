"""Networks for the new baselines. Input everywhere: frames uint8-valued (B, 4, 128, 128)
(divided by 255 inside, as in BTR / SB3) + the 2 HP fractions (B, 2), concatenated to the
flattened conv features before the first linear layer - the same place the paper's agent
(model.py) puts them.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- Nature DQN
class NatureQNet(nn.Module):
    """Mnih et al. 2015: conv 32x8/4, 64x4/2, 64x3/1, fc 512, linear out. On 128x128 input
    the conv output is 64 x 12 x 12 = 9216 (+2 HP inputs)."""

    def __init__(self, n_actions, in_ch=4, hp_dim=2, frame_hw=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch, frame_hw, frame_hw)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n + hp_dim, 512), nn.ReLU(), nn.Linear(512, n_actions))

    def forward(self, frames, hp):
        x = self.conv(frames.float() / 255.0)
        return self.fc(torch.cat([x, hp], dim=1))


# --------------------------------------------------------------------------- BTR
# Ported from github.com/VIPTankz/BTR networks.py (FactorizedNoisyLinear, Dueling,
# ImpalaCNNResidual, ImpalaCNNBlock, ImpalaCNNLargeIQN) with the defaults main.py uses:
# model_size 2, spectral norm on the residual convs, adaptive max-pool 6x6, linear 512,
# 8 taus, 64 cos embeddings, dueling, factorised noisy linear layers (sigma_0 0.5), ReLU.
# Only change: the 2 HP inputs are concatenated to the pooled conv features (so the cos
# embedding and the first dueling layers are 2 inputs wider).

class FactorizedNoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma_0=0.5):
        super().__init__()
        self.in_features, self.out_features, self.sigma_0 = in_features, out_features, sigma_0
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))
        self.reset_parameters()
        self.reset_noise()
        self.disable_noise()  # as in BTR: noise is off until reset_noise() is called

    @torch.no_grad()
    def reset_parameters(self):
        scale = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight_mu, -scale, scale)
        nn.init.uniform_(self.bias_mu, -scale, scale)
        nn.init.constant_(self.weight_sigma, self.sigma_0 * scale)
        nn.init.constant_(self.bias_sigma, self.sigma_0 * scale)

    @torch.no_grad()
    def _get_noise(self, size):
        noise = torch.randn(size, device=self.weight_mu.device)
        return noise.sign().mul_(noise.abs().sqrt_())

    @torch.no_grad()
    def reset_noise(self):
        eps_in, eps_out = self._get_noise(self.in_features), self._get_noise(self.out_features)
        self.weight_epsilon.copy_(eps_out.outer(eps_in))
        self.bias_epsilon.copy_(eps_out)

    @torch.no_grad()
    def disable_noise(self):
        self.weight_epsilon[:] = 0
        self.bias_epsilon[:] = 0

    def forward(self, x):
        return F.linear(x, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                        self.bias_mu + self.bias_sigma * self.bias_epsilon)


class Dueling(nn.Module):
    def __init__(self, value_branch, advantage_branch):
        super().__init__()
        self.value_branch, self.advantage_branch = value_branch, advantage_branch

    def forward(self, x, advantages_only=False):
        adv = self.advantage_branch(x)
        if advantages_only:
            return adv
        v = self.value_branch(x)
        return v + (adv - adv.mean(dim=1, keepdim=True))


class ImpalaCNNResidual(nn.Module):
    def __init__(self, depth, norm_func):
        super().__init__()
        self.conv_0 = norm_func(nn.Conv2d(depth, depth, 3, 1, padding=1))
        self.conv_1 = norm_func(nn.Conv2d(depth, depth, 3, 1, padding=1))

    def forward(self, x):
        x_ = self.conv_0(F.relu(x))
        x_ = self.conv_1(F.relu(x_))
        return x + x_


class ImpalaCNNBlock(nn.Module):
    def __init__(self, depth_in, depth_out, norm_func):
        super().__init__()
        self.conv = nn.Conv2d(depth_in, depth_out, 3, 1, padding=1)
        self.max_pool = nn.MaxPool2d(3, 2, padding=1)
        self.residual_0 = ImpalaCNNResidual(depth_out, norm_func)
        self.residual_1 = ImpalaCNNResidual(depth_out, norm_func)

    def forward(self, x):
        return self.residual_1(self.residual_0(self.max_pool(self.conv(x))))


class ImpalaIQN(nn.Module):
    def __init__(self, n_actions, in_ch=4, hp_dim=2, model_size=2, spectral=True, noisy=True,
                 maxpool_size=6, num_tau=8, n_cos=64, linear_size=512, dueling=True):
        super().__init__()
        self.n_actions, self.num_tau, self.n_cos = n_actions, num_tau, n_cos
        norm = torch.nn.utils.parametrizations.spectral_norm if spectral else (lambda m: m)
        c1, c2 = int(16 * model_size), int(32 * model_size)
        self.conv = nn.Sequential(ImpalaCNNBlock(in_ch, c1, norm), ImpalaCNNBlock(c1, c2, norm),
                                  ImpalaCNNBlock(c2, c2, norm), nn.ReLU())
        self.pool = nn.AdaptiveMaxPool2d((maxpool_size, maxpool_size))
        self.feat = c2 * maxpool_size * maxpool_size + hp_dim     # 2304 + 2
        self.register_buffer("pis", torch.tensor([np.pi * i for i in range(n_cos)], dtype=torch.float32).view(1, 1, n_cos))
        self.cos_embedding = nn.Linear(n_cos, self.feat)
        lin = FactorizedNoisyLinear if noisy else nn.Linear
        self.dueling = dueling
        if dueling:
            self.head = Dueling(nn.Sequential(lin(self.feat, linear_size), nn.ReLU(), lin(linear_size, 1)),
                                nn.Sequential(lin(self.feat, linear_size), nn.ReLU(), lin(linear_size, n_actions)))
        else:
            self.head = nn.Sequential(lin(self.feat, linear_size), nn.ReLU(), lin(linear_size, n_actions))

    def forward(self, frames, hp, advantages_only=False, num_tau=None):
        """-> quantiles (B, num_tau, A), taus (B, num_tau, 1)"""
        T = num_tau or self.num_tau
        B = frames.shape[0]
        x = self.pool(self.conv(frames.float() / 255.0)).view(B, -1)
        x = torch.cat([x, hp], dim=1)
        taus = torch.rand(B, T, 1, device=frames.device)
        cos = torch.cos(taus * self.pis).view(B * T, self.n_cos)
        cos_x = F.relu(self.cos_embedding(cos)).view(B, T, self.feat)
        x = (x.unsqueeze(1) * cos_x).view(B * T, self.feat)
        out = self.head(x, advantages_only=advantages_only) if self.dueling else self.head(x)
        return out.view(B, T, self.n_actions), taus

    def qvals(self, frames, hp, advantages_only=False):
        q, _ = self.forward(frames, hp, advantages_only)
        return q.mean(dim=1)


def noisy_modules(net):
    return [m for m in net.modules() if isinstance(m, FactorizedNoisyLinear)]
