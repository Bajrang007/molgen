"""E(3)-equivariant graph network.

Why this is equivariant, in one paragraph:

Every scalar the network computes comes from atom features and SQUARED
DISTANCES between atoms. Distances do not change when you rotate or translate
a molecule, so all scalars are invariant. Positions are only ever updated by
adding RELATIVE vectors (x_i - x_j) multiplied by those invariant scalars.
A rotation applied to the input therefore passes straight through to the
output. Nothing anywhere uses an absolute coordinate -- if you add one, the
equivariance test in tests/ fails, which is the point of that test.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .data import center


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding of the diffusion timestep."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([args.cos(), args.sin()], dim=-1)


class EGNNLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        # Message depends on both atoms' features and their squared distance only.
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        # Produces ONE scalar per pair: how hard j pushes i along (x_i - x_j).
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        # Small init keeps coordinate updates gentle at the start of training.
        nn.init.zeros_(self.coord_mlp[-1].bias)
        nn.init.uniform_(self.coord_mlp[-1].weight, -1e-3, 1e-3)

    def forward(self, h, x, mask):
        B, N, _ = x.shape
        pair_mask = (mask.unsqueeze(1) & mask.unsqueeze(2)).float()
        eye = torch.eye(N, device=x.device, dtype=pair_mask.dtype).unsqueeze(0)
        pair_mask = pair_mask * (1 - eye)                       # no self edges

        diff = x.unsqueeze(2) - x.unsqueeze(1)                  # (B,N,N,3)
        dist2 = (diff ** 2).sum(-1, keepdim=True)               # (B,N,N,1) invariant

        hi = h.unsqueeze(2).expand(-1, -1, N, -1)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1)
        m = self.edge_mlp(torch.cat([hi, hj, dist2], dim=-1))
        m = m * pair_mask.unsqueeze(-1)

        # Feature update: sum of incoming messages.
        agg = m.sum(dim=2)
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        h = h * mask.unsqueeze(-1)

        # Coordinate update: relative vectors scaled by invariant weights.
        # Dividing by (1 + distance) stops long edges from dominating and is
        # the difference between training and coordinates exploding.
        #
        # The EPS inside the square root is not cosmetic. Self-pairs and padded
        # pairs have distance exactly zero, and d/dx sqrt(x) at x=0 is infinite.
        # Masking afterwards does not help: 0 * inf is NaN, so the loss goes
        # NaN within a few dozen steps. This bug is invisible in the forward
        # pass and only appears once gradients flow.
        dist = (dist2 + 1e-8).sqrt()
        w = self.coord_mlp(m) * pair_mask.unsqueeze(-1)
        dx = (diff / (1.0 + dist) * w).sum(dim=2)
        denom = pair_mask.sum(dim=2, keepdim=True).clamp(min=1)
        x = x + dx / denom
        x = center(x, mask)

        return h, x


class EGNNDiffusion(nn.Module):
    def __init__(self, n_types: int, hidden: int = 128, layers: int = 4, time_dim: int = 64):
        super().__init__()
        self.time_dim = time_dim
        self.embed = nn.Linear(n_types + time_dim, hidden)
        self.layers = nn.ModuleList([EGNNLayer(hidden) for _ in range(layers)])
        self.out_h = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_types)
        )

    def forward(self, x, h, t, mask):
        """Returns predicted noise on coordinates and on atom types."""
        temb = timestep_embedding(t, self.time_dim)             # (B, time_dim)
        temb = temb.unsqueeze(1).expand(-1, x.shape[1], -1)
        feat = self.embed(torch.cat([h, temb], dim=-1)) * mask.unsqueeze(-1)

        x_in = x
        for layer in self.layers:
            feat, x = layer(feat, x, mask)

        # The network moves atoms; the displacement IS the predicted noise.
        eps_x = center(x - x_in, mask)
        eps_h = self.out_h(feat) * mask.unsqueeze(-1)
        return eps_x, eps_h
