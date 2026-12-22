"""The forward (noising) process and the training loss.

No network appears in this file. That is deliberate: everything here can be
tested on its own, which is what tests/test_diffusion.py does.

Representation: a molecule is coordinates x (B,N,3) plus one-hot atom types
h (B,N,K). Both are diffused. Coordinates are noised inside the zero
centre-of-mass subspace -- the noise itself is centred before it is added --
so a noised molecule is still centred and translation invariance still holds.
Treating one-hot types as continuous values is a known simplification; proper
categorical diffusion is a later upgrade.
"""

from __future__ import annotations

import math

import torch

from .data import center


def cosine_alpha_bar(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative alpha schedule. Behaves better than linear on small molecules."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    alpha_bar = alpha_bar.clamp(1e-5, 0.99999)
    return alpha_bar.float()


class Diffusion:
    def __init__(self, timesteps: int = 1000, device: str = "cpu"):
        self.T = timesteps
        ab = cosine_alpha_bar(timesteps).to(device)
        self.alpha_bar = ab[1:]                      # index t-1 holds alpha_bar_t
        self.alpha_bar_prev = ab[:-1]
        self.alpha = self.alpha_bar / self.alpha_bar_prev
        self.beta = (1 - self.alpha).clamp(1e-8, 0.999)
        self.device = device

    def _gather(self, arr: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Pick per-sample schedule values and shape them for broadcasting."""
        return arr.to(t.device)[t].view(-1, 1, 1)

    def sample_noise(self, x: torch.Tensor, h: torch.Tensor, mask: torch.Tensor):
        """Noise for coordinates is centred; noise for types is not."""
        eps_x = center(torch.randn_like(x), mask)
        eps_h = torch.randn_like(h) * mask.unsqueeze(-1)
        return eps_x, eps_h

    def q_sample(self, x0, h0, t, eps_x, eps_h, mask):
        """Jump straight to timestep t in closed form."""
        ab = self._gather(self.alpha_bar, t)
        a, b = ab.sqrt(), (1 - ab).sqrt()
        xt = (a * x0 + b * eps_x) * mask.unsqueeze(-1)
        ht = (a * h0 + b * eps_h) * mask.unsqueeze(-1)
        return center(xt, mask), ht

    def q_step(self, x, h, t, mask):
        """Add exactly one step of noise. Only used to verify q_sample."""
        beta = self._gather(self.beta, t)
        eps_x = center(torch.randn_like(x), mask)
        eps_h = torch.randn_like(h) * mask.unsqueeze(-1)
        a = (1 - beta).sqrt()
        xt = center((a * x + beta.sqrt() * eps_x) * mask.unsqueeze(-1), mask)
        ht = (a * h + beta.sqrt() * eps_h) * mask.unsqueeze(-1)
        return xt, ht

    def loss(self, model, x0, h0, mask):
        """Draw a random timestep per molecule, noise, predict, compare."""
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        eps_x, eps_h = self.sample_noise(x0, h0, mask)
        xt, ht = self.q_sample(x0, h0, t, eps_x, eps_h, mask)

        pred_x, pred_h = model(xt, ht, t, mask)

        m = mask.unsqueeze(-1).to(x0.dtype)
        n = m.sum().clamp(min=1)
        loss_x = (((pred_x - eps_x) ** 2) * m).sum() / (n * x0.shape[-1])
        loss_h = (((pred_h - eps_h) ** 2) * m).sum() / (n * h0.shape[-1])
        return loss_x + loss_h, {"loss_x": loss_x.item(), "loss_h": loss_h.item()}
