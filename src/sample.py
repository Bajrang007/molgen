"""The reverse process: turn pure noise into molecules.

Three things this file gets right that are easy to get wrong:
  1. The number of atoms is drawn from the training distribution BEFORE
     denoising starts -- you cannot denoise a cloud without deciding its size.
  2. Sampling is batched. Generating 256 molecules in one reverse loop rather
     than 256 loops is the difference between a usable and unusable sampler.
  3. The coordinate scaling applied in data.py is undone at the end, so the
     molecules come out in real angstroms.
"""

from __future__ import annotations

import numpy as np
import torch

from .data import COORD_SCALE, center
from .diffusion import Diffusion


@torch.no_grad()
def sample(
    model,
    diffusion: Diffusion,
    n_molecules: int,
    atom_histogram: np.ndarray,
    n_types: int,
    device: str = "cpu",
    steps: int | None = None,
    seed: int | None = None,
):
    """Returns (coords, types, mask) as numpy arrays, coordinates in angstroms."""
    if seed is not None:
        torch.manual_seed(seed)

    counts = np.random.choice(len(atom_histogram), size=n_molecules, p=atom_histogram)
    counts = np.clip(counts, 1, None)
    n_max = int(counts.max())

    mask = torch.zeros(n_molecules, n_max, dtype=torch.bool, device=device)
    for i, c in enumerate(counts):
        mask[i, :c] = True

    # Start from pure noise, already centred.
    x = center(torch.randn(n_molecules, n_max, 3, device=device), mask)
    h = torch.randn(n_molecules, n_max, n_types, device=device) * mask.unsqueeze(-1)

    # Allow fewer denoising steps than training timesteps by striding.
    total = diffusion.T
    schedule = list(range(total))
    if steps is not None and steps < total:
        schedule = sorted(set(np.linspace(0, total - 1, steps).astype(int).tolist()))

    model.eval()
    for idx in reversed(range(len(schedule))):
        t_now = schedule[idx]
        t_prev = schedule[idx - 1] if idx > 0 else None

        t = torch.full((n_molecules,), t_now, dtype=torch.long, device=device)
        eps_x, eps_h = model(x, h, t, mask)

        ab_t = diffusion.alpha_bar[t_now]
        ab_prev = diffusion.alpha_bar[t_prev] if t_prev is not None else torch.tensor(1.0, device=device)

        # Predict the clean molecule, then step part way back towards it.
        x0 = (x - (1 - ab_t).sqrt() * eps_x) / ab_t.sqrt()
        h0 = (h - (1 - ab_t).sqrt() * eps_h) / ab_t.sqrt()
        x0 = center(x0.clamp(-10, 10), mask)
        h0 = h0.clamp(-10, 10) * mask.unsqueeze(-1)

        if t_prev is None:
            x, h = x0, h0
            break

        noise_x = center(torch.randn_like(x), mask)
        noise_h = torch.randn_like(h) * mask.unsqueeze(-1)
        x = center(ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * noise_x, mask)
        h = ab_prev.sqrt() * h0 + (1 - ab_prev).sqrt() * noise_h

    coords = (x * COORD_SCALE).cpu().numpy()
    types = h.argmax(dim=-1).cpu().numpy()
    return coords, types, mask.cpu().numpy()
