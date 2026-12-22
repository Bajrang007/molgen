"""Step 2 checks: the noise process, with no network involved.

Run:  python -m pytest tests/test_diffusion.py -v
If any of these fail, nothing downstream can work. Fix here first.
"""

import torch

from src.data import center
from src.diffusion import Diffusion


def make_batch(b=64, n=9, k=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, 3, generator=g)
    h = torch.randn(b, n, k, generator=g)
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[:, -2:] = False                      # a couple of padded slots
    x = center(x * mask.unsqueeze(-1), mask)
    h = h * mask.unsqueeze(-1)
    return x, h, mask


def test_noised_data_reaches_the_prior():
    """At the last timestep the data must look like standard normal noise."""
    x0, h0, mask = make_batch(b=4096)
    d = Diffusion(timesteps=1000)
    t = torch.full((x0.shape[0],), d.T - 1, dtype=torch.long)
    eps_x, eps_h = d.sample_noise(x0, h0, mask)
    xt, _ = d.q_sample(x0, h0, t, eps_x, eps_h, mask)

    real = xt[mask]
    assert real.mean().abs() < 0.05, f"mean {real.mean():.4f} should be ~0"
    assert abs(real.std().item() - 1.0) < 0.1, f"std {real.std():.4f} should be ~1"


def test_closed_form_matches_iterative_noising():
    """One jump to t must match t single steps, as a distribution."""
    x0, h0, mask = make_batch(b=2048)
    d = Diffusion(timesteps=200)
    target = 50

    t = torch.full((x0.shape[0],), target - 1, dtype=torch.long)
    eps_x, eps_h = d.sample_noise(x0, h0, mask)
    xt_closed, _ = d.q_sample(x0, h0, t, eps_x, eps_h, mask)

    xt_iter, ht_iter = x0.clone(), h0.clone()
    for step in range(target):
        s = torch.full((x0.shape[0],), step, dtype=torch.long)
        xt_iter, ht_iter = d.q_step(xt_iter, ht_iter, s, mask)

    a, b = xt_closed[mask], xt_iter[mask]
    assert abs(a.std().item() - b.std().item()) < 0.05, "spread differs"
    assert abs(a.mean().item() - b.mean().item()) < 0.05, "centre differs"


def test_exact_reconstruction_from_true_noise():
    """Given x_t and the noise that made it, x_0 comes back exactly."""
    x0, h0, mask = make_batch()
    d = Diffusion(timesteps=1000)
    t = torch.randint(0, d.T, (x0.shape[0],))
    eps_x, eps_h = d.sample_noise(x0, h0, mask)
    xt, _ = d.q_sample(x0, h0, t, eps_x, eps_h, mask)

    ab = d._gather(d.alpha_bar, t)
    recovered = (xt - (1 - ab).sqrt() * eps_x) / ab.sqrt()
    recovered = center(recovered * mask.unsqueeze(-1), mask)
    assert torch.allclose(recovered[mask], x0[mask], atol=1e-4)


def test_noising_keeps_molecules_centred():
    """Leaving the zero centre-of-mass subspace breaks translation invariance."""
    x0, h0, mask = make_batch()
    d = Diffusion(timesteps=1000)
    for step in [0, 250, 500, 999]:
        t = torch.full((x0.shape[0],), step, dtype=torch.long)
        eps_x, eps_h = d.sample_noise(x0, h0, mask)
        xt, _ = d.q_sample(x0, h0, t, eps_x, eps_h, mask)
        com = (xt * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        assert com.abs().max() < 1e-5, f"drifted off centre at t={step}"
