"""Step 3 check: the network's symmetry, tested BEFORE any training.

Rotate the input molecule and the predicted coordinate noise must come out
rotated by exactly the same rotation. Atom-type predictions must not change
at all. This holds for a randomly initialised network -- it is a property of
the architecture, not of training. If it fails, training cannot fix it.

Run:  python -m pytest tests/test_equivariance.py -v
"""

import torch

from src.data import center
from src.egnn import EGNNDiffusion


def random_rotation(seed: int = 0) -> torch.Tensor:
    """A proper rotation matrix (determinant +1) via QR."""
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g))
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def setup(seed: int = 0):
    torch.manual_seed(seed)
    model = EGNNDiffusion(n_types=4, hidden=64, layers=3).eval()
    b, n = 8, 9
    x = torch.randn(b, n, 3)
    h = torch.randn(b, n, 4)
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[:, -3:] = False
    x = center(x * mask.unsqueeze(-1), mask)
    h = h * mask.unsqueeze(-1)
    t = torch.randint(0, 1000, (b,))
    return model, x, h, t, mask


def test_rotation_equivariance():
    model, x, h, t, mask = setup()
    R = random_rotation()

    with torch.no_grad():
        eps_x, eps_h = model(x, h, t, mask)
        eps_x_rot, eps_h_rot = model(x @ R.T, h, t, mask)

    expected = eps_x @ R.T
    err = (eps_x_rot - expected)[mask].abs().max().item()
    assert err < 1e-4, f"coordinate output not equivariant, max error {err:.2e}"

    err_h = (eps_h_rot - eps_h)[mask].abs().max().item()
    assert err_h < 1e-4, f"type output not invariant, max error {err_h:.2e}"


def test_translation_invariance():
    model, x, h, t, mask = setup()
    shift = torch.tensor([1.3, -0.7, 2.1])

    with torch.no_grad():
        eps_x, _ = model(x, h, t, mask)
        shifted = (x + shift) * mask.unsqueeze(-1)
        eps_x_shift, _ = model(shifted, h, t, mask)

    err = (eps_x_shift - eps_x)[mask].abs().max().item()
    assert err < 1e-4, f"not translation invariant, max error {err:.2e}"


def test_permutation_equivariance():
    """Relabelling atoms must permute the output the same way."""
    model, x, h, t, mask = setup()
    mask_full = torch.ones_like(mask)
    perm = torch.randperm(x.shape[1])

    with torch.no_grad():
        eps_x, _ = model(x, h, t, mask_full)
        eps_x_perm, _ = model(x[:, perm], h[:, perm], t, mask_full)

    err = (eps_x_perm - eps_x[:, perm]).abs().max().item()
    assert err < 1e-4, f"not permutation equivariant, max error {err:.2e}"


def test_output_stays_centred():
    model, x, h, t, mask = setup()
    with torch.no_grad():
        eps_x, _ = model(x, h, t, mask)
    com = (eps_x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    assert com.abs().max() < 1e-5
