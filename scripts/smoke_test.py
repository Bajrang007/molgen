"""End-to-end smoke test on synthetic data. No download, no GPU, ~1 minute.

Proves every module imports, connects and runs before you spend time on real
data. It does NOT prove the model learns anything -- that is scripts/overfit.py.

    python -m scripts.smoke_test
"""

from __future__ import annotations

import tempfile, os
import numpy as np
import torch

from src.data import MoleculeDataset, make_synthetic
from src.diffusion import Diffusion
from src.egnn import EGNNDiffusion
from src.sample import sample
from src.evaluate import evaluate


def main():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "synthetic.npz")
    np.savez_compressed(path, **make_synthetic(n_molecules=128, max_atoms=9))
    print(f"1. synthetic data written to {path}")

    ds = MoleculeDataset(path, with_hydrogens=False)
    item = ds[0]
    assert item["x"].shape[1] == 3
    com = item["x"][item["mask"]].mean(0).abs().max()
    print(f"2. loader OK: {len(ds)} molecules, centre-of-mass offset {com:.2e}")

    model = EGNNDiffusion(ds.n_types, hidden=32, layers=2)
    diff = Diffusion(timesteps=100)
    x = torch.stack([ds[i]["x"] for i in range(8)])
    h = torch.stack([ds[i]["h"] for i in range(8)])
    m = torch.stack([ds[i]["mask"] for i in range(8)])

    loss, parts = diff.loss(model, x, h, m)
    print(f"3. forward+loss OK: {loss.item():.4f} {parts}")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(20):
        loss, _ = diff.loss(model, x, h, m)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"4. 20 training steps OK, loss now {loss.item():.4f}")

    coords, types, mask = sample(model, diff, 8, ds.atom_count_histogram(),
                                 ds.n_types, steps=20, seed=0)
    print(f"5. sampling OK: {coords.shape[0]} molecules, max {coords.shape[1]} atoms")

    res = evaluate(coords, types, mask, with_hydrogens=False, seed=0)
    print(f"6. evaluation OK: validity {res.validity:.0%}, "
          f"mol stability {res.mol_stability:.0%}, mean atoms {res.mean_atoms:.1f}")

    print("\nAll six stages connect. Numbers are meaningless (random data, "
          "20 steps) -- this only proves the plumbing works.")


if __name__ == "__main__":
    main()
