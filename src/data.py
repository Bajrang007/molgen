"""QM9 data loading for 3D molecule diffusion.

Molecules are stored padded to a fixed maximum atom count with a boolean mask.
Two invariants this module guarantees, and that everything downstream assumes:

  1. Every molecule is centred: the mean position of its real atoms is (0,0,0).
     This makes translation invariance exact instead of something the network
     has to learn.
  2. Coordinates are divided by COORD_SCALE so they sit near unit scale, which
     is the range the noise schedule assumes. sample.py multiplies this back.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

# Element set used by QM9. Index 0 is reserved for padding.
ATOM_TYPES = ["H", "C", "N", "O", "F"]
HEAVY_TYPES = ["C", "N", "O", "F"]

# Divides raw angstroms. Chosen so coordinates land roughly in [-2, 2].
COORD_SCALE = 1.7


def type_list(with_hydrogens: bool) -> list[str]:
    return ATOM_TYPES if with_hydrogens else HEAVY_TYPES


def center(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Subtract the mean of the real atoms, per molecule.

    x:    (B, N, 3)
    mask: (B, N) boolean, True for real atoms
    """
    m = mask.unsqueeze(-1).to(x.dtype)
    mean = (x * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1)
    return (x - mean) * m


class MoleculeDataset(Dataset):
    """Reads the .npz written by scripts/fetch_qm9.py.

    Expected arrays:
        coords     (M, N_max, 3) float32, raw angstroms
        types      (M, N_max)    int64, index into the type list, -1 for padding
        n_atoms    (M,)          int64
    """

    def __init__(self, npz_path: str, with_hydrogens: bool = True):
        blob = np.load(npz_path)
        self.coords = blob["coords"].astype(np.float32)
        self.types = blob["types"].astype(np.int64)
        self.n_atoms = blob["n_atoms"].astype(np.int64)
        self.with_hydrogens = with_hydrogens
        self.types_list = type_list(with_hydrogens)
        self.n_types = len(self.types_list)
        self.max_atoms = self.coords.shape[1]

    def __len__(self) -> int:
        return self.coords.shape[0]

    def __getitem__(self, i: int) -> dict:
        n = int(self.n_atoms[i])
        mask = torch.zeros(self.max_atoms, dtype=torch.bool)
        mask[:n] = True

        x = torch.from_numpy(self.coords[i]).clone()
        t = torch.from_numpy(self.types[i]).clone()
        t[~mask] = 0  # padding rows must hold a valid index for one_hot

        x = center(x.unsqueeze(0), mask.unsqueeze(0)).squeeze(0) / COORD_SCALE
        h = torch.nn.functional.one_hot(t, num_classes=self.n_types).float()
        h = h * mask.unsqueeze(-1)

        return {"x": x, "h": h, "mask": mask, "n_atoms": n}

    def atom_count_histogram(self) -> np.ndarray:
        """P(number of atoms), used by the sampler to decide molecule size."""
        counts = np.bincount(self.n_atoms, minlength=self.max_atoms + 1)
        return counts / counts.sum()


def make_synthetic(n_molecules: int = 512, max_atoms: int = 9, seed: int = 0) -> dict:
    """Fake dataset so the whole loop can be smoke-tested with no download.

    Produces blobs of atoms at plausible bond distances. These are NOT valid
    molecules -- they exist only to prove the code runs end to end.
    """
    rng = np.random.default_rng(seed)
    coords = np.zeros((n_molecules, max_atoms, 3), dtype=np.float32)
    types = np.zeros((n_molecules, max_atoms), dtype=np.int64)
    n_atoms = rng.integers(4, max_atoms + 1, size=n_molecules)

    for i, n in enumerate(n_atoms):
        pos = [np.zeros(3)]
        for _ in range(n - 1):
            anchor = pos[rng.integers(0, len(pos))]
            step = rng.normal(size=3)
            step = step / np.linalg.norm(step) * 1.5
            pos.append(anchor + step)
        coords[i, :n] = np.stack(pos)
        types[i, :n] = rng.integers(0, 4, size=n)

    return {"coords": coords, "types": types, "n_atoms": n_atoms}
