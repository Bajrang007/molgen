"""Step 1 check: take molecules back OUT of the loader and confirm they are real.

Undoes the centring and scaling, perceives bonds, prints SMILES, and verifies
the two invariants data.py promises.

    python -m scripts.inspect_data --data data/qm9.npz --n 5
"""

from __future__ import annotations

import argparse

import numpy as np

from src.chem import build_mol, to_smiles
from src.data import COORD_SCALE, MoleculeDataset, type_list


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    args = p.parse_args()

    ds = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    symbols = type_list((not args.heavy_only))
    print(f"{len(ds)} molecules, padded to {ds.max_atoms} atoms, "
          f"{ds.n_types} element types: {','.join(symbols)}\n")

    worst_com, n_valid = 0.0, 0
    for i in range(args.n):
        item = ds[i]
        keep = item["mask"].numpy()
        xyz = item["x"].numpy()[keep] * COORD_SCALE
        syms = [symbols[t] for t in item["h"].argmax(-1).numpy()[keep]]

        worst_com = max(worst_com, float(np.abs(xyz.mean(axis=0)).max()))
        mol, stable = build_mol(syms, xyz, (not args.heavy_only))
        smi = to_smiles(mol) if mol else None
        n_valid += smi is not None
        print(f"  {i}: {len(syms):>2} atoms  stable={stable}  {smi or '(does not sanitize)'}")

    print(f"\n{n_valid}/{args.n} parse as molecules.")
    print(f"Worst centre-of-mass offset: {worst_com:.2e} A (must be ~0)")

    hist = ds.atom_count_histogram()
    sizes = np.nonzero(hist)[0]
    print(f"Atom counts present: {sizes.min()} to {sizes.max()}, "
          f"mean {(hist * np.arange(len(hist))).sum():.1f}")

    if n_valid < args.n:
        print("\nSome source molecules do not sanitize. A few is normal with "
              "distance-based bond perception; most of them failing means the "
              "loader or the scaling constant is wrong.")


if __name__ == "__main__":
    main()
