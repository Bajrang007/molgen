"""Step 1: get QM9 onto disk in the format everything else reads.

PyTorch Geometric is used HERE AND ONLY HERE, to handle the download and
parsing. The rest of the codebase has no PyG dependency, so a version clash
on the cluster can never break training -- it could only break this one
script, which you run once.

    pip install torch_geometric
    python -m scripts.fetch_qm9 --out data/qm9.npz

No internet, or PyG will not install? Use the synthetic set to prove the
pipeline runs end to end before you have real data:

    python -m scripts.fetch_qm9 --synthetic --out data/synthetic.npz
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from src.data import HEAVY_TYPES, make_synthetic

# QM9 atomic numbers -> index into HEAVY_TYPES
Z_TO_HEAVY = {6: 0, 7: 1, 8: 2, 9: 3}
Z_TO_ALL = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4}


def from_pyg(root: str, with_hydrogens: bool, limit: int | None):
    import torch
    if not hasattr(torch.jit, "script"):     # PyG 2.8 calls a torch API removed in 2.16
        torch.jit.script = lambda f, *a, **k: f
    from torch_geometric.datasets import QM9

    ds = QM9(root=root)
    mapping = Z_TO_ALL if with_hydrogens else Z_TO_HEAVY
    mols = []

    for i, d in enumerate(ds):
        if limit and len(mols) >= limit:
            break
        z = d.z.numpy()
        pos = d.pos.numpy()
        if not with_hydrogens:
            keep = z != 1
            z, pos = z[keep], pos[keep]
        if len(z) == 0 or any(int(a) not in mapping for a in z):
            continue
        mols.append((np.array([mapping[int(a)] for a in z]), pos.astype(np.float32)))

    n_max = max(len(t) for t, _ in mols)
    coords = np.zeros((len(mols), n_max, 3), dtype=np.float32)
    types = np.zeros((len(mols), n_max), dtype=np.int64)
    n_atoms = np.zeros(len(mols), dtype=np.int64)

    for i, (t, p) in enumerate(mols):
        coords[i, :len(t)] = p
        types[i, :len(t)] = t
        n_atoms[i] = len(t)

    return {"coords": coords, "types": types, "n_atoms": n_atoms}


DEMO_SMILES = [
    "CCO", "CCN", "CCC", "CC=O", "CCOC", "CC(C)O", "CCCO", "CC(=O)C",
    "c1ccccc1", "c1ccncc1", "CC(N)=O", "COC=O", "CC#N", "CCOC=O",
    "OCC=O", "NCC=O", "C1CCOC1", "C1CCNC1", "C1CCCC1", "C1CCCCC1",
    "CC(C)=O", "CCCC=O", "CNC=O", "CC(O)=O", "CCC#N", "c1ccoc1",
    "c1cc[nH]c1", "C1CO1", "C1CN1", "CC(C)(C)O", "OCCO", "NCCO",
    "CC(C)C=O", "CCN(C)C", "COCCO", "CC1CC1", "C1CCNCC1", "CCC(C)O",
]


def from_smiles(n_conformers: int = 1, seed: int = 0):
    """Real molecules with real 3D geometry, built offline by RDKit.

    Lets you run the overfit gate before QM9 has downloaded, and on a machine
    with no internet. These are genuine molecules, unlike --synthetic.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from src.data import ATOM_TYPES

    idx = {s: i for i, s in enumerate(ATOM_TYPES)}
    mols = []
    for smi in DEMO_SMILES:
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        for c in range(n_conformers):
            mm = Chem.Mol(m)
            if AllChem.EmbedMolecule(mm, randomSeed=seed + c) != 0:
                continue
            AllChem.MMFFOptimizeMolecule(mm)
            conf = mm.GetConformer()
            syms = [a.GetSymbol() for a in mm.GetAtoms()]
            if any(s not in idx for s in syms):
                continue
            pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mm.GetNumAtoms())])
            mols.append((np.array([idx[s] for s in syms]), pos.astype(np.float32)))

    n_max = max(len(t) for t, _ in mols)
    coords = np.zeros((len(mols), n_max, 3), dtype=np.float32)
    types = np.zeros((len(mols), n_max), dtype=np.int64)
    n_atoms = np.zeros(len(mols), dtype=np.int64)
    for i, (t, p) in enumerate(mols):
        coords[i, :len(t)] = p
        types[i, :len(t)] = t
        n_atoms[i] = len(t)
    return {"coords": coords, "types": types, "n_atoms": n_atoms}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/qm9.npz")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    p.add_argument("--limit", type=int, default=None, help="use a subset, for a small GPU")
    p.add_argument("--synthetic", action="store_true",
                   help="fake blobs, proves plumbing only")
    p.add_argument("--demo", action="store_true",
                   help="real small molecules built offline by RDKit, "
                        "enough to run the overfit gate without QM9")
    p.add_argument("--conformers", type=int, default=4)
    args = p.parse_args()

    if args.synthetic:
        blob = make_synthetic()
    elif args.demo:
        blob = from_smiles(n_conformers=args.conformers)
    else:
        blob = from_pyg(args.root, (not args.heavy_only), args.limit)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **blob)

    n = blob["n_atoms"]
    print(f"wrote {args.out}")
    print(f"  molecules: {len(n)}")
    print(f"  atoms: min {n.min()}  mean {n.mean():.1f}  max {n.max()}")
    print(f"  elements: {'H,' if (not args.heavy_only) else ''}{','.join(HEAVY_TYPES)}")


if __name__ == "__main__":
    main()
