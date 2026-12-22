"""Step 7: sample from a checkpoint and append one metrics row.

    python -m scripts.eval_checkpoint --data data/qm9.npz --ckpt runs/base/ckpt.pt \
        --n 10000 --seed 0 --csv results/eval.csv

Run it with three seeds and summarise, rather than quoting one number.
"""

from __future__ import annotations

import argparse
import json

import torch

from src.chem import build_mol, to_smiles
from src.data import COORD_SCALE, MoleculeDataset, type_list
from src.diffusion import Diffusion
from src.evaluate import append_row, evaluate
from src.sample import sample
from scripts.generate import load_model


def training_smiles(ds, symbols, with_hydrogens=True, limit=20000):
    """Canonical SMILES of the training molecules, for the novelty check."""
    out = set()
    for i in range(min(len(ds), limit)):
        item = ds[i]
        keep = item["mask"].numpy()
        syms = [symbols[t] for t in item["h"].argmax(-1).numpy()[keep]]
        mol, _ = build_mol(syms, item["x"].numpy()[keep] * COORD_SCALE, with_hydrogens)
        if mol is not None:
            smi = to_smiles(mol)
            if smi:
                out.add(smi)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    p.add_argument("--no-novelty", action="store_true", help="skip the slow training-set scan")
    p.add_argument("--csv", default="results/eval.csv")
    p.add_argument("--note", default="")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    symbols = type_list((not args.heavy_only))
    model, _ = load_model(args.ckpt, ds.n_types, device)
    diffusion = Diffusion(1000, device=device)
    hist = ds.atom_count_histogram()

    train_smi = None if args.no_novelty else training_smiles(ds, symbols, (not args.heavy_only))

    all_coords, all_types, all_mask = [], [], []
    made = 0
    while made < args.n:
        take = min(args.batch, args.n - made)
        c, t, m = sample(model, diffusion, take, hist, ds.n_types,
                         device=device, steps=args.steps, seed=args.seed + made)
        width = max(x.shape[1] for x in [c] + ([all_coords[0]] if all_coords else []))
        all_coords.append(c); all_types.append(t); all_mask.append(m)
        made += take

    import numpy as np
    width = max(c.shape[1] for c in all_coords)

    def pad(arr, fill=0):
        return np.concatenate([
            np.pad(a, [(0, 0), (0, width - a.shape[1])] + [(0, 0)] * (a.ndim - 2),
                   constant_values=fill) for a in arr])

    coords, types, mask = pad(all_coords), pad(all_types), pad(all_mask, False)

    result = evaluate(coords, types, mask,
                      with_hydrogens=(not args.heavy_only),
                      training_smiles=train_smi,
                      seed=args.seed, checkpoint=args.ckpt,
                      device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                      note=args.note)

    print(json.dumps(result.__dict__, indent=2))
    append_row(args.csv, result)
    print(f"\nappended to {args.csv}")


if __name__ == "__main__":
    main()
