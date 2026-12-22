"""Step 6: generate molecules from a checkpoint and write them to SDF.

    python -m scripts.generate --data data/qm9.npz --ckpt runs/base/ckpt.pt \
        --n 1000 --steps 250 --out samples/base.sdf
"""

from __future__ import annotations

import argparse
import os
import time

import torch
from rdkit import Chem

from src.chem import build_mol, to_smiles
from src.data import MoleculeDataset, type_list
from src.diffusion import Diffusion
from src.egnn import EGNNDiffusion
from src.sample import sample


def load_model(ckpt_path: str, n_types: int, device: str, use_ema: bool = True):
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = blob.get("args", {})
    model = EGNNDiffusion(n_types, saved.get("hidden", 128), saved.get("layers", 4)).to(device)
    model.load_state_dict(blob["ema" if use_ema and "ema" in blob else "model"])
    model.eval()
    return model, blob


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="only for the atom-count histogram")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw-weights", action="store_true", help="skip EMA (worse; for comparison)")
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    p.add_argument("--out", default="samples/out.sdf")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    symbols = type_list((not args.heavy_only))
    model, _ = load_model(args.ckpt, ds.n_types, device, use_ema=not args.raw_weights)
    diffusion = Diffusion(1000, device=device)
    hist = ds.atom_count_histogram()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = Chem.SDWriter(args.out)

    t0, made, valid = time.time(), 0, 0
    while made < args.n:
        take = min(args.batch, args.n - made)
        coords, types, mask = sample(model, diffusion, take, hist, ds.n_types,
                                     device=device, steps=args.steps,
                                     seed=args.seed + made)
        for i in range(take):
            keep = mask[i]
            syms = [symbols[t] for t in types[i][keep]]
            mol, _ = build_mol(syms, coords[i][keep], (not args.heavy_only))
            if mol is not None and to_smiles(mol):
                conf = Chem.Conformer(mol.GetNumAtoms())
                for j, pos in enumerate(coords[i][keep]):
                    conf.SetAtomPosition(j, [float(v) for v in pos])
                mol.AddConformer(conf, assignId=True)
                writer.write(mol)
                valid += 1
        made += take
        print(f"  {made}/{args.n} generated, {valid} valid", flush=True)

    writer.close()
    dt = time.time() - t0
    print(f"\nwrote {valid} molecules to {args.out}")
    print(f"{dt:.1f}s for {args.n} samples at {args.steps} denoising steps on {device}")
    print(f"{dt / args.n * 1000:.1f} GPU-seconds per 1000 generated")
    if valid:
        print(f"{dt / valid * 1000:.1f} GPU-seconds per 1000 VALID  <- the planning number")


if __name__ == "__main__":
    main()
