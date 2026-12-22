"""Render a grid of generated molecules. This is the figure for the mentor.

    python -m scripts.grid_image --sdf samples/base.sdf --out figures/samples.png
"""

from __future__ import annotations

import argparse
import os

from rdkit import Chem
from rdkit.Chem import Draw, AllChem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sdf", required=True)
    p.add_argument("--out", default="figures/samples.png")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--cols", type=int, default=5)
    args = p.parse_args()

    supplier = Chem.SDMolSupplier(args.sdf)
    mols = []
    for m in supplier:
        if m is None:
            continue
        flat = Chem.Mol(m)
        flat.RemoveAllConformers()
        AllChem.Compute2DCoords(flat)
        mols.append(flat)
        if len(mols) >= args.n:
            break

    if not mols:
        raise SystemExit(f"no readable molecules in {args.sdf}")

    img = Draw.MolsToGridImage(mols, molsPerRow=args.cols, subImgSize=(260, 230),
                               legends=[Chem.MolToSmiles(m) for m in mols])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data = img.data if hasattr(img, "data") else img
    if isinstance(data, bytes):
        with open(args.out, "wb") as f:
            f.write(data)
    else:
        data.save(args.out)
    print(f"wrote {args.out} with {len(mols)} molecules")


if __name__ == "__main__":
    main()
