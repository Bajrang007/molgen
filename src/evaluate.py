"""Step 7: the evaluation harness.

Standalone on purpose. You will run this identical code on your model at
different epochs, at different sampling step counts, before and after the
Phase 8 feedback loop, and on the pretrained benchmark model in Phase 2.
If any of those used slightly different metric code, none of the comparisons
would mean anything -- and those comparisons are the project's whole claim.

Every result row carries the checkpoint, git commit, seed, sample count and
hardware, so a number in the report can always be traced back.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from dataclasses import asdict, dataclass

import numpy as np

from .chem import build_mol, n_fragments, to_smiles
from .data import type_list


@dataclass
class EvalResult:
    n_samples: int
    validity: float
    validity_connected: float
    mean_fragments: float
    atom_stability: float
    mol_stability: float
    uniqueness: float
    novelty: float
    mean_atoms: float
    seed: int
    checkpoint: str = ""
    git_commit: str = ""
    device: str = ""
    note: str = ""


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def evaluate(coords, types, mask, with_hydrogens=True, training_smiles=None, seed=0,
             checkpoint="", device="", note="") -> EvalResult:
    symbols_for = type_list(with_hydrogens)
    n = coords.shape[0]

    valid_smiles, n_stable_mols, atoms_total, atoms_ok, sizes = [], 0, 0, 0, []
    n_connected, frag_counts = 0, []

    for i in range(n):
        keep = mask[i]
        if keep.sum() == 0:
            continue
        syms = [symbols_for[t] for t in types[i][keep]]
        xyz = coords[i][keep]
        sizes.append(len(syms))

        mol, stable = build_mol(syms, xyz, with_hydrogens)
        atoms_total += len(syms)
        if stable:
            n_stable_mols += 1
            atoms_ok += len(syms)

        if mol is not None:
            nf = n_fragments(mol)
            frag_counts.append(nf)
            smi = to_smiles(mol)
            if smi:
                valid_smiles.append(smi)
                if nf == 1:
                    n_connected += 1
        else:
            frag_counts.append(0)

    validity = len(valid_smiles) / max(n, 1)
    validity_connected = n_connected / max(n, 1)
    unique = set(valid_smiles)
    uniqueness = len(unique) / max(len(valid_smiles), 1)

    if training_smiles:
        novel = unique - set(training_smiles)
        novelty = len(novel) / max(len(unique), 1)
    else:
        novelty = float("nan")

    return EvalResult(
        n_samples=n,
        validity=validity,
        validity_connected=validity_connected,
        mean_fragments=float(np.mean(frag_counts)) if frag_counts else 0.0,
        atom_stability=atoms_ok / max(atoms_total, 1),
        mol_stability=n_stable_mols / max(n, 1),
        uniqueness=uniqueness,
        novelty=novelty,
        mean_atoms=float(np.mean(sizes)) if sizes else 0.0,
        seed=seed,
        checkpoint=checkpoint,
        git_commit=git_commit(),
        device=device,
        note=note,
    )


def append_row(path: str, result: EvalResult) -> None:
    row = asdict(result)
    exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def summarise(results: list[EvalResult]) -> dict:
    """Mean and spread across seeds. Report this, not a single run."""
    def ms(key):
        vals = [getattr(r, key) for r in results]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {k: ms(k) for k in
            ["validity", "validity_connected", "atom_stability",
             "mol_stability", "uniqueness", "novelty"]}


if __name__ == "__main__":
    print(json.dumps({"note": "import and call evaluate(); see README step 7"}))
