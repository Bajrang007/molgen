"""Turning generated atom clouds into molecules, and judging them.

The generator outputs atom types and 3D positions. There are no bonds. Bonds
have to be inferred, and HOW you infer them changes your reported validity,
so the choice is documented here rather than buried.

Two perception routes:

  with hydrogens (default)  RDKit's DetermineBonds (the xyz2mol algorithm)
                            recovers full bond orders including aromaticity.
                            Benzene comes back as benzene.
  heavy atoms only          DetermineBonds has no hydrogens to satisfy valence
                            with, so it invents triple bonds -- a six-carbon
                            ring comes back as c1c#cc#cc#1. We fall back to
                            connectivity only, with all bonds single and
                            hydrogens implicit. Validity then measures whether
                            the connectivity is sane, NOT whether bond orders
                            are right, and is not comparable to published
                            numbers. Use this mode for speed, not for results.

Definitions, identical everywhere so comparisons mean something:

  valid     RDKit sanitizes the perceived molecule without error.
  stable    No atom exceeds its maximum valence, judged from the distance
            table below. In heavy-atom mode the remaining valence is assumed
            filled by implicit hydrogens, so stable means "not over-bonded".
  unique    Distinct canonical SMILES among the valid molecules.
  novel     Canonical SMILES not present in the training split.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds

RDLogger.DisableLog("rdApp.*")

MAX_VALENCE = {"H": 1, "C": 4, "N": 3, "O": 2, "F": 1}

# Typical bond lengths in angstroms: (single, double, triple). None = no such bond.
BOND_LENGTHS = {
    ("H", "H"): (0.74, None, None), ("H", "C"): (1.09, None, None),
    ("H", "N"): (1.01, None, None), ("H", "O"): (0.96, None, None),
    ("H", "F"): (0.92, None, None),
    ("C", "C"): (1.54, 1.34, 1.20), ("C", "N"): (1.47, 1.29, 1.16),
    ("C", "O"): (1.43, 1.20, 1.13), ("C", "F"): (1.35, None, None),
    ("N", "N"): (1.45, 1.25, 1.10), ("N", "O"): (1.40, 1.21, None),
    ("N", "F"): (1.36, None, None), ("O", "O"): (1.48, 1.21, None),
    ("O", "F"): (1.42, None, None), ("F", "F"): (1.42, None, None),
}

MARGINS = (0.10, 0.05, 0.03)   # tolerance per bond order: single, double, triple

# Aromatic bonds sit between single and double and would otherwise be counted
# as double, which makes every aromatic carbon look over-valent. Benzene would
# be reported unstable. Checked before the double-bond test, counted as 1.5.
AROMATIC_WINDOW = {("C", "C"): (1.36, 1.44), ("C", "N"): (1.31, 1.40),
                   ("N", "N"): (1.30, 1.38)}


def _lengths(a: str, b: str):
    return BOND_LENGTHS.get((a, b)) or BOND_LENGTHS.get((b, a))


def bond_order(a: str, b: str, dist: float) -> float:
    """0 = not bonded, 1/1.5/2/3 = single/aromatic/double/triple."""
    ref = _lengths(a, b)
    if ref is None:
        return 0
    single, double, triple = ref

    if triple is not None and dist < triple + MARGINS[2]:
        return 3

    arom = AROMATIC_WINDOW.get((a, b)) or AROMATIC_WINDOW.get((b, a))
    if arom is not None and arom[0] <= dist <= arom[1]:
        return 1.5

    if double is not None and dist < double + MARGINS[1]:
        return 2
    if single is not None and dist < single + MARGINS[0]:
        return 1
    return 0


def is_stable(symbols: list[str], coords: np.ndarray) -> tuple[bool, int, int]:
    """Valence check from the distance table. Independent of RDKit perception.

    Returns (molecule_stable, n_stable_atoms, n_atoms).
    """
    n = len(symbols)
    valence = [0.0] * n
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            order = bond_order(symbols[i], symbols[j], d)
            valence[i] += order
            valence[j] += order
    ok = [valence[i] <= MAX_VALENCE[symbols[i]] + 1e-6 for i in range(n)]
    return all(ok), sum(ok), n


def _xyz_mol(symbols: list[str], coords: np.ndarray) -> Chem.Mol | None:
    block = f"{len(symbols)}\n\n" + "\n".join(
        f"{s} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" for s, c in zip(symbols, coords)
    )
    return Chem.MolFromXYZBlock(block)


def build_mol(symbols: list[str], coords: np.ndarray,
              with_hydrogens: bool = True) -> tuple[Chem.Mol | None, bool]:
    """Perceive bonds and sanitize. Returns (mol or None, stable)."""
    stable, _, _ = is_stable(symbols, coords)

    raw = _xyz_mol(symbols, coords)
    if raw is None:
        return None, stable

    if with_hydrogens:
        mol = Chem.Mol(raw)
        try:
            rdDetermineBonds.DetermineBonds(mol, charge=0)
            Chem.SanitizeMol(mol)
            return mol, stable
        except Exception:
            pass

    # Fallback: connectivity only, single bonds, hydrogens filled in implicitly.
    # Without clearing NoImplicit every atom comes out as a radical ([C] rather
    # than C) and the SMILES is unreadable.
    mol = Chem.Mol(raw)
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
        for atom in mol.GetAtoms():
            atom.SetNoImplicit(False)
            atom.SetNumRadicalElectrons(0)
        Chem.SanitizeMol(mol)
        return mol, stable
    except Exception:
        return None, stable


def n_fragments(mol: Chem.Mol) -> int:
    """How many disconnected pieces. 1 means a single real molecule."""
    try:
        return len(Chem.GetMolFrags(mol))
    except Exception:
        return 0


def largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return max(frags, key=lambda m: m.GetNumAtoms()) if len(frags) > 1 else mol


def to_smiles(mol: Chem.Mol) -> str | None:
    try:
        return Chem.MolToSmiles(largest_fragment(mol))
    except Exception:
        return None
