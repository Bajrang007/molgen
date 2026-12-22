"""Compare generated molecules against the training set, structurally.

Answers one question: HOW are the bad molecules bad? Three distributions,
generated vs training, each of which points at a different failure:

  nearest-neighbour distance  shifted short -> atoms packed too tight, which
                              creates bonds that should not exist
  ring sizes                  excess 3-rings -> spurious triangles from those
                              over-close atoms
  formal charges              non-zero charges -> RDKit rescuing over-valent
                              atoms invented by the two problems above

    python -m scripts.diagnose_samples --sdf samples/main.sdf --data data/qm9.npz
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from rdkit import Chem, RDLogger

from src.chem import build_mol
from src.data import COORD_SCALE, MoleculeDataset, type_list

RDLogger.DisableLog("rdApp.*")


def nn_distances(mol: Chem.Mol) -> list[float]:
    """Distance from each atom to its closest neighbour, heavy atoms only."""
    conf = mol.GetConformer()
    idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() != "H"]
    if len(idx) < 2:
        return []
    pos = np.array([list(conf.GetAtomPosition(i)) for i in idx])
    d = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1).tolist()


def bond_angles(mol: Chem.Mol) -> list[float]:
    """Every neighbour-atom-neighbour angle, heavy atoms only, in degrees.

    A cyclopropane has perfectly normal 1.51 A bonds; what is wrong with it is
    the 60 degree angle. No pairwise-distance metric can see that.
    """
    conf = mol.GetConformer()
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() == "H":
            continue
        nb = [n.GetIdx() for n in a.GetNeighbors() if n.GetSymbol() != "H"]
        if len(nb) < 2:
            continue
        c = np.array(list(conf.GetAtomPosition(a.GetIdx())))
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                v1 = np.array(list(conf.GetAtomPosition(nb[i]))) - c
                v2 = np.array(list(conf.GetAtomPosition(nb[j]))) - c
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 < 1e-6 or n2 < 1e-6:
                    continue
                cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
                out.append(float(np.degrees(np.arccos(cos))))
    return out


def profile(mols) -> dict:
    rings, charges, nn, sizes, ang = Counter(), Counter(), [], [], []
    for mol in mols:
        if mol is None:
            continue
        for r in mol.GetRingInfo().AtomRings():
            rings[len(r)] += 1
        for a in mol.GetAtoms():
            charges[a.GetFormalCharge()] += 1
        if mol.GetNumConformers():
            nn += nn_distances(mol)
            ang += bond_angles(mol)
        sizes.append(sum(1 for a in mol.GetAtoms() if a.GetSymbol() != "H"))
    return {"n": len(sizes), "rings": rings, "charges": charges,
            "nn": np.array(nn), "sizes": np.array(sizes),
            "ang": np.array(ang)}


def show(name: str, p: dict, per_mol: bool = True) -> None:
    n = max(p["n"], 1)
    print(f"\n{name}  ({p['n']} molecules, mean {p['sizes'].mean():.1f} heavy atoms)")
    tot_rings = sum(p["rings"].values())
    print("  rings per 100 molecules:", end=" ")
    for size in sorted(p["rings"]):
        print(f"{size}-ring {100 * p['rings'][size] / n:.0f}", end="  ")
    print(f"| any ring {100 * tot_rings / n:.0f}")

    charged = sum(v for k, v in p["charges"].items() if k != 0)
    tot_atoms = sum(p["charges"].values())
    print(f"  charged atoms: {100 * charged / max(tot_atoms, 1):.2f}% "
          f"({charged} of {tot_atoms})")

    if len(p["nn"]):
        q = np.percentile(p["nn"], [1, 5, 50, 95])
        print(f"  nearest-neighbour distance (A): "
              f"p1 {q[0]:.2f}  p5 {q[1]:.2f}  median {q[2]:.2f}  p95 {q[3]:.2f}")
        print(f"  pairs closer than 1.30 A: {100 * (p['nn'] < 1.30).mean():.1f}%")
    if len(p["ang"]):
        a = p["ang"]
        print("  bond angles (deg):", end=" ")
        for lo, hi, lab in [(0, 75, "<75 (3-ring)"), (75, 100, "75-100"),
                            (100, 115, "100-115 (sp3)"), (115, 130, "115-130 (sp2)"),
                            (130, 181, ">130")]:
            print(f"{lab} {100 * ((a >= lo) & (a < hi)).mean():.0f}%", end="  ")
        print(f"\n  median angle {np.median(a):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--heavy-only", action="store_true")
    ap.add_argument("--figure", default=None,
                    help="write a three-panel PNG summarising the comparison")
    args = ap.parse_args()

    gen = [m for m in Chem.SDMolSupplier(args.sdf, removeHs=False) if m is not None]

    ds = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    symbols = type_list(not args.heavy_only)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ds), size=min(args.n_train, len(ds)), replace=False)
    train = []
    for i in pick:
        it = ds[int(i)]
        keep = it["mask"].numpy()
        syms = [symbols[t] for t in it["h"].argmax(-1).numpy()[keep]]
        xyz = it["x"].numpy()[keep] * COORD_SCALE
        mol, _ = build_mol(syms, xyz, not args.heavy_only)
        if mol is None:
            continue
        conf = Chem.Conformer(mol.GetNumAtoms())
        for j, p in enumerate(xyz):
            conf.SetAtomPosition(j, [float(v) for v in p])
        mol.AddConformer(conf, assignId=True)
        train.append(mol)

    pg, pt = profile(gen), profile(train)
    show("GENERATED", pg)
    show("TRAINING", pt)

    print("\nVERDICT")
    g3 = pg["rings"].get(3, 0) / max(pg["n"], 1)
    t3 = pt["rings"].get(3, 0) / max(pt["n"], 1)
    print(f"  3-rings per molecule: generated {g3:.2f} vs training {t3:.2f}"
          f"  ({g3 / max(t3, 1e-6):.1f}x)")
    if len(pg["nn"]) and len(pt["nn"]):
        shift = np.median(pg["nn"]) - np.median(pt["nn"])
        print(f"  median nearest-neighbour shift: {shift:+.3f} A "
              f"(near zero = bond LENGTHS are learned)")
    if len(pg["ang"]) and len(pt["ang"]):
        ga = (pg["ang"] < 75).mean()
        ta = (pt["ang"] < 75).mean()
        print(f"  angles below 75 deg: generated {100 * ga:.1f}% vs "
              f"training {100 * ta:.1f}%  ({ga / max(ta, 1e-6):.1f}x)")
        if ga / max(ta, 1e-6) > 1.3:
            print("  ^ angular defect: bond lengths right, bond ANGLES wrong")
        else:
            print("  ^ no angular excess in this sample")

    if args.figure:
        figure(pg, pt, args.figure)


GEN_C, TRAIN_C = "#257de0", "#f47230"      # validated categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def figure(pg: dict, pt: dict, path: str) -> None:
    """Three panels, left to right: the control, the defect, the cause."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for a in ax:
        a.set_facecolor("white")
        a.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=9, length=0)

    # --- A: bond lengths, the control that makes the rest credible -----------
    bins = np.linspace(1.0, 1.75, 60)
    for p, c, lab in ((pt, TRAIN_C, "QM9 training"), (pg, GEN_C, "Generated")):
        ax[0].hist(p["nn"], bins=bins, density=True, histtype="step",
                   lw=2, color=c, label=lab, zorder=3)
    d = np.median(pg["nn"]) - np.median(pt["nn"])
    t0 = "Bond lengths: matched" if abs(d) < 0.03 else \
         f"Bond lengths: shifted {d:+.2f} \u00c5"
    ax[0].set_title(t0, color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[0].set_xlabel("nearest-neighbour distance (\u00c5)", color=INK2, fontsize=9)
    ax[0].set_ylabel("density", color=INK2, fontsize=9)
    ax[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    shift = np.median(pg["nn"]) - np.median(pt["nn"])
    ax[0].annotate(f"median shift {shift:+.3f} \u00c5", xy=(0.97, 0.62),
                   xycoords="axes fraction", ha="right", color=INK2, fontsize=9)

    # --- B: ring sizes, the defect isolated ----------------------------------
    sizes = [3, 4, 5, 6, 7]
    gv = [100 * pg["rings"].get(k, 0) / max(pg["n"], 1) for k in sizes]
    tv = [100 * pt["rings"].get(k, 0) / max(pt["n"], 1) for k in sizes]
    x = np.arange(len(sizes))
    w = 0.38
    ax[1].bar(x - w / 2 - 0.01, tv, w, color=TRAIN_C, zorder=3)
    ax[1].bar(x + w / 2 + 0.01, gv, w, color=GEN_C, zorder=3)
    pad = 0.025 * max(max(gv), max(tv), 1)               # scales with the axis
    for xi, (t, g) in enumerate(zip(tv, gv)):            # direct labels = relief
        ax[1].text(xi - w / 2 - 0.01, t + pad, f"{t:.0f}", ha="center",
                   color=INK2, fontsize=8.5)
        ax[1].text(xi + w / 2 + 0.01, g + pad, f"{g:.0f}", ha="center",
                   color=INK, fontsize=8.5,
                   fontweight="bold" if xi == 0 else "normal")
    ax[1].set_xticks(x, [f"{k}" for k in sizes])
    r = [g / t if t > 0 else float("nan") for g, t in zip(gv, tv)]
    rest = [v for v in r[1:] if v == v]
    if r[0] == r[0] and r[0] > 1.5 and (not rest or max(rest) < 1.5):
        t1 = "Rings: only 3-rings over-produced"
    elif rest and max(rest + [r[0] if r[0] == r[0] else 0]) > 1.5:
        t1 = "Rings: several sizes over-produced"
    else:
        t1 = "Rings: distribution matched"
    ax[1].set_title(t1, color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[1].set_xlabel("ring size", color=INK2, fontsize=9)
    ax[1].set_ylabel("rings per 100 molecules", color=INK2, fontsize=9)
    ax[1].set_ylim(0, max(max(gv), max(tv)) * 1.22)
    if tv[0] > 0:
        ax[1].annotate(f"3-rings {gv[0] / tv[0]:.1f}\u00d7", xy=(0.97, 0.90),
                       xycoords="axes fraction", ha="right", color=INK,
                       fontsize=12, fontweight="bold")

    # --- C: bond angles, the mechanism ---------------------------------------
    bins = np.linspace(40, 180, 71)
    ax[2].axvspan(40, 75, color=GRID, alpha=0.55, zorder=1, lw=0)
    for p, c in ((pt, TRAIN_C), (pg, GEN_C)):
        ax[2].hist(p["ang"], bins=bins, density=True, histtype="step",
                   lw=2, color=c, zorder=3)
    ax[2].axvline(109.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
    ax[2].annotate("sp\u00b3 109.5\u00b0", xy=(111, 0.96), xycoords=("data", "axes fraction"),
                   color=INK2, fontsize=8.5)
    gl = 100 * (pg["ang"] < 75).mean() if len(pg["ang"]) else float("nan")
    tl = 100 * (pt["ang"] < 75).mean() if len(pt["ang"]) else float("nan")
    ax[2].annotate(f"<75\u00b0\n{gl:.0f}% vs {tl:.0f}%", xy=(57, 0.70),
                   xycoords=("data", "axes fraction"), ha="center",
                   color=INK, fontsize=9, fontweight="bold")
    t2 = "Bond angles: the defect" if (gl == gl and tl > 0 and gl / tl > 1.3) \
         else "Bond angles: matched"
    ax[2].set_title(t2, color=INK, fontsize=11,
                    fontweight="bold", loc="left", pad=10)
    ax[2].set_xlabel("bond angle (degrees)", color=INK2, fontsize=9)
    ax[2].set_ylabel("density", color=INK2, fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
