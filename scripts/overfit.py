"""Step 4: THE GATE. Memorise ten molecules, then generate.

Run:  python -m scripts.overfit --data data/qm9.npz

Read the result like this:

  loss collapses AND samples resemble the ten          -> code is correct, go to step 5
  loss collapses AND samples are garbage               -> bug is in the REVERSE PROCESS
                                                          (sample.py and the variance terms).
                                                          Training is proven fine by the low loss.
  loss plateaus high                                   -> bug is in the FORWARD PROCESS,
                                                          NETWORK or LOSS. The model cannot
                                                          fit what it can see.

That three-way split is the entire point. Without it the first signal you get
is "samples look bad" after a long run, which has about fifteen causes spread
over four files. Do not continue past this script until the first line holds.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from src.chem import build_mol, to_smiles
from src.data import COORD_SCALE, MoleculeDataset, center, type_list
from src.diffusion import Diffusion
from src.egnn import EGNNDiffusion
from src.sample import sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n-molecules", type=int, default=10)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    items = [ds[i] for i in range(args.n_molecules)]
    x = torch.stack([it["x"] for it in items]).to(device)
    h = torch.stack([it["h"] for it in items]).to(device)
    mask = torch.stack([it["mask"] for it in items]).to(device)

    symbols = type_list((not args.heavy_only))
    print(f"Memorising {args.n_molecules} molecules on {device}\n")
    print("The ten targets:")
    for i in range(len(items)):
        keep = mask[i].cpu().numpy()
        syms = [symbols[t] for t in h[i].argmax(-1).cpu().numpy()[keep]]
        xyz = x[i].cpu().numpy()[keep] * COORD_SCALE
        mol, _ = build_mol(syms, xyz, (not args.heavy_only))
        print(f"  {i}: {to_smiles(mol) if mol else '(unparsable in source data)'}")

    model = EGNNDiffusion(ds.n_types, hidden=128, layers=4).to(device)
    diffusion = Diffusion(args.timesteps, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def fixed_probe() -> dict[int, float]:
        """How close does the model get to recovering the ORIGINAL molecule?

        Two deliberate choices here, both of which matter:

        1. Fixed timesteps and a fixed noise draw. The training loss samples a
           new timestep every step, so it swings by 50% between consecutive
           steps and you cannot read a trend off it.

        2. Error measured on the recovered molecule x0, in angstroms -- NOT on
           the predicted noise. For an epsilon-prediction model the noise error
           is naturally LARGE at low t and small at high t, so a noise-space
           probe looks like failure even when the model is learning well. The
           molecule-space error is the thing that actually means memorisation:
           given a heavily noised input, does it snap back to one of the ten?
        """
        out = {}
        g = torch.Generator(device="cpu").manual_seed(1234)
        m = mask.unsqueeze(-1).float()
        for probe_t in (200, 500, 800):
            eps_x = center(torch.randn(x.shape, generator=g).to(device), mask)
            eps_h = torch.randn(h.shape, generator=g).to(device) * mask.unsqueeze(-1)
            tt = torch.full((x.shape[0],), probe_t, dtype=torch.long, device=device)
            xt, ht = diffusion.q_sample(x, h, tt, eps_x, eps_h, mask)
            with torch.no_grad():
                px, _ = model(xt, ht, tt, mask)
            ab = diffusion.alpha_bar[probe_t]
            x0_hat = center((xt - (1 - ab).sqrt() * px) / ab.sqrt(), mask)
            sq = (((x0_hat - x) ** 2).sum(-1, keepdim=True) * m).sum().item()
            rmsd = (sq / m.sum().item()) ** 0.5
            out[probe_t] = rmsd * COORD_SCALE            # angstroms
        return out

    print("\nTraining (running mean of the last 100 steps, plus fixed probes):")
    start_probe = fixed_probe()
    recent, first_mean = [], None

    for step in range(1, args.steps + 1):
        loss, _ = diffusion.loss(model, x, h, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        recent.append(loss.item())
        recent = recent[-100:]
        if step == 100:
            first_mean = sum(recent) / len(recent)
        if step % max(args.steps // 8, 1) == 0:
            pr = fixed_probe()
            print(f"  step {step:>5}  loss(mean100) {sum(recent)/len(recent):.4f}"
                  f"   molecule RMSD/A  t=200 {pr[200]:.2f}  t=500 {pr[500]:.2f}"
                  f"  t=800 {pr[800]:.2f}")

    end_probe = fixed_probe()
    final_mean = sum(recent) / len(recent)
    first_mean = first_mean or final_mean
    drop = first_mean / max(final_mean, 1e-9)
    probe_drop = start_probe[500] / max(end_probe[500], 1e-9)

    print(f"\nMean loss {first_mean:.4f} -> {final_mean:.4f}  ({drop:.1f}x)")
    print(f"Molecule RMSD at t=500: {start_probe[500]:.2f} A -> {end_probe[500]:.2f} A"
          f"  ({probe_drop:.1f}x)")
    print("  Under ~0.5 A means the model recovers the training molecules from noise.")

    hist = np.zeros(ds.max_atoms + 1)
    for it in items:
        hist[it["n_atoms"]] += 1
    hist = hist / hist.sum()

    coords, types, smask = sample(model, diffusion, 10, hist, ds.n_types,
                                  device=device, steps=250, seed=args.seed)

    print("\nGenerated from the overfitted model:")
    n_valid = 0
    for i in range(coords.shape[0]):
        keep = smask[i]
        syms = [symbols[t] for t in types[i][keep]]
        mol, _ = build_mol(syms, coords[i][keep], (not args.heavy_only))
        smi = to_smiles(mol) if mol else None
        n_valid += smi is not None
        print(f"  {i}: {smi or '(invalid)'}")

    print(f"\n{n_valid}/10 generated molecules are valid.")
    print("\nVERDICT")
    memorised = end_probe[500] < 0.5
    if memorised and n_valid >= 5:
        print("  Low-t probe collapsed and samples parse.")
        print("  Implementation looks correct -> go to step 5.")
    elif memorised:
        print("  Low-t probe collapsed but samples do not parse.")
        print("  The model CAN denoise, so training is fine. The bug is in the")
        print("  REVERSE PROCESS: src/sample.py, the variance terms, the step order.")
    elif probe_drop > 3:
        print("  Probe is falling but has not collapsed yet: UNDERTRAINED, not broken.")
        print(f"  Run again with more steps (--steps {args.steps * 4}).")
        print("  On CPU this is slow; this script is meant for a GPU.")
    else:
        print("  Probe barely moved. The model cannot fit ten molecules.")
        print("  Look ONLY at src/diffusion.py, src/egnn.py and the loss.")
        print("  The sampler is innocent -- it was never reached.")


if __name__ == "__main__":
    main()
