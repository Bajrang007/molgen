"""Step 8: performance measurement.

Produces the rows your mentor report needs. Three rules are built in, because
they are the difference between a measurement and an anecdote:

  1. Warm-up is discarded (the first 50 steps include CUDA kernel compilation).
  2. Every timing is repeated and reported with its spread.
  3. Hardware and configuration travel with the number.

Run:
    python -m src.bench --data data/qm9.npz --what train
    python -m src.bench --data data/qm9.npz --what sample --ckpt runs/base/ckpt.pt
    python -m src.bench --data data/qm9.npz --what workers
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import MoleculeDataset
from .diffusion import Diffusion
from .egnn import EGNNDiffusion
from .sample import sample


def hardware() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cpu": platform.processor() or "unknown"}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    else:
        info["gpu"] = "none (CPU run)"
    return info


def time_training(ds, batch, hidden, layers, steps, warmup, amp, device, workers=2):
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True,
                        num_workers=workers, pin_memory=torch.cuda.is_available())
    model = EGNNDiffusion(ds.n_types, hidden, layers).to(device)
    diff = Diffusion(1000, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    amp_dtype = None
    if amp and torch.cuda.is_available():
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    done, t0, counted = 0, None, 0
    it = iter(loader)
    while done < steps + warmup:
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            continue
        x, h, m = b["x"].to(device), b["h"].to(device), b["mask"].to(device)
        if amp_dtype is not None:
            with torch.autocast("cuda", dtype=amp_dtype):
                loss, _ = diff.loss(model, x, h, m)
        else:
            loss, _ = diff.loss(model, x, h, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        done += 1
        if done == warmup:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0, counted = time.time(), 0
        elif done > warmup:
            counted += x.shape[0]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return {"mol_per_s": counted / elapsed, "steps_per_s": steps / elapsed,
            "peak_vram_gb": round(peak, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--what", choices=["train", "sample", "workers", "batch"], default="train")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    p.add_argument("--out", default="benchmarks/results.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    report = {"hardware": hardware(), "what": args.what, "config": vars(args)}

    if args.what == "train":
        runs = [time_training(ds, args.batch, args.hidden, args.layers,
                              args.steps, args.warmup, args.amp, device)
                for _ in range(args.repeats)]
        rates = [r["mol_per_s"] for r in runs]
        report["runs"] = runs
        report["mol_per_s_mean"] = statistics.mean(rates)
        report["mol_per_s_std"] = statistics.pstdev(rates)

    elif args.what == "workers":
        report["sweep"] = {}
        for w in [0, 2, 4, 8]:
            r = time_training(ds, args.batch, args.hidden, args.layers,
                              args.steps, args.warmup, args.amp, device, workers=w)
            report["sweep"][w] = r["mol_per_s"]
        best, worst = max(report["sweep"].values()), min(report["sweep"].values())
        report["verdict"] = ("data-loader bound: more workers help"
                             if best / max(worst, 1e-9) > 1.15 else
                             "compute bound: safe to report scaling")

    elif args.what == "batch":
        report["sweep"] = {}
        for b in [16, 32, 64, 128, 256]:
            try:
                r = time_training(ds, b, args.hidden, args.layers, 100, 30, args.amp, device)
                report["sweep"][b] = r["mol_per_s"]
            except RuntimeError as e:
                report["sweep"][b] = f"OOM: {str(e)[:60]}"
                break

    elif args.what == "sample":
        if not args.ckpt:
            raise SystemExit("--ckpt required for sampling benchmark")
        blob = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = EGNNDiffusion(ds.n_types, args.hidden, args.layers).to(device)
        model.load_state_dict(blob["ema"])
        diff = Diffusion(1000, device=device)
        hist = ds.atom_count_histogram()

        report["sampling"] = {}
        for nsteps in [100, 250, 1000]:
            t0 = time.time()
            coords, types, mask = sample(model, diff, 128, hist, ds.n_types,
                                         device=device, steps=nsteps, seed=0)
            dt = time.time() - t0
            report["sampling"][nsteps] = {
                "molecules_per_min": 128 / dt * 60,
                "gpu_seconds_per_1000": dt / 128 * 1000,
            }
        report["note"] = ("divide gpu_seconds_per_1000 by the valid fraction from "
                          "evaluate.py to get GPU-seconds per 1000 VALID molecules -- "
                          "that is the number the pipeline budget is built from")

    print(json.dumps(report, indent=2, default=str))
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(report, default=str) + "\n")


if __name__ == "__main__":
    main()
