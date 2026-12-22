"""Step 5: training, with EMA, checkpointing, CSV logging and optional DDP.

Run on one GPU:
    python -m src.train --data data/qm9.npz --steps 20000 --out runs/base

Run on two GPUs (step 9):
    torchrun --nproc_per_node=2 -m src.train --data data/qm9.npz --steps 20000 \
        --out runs/ddp2 --global-batch 256

Two scaling modes, and they must not be confused:
  --global-batch  fixed total batch, split across GPUs  -> STRONG scaling
  --per-gpu-batch fixed batch per GPU, total grows      -> WEAK scaling
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .data import MoleculeDataset
from .diffusion import Diffusion
from .egnn import EGNNDiffusion
from .evaluate import evaluate
from .sample import sample


class EMA:
    """Exponential moving average of weights. Sample from these, not the raw ones.

    On diffusion models this is one of the largest quality wins available and
    costs almost nothing.
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


def setup_distributed() -> tuple[int, int, bool]:
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        return dist.get_rank(), dist.get_world_size(), True
    return 0, 1, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/base")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--global-batch", type=int, default=None)
    p.add_argument("--per-gpu-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="bf16 mixed precision")
    p.add_argument("--heavy-only", action="store_true",
               help="drop hydrogens: faster, but bond-order perception becomes\n                     unreliable and validity is not comparable to published numbers")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=0,
                   help="sample and score this often; 0 disables")
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None,
                   help="path to ckpt.pt to continue from; step count carries over")
    args = p.parse_args()

    rank, world, distributed = setup_distributed()
    torch.manual_seed(args.seed + rank)
    device = f"cuda:{rank % max(torch.cuda.device_count(), 1)}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    if args.global_batch is not None:
        batch = args.global_batch // world          # strong scaling
        mode = "strong"
    else:
        batch = args.per_gpu_batch                  # weak scaling
        mode = "weak"

    dataset = MoleculeDataset(args.data, with_hydrogens=(not args.heavy_only))
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(
        dataset, batch_size=batch, shuffle=sampler is None, sampler=sampler,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), drop_last=True,
    )

    model = EGNNDiffusion(dataset.n_types, args.hidden, args.layers).to(device)
    ema = EMA(model, args.ema_decay)
    net = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None) if distributed else model
    diffusion = Diffusion(args.timesteps, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-12)

    # Mixed precision: bfloat16 needs Ampere or newer. On Turing (GTX 16xx,
    # RTX 20xx) bf16 is unavailable, so fall back to float16 -- which DOES need
    # a gradient scaler, because fp16 gradients underflow to zero without one.
    amp_dtype = None
    if args.amp and torch.cuda.is_available():
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    if rank == 0:
        print(f"device={device}  amp={amp_dtype}  scaler={'on' if scaler.is_enabled() else 'off'}", flush=True)

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, "train_log.csv"), "a", newline="")
        writer = csv.writer(log)
        if log.tell() == 0:
            writer.writerow(["step", "loss", "loss_x", "loss_h", "lr", "grad_norm",
                             "mol_per_s", "world", "mode", "wall_s"])

    if rank == 0 and args.eval_every:
        hist = dataset.atom_count_histogram()
        eval_log = open(os.path.join(args.out, "eval_log.csv"), "a", newline="")
        eval_writer = csv.writer(eval_log)
        if eval_log.tell() == 0:
            eval_writer.writerow(["step", "validity", "validity_connected",
                                  "mol_stability", "atom_stability", "uniqueness",
                                  "mean_fragments", "mean_atoms",
                                  "sample_s", "wall_s"])

    start_step = 0
    if args.resume:
        blob = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        ema.shadow.load_state_dict(blob["ema"])
        opt.load_state_dict(blob["opt"])
        start_step = int(blob.get("step", 0))
        if rank == 0:
            print(f"resumed from {args.resume} at step {start_step}", flush=True)

    step, epoch, t_start, seen = start_step, 0, time.time(), 0
    warm_done = None
    net.train()

    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)        # without this every epoch reuses one shuffle
        for b in loader:
            if step >= args.steps:
                break
            x = b["x"].to(device, non_blocking=True)
            h = b["h"].to(device, non_blocking=True)
            mask = b["mask"].to(device, non_blocking=True)

            if amp_dtype is not None:
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss, parts = diffusion.loss(net, x, h, mask)
            else:
                loss, parts = diffusion.loss(net, x, h, mask)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            lr = args.lr * min(1.0, (step - start_step + 1) / max(args.warmup, 1))
            for g in opt.param_groups:
                g["lr"] = lr
            scaler.step(opt)
            scaler.update()
            ema.update(model)

            step += 1
            seen += x.shape[0] * world
            if step == start_step + 50:                  # discard warm-up before timing
                warm_done, seen = time.time(), 0

            if rank == 0 and step % args.log_every == 0:
                elapsed = time.time() - (warm_done or t_start)
                writer.writerow([step, f"{loss.item():.5f}", f"{parts['loss_x']:.5f}",
                                 f"{parts['loss_h']:.5f}", f"{lr:.2e}", f"{gn:.3f}",
                                 f"{seen / max(elapsed, 1e-9):.1f}", world, mode,
                                 f"{time.time() - t_start:.1f}"])
                log.flush()
                print(f"step {step:>6}  loss {loss.item():.4f}  "
                      f"{seen / max(elapsed, 1e-9):7.1f} mol/s", flush=True)

            if rank == 0 and args.eval_every and step % args.eval_every == 0:
                # Sample from the EMA weights - that is what you would ship.
                t_eval = time.time()
                coords, types, smask = sample(
                    ema.shadow, diffusion, args.eval_n, hist, dataset.n_types,
                    device=device, steps=args.eval_steps, seed=step)
                res = evaluate(coords, types, smask,
                               with_hydrogens=(not args.heavy_only), seed=step)
                took = time.time() - t_eval
                eval_writer.writerow([step, f"{res.validity:.4f}",
                                      f"{res.validity_connected:.4f}",
                                      f"{res.mol_stability:.4f}",
                                      f"{res.atom_stability:.4f}",
                                      f"{res.uniqueness:.4f}",
                                      f"{res.mean_fragments:.2f}",
                                      f"{res.mean_atoms:.2f}", f"{took:.1f}",
                                      f"{time.time() - t_start:.1f}"])
                eval_log.flush()
                print(f"  [eval @ {step}] valid {res.validity:.1%}  "
                      f"CONNECTED {res.validity_connected:.1%}  "
                      f"frags {res.mean_fragments:.1f}  "
                      f"stable {res.mol_stability:.1%}  "
                      f"unique {res.uniqueness:.1%}  ({took:.0f}s)", flush=True)
                net.train()

            if rank == 0 and step % args.ckpt_every == 0:
                torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict(),
                            "opt": opt.state_dict(), "step": step, "args": vars(args)},
                           os.path.join(args.out, "ckpt.pt"))
        epoch += 1

    if rank == 0:
        torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict(),
                    "opt": opt.state_dict(), "step": step, "args": vars(args)},
                   os.path.join(args.out, "ckpt.pt"))
        log.close()
        print(f"done in {time.time() - t_start:.1f}s")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
