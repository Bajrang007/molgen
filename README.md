# Phase 1 — 3D molecule generator

A pocket-free 3D diffusion model for QM9, with the tests, evaluation harness and
benchmark scripts that make its numbers defensible. This is Phase 1 of the
closed-loop drug design project. Phase 2 adds pocket conditioning on top of the
same four components.

Nothing here touches proteins, simulation or the cluster.

---

## 0. Setup (about 20 minutes)

```bash
git init molgen && cd molgen        # or clone your own repo
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` deliberately does not pin a CUDA version. Install torch to
match your own GPU:

```bash
# NVIDIA GPU, CUDA 12.x
pip install torch --index-url https://download.pytorch.org/whl/cu124
# CPU only (fine for the tests and the overfit run, too slow for real training)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Record your hardware now — every performance number below is meaningless
without it:

```bash
python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" | tee hardware.txt
nvidia-smi | tee -a hardware.txt
```

---

## 1. Get the data

```bash
pip install torch_geometric                       # needed only by this one script
python -m scripts.fetch_qm9 --out data/qm9.npz
```

Small GPU? Start with a subset and scale up later:

```bash
python -m scripts.fetch_qm9 --out data/qm9_30k.npz --limit 30000
```

Two offline options, useful before QM9 finishes downloading:

```bash
# 150 REAL molecules, 3D geometry built by RDKit. Enough to run the step-4 gate.
python -m scripts.fetch_qm9 --demo --out data/demo.npz

# fake blobs: proves the plumbing runs, proves nothing about chemistry
python -m scripts.fetch_qm9 --synthetic --out data/synthetic.npz
```

Before anything else, check that all six stages connect — one minute, no GPU:

```bash
python -m scripts.smoke_test
```

**Check that closes this step** — draw five molecules back out of the loader and
confirm they look real:

```bash
python -m scripts.inspect_data --data data/qm9.npz --n 5
```

**Hydrogens are included by default, and you should keep them.** It is tempting
to drop them — half the atoms, faster training — but bond-order perception
falls apart without them. RDKit's `DetermineBonds` has no hydrogens to satisfy
valence with, so it invents multiple bonds: a benzene ring comes back as
`c1c#cc#cc#1` instead of benzene. In heavy-atom mode the code falls back to
connectivity only, with every bond single, which means your validity number
measures whether the connectivity is sane rather than whether the chemistry is
right, and is not comparable to published results.

`--heavy-only` exists for quick experiments. Do not report numbers from it.

---

## 2 and 3. Test the noise process and the network, separately

```bash
python -m pytest tests/ -v
```

Eight tests. They cover, with no training involved:

| Test | What breaks if it fails |
| --- | --- |
| `test_noised_data_reaches_the_prior` | Sampling starts from a distribution the model never saw |
| `test_closed_form_matches_iterative_noising` | Your schedule maths is wrong |
| `test_exact_reconstruction_from_true_noise` | The reconstruction formula is wrong |
| `test_noising_keeps_molecules_centred` | Translation invariance silently lost |
| `test_rotation_equivariance` | The architecture is not equivariant — training cannot fix this |
| `test_translation_invariance` | An absolute coordinate leaked into a scalar path |
| `test_permutation_equivariance` | Atom ordering affects the output |
| `test_output_stays_centred` | Predicted noise leaves the subspace |

All eight must pass before you train anything.

---

## 4. The gate: memorise ten molecules

```bash
python -m scripts.overfit --data data/demo.npz --steps 6000    # or your QM9 file
```

**Do not judge this by the training loss.** A fresh timestep is drawn every
step, so the loss swings by 50% between consecutive steps and you cannot read a
trend off it. The script instead prints a *fixed probe*: noise the ten
molecules by a fixed amount with a fixed random draw, denoise them, and measure
**how far the recovered molecule is from the original, in angstroms**.

Measuring in molecule space rather than noise space matters. For an
epsilon-prediction model the noise error is naturally large at low t and small
at high t, so a noise-space probe looks like failure even when the model is
learning fine. Molecule RMSD is the thing that actually means memorisation:
given a heavily noised input, does it snap back to one of the ten? Under about
0.5 A at t=500 means yes.

Then read the verdict:

- **Probe collapsed, samples parse** — implementation is correct, go to step 5.
- **Probe collapsed, samples garbage** — the model can denoise, so training is
  fine. The bug is in the reverse process: `src/sample.py`, the variance terms,
  the step order. Look nowhere else.
- **Probe falling but not collapsed** — undertrained, not broken. More steps.
- **Probe barely moved** — the bug is in `src/diffusion.py`, `src/egnn.py` or
  the loss. The sampler is innocent; it was never reached.

Minutes on a GPU, considerably longer on CPU. Do not continue until the first
case is what you see.

---

## 5. Train

```bash
python -m src.train --data data/qm9.npz --out runs/base \
    --steps 20000 --per-gpu-batch 64 --amp
```

Writes `runs/base/train_log.csv` (step, loss, lr, grad norm, molecules/sec) and
`runs/base/ckpt.pt` every 2000 steps, including optimizer and EMA state — the
same checkpoint code Phase 7 needs for cluster restarts.

Sample periodically while it trains and plot validity against step. Loss alone
does not tell you whether the molecules are any good:

```bash
python -m scripts.eval_checkpoint --data data/qm9.npz --ckpt runs/base/ckpt.pt --n 500
```

---

## 6. Generate

```bash
python -m scripts.generate --data data/qm9.npz --ckpt runs/base/ckpt.pt \
    --n 1000 --steps 250 --out samples/base.sdf
```

Open `samples/base.sdf` in PyMOL or ChimeraX, or render a grid:

```bash
python -m scripts.grid_image --sdf samples/base.sdf --out figures/samples.png
```

That grid is the figure that makes the project real to your mentor.

---

## 7. Evaluate

```bash
for SEED in 0 1 2; do
  python -m scripts.eval_checkpoint --data data/qm9.npz --ckpt runs/base/ckpt.pt \
      --n 10000 --seed $SEED --csv results/eval.csv
done
python -m scripts.summarise --csv results/eval.csv
```

Three seeds, then mean and spread. Report `82 ± 3%`, never `82.4%`. It costs
minutes and it is immediately visible to anyone who knows what they are reading.

---

## 8. Measure performance

```bash
python -m src.bench --data data/qm9.npz --what train      # throughput, 3 repeats
python -m src.bench --data data/qm9.npz --what workers    # data-loader bound?
python -m src.bench --data data/qm9.npz --what batch      # batch size sweep
python -m src.bench --data data/qm9.npz --what sample --ckpt runs/base/ckpt.pt
```

Run the `workers` sweep before quoting any scaling number. If it says
data-loader bound, your GPU is starving and a scaling result would be measuring
your disk, not your model.

The sampling benchmark gives GPU-seconds per 1000 molecules. Divide by the valid
fraction from step 7 to get **GPU-seconds per 1000 valid molecules** — the single
number the entire downstream pipeline budget is built from, and the basis of your
PARAM request.

---

## 9. Two GPUs

```bash
# STRONG scaling: fixed total work, split across GPUs
torchrun --nproc_per_node=1 -m src.train --data data/qm9.npz --out runs/s1 --global-batch 128 --steps 2000
torchrun --nproc_per_node=2 -m src.train --data data/qm9.npz --out runs/s2 --global-batch 128 --steps 2000

# WEAK scaling: fixed work per GPU, total grows
torchrun --nproc_per_node=1 -m src.train --data data/qm9.npz --out runs/w1 --per-gpu-batch 64 --steps 2000
torchrun --nproc_per_node=2 -m src.train --data data/qm9.npz --out runs/w2 --per-gpu-batch 64 --steps 2000
```

Speedup = 1-GPU time / 2-GPU time. Efficiency = speedup / 2. Label which mode
each number came from; conflating the two is the most common mistake in student
scaling sections.

**Before reporting speed, verify correctness**: with the same global batch and
seed, the 2-GPU loss curve must track the 1-GPU curve. If it does not, the usual
causes are a missing `sampler.set_epoch()` (already handled in `src/train.py`) or
a wrong loss reduction across ranks.

On Kaggle's dual T4 there is no NVLink, so communication is over PCIe and your
efficiency will look worse than on a cluster node. Report that alongside the
number — it explains your result and predicts that PARAM should do better.

---

## 10. The mentor package

Four figures: loss with validity on the same axis, the sample grid, scaling bars,
validity against sampling steps. Two tables: quality and performance, both with
hardware and sample counts in the header. One slide: GPU-hours needed, derived
from step 8.

State before being asked: these are QM9 numbers with no protein conditioning;
the hardware is a T4, not PARAM; the model is deliberately smaller than published
ones and gets benchmarked against one in Phase 2.

---

## Layout

```
src/data.py        QM9 loading, centring, scaling
src/diffusion.py   noise schedule, forward process, loss   (no network)
src/egnn.py        equivariant network                     (no diffusion)
src/sample.py      reverse process
src/chem.py        bond perception, validity, stability
src/evaluate.py    the metric harness
src/train.py       training loop, EMA, checkpoints, DDP
src/bench.py       performance measurement
tests/             the eight checks
scripts/           data fetch, overfit gate, generate, evaluate
```

`diffusion.py` imports no network and `egnn.py` imports no diffusion. That
separation is what makes steps 2 and 3 testable in isolation, which is what
makes step 4 a clean three-way diagnosis.

## Why no PyTorch Geometric in the model

Padded tensors with a mask, plain PyTorch. Nine atoms per molecule makes a fully
connected graph cheap, PyG version clashes on clusters are a real and common
problem, and the dense form is easier to read when you are explaining your own
code in a viva. A distance cutoff replaces the dense pairwise block in Phase 2,
when pockets bring hundreds of atoms.

---

## What has and has not been verified

Verified by running it:

- All eight tests pass, including rotation equivariance on an untrained network.
- `scripts.smoke_test` runs all six stages end to end.
- Bond perception reproduces benzene, pyridine and ethanol from 3D coordinates,
  and marks a clashed carbon cluster unstable.
- The loader round-trips real molecules: ethanol in, ethanol out, centre of mass
  at 1e-8.
- Training runs, the loss falls, and the overfit probe falls. Ethanol appeared
  among the generated molecules in a short overfit run.

NOT verified, because it needs a GPU:

- That the model reaches good validity on full QM9. Nobody has trained this to
  convergence yet. That is your step 5, and the numbers it produces are yours.

Two bugs were found and fixed while testing, both worth knowing about because
they are the kind that do not announce themselves:

1. **NaN after a few dozen steps.** Self-pairs and padded pairs sit at distance
   exactly zero, and the derivative of `sqrt` at zero is infinite. Masking
   afterwards does not save you: `0 * inf` is NaN. Fixed with an epsilon inside
   the square root in `src/egnn.py`. The forward pass looks perfectly healthy;
   it only breaks once gradients flow.
2. **Benzene reported unstable.** Aromatic C-C sits at 1.39 A, between the
   single and double reference lengths, so the valence counter scored it as a
   double bond and every aromatic carbon came out over-valent. Fixed with an
   explicit aromatic window counted as 1.5 in `src/chem.py`.

## Mixed precision on older GPUs

`--amp` picks its own dtype: bfloat16 where the card supports it (Ampere and
newer), float16 otherwise. Turing cards — GTX 16xx and RTX 20xx — have no
bfloat16, so they get float16 plus a gradient scaler, because fp16 gradients
underflow to zero without one. The run prints which it chose at startup.

Turing also has no tensor cores on the GTX 16xx line, so expect little or no
speedup there. Keep the mixed-precision comparison for a T4.
