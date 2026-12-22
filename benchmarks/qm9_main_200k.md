# QM9 generator, main run
Kaggle T4, fp16 + GradScaler, batch 128, 200,000 steps (~190 epochs)
12,953 s wall = 3.6 h | ~1987 mol/s sustained | commit 375b118

| step    | valid | connected | stable | unique | frags |
|---------|-------|-----------|--------|--------|-------|
| 20,000  | 57.4% | 41.3%     | 16.4%  | 97.7%  | 1.3   |
| 40,000  | 72.2% | 59.4%     | 24.0%  | 98.8%  | 1.2   |
| 60,000  | 79.6% | 69.9%     | 32.4%  | 99.1%  | 1.1   |
| 80,000  | 82.8% | 74.3%     | 36.0%  | 99.4%  | 1.1   |
| 100,000 | 83.1% | 77.0%     | 43.9%  | 99.8%  | 1.1   |
| 120,000 | 85.7% | 81.2%     | 44.1%  | 99.8%  | 1.1   |
| 140,000 | 84.8% | 80.7%     | 48.3%  | 99.6%  | 1.0   |
| 160,000 | 85.7% | 81.4%     | 50.5%  | 99.3%  | 1.1   |
| 180,000 | 87.3% | 82.9%     | 49.6%  | 99.9%  | 1.1   |
| 200,000 | 87.2% | 83.2%     | 53.7%  | 99.8%  | 1.0   |

Connectivity plateaus near 85%; stability does NOT plateau and is still rising
linearly at 200k. The model learns plausible geometry before correct valence.
Training stopped at 200k for compute budget, not convergence - stated as such.
Uniqueness 99.8% throughout: no mode collapse.

## Sampling cost (GTX 1650, 250 denoising steps, batch 256)
1000 samples in 103 s | 903 valid (90.3%)
103 GPU-s per 1000 generated | 114 GPU-s per 1000 VALID

This is the planning number for every downstream budget. T4 is roughly 2x faster,
so expect ~55 GPU-s per 1000 valid there. Generating 2000 molecules for one
closed-loop epoch therefore costs ~2 GPU-minutes - negligible next to MD.
