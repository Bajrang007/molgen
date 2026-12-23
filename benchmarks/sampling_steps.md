# Denoising steps vs quality and cost

2000 samples per setting, seed 0, 200k checkpoint, Tesla T4, commit e18cb14.
Wall time from Kaggle log timestamps.

| steps | wall (2000) | valid | connected | stable | GPU-s / 1000 stable |
|---|---|---|---|---|---|
| 50 | 55.8 s | 73.2% | 65.4% | 34.2% | 82 |
| 100 | 72.1 s | 81.7% | 75.5% | 43.6% | 83 |
| 250 | 140.8 s | 88.5% | 83.0% | 53.0% | 133 |
| 500 | 274.7 s | 90.3% | 85.4% | 54.9% | 250 |
| 1000 | 541.9 s | 92.5% | 87.8% | 55.7% | 486 |

## Quality saturates at ~250 steps
250 -> 1000: 3.85x compute for +2.7 points stability, +4.8 connected.
50 -> 250:   2.52x compute for +18.8 points stability.
The knee is at 250, which is the current default.

## Cost per STABLE molecule falls with FEWER steps
82 GPU-s per 1000 stable at 50 steps vs 486 at 1000 steps - 6x cheaper.
Generating more at lower quality and filtering beats generating fewer at
higher quality, by the stability criterion.

For 10,000 stable molecules: 14 GPU-min at 50 steps, 81 GPU-min at 1000.

## UNTESTED caveat
"Stable" is a valence check, not a geometry check. A 50-step molecule that
passes stability may still have worse bond angles than a 250-step one, which
would surface downstream as parameterisation failures or unstable MD - where
compute per molecule is orders of magnitude higher and the saving would be
wiped out. Settle this by running scripts/diagnose_samples.py on 50-step and
1000-step samples against the same training reference and comparing
canonical-window occupancy and W1. Until then, 250 steps remains the default.
