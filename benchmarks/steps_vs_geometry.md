# Do fewer denoising steps hurt molecular GEOMETRY?

The sampling-steps sweep showed cost per STABLE molecule is 6x lower at 50
steps than at 1000. But "stable" is a valence check, not a geometry check.
This tests whether 50-step molecules are actually as good.

2000 samples each, 200k checkpoint, Tesla T4, commit 729c560.
Training reference: 1898 random QM9 molecules, identical for both.

| | 50 steps | 1000 steps | training |
|---|---|---|---|
| angles in canonical windows | 57.5% | 74.7% | 81.2% |
| ratio to training | 0.71 | 0.92 | 1.00 |
| W1 bond angles | 10.35 deg (28.9x floor) | 7.57 deg (21.2x floor) | - |
| charged atoms | 2.15% | 0.75% | 0.04% |
| 109.5 sp3 window ratio | 0.65 | 0.76 | 1.00 |
| 120 sp2 window ratio | 0.57 | 0.87 | 1.00 |
| 180 sp window ratio | 0.13 | 0.31 | 1.00 |
| median bond angle | 105.2 deg | 108.9 deg | 111.8 deg |
| GPU-s per 1000 valid | 16.4 | 291.7 | - |

## Result: 50 steps IS worse
Only 57.5% of bond angles land in canonical windows vs 74.7% at 1000 steps.
Charge errors nearly 3x worse. The sp2 (planar) window is the worst affected.

Selection bias works AGAINST this conclusion and it survives anyway: the
diagnostic only sees molecules RDKit could build - 1462/2000 at 50 steps vs
1854/2000 at 1000. The 50-step numbers come from its best 73% of output and
are still clearly worse.

## Decision: 250 steps stays the default
The 6x cost saving at 50 steps was buying molecules that would fail in the
expensive downstream stages (force-field parameterisation, MD), where compute
per molecule is orders of magnitude higher than generation.

250 steps sits at the quality knee: 88.5% valid, 83.0% connected, 53.0%
stable, 133 GPU-s per 1000 stable.

## Unexplained
W1 on bond LENGTHS is better at 50 steps (0.0136 A, 5.9x floor) than at 1000
(0.0198 A, 8.7x floor) - backwards from every other metric. Most likely an
artefact of the smaller, more heavily filtered 50-step sample. Not resolved;
does not affect the decision, which rests on the angle metrics.
