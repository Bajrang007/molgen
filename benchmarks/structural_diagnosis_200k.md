# Structural diagnosis of the 200k checkpoint

Samples: 903 valid of 1000, commit 375b118, GTX 1650, 250 denoising steps.
Training reference: 1898 molecules, random sample of QM9 (n-train 2000).
Heavy-atom means matched: generated 8.6, training 8.8.

## Bond lengths: learned
Median nearest-neighbour shift +0.014 A.
p1/p5/p95 generated 1.14/1.19/1.54 vs training 1.16/1.20/1.54.

## Rings: only 3-rings are wrong
| ring size | gen /100 mol | train /100 mol | ratio |
|---|---|---|---|
| 3 | 136 | 50 | 2.7x |
| 4 | 35 | 43 | 0.8x |
| 5 | 51 | 47 | 1.1x |
| 6 | 16 | 16 | 1.0x |
| 7 | 2 | 3 | 0.7x |

## Bond angles: the defect
| band | generated | training |
|---|---|---|
| <75 deg (3-ring) | 25.9% | 11.1% |
| 75-100 | 12% | 14% |
| 100-115 (sp3) | 30% | 37% |
| 115-130 (sp2) | 25% | 32% |
| >130 | 8% | 6% |

Median angle 107.7 vs 111.8.

Deficit in the sp3 band plus pile-up below 75 deg, with the 75-100 band
slightly UNDER training: a bimodal over-commitment to the triangle motif,
not diffuse angular smearing.

## Formal charges
1.20% of atoms charged (194/16188) vs 0.04% (14/34209) in training.
Consequence of over-valence at crowded atoms, not an independent defect.

## Interpretation
Two readings not separable from this data: (1) three-body geometry converges
slower than two-body; (2) the model captured a real QM9 motif before learning
its correct frequency. Both predict improvement with training, consistent with
stability still rising linearly at 200k while connectivity plateaued at 85%.
Separate them in Phase 2 by running this diagnostic across checkpoints.

## Note on method
First version of this script took the FIRST n training molecules; QM9 is
roughly size-ordered, so the reference was biased small (6.0 vs 8.6 heavy
atoms) and inflated every ring ratio. Fixed by random sampling. The original
hypothesis (atoms packed too close) was REFUTED by the distance data.

## Mode sharpness (added after the figure revealed blurring)

Canonical-window occupancy, fraction of all bond angles:

| window | generated | training | ratio |
|---|---|---|---|
| 60 deg 3-ring | 18.4% | 10.9% | 1.69 |
| 90 deg 4-ring | 8.2% | 10.8% | 0.76 |
| 109.5 deg sp3 | 22.7% | 30.8% | 0.74 |
| 120 deg sp2 | 19.6% | 26.3% | 0.75 |
| 180 deg sp | 0.4% | 2.4% | 0.18 |
| ANY window | 69.4% | 81.2% | 0.85 |

Every window except the triangle is UNDER-occupied, and the three
non-triangle ring/hybridisation windows are depleted by almost the same
factor (0.74-0.76). That is what uniform smoothing looks like. 12 points
of angular mass sit BETWEEN the modes instead of in them.

Linear geometry (180 deg sp) at 0.18 is the single worst failure:
alkynes and nitriles are nearly absent from the output.

## Distribution distance vs measured noise floor

| | value | noise floor | x floor |
|---|---|---|---|
| W1 bond lengths | 0.0200 A | 0.0023 A | 8.7 |
| W1 bond angles | 8.56 deg | 0.36 deg | 23.9 |

Noise floor = W1 between two random halves of the training set.
The floor's halves are ~949 each while the real comparison is 903 vs 1898,
so the comparison carries LESS sampling noise than the floor: both ratios
are conservative lower bounds.

## Correction to the section above
An earlier version of this file reported bond lengths as "matched" on the
strength of a +0.014 A median shift. That was wrong. The median matches;
the DISTRIBUTION does not. Training bond lengths are sharply multimodal
(quantised by bond order) and the generated ones are smoothed across those
modes. A median comparison cannot see this; W1 against a measured floor can.

## Revised interpretation
The model has learned the LOCATION of every geometric distribution but not
its SHARPNESS. Excess mass piles into the mode easiest to hit by accident,
the triangle, which is why 3-rings are over-produced. The 3-ring excess is
a symptom of the blur, not an independent defect.
