# Mixed precision, GTX 1650 (Turing sm_75, 4GB, no tensor cores)
QM9 130,831 molecules | batch 32 | hidden 128 | layers 4 | 300 steps | torch 2.16.0+cu132

| precision        | mol/s | vs fp32 |
|------------------|-------|---------|
| fp32             | 672   | --      |
| bf16 (emulated)  | 498   | -26%    |
| fp16 + scaler    | 294   | -56%    |

Loss identical at step 100 in all three (1.8692) - precision is not changing the maths.
Turing has no native bf16; torch.cuda.is_bf16_supported() returns True for the
EMULATED path, so detection uses compute capability >= 8 instead.
GTX 1650 has no tensor cores at all, so fp16 buys no compute speedup and costs
cast + scaler overhead.

Conclusion: do NOT use --amp on this card. Re-measure on Kaggle T4, which is also
Turing but DOES have fp16 tensor cores - fp16 should win there. That comparison is
the one that goes in the report.
