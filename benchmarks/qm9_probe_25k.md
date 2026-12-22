# QM9 generator, probe run (Kaggle T4, fp16+scaler, batch 128)
200k-step run sized from this. 25,000 steps in 1595 s = ~2030 mol/s sustained.

| step   | valid | connected | stable | unique |
|--------|-------|-----------|--------|--------|
| 5,000  | 0%    | 0%        | 0%     | --     |
| 10,000 | 37%   | 9%        | 16%    | 97%    |
| 15,000 | 36%   | 28%       | 12%    | 100%   |
| 20,000 | 58%   | 40%       | 14%    | 99%    |
| 25,000 | 61%   | 44%       | 16%    | 99.5%  |

Step 5,000 reads zero because the model still collapses coordinates: every atom
pair looks bonded, everything is over-valent, nothing builds. Not a bug - it is
what an untrained 3D generator does, and it is why the curve starting at zero is
evidence the model learned rather than arrived pretrained.

Stability is the strict metric, validity the lenient one. The 61% vs 16% gap at
25k steps means molecules parse but are not yet chemically correct. Published QM9
diffusion models reach 90%+ stability after ~1000 epochs; this is 24 epochs.
