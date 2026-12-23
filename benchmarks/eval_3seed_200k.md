# Three-seed evaluation, 200k checkpoint

10,000 samples per seed, seeds 0/1/2, Tesla T4, commit 65881c5.

| metric | mean +- spread |
|---|---|
| validity | 88.0 +- 0.1 % |
| atom stability | 53.1 +- 0.2 % |
| molecule stability | 51.4 +- 0.2 % |
| uniqueness | 97.2 +- 0.2 % |
| novelty | 96.8 +- 0.3 % |

Spreads of 0.1-0.3 points. Single-seed numbers were reliable, but that is
now measured rather than assumed.

NOTE: molecule stability is 51.4%, not the 53.7% reported from the earlier
1000-sample run. The small-sample figure was optimistic by ~2 points.
Report 51.4 +- 0.2.
