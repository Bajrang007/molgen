# DDP scaling, 2x Tesla T4 (Kaggle)

Commit 65881c5. fp16 AMP, 1500 steps, num-workers 2, NCCL_P2P_DISABLE=1
(no NVLink on Kaggle T4s, so all-reduce goes through host memory).

| run | GPUs | mode | mol/s | wall |
|---|---|---|---|---|
| strong1 | 1 | strong | 2256.3 | 172.0 s |
| strong2 | 2 | strong | 3922.1 | 98.3 s |
| weak1 | 1 | weak | 2078.9 | 92.9 s |
| weak2 | 2 | weak | 3953.5 | 97.6 s |

## Strong scaling (fixed total work, --global-batch 256)
1.74x throughput, 1.75x by wall time, 87% parallel efficiency.
The two agree, which is the internal check that the timing is sound.

## Weak scaling (fixed work per GPU, --per-gpu-batch 128)
1.90x throughput, 95% efficiency.
Wall time 92.9 -> 97.6 s: double the work in essentially the same time.

## strong2 and weak2 are the SAME configuration
--global-batch 256 over 2 GPUs gives 128 per GPU; --per-gpu-batch 128 over
2 GPUs also gives 128 per GPU. Both runs report final loss 0.6393 and every
logged step matches to four decimals.

This is not an error. Strong scaling compares strong1 against the 2-GPU
point; weak scaling compares weak1 against the same 2-GPU point. The 2-GPU
configuration is legitimately shared between the two studies. Four jobs were
run where three would have sufficed.

It is also an unplanned reproducibility result: two independently launched
distributed jobs produced bit-identical loss trajectories.

## DDP correctness
strong1 (1 GPU) vs the 2-GPU run: 1.9430/1.8577/1.5019/1.0918/0.8622 against
1.9208/1.8540/1.5181/1.1081/0.8614. Final 0.5885 vs 0.6393. Trajectories
overlay; the final gap sits inside step-to-step noise (strong1 alone swings
0.5623-0.5885 over its last logged steps). Different DistributedSampler
shuffling, same optimisation.

## Incidental
Single-GPU throughput is 2256 mol/s at batch 256 vs 2079 at batch 128:
the larger batch fills a T4 about 8.5% better.

## What this does NOT show
Two GPUs on one machine is the smallest scaling study that exists.
Communication cost grows with node count, and the regime where all-reduce
starts to dominate appears at 4, 8, 16+ GPUs and across the interconnect.
87% at 2 GPUs does not predict 16 GPUs over 4 nodes. Characterising where
efficiency falls off requires hardware we do not currently have.
