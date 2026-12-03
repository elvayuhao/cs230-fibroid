# Training-only BatchNorm diagnostic — completed and independently audited

2026-11-16, Modal app `ap-GLmOoRx05k9eXX7c8MR3bU`. Actual function duration 128.43 s. Source commit `5fa7f8f888c9cc51bee53bf05db074dfe2749a4e`, launch dirty digest `b33d331fbf6406a4`.

| Source | Dice before → after | Lesion recall before → after | Small-voxel-proxy recall before → after | FP/patient before → after |
|---|---:|---:|---:|---:|
| Original W0 | .5171 → .5043 | .4432 → .3920 | .2105 → .1842 | 5.25 → 4.08 |
| A baseline | .5236 → .5239 | .4830 → .3977 | .2105 → .1316 | 7.42 → 5.78 |
| B random 25% | .4919 → .4835 | .5398 → .3977 | .2632 → .0789 | 15.33 → 6.67 |
| C importance 25% | .1538 → .4233 | .6761 → .4773 | .4211 → .2368 | 116.36 → 11.89 |

Only BatchNorm running buffers changed. Independent comparison of downloaded checkpoint tensors confirmed every parameter and non-BN buffer remained bitwise identical, source SHA256 unchanged, all tensors/metrics finite, all models in evaluation mode, identical split hash `2c2fbd385c44bd6b`, identical 36 validation IDs, and the same 4,661 training slices / 292 calibration batches (last batch 5). No test cases were loaded. The last small batch receives equal batch weight under cumulative averaging.

Interpretation: changing normalization statistics alone partially reverses C's failure. This supports a normalization-mismatch contribution but is not proof that masking was its sole cause. C remains below A and has approximately twice A's post-recalibration false positives. Recalibration also changes recall in A/B/W0, so it cannot be promoted selectively for C. There is no demonstrated suppression-method advantage or clinical/generalization benefit.

The next controlled pilot will use **frozen W0 BatchNorm running buffers in all arms**, with affine parameters still trainable, as a pre-specified mechanism-control intervention. This is a new protocol, not directly comparable as an isolated one-factor change against the earlier pilot. Within the new pilot, compare only matched arms. No further training of the failed C checkpoint.

W&B analysis runs: W0 `sbt7gcqj`, A `e15mi2i4`, B `jwvpr5to`, C `r6z6z5bj`. The verified comparison image/table is in [comparison run](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/8vuwwd2u).

Downloaded evidence is under `run_outputs/elva_campaign_20261116/bn_recalibration_v1/bn_recalibration_v1/` (nested directory is the Modal downloader layout), including `verified_bn_comparison.json`, before/after patient records, checkpoints and `bn_comparison.png`. Audit script: `analyze_bn.py`.

Persistent budget ledger: $8.333333 conservative accounting charge, no open reservation, $31.666667 remaining in $40 operating envelope plus $10 buffer. This is a conservative reservation ledger, not a claim about billed cost. No new $50 allowance was created.
