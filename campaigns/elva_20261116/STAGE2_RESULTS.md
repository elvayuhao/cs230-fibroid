# Stage 2: completed, independently audited; no suppression Dice advantage

Completed 2026-11-16 at 22:37 PT. All three arms finished 12 additional epochs. Keep the control's epoch-8 checkpoint as the current baseline under the predeclared primary validation-Dice criterion. Preserve every checkpoint and the negative result; do not launch another job from this report.

## Evidence and provenance

- Modal app: [ap-QBaeuIxzAwkFiaklztx8xB](https://modal.com/apps/elvayu20/main/ap-QBaeuIxzAwkFiaklztx8xB), stopped, zero tasks, successful three-arm manifest.
- Launch commit `5fa7f8f888c9cc51bee53bf05db074dfe2749a4e`; launch dirty digest `30c326e1a8fe7472`. Subsequent analysis/report files are not part of that launch digest.
- [Verified W&B comparison](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/j92gg8w1): metrics table, learning curves, paired patient scatterplots, and matched best/final overlays. This is a new analysis run in Elva's project; original training runs were not edited.
- Training runs: [control](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/koxi39er), [random5](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/qgwznhye), [rsc5](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/9iroo2eh), all finished.
- Immutable W0 SHA256: `b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3`.
- Split hash: `2c2fbd385c44bd6b`. Fold 0, seed 0, one input slice; 204 training / 36 validation patients. The 60 test IDs were excluded; Stage 2 did not load their data.
- Independent audit script: `analyze_rsc5.py`. Downloaded evidence: `run_outputs/stage2_downloads/`. Generated audit, checkpoint hashes, plots, media audit, publication receipt and budget snapshot: `run_outputs/stage2_verified/` (ignored artifacts).

## Controlled comparison and audit

Each arm started from the same raw W0 with a fresh AdamW optimizer, learning rate 1e-4, weight decay 1e-4, batch size 16, FP32, and the same augmentation/shuffle stream. All 42 BatchNorm running buffers stayed bitwise equal to W0; affine parameters remained trainable. The control had no suppression. Random5 and RSC5 masked 13/256 bottleneck channels per selected image on exactly half of each minibatch, with identical selected-image gates. RSC5 used signed, class-balanced correct-class gradients independently per image. Inference was unmasked. This is a channel-RSC-inspired segmentation adaptation, not an exact reproduction of the classification paper.

Independent checks passed:

- All three epoch-zero validation Dice values equal **0.5170988943109904**; W0 was eligible for best-checkpoint selection.
- Same split, dataset/fold fingerprints, 36 unique validation IDs, ground-truth lesion sizes, and ordered augmented-input digests across arms.
- Exactly 12 complete epochs, 291 training batches per epoch, and identical random/RSC gate hashes; realized mask fractions match the plan.
- Best, final and resumable last checkpoints present; model/optimizer tensors and reported metrics finite. Saved optimizer/RNG/loader/mask-stream provenance present and consistent.
- Best/final patient-level metrics recomputed from the saved records and matched the reported summaries.
- Same MRI images, ground-truth masks and captions across arms for the fixed overlay cases.

These checks complement the 57 prelaunch local tests documented in `STAGE2_REVIEW.md`. They establish implementation/protocol consistency, not scientific efficacy.

## Results

Best checkpoints selected by mean patient validation Dice, including epoch zero:

| Arm | Best epoch | Patient Dice | Lesion recall | Small-voxel-proxy recall | FP/patient | Mean predicted foreground |
|---|---:|---:|---:|---:|---:|---:|
| Control | 8 | 0.53246 | 84/176 = 47.73% | 6/38 = 15.79% | 8.11 | 0.9733% |
| Random5 | 8 | 0.52882 | 83/176 = 47.16% | 6/38 = 15.79% | 7.69 | 1.0216% |
| RSC5 | 1 | 0.52294 | 82/176 = 46.59% | 8/38 = 21.05% | 4.81 | 0.9716% |

Final checkpoints after the same 12 additional epochs:

| Arm | Patient Dice | Lesion recall | Small-voxel-proxy recall | FP/patient | Mean predicted foreground |
|---|---:|---:|---:|---:|---:|
| Control | 0.49551 | 76/176 = 43.18% | 6/38 = 15.79% | 4.94 | 0.9864% |
| Random5 | 0.48295 | 76/176 = 43.18% | 6/38 = 15.79% | 4.36 | 0.9890% |
| RSC5 | 0.49072 | 80/176 = 45.45% | 7/38 = 18.42% | 5.64 | 1.0046% |

Paired patient Dice differences, intervention minus control:

| Checkpoint comparison | Mean difference | Patients higher / lower / tied |
|---|---:|---:|
| Random5 best vs control best | -0.00363 | 13 / 18 / 5 |
| RSC5 best vs control best | -0.00951 | 12 / 19 / 5 |
| Random5 final vs control final | -0.01257 | 9 / 21 / 6 |
| RSC5 final vs control final | -0.00479 | 16 / 14 / 6 |

Definitions: probability threshold 0.5; patient-mean hard Dice; 3D face-connected reference components detected when at least 10% of their voxels overlap predicted foreground. Small-voxel proxy means component size at or below the training-set 25th percentile (24.5 resized voxels), **not a clinical small-fibroid size definition**. FP counts predicted connected components with no reference overlap, including single voxels; it can miss merged/overlarge prediction errors. Mean ground-truth foreground fraction was 0.8946% for all arms. Metrics must be interpreted together.

## What we learned

1. **Neither suppression arm beats matched control on Dice.** Best RSC5 is 0.00951 below control. This pilot does not support presenting suppression as an established improvement.
2. Best RSC5 has fewer false-positive components and detects two more small-proxy lesions than best control, but lower overall lesion recall and Dice. Moreover, its 8/38 small-proxy detections equal the original W0's 8/38; this is not an improvement over the starting checkpoint. The best RSC and control checkpoints come from different epochs (1 versus 8).
3. All epoch-12 Dice values are below the common W0 value of 0.51710. Longer continuation did not improve validation Dice here. Keep best and final results separate rather than reporting only a favorable point. This alone does not identify a unique cause of deterioration.
4. The catastrophic Dice collapse seen in the earlier importance-suppression pilot did not recur. However, normalization policy, learning rate and suppression implementation all changed between stages; we cannot attribute that difference to just one factor. The earlier BN-only audit remains the cleaner normalization diagnostic.
5. The fixed same-patient overlays show shared misses and boundary errors. For UMD_221129_008's displayed slice, all three models miss the marked region; predictions on UMD_221129_001 shrink substantially by the final epoch. These three largest-GT slices were fixed by validation ordering, not selected for favorable results, but are not representative of all small lesions and are not clinical assessments.

This is one fold and one training seed. Best checkpoints were selected on these same 36 validation patients. Optional paired bootstrap intervals in the JSON are exploratory, conditional on these trained models and this validation selection; they do not measure training-seed uncertainty or provide independent confirmation. No generalization, clinical benefit, cancer-prevention or causal-mechanism claim follows.

## Next proposed matched experiment — not launched

**Hypothesis:** indiscriminately suppressing high-reliance channels may also remove useful lesion evidence. Protecting lesion-sensitive channels could be better than ordinary RSC, but this is untested.

First do a training-only counterfactual-versus-sham feature audit, using the immutable W0 and a fixed training subset. Compare lesion-region hypothetical edits against matched non-lesion sham edits; preserve pixels outside the edit region, use multiple plausible edit constructions and inspect artifacts. Measure how channel activations and correct-class scores change. Ground-truth masks may guide training-only edits, never validation/test inference. Do not call edited tissue verified healthy or interpret sensitivity as proven causality. Stop if editing artifacts dominate the signal.

Only if that audit is credible, preregister a matched comparison of control, random suppression, ordinary RSC and lesion-evidence-protected suppression. Keep W0, BN policy, data streams, optimizer, gates, masking amount, update budget and checkpoint-selection rule equal. Add a sham-guided control if claiming that lesion-targeted information, rather than generic image perturbation, explains a benefit. Choose the rule before seeing further validation results; retain Dice, lesion recall, FP and foreground burden jointly. Independent folds/seeds and a genuinely untouched final evaluation would be necessary later, but are **not authorized by this completed monitoring run**.

This proposal follows the research mapping in `PAPER_TO_EXPERIMENT.md`; it is a hypothesis to test, not a claim of novelty or an implemented result. No Stage 3, generative training, extra folds, sweeps, reruns or Git pushes were performed.

## Budget and handoff

Stage 2 function runtime was 1613.74 seconds; the runtime-based conservative estimate is $0.89652, **not an invoice**. The persistent ledger conservatively retains its full $3.166667 Stage-2 reservation as settled charge. Total campaign conservative charge is now **$11.50**, with **$0 open reservations**, **$28.50 remaining in the $40 operating envelope**, plus the untouched **$10 buffer**. The original authorization is still $50 additional total, not a fresh allowance.

All outputs and checkpoints were preserved. Only Elva's repo, output artifacts and W&B were changed. Kuba's repo/W&B and the shared input volume were not modified. Pause the monitor after delivering this result; any next GPU experiment requires a new scoped decision within the remaining budget.
