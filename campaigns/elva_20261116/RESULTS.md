# Pilot results — completed 2026-11-16

## Decision

**Do not promote the current importance-suppression model.** The completed pilot is negative for this implementation: its best post-update validation Dice is 0.1538 versus 0.5236 for matched baseline continuation, with far more false-positive components. Higher recall does not compensate for this failure. Keep the immutable original W0 and the baseline-continuation checkpoint. No new paid jobs were launched during result monitoring.

All three arms completed 12 additional epochs independently from identical W0. This is one fold and one seed, with 204 training and 36 validation patients; the 60 outer-test patients were not scored or used for selection in this campaign. This is not evidence of clinical benefit or independent generalization.

## Verified results

Metrics below use each arm's **best post-optimization validation-Dice checkpoint**, not necessarily epoch 12. W0 at epoch zero was recorded for comparison but was not eligible for the trainer's post-update `best.pt`. This distinction matters: if initial W0 were eligible, it would beat both suppression arms.

| Arm | Best epoch | Patient Dice | Lesion recall | Small-voxel-proxy recall | False positives/patient | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| A: continued baseline | 1 | 0.523644 | 48.30% (85/176) | 21.05% (8/38) | 7.42 | 431 s |
| B: random suppression, 25% | 11 | 0.491867 | 53.98% (95/176) | 26.32% (10/38) | 15.33 | 435 s |
| C: importance suppression, 25% | 12 | 0.153827 | 67.61% (119/176) | 42.11% (16/38) | 116.36 | 565 s |

Original W0 patient Dice: **0.517099**. A's increase is only **0.006546** (0.65 percentage points), selected on this same validation set; do not present this as a confirmed improvement.

- B versus A: Dice **-0.031777**; 9 patients better, 2 tied, 25 worse.
- C versus A: Dice **-0.369818**; 2 patients better, 1 tied, 33 worse.
- C's false-positive component count is about **15.7 times** A's, and its wall time is about **31% longer**.
- Final-epoch Dice (different from best-checkpoint Dice): A 0.441284, B 0.469084, C 0.153827.

Lesion detection means at least 10% overlap of a reference 3D connected component at probability threshold 0.5. False positives are predicted components touching no reference lesion, including single voxels. The “small” group is a **training-derived lower-quartile voxel-count proxy** (cutoff 24.5 resized voxels), not a clinical size definition. There are 176 validation components, 38 in that proxy group; neither count should be interpreted as independently adjudicated clinical lesions.

Exploratory patient-paired bootstrap 95% intervals for Dice difference versus A: B [-0.05776, -0.00320]; C [-0.44494, -0.29279]. These intervals describe resampling the existing 36 patients after validation-based checkpoint selection; they are not confirmatory statistical evidence, independent-test confidence intervals, or multiple-fold estimates.

## What likely needs investigation

Observed: C dropped from W0 Dice 0.5171 to 0.0941 after its first epoch, while its reported training soft Dice remained around 0.85. Training soft batch Dice and validation hard patient Dice are not directly comparable, but the abrupt collapse plus many false positives warrants a train/evaluation-distribution investigation.

Hypotheses, **not established causes**:

1. Training masks important bottleneck channels while inference restores them. Decoder BatchNorm running statistics learn from masked activations, potentially mismatching the unmasked inference distribution. Preventing duplicate BN updates during scoring does not eliminate this separate distribution-shift problem.
2. High activation-times-loss-gradient importance does not identify a spurious feature. Removing 25% of the most influential channels may remove useful lesion evidence. This pilot is not yet counterfactual-guided protection of lesion features.
3. A fresh optimizer at learning rate 0.001 and abrupt 25% suppression may be too disruptive for this already-trained checkpoint. A's own late-epoch deterioration also suggests continuation should be controlled carefully.

## Next matched experiment (proposed; not launched)

Start with a **no-gradient BatchNorm recalibration diagnostic**: preserve each existing checkpoint, copy it, update only BatchNorm running statistics on the SAME training-only slice stream with suppression disabled, then evaluate the unchanged validation set. Do this for A, B and C, not C alone. Keep optimizer/weights frozen, use no validation/test cases for calibration, save to new output paths, and compare the same four metrics before/after. This tests whether normalization mismatch explains part of the failure; it does not prove that suppression helps.

If that does not resolve the collapse, return to original W0 and run a small, pre-specified **0% / 5% random / 5% importance** comparison, with one common lower continuation learning rate and identical epoch budgets. Do not change multiple settings only for C. A later suppression-to-unsuppressed fine-tuning schedule needs its own equal-budget baseline control. Require Dice plus recall at controlled false-positive burden before extending to folds/seeds or investing in generative counterfactuals.

Do not blindly extend the failed 25% run, choose by outer-test scores, or present increased recall alone as success.

## Verification and preserved evidence

`analyze_pilot.py` returned **PASS** after checking:

- 13 logged rows per arm: epoch zero plus all 12 training epochs; finite losses, Dice, checkpoint tensors.
- Full-resume `last.pt` at epoch 12 and matching best-checkpoint epoch/score.
- Identical W0 SHA-256, split/fold hashes, cache fingerprint, seed, inputs, learning rate, batch size, weight decay, augmentation, epochs, source version and launch digest.
- All three epoch-zero scores match W0 within 1.10e-11; 36 validation patients and identical reference-component voxel counts across arms.
- No campaign `test.json`; campaign manifest successful; budget reservation closed.

Downloaded outputs and checkpoints are preserved under `run_outputs/elva_campaign_20261116/` (gitignored), with the original copies still in the separate Modal output volume. Derived analysis: `analysis_summary.json` and `pilot_comparison.png`. The scientific code and W&B for Kuba were not modified. No Git push was performed.

W&B runs: [A](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/40vxu4f2), [B](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/tbiqu9kt), [C](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/32vbm2nf). The separate tiny smoke run `ynhi13rm` is excluded.

## Budget reconciliation

The app stopped at 00:49:18 Pacific. Its function ran for 1,547.95 seconds. Modal's reported app-attributed metered charges at the post-run check:

- A10G: $0.47361135
- CPU: $0.08372258
- Memory: $0.05524003
- Network egress: $0.00014389
- **Reported app total: $0.61271785**, excluding separately metered volume storage and any delayed updates.

Workspace metered usage changed from $11.20905612 to $11.90615375, a $0.69709763 increase; this includes workspace-level storage and is not a pure app-cost attribution. The runtime ledger's field named `actual_usd` is actually a conservative time-based estimate ($0.859974), not the billing API result. Its retained worst-case accounting charge remains $7.166667, leaving $32.833333 within the $40 operating envelope, plus the untouched $10 buffer under the user's $50 additional authorization. No billing settings were changed and no further paid job was launched. Reconcile storage and delayed charges before any future launch.

The completed-campaign monitor was deleted; it will not keep polling the stopped app or launch further experiments automatically.
