# Stage3B: energy-matched local diagnostic — completed and audited

Completed 2026-11-17 after V1 delivery, using Cursor for implementation and the supervising chat for independent review/audit. This is a training-case feature diagnostic, not segmentation training or validation improvement.

## What ran

- Same 12 selected training patients, immutable raw W0, source masks/full-myoma targets and two constructions from Stage3A.
- Four equal-area supports per patient: lesion and three translated uterine-wall shams. Per-method minimum edit RMS is E*. Scale each edit down to doses 0.25, 0.5 and 1.0 times E*, never amplify.
- All 24 patient/method bundles informative; 72 conditions, 288 edited images, 12/12 patients, zero failures. Runner accounting: 12 ranking + 12 parity + 288 edited encodes = 312 calls.
- No optimizer, new checkpoint, validation/test image access, Modal job, source-data change, Git push or teammate-system modification.

## Independent verification

91 local tests passed. The nine legacy source files still matched their prior snapshots. Independent audit recomputed the saved feature vectors using 301 full-model forwards rather than the runner's encoder helper. All 160 Stage3A output hashes, raw W0, masks, exterior pixels, scaling/RMS, full targets, channel rankings and model/gradient state passed. Clean-repeat feature difference was zero; no near-zero normalization denominator. Maximum relative RMS spread: 1.1395408459937343e-6.

The audit's presentation-only `--plots` mode regenerated plots from verified JSON to fix crowded tick labels and patient colors; it did not execute models or modify scientific outputs. All 12 shared-scale case panels were visually inspected. All output numbers and exact provenance remain in `run_outputs/stage3_qc_energy_matched_v1/independent_analysis/verified_summary.json`.

## Results

Positive means a positive patient-mean lesion sensitivity minus median sham sensitivity. Sensitivity is mean absolute bottleneck activation difference, not Dice.

| Method | Dose | Positive patients | Median raw contrast | Mean RSC13 overlap | Sign flips versus Stage3A |
|---|---:|---:|---:|---:|---:|
| Ring median | 0.25 | 4/12 | -1.74803e-5 | 0.8333/13 | 5/12 |
| Ring median | 0.50 | 3/12 | -3.49293e-5 | 0.9167/13 | 4/12 |
| Ring median | 1.00 | 4/12 | -5.40209e-5 | 0.9167/13 | 3/12 |
| Harmonic | 0.25 | 4/12 | -1.35492e-5 | 1.0833/13 | 6/12 |
| Harmonic | 0.50 | 4/12 | -3.02304e-5 | 1.0833/13 | 6/12 |
| Harmonic | 1.00 | 5/12 | -4.32402e-5 | 1.0000/13 | 5/12 |

All six median normalized contrasts are also negative. At dose 1, positive-patient counts fell from 7 to 4 (median) and 10 to 5 (harmonic) out of the same 12. Cross-method median rank correlations were 0.870/0.874/0.827 for doses 0.25/0.5/1.0; agreement is not causal validity. Overlap statistics are descriptive, not an independent-channel significance test.

## Interpretation and stop gate

The earlier apparent lesion specificity is not robust to matching edit strength. This does not establish that energy was the sole cause, that W0 ignores lesions or that counterfactual methods cannot work. Context, texture, perturbation direction and boundary artifacts remain unmatched; scaled edits are partial hypothetical perturbations, not healthy tissue or complete lesion removal. These selected training cases cannot establish held-out generalization.

**HOLD protected suppression and learned-generator training.** Preserve Stage2 control best epoch 8 (patient validation Dice 0.5324556181), not a later degraded checkpoint. Ask the TA whether to prioritize edit validity/stronger controls or independent baseline replication and clinically meaningful evaluation. Do not select a favorable dose/patient or launch paid follow-ups automatically. Partial-convolution/diffusion training, adaptive schedule, protected-suppression efficacy and extra folds/seeds remain unrun.

## Published evidence and budget

- [Stage3B W&B](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/fu57cgpo): finished, read-back verified, 22 remote files, 72-condition table, two scientific plots, all 12 case panels and audit artifact.
- [V1 evidence gallery](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/njyfb6i0): finished; original experimental runs unchanged.
- [Milestone V1](https://docs.google.com/document/d/1DywYBpBv4jpTv-wzVKAWeGbdlaMbbBYKKUsV2TTEl9c/edit): historical evidence before Stage3B.
- [Milestone V2](https://docs.google.com/document/d/1uG9vVa3INYoqbuOQsHEApns3E6Dx4-hxegfptgqporU/edit): full record plus Stage3B, presentation notes and TA questions.
- Same original $50 additional total: $11.50 conservative settled charge, $0 reserved, $28.50 operating capacity plus $10 buffer. No new GPU spending during this follow-up; accounting is not a billing invoice. No new automation; Stage2 monitor remains paused.

## Delivery verification

V1 native Google Doc retained unchanged (25-page extended briefing). V2 native copy updated and exported/rendered: 28 pages, 10 native tables, 16 inline figures/screenshots, no unfilled placeholders. Corrected two pagination orphans; inspected the new result table, all-case contact sheet, dose/before-after plots and shared-scale case panels. The PDF QA copy is `run_outputs/milestone_v2/report_v2.pdf`, not the original three-page submission. V1 retains brief primary-source quotations; V2 paraphrases the design map and preserves references. Own W&B readback confirms 26 runs, Stage3B finished, 22 files, 72 conditions, 12 patients. Latest Modal app list is empty. Cursor acknowledged completion/HOLD and stopped; final runner/test SHA256 still match the reviewed values. `git diff --check` passes. No Git push or new paid job.
