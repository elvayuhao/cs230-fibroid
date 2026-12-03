# Elva MRI pilot — 2026-11-16

## Latest status (2026-11-17)

Stages1/2/3A and the Stage3B energy-matched local diagnostic are complete; **do not relaunch**. Read [Stage3B results](STAGE3B_RESULTS.md): 91 tests passed; all 12 patients/72 conditions independently audited with 301 full-model forwards. Energy matching weakened the apparent lesion-specific response; protected suppression and learned-generator training remain on HOLD. [Stage3B W&B](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/fu57cgpo) is finished. No active GPU work or new paid Stage3 compute. Same remaining conservative budget: $28.50 operating + $10 buffer. Historical launch/budget instructions below must not be rerun.

## Original pilot record (historical)

**Completed:** all three arms finished. See [RESULTS.md](RESULTS.md) for verified comparisons, budget reconciliation and the next proposed diagnostic. The 25% importance-suppression variant degraded validation Dice and increased false positives; no improvement is claimed and no further paid run has been launched.

## Isolation and launch

- Writable checkout: `/Users/elvayu/cs230-fibroid-elva`, branch `elva/cs230-uterine-fibroid`.
- Own remote: `https://github.com/Lorain777/cs230-fibroid-elva.git`. No push performed in this session.
- Do not write to `/Users/elvayu/CS230`, `thecodingkuba/CS230`, or Kuba's W&B.
- Source baseline commit: `5fa7f8f888c9cc51bee53bf05db074dfe2749a4e`.
- Launch-time dirty-tree digest: `066281c09b7f4488`. This is a digest of the local changes at launch, not a Git commit. This operational note was added after launch.
- Modal app: https://modal.com/apps/elvayu20/main/ap-dBZqzNWJAG06JsV6COa0gN
- Own W&B: https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/workspace
- Interpreter / CLI: `.conda-env/bin/python` / `.conda-env/bin/modal`.
- Local verification before launch: **18 tests passed**, `git diff --check` clean.
- Cloud preflight completed: **300/300 cached patients decoded**, no invalid pairs, all five folds disjoint at **204/36/60**, and 1/3/5 input-channel shapes verified.
- Smoke test completed and synced to own W&B: run `ynhi13rm`. This tiny fresh-weight test is not a scientific result.
- Main baseline continuation started: own W&B run `40vxu4f2`.
- Main baseline W0 parity passed before optimization: measured validation Dice `0.5170988943`, absolute difference from recorded value `1.09904e-11`.
- The 15-minute follow-up completed its monitoring and was deleted after completion. Automation ID: `monitor-elva-s-mri-experiment`. It did not authorize duplicate/new paid jobs.

Command submitted (do not rerun while this app is active):

```sh
.conda-env/bin/modal run --detach -m fibroid.modal_campaign::campaign --source-commit 5fa7f8f888c9cc51bee53bf05db074dfe2749a4e --dirty-hash 066281c09b7f4488 --additional-epochs 12 --suppress-ratio 0.25
```

## Budget

The user authorized **$50 additional** Modal resource spend, not $50 lifetime, and not unlimited spending. Prior observed workspace metered usage was $11.20905612 (excluded from this authorization). Credits and net billing do not measure consumption.

One A10G container, maximum 4 CPU cores / 16 GiB memory, no retries, one concurrent container, 12,600-second execution timeout plus 300-second startup allowance. Reserve **$7.1667** at a conservative $2/hour, using a $40 operating envelope and a $10 buffer. This reservation is not an actual invoice. Final actual consumption must be reconciled against Modal metered usage. Build/storage/egress overhead is not claimed to be exactly known.

Runtime ledger: `umd-fibroid-elva-runs:/elva_campaign_20261116/BUDGET_LEDGER_runtime.json`. Open reservations remain charged after a killed container; completed/failed calls retain their full worst-case reservation conservatively. Never run simultaneous launchers or bypass the ledger. Do not change account billing settings.

## Data provenance and gates

The existing Modal input volume `umd-fibroid` is read-only by workflow. Use `/data/cache256`; do not call cache upload or overwrite shared data. Save new outputs only to volume `umd-fibroid-elva-runs`, mounted at `/runs/elva_campaign_20261116`.

The cloud preflight must decode all 300 NPZ image/mask pairs, verify finite values, expected 256 x 256 shapes, valid mask classes, positive voxel volume, matching patient IDs, disjoint folds and 1/3/5-channel loader shapes. The raw local NIfTI audit did not complete: several files are iCloud dataless placeholders. It was stopped, without deleting data. Do not claim that local raw data were all re-audited.

The inherited preprocessing normalizes intensities, resizes images and labels, and uses class 3 as myoma. Several raw mask headers are irregular; pairing by voxel index is an inherited dataset workaround, not verified clinical registration. Fingerprints based on filenames/size/mtime are not cryptographic voxel-content guarantees.

`1/3/5 slices` means adjacent input channels, not 1/3/5 training examples per patient. This pilot uses **one input slice** and fold 0: expected **204 training / 36 validation / 60 outer-test patients**. All model selection is validation-only. Previously viewed test results are not a fresh confirmatory holdout.

## Matched experiment

First run a tiny fresh-weight smoke test, tagged `smoke_test`; exclude its results from scientific comparisons. Then independently initialize each arm from the SAME immutable W0:

- Source W0: `umd-fibroid:/runs/standard_s1/fold0/best.pt`.
- Copy: `/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt`; verify SHA-256 equality and never silently overwrite.
- Historical best epoch 68, validation patient Dice `0.5170988943109904`.
- Each arm must reproduce W0 validation Dice to absolute tolerance `1e-4` **before optimizing**; fail closed otherwise.
- W0 is weights-only. Each arm gets a fresh identical AdamW optimizer, not a resumed historical optimizer.

| Arm | Intervention | Fixed conditions |
|---|---|---|
| A | Continued standard U-Net training | W0, fold 0, seed 0, 12 additional epochs |
| B | Random bottleneck-channel suppression | Same; suppress 25% batch-shared channels |
| C | Importance-based bottleneck-channel suppression | Same number/granularity as B; choose highest absolute activation-times-loss-gradient score |

Common settings: learning rate 0.001, weight decay 0.0001, batch size 16, same augmentation and validation set, FP32, no early stopping before the matched 12-epoch budget. Each arm starts from W0, never from the preceding arm. The control also receives 12 additional epochs; compare C to A **and** B, not only to the historical W0.

The importance method is an **RSC-inspired loss-gradient adaptation**, not a verified reproduction of Kuba's unpublished code or the original paper's exact scoring. Scoring freezes BatchNorm/dropout temporarily; the real training pass updates BN once. Suppression is disabled for evaluation.

## Outputs and interpretation

W&B groups: `elva_campaign_20261116_smoke` and `elva_campaign_20261116_pilot_abc`.

Each experiment has a config-hashed directory containing identity/config provenance, CSV curves, `last.pt` (full optimizer/RNG resume), `best.pt`, epoch-zero W0 parity, `val_summary.json` and `validation_diagnostics.json`. W&B records losses, Dice, timing, suppression and best-checkpoint overlays of the same validation patients/slices.

Report:

1. Best validation patient-averaged Dice and delta from A and W0.
2. Lesion recall at threshold 0.5; detection means at least 10% overlap of each reference 3D connected component.
3. False-positive components per patient at threshold 0.5; single-voxel components count.
4. Recall for the lowest-quartile **training-derived voxel-count proxy**. This is not a clinical small-fibroid cutoff; physical lesion size, resizing and slice spacing require separate validation.
5. Training wall time and GPU cost, because importance scoring adds computation.

An improvement in Dice with worse recall or much higher false positives is a trade-off, not an unqualified success. Patient-level paired differences/bootstrapping can be computed from saved validation records. A single fold/seed and validation-based checkpoint selection cannot establish generalization or clinical benefit. Do not fabricate results or hide negative findings.

## Next stages after evidence review

1. Validate finished A/B/C outputs and their matching identities; inspect failure cases, overlays and lesion metrics.
2. If promising, repeat matched comparisons across seeds/folds within a freshly reconciled remaining budget. If not, investigate suppression strength, BN behavior and optimization rather than selecting by test score.
3. Evaluate a warm-up -> suppression -> unsuppressed fine-tuning schedule against an equal-budget control.
4. Only then introduce lesion-removal counterfactuals with artifact checks and matched random/importance controls. Generated tissue is hypothetical, not proven healthy anatomy; protect lesion evidence rather than indiscriminately deleting important features.
5. Reserve any final test evaluation for a documented locked protocol; label reuse exploratory.

Counterfactual generation and adaptive scheduling are **not yet implemented** by this pilot. No claim of improved accuracy or paper-level novelty is made before results.

Relevant primary sources: [RSC](https://arxiv.org/abs/2007.02454), [CF-Seg](https://arxiv.org/abs/2506.16213), [Partial Convolutions](https://arxiv.org/abs/1804.07723), [UMD dataset](https://doi.org/10.6084/m9.figshare.23541312.v3).
