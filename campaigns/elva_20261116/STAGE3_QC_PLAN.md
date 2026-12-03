# Stage 3A: local, training-only perturbation and feature audit

Enabled by the user's "continue" after the Stage-2 result. This is a bounded diagnostic, not another training campaign. Implement through the existing Cursor chat; supervising agent independently reviews/tests before real-data execution. Prefer local CPU: **no paid Modal compute launch, no optimizer, no retraining, no generative-model fitting** in this stage. Reading/downloading the existing cache from Modal is allowed; never change that shared volume.

## Question and scientific limits

Stage 2 did not show a suppression Dice advantage. Does its signed-gradient channel ranking suppress channels that also respond to lesion-region appearance changes, and are those responses distinguishable from matched non-lesion edits? This is a model-behavior and artifact audit. Neither local inpainting nor a sensitivity contrast establishes a causal counterfactual or verified healthy anatomy. Do not score edited images against unchanged original masks as a segmentation-accuracy experiment.

Background, not exact replication: RSC https://arxiv.org/html/2007.02454v1 ; CF-Seg https://arxiv.org/html/2506.16213v1 . The latter's chest-X-ray structural generative model is not implemented here. Our masked edits are explicitly cheap negative-control constructions.

## Scope and sample selection fixed before viewing predictions

- Work only in `/Users/elvayu/cs230-fibroid-elva`, branch `elva/cs230-uterine-fibroid`; existing dirty files belong to the user. New code/tests only, without changing completed trainers or old results. No push/commit/deletion/security-setting changes.
- Raw immutable W0, SHA256 `b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3`, existing standard one-channel U-Net in eval mode. Never choose a newer checkpoint based on these results.
- Read cached folds.json; reproduce fold0/seed0 split (204 train, 36 val, 60 test). Assert disjointness and expected split hash `2c2fbd385c44bd6b` before opening any patient archive. Download/load TRAIN archives only, into a new ignored `run_outputs/stage3_qc_v1/cache/`. Never load validation/test pixels or masks for this diagnostic.
- Deterministically inspect first 24 sorted training IDs, no prediction-based selection. At most one eligible 2D connected myoma component per patient; choose increasing `(area, slice_index, component_id)` among components of 8–256 pixels. Use up to 12 eligible patients; log all considered IDs and exclusion reasons. Stop once 12 eligible; no unbounded scanning. This is a convenience QC subset, not representative/clinical "small lesions".
- Require a dilated surrounding ring (5 pixels) with >=8 uterine-wall pixels (cache label 1), excluding all myoma (label 3). Require three distinct same-shape translated sham masks wholly inside uterine wall, away from any myoma by >3 pixels. Never wrap/crop translated masks; never silently use background as a substitute. Choose sham sites deterministically with seed 20261116; save locations and support masks. Predeclared minimum for a usable QC cohort: 8 eligible patients out of this bounded search (target 12). Fewer than 8 is a feasibility failure, not a successful cohort.

## Two deliberately simple edit constructions

1. `ring_median`: replace only masked pixels with median intensity of the valid local uterine-wall ring.
2. `harmonic`: initialize the masked pixels with that median, then 200 Jacobi iterations of four-neighbor averaging with fixed unedited boundary values. No wrap-around boundary behavior. Reject image-edge-touching edit regions if needed.

Apply both to each lesion region and each of the three same-shape non-lesion shams. Inputs remain float32; no renormalization of the whole image after editing. Original image/mask arrays must remain unchanged. Verify outside-mask change exactly zero, equal lesion/sham support area/shape, finite bounded output, and identity for an empty edit mask. Record RMS edit energy, boundary discontinuity before/after, ring statistics, and target/sham area. Save original, masks, edited images and difference maps for every case/method. They are hypothetical perturbations, not learned/generative reconstructions.

## Feature and score diagnostics

- Extract bottleneck plus skips in eval mode; assert recomposed clean logits equal model(image). Keep all parameters, BN buffers, RNG and existing parameter gradients unchanged. Gradient calculation is allowed only for the detached bottleneck using autograd.grad; no backward/optimizer.
- On ORIGINAL image and original target, compute the same signed spatial-mean correct-class-score gradient ranking used in Stage 2. Top13/256 channels must agree with that implementation (direct parity test).
- For each edited input, compute per-channel mean absolute bottleneck difference divided by mean absolute ORIGINAL channel activation plus epsilon=1e-6. Save denominators, raw differences and normalized values; flag near-zero denominator channels rather than pretending huge ratios are robust evidence.
- For each method, lesion-specific contrast is lesion sensitivity minus median sensitivity across its three sham edits. Save full channel vectors, RSC-selected channel indices, top-sensitivity indices and overlap/enrichment. Report raw and normalized analyses, agreement across edit methods, and whether differences track edit energy/boundary artifacts. Do not label a signed contrast as ground-truth lesion importance.
- Independently on the ORIGINAL image/target, compare clean logits to decoder logits with RSC13 channels masked and three fixed random13 masks. Unchanged clean skip tensors, all BN in eval mode, same channel count. Record foreground mean-logit change, class-balanced score change and original-image soft-Dice change. This is a training-case ablation diagnostic, NOT improved segmentation or validation performance.
- Aggregate per patient (one case per patient), show all individual records and paired comparisons. No hypothesis significance or causal claims from this small convenience sample. Keep the original skip path caveat: bottleneck-only interventions can be bypassed by U-Net skips.

## Safety, reproducibility and tests

Use `.conda-env/bin/python`, fixed CPU threads <=4, deterministic seeds, no extra dependencies unless necessary and reviewed. Reuse installed numpy/scipy/torch/matplotlib/PIL. New output root only, refuse overwrite, record dataset/meta/patient archive/W0/source hashes, all config, selection and exclusion manifest, source identities and unchanged-model audit. Save outputs before optional W&B work.

Tests must cover: known toy-gradient signs/ranking and actual Stage2 ranking parity; recomposed forward parity; no parameter/BN/grads/RNG mutation; train-only loader rejecting val/test IDs *before* reading files; deterministic selection/sham translations; no wrapped/truncated supports; mask identity/empty masks/non-finite rejection; exact outside-mask preservation for BOTH methods; ring exclusion of lesions; equal sham/target support; synthetic end-to-end run with complete records and no output overwrite. Run all 57 existing tests plus new tests.

STOP after implementation/synthetic tests for independent review. Show proposed read-only cache-download commands and local real-data command, changed files and tests. Do not execute the real-data audit, publish W&B, launch Modal, or proceed to protected-suppression training until the supervising chat reviews the code. After review, local execution can proceed under this plan; W&B publishing only to `elvayu-stanford-university/umd-fibroid` in new analysis group `elva_20261116_counterfactual_qc_v1`, with metadata/images clearly marked TRAINING-ONLY / HYPOTHETICAL EDITS. No modification of original training runs.

## Decision gate

Require enough eligible cases and visual/QC evidence that lesion-vs-sham contrasts are interpretable across both edit methods before designing a protected-suppression trainer. Otherwise stop and report artifact/feasibility limitations and a specific revised data/editing plan. Even a passed QC gate is not proof of method efficacy. No additional folds/seeds/test evaluation or automatic overnight sweep. Remaining budget is $28.50 operating plus $10 buffer, but this stage should use **no paid GPU compute**.
