# Cross-job stream review — 28 November 2026

## Observed, not inferred

- `sampling_v1/slice_uniform` and `anatomy_context_v1/anatomy` have identical source SHA, split IDs, epoch-zero report, sampler weights SHA, learning rate, batch size and step budget. Their first seven observed augmented-input epoch digests differ at every epoch.
- A read-only CPU replay in the already active container, using all 204 training patients and 291 batches, exactly reproduces the anatomy epoch-one digest `504df224e19e365154b45ea79e61d962e39416c4a2264da952fe653a8eebe90e`. It does not reproduce the control digest `2573e50582a70f9cd386840e4a6b471c507251b73e6a078aad21c26a64de7964`.
- Repeating replay with `ATEN_CPU_CAPABILITY=default` leaves sampled-index and raw-input hashes identical to the AVX2 replay, but changes augmented image and thresholded-target hashes. This demonstrates CPU-path sensitivity in this augmentation pipeline. It does **not** establish which path the earlier control used, or exclude changed cached training data.
- Metadata identifies the earlier job as NVIDIA A10 and the current job as NVIDIA A10G, with the same nominal OS/Python, 4 CPU count and 16 GiB memory. CPU model/capability for the old job was not recorded. Do not label hardware as the proven cause.
- An independent synthetic check of `augment_seeded` finds another limitation: with an identical center slice and repeated neighbors, 1-channel versus 3-channel input gets different center-channel Gaussian noise under the same seed (`randn_like` is shape-dependent). Target transforms match; center image max/mean absolute differences in the fixed fixture were .15291166/.03298719. A claim of exact center-input pairing is therefore unsupported in current context3.

## Current results and containment

- Anatomy completed 12 epochs: selected best patient Dice .51848436 at epoch2; final .48559811. Best component recall 81/176, small voxel proxy 8/38, FP/patient 5.44444. These are provisional single-arm validation results, not an audited causal comparison.
- Its W&B run `678b0618` finished and exported 824 best-checkpoint validation slices. Added `audit/stream_parity=false` and an explicit comparison-hold note to that own run.
- Downloaded all anatomy best/final artifacts and independently checked finite weights/probabilities, frozen BN, equal updates, all 36 patient records/aggregates and 824 montage files per phase. `run_outputs/stream_diagnostic/anatomy_artifact_checks.json` passes these single-arm checks but explicitly keeps cross-pilot comparison BLOCKED. No pilot audit-passed marker was created.
- Context3 is already running as the second arm of the same bounded app, not a new job. Preserve its results/checkpoints and finish retrieval. Do not spend on adaptive or another pilot while `run_outputs/CAMPAIGN_HOLD.json` is unresolved.
- Original evidence, training source and shared input volume were not modified. CPU replay created no new app/GPU and wrote no remote data. Full raw evidence is in ignored `run_outputs/stream_diagnostic`.
- Launcher now fails closed on unresolved scientific holds; six launcher tests pass. Full suite: 124 passed, 16 pre-existing warnings, 43.92 seconds.

## Repair plan before any additional GPU training

1. Finish/retrieve the current bounded job. Audit artifacts, epoch budget, splits, finite tensors and frozen BN independently. Preserve a BLOCKED comparison record, not `AUDIT_PASSED`, if exact stream checks still fail.
2. Fingerprint the training cache and execution environment before future runs. Record sampled patient/slice IDs, unaugmented image/target digests, spatial-transform parameters, post-transform target digests and center-image digests separately. An opaque combined hash cannot locate the source of divergence.
3. Add a new, isolated matched augmentation path without changing Kuba/legacy code: keyed RNG for spatial transforms and brightness/contrast; independently keyed per-relative-slice noise with a shared center-noise key. Test identical center images/targets for 1/3/5 channels and identical streams despite different model/logging RNG consumption. Pin/record the CPU dispatch path and numerical environment for all arms.
4. CPU-only stream preflight must verify complete one-epoch pairings before spending on model optimization. Do not simply relax byte-level comparisons after seeing the result. Any numerical tolerance needs a justified, predeclared rule and evidence showing the discrepancy's magnitude and label effects.
5. If a repaired paid experiment is warranted, use a new identity/output root, matched new control and methods in the same bounded call, reserve from the SAME ledger, and independently review/test first. No blind replay of the old job. Keep the earlier results as exploratory/diagnostic evidence, not an exact matched-method result.

No test images were accessed. No clinical or generalization claim follows from these development results.
