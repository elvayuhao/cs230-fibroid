# Paired-stream repair v2 — design before training

This is an in-scope reproducibility repair under Elva's existing autonomous authority and SAME $50 additional TOTAL cap. It is not a blind retry and does not rehabilitate v1's comparison. **Launched after review at06:28UTC Nov28 as ap-6GtuXJPLsk3rOmmS0rV2Gt; do not launch again.** Read current STATE and REPAIR_V2_REVIEW. The legacy `CAMPAIGN_HOLD` remains unresolved; only this exact reviewed new pilot is allowed through the dedicated guarded launcher.

## Why a new matched control is necessary

The prior anatomy/context job produced valid single-arm saved predictions but failed its intended cross-job augmented-stream matching. The previous context augmentation also gave the shared center slice different Gaussian noise when channel count changed. v2 changes the augmentation RNG scheme, so the old control must not be reused as an exact matched reference.

## Prespecified repaired pilot

- New identity/output root (proposed `paired_repair_v2`); never reuse any prior output or launch record.
- All five arms in ONE sequential bounded container: **control, anatomy, context3, rsc_continuous, rsc_schedule**. This replaces the planned old `adaptive_v1` launch, which would inherit the unrepaired augmentation. It is not an extra concurrent sweep.
- Same immutable raw W0, fold0/seed0, 204 train/36 validation/60 unopened test, one input slice except context3. Frozen W0 BN buffers/trainable affine, AdamW lr1e-4/wd1e-4, batch16, 291 optimizer updates/epoch, 12 epochs, threshold.5. Best checkpoint includes W0.
- Same slice-uniform replacement indices, spatial transforms, photometric factors, and center-channel Gaussian noise. Auxiliary wall/cavity BCE .2 only for anatomy. Center-only W0 kernel embedding only for context3. RSC5 continuous vs 3 ordinary + 6 RSC5 + 3 ordinary epochs, random50% batch gates, as already implemented; no new loss or threshold tuning.
- Use the isolated `fibroid/paired_augmentation.py` path. Set `ATEN_CPU_CAPABILITY=default` BEFORE each Python process imports torch; enforce four CPU threads and record the actual numerical environment. This is a deliberate pinned execution contract, not a claim of universal cross-platform bitwise equality.
- Record training-cache SHA inventory, ordered patient/slice identities, sampler-index hashes, raw center/target hashes, spatial parameters, center-noise hashes, augmented target/center hashes and full-input hashes separately. Full-input hashes intentionally differ for context; all center/target hashes must match exactly.
- W&B numerical curves and complete validation image tables; own private/local evidence only. Preserve best/final model, optimizer, RNG, masks, BN, stream/environment/source/cache provenance. No test labels/pixels or external adaptation.

## Gates still required before launch

1. Finish download and independent single-arm artifact checks for v1; preserve its comparison as BLOCKED, not passed.
2. Integrate the new augmentation into an ISOLATED runner, not a monkeypatch of the old active code. Full actual-runner CPU integration tests must cover data streams, W0 eligibility, source/cache provenance, finite gradients, frozen BN, no test access and deterministic mask gates.
3. Local real-data epoch preflight has passed: 204 training patients, 291 batches, 4,656 sampled examples, 1/3/5-channel center/target fingerprints identical. This used arm64 CPU, not remote GPU training. Existing-container pinned x86_64 fixture also passed four seeds without creating a new app.
4. Future remote call must first fingerprint cache and run a CPU-only full-stream pairing gate in its pinned environment BEFORE optimizer/GPU model training. If it fails, stop and preserve diagnostics; no automatic retry.
5. Independent source review, regression tests and a new review/launch record must explicitly approve only this repaired pilot. Do not clear the campaign hold merely because unit tests pass. Never silently relax the old audit or pretend its stream hashes matched.
6. Verify no running app/open reservation, fresh SAME remote ledger, absent new output identity, source archive hashes, and bounded resources before any launch. Proposed A10G/CPU4/RAM16GiB maximum, timeout5400+startup300, retries0, conservative reservation **at most $3.666667**. If measured throughput cannot fit five arms safely, shorten the queue/adjust the reviewed design before launch, not after selectively seeing results. Never increase spending caps.

## Interpretation

Compare paired patient Dice, component and small-voxel-proxy recall, FP/patient, foreground burden, uterine-wall FP, best AND final checkpoints, and complete same-patient qualitative outputs. v2 and v1 are separate protocols. One fold/seed with repeated validation selection cannot establish generalization or clinical benefit. Negative results remain reportable.
