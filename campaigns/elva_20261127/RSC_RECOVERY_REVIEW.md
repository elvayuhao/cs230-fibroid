# Explicit two-arm recovery — 29 November 2026

Elva has now explicitly requested a rerun after the cancellation. This clears the cancellation-intent hold **only for the two unfinished RSC arms**, not a blanket permission to repeat completed studies or increase the budget. Old failure evidence is retained.

## Reviewed scope

- New execution/output identity `rsc_recovery_v1`; original scientific protocol remains `paired_repair_v2`. Restart continuous RSC and scheduled RSC from rawW0/epoch0, sequentially. No rerun of control/anatomy/context3, and no implicit resume from unsaved partial updates.
- Entire original `fibroid/*.py` training source remains SHA256 `4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540`. New orchestration lives only under this campaign directory. The original optimizer, loss, augmentation, model, BN, training loop and per-batch matching gates are reused unchanged.
- Same split204train/36validation/60unopened test, fold0/seed0, single input slice,12epochs×291updates, batch16, AdamW lr1e-4/wd1e-4, frozenW0BN/trainable affine, threshold0.5. ContinuousRSC versus3normal/6RSC/3normal. RSC remains a segmentation adaptation, not exact reproduction of the original classification paper.
- Same pinned image packages, CPU dispatch/thread contract, CUDA flags and recorded GPU type. A fresh CPU stream gate must match archived parent batches before constructing a training model. Every later batch must also match the archived completed control before optimizer updates. Exact config/environment/compute equality is required; no relaxed cross-container tolerance.
- New container means this is a recovery extension with a preserved historical control, **not the originally planned five arms in one container**. Cross-container hardware/numerical limitations remain reportable even when recorded environments and inputs match. Do not retrofit a full-pilot completion marker onto the cancelled parent.

## Review and tests

Separate engineering review of the new wrapper by the implementing assistant, not a third-party scientific review. Local and remote gates verify the immutable parent evidence, source/runner hashes, authority, absent output identity and existing ledger. Only the two named arms are accepted. Parent paths cannot escape the parent output directory. Shared input data are only read.

**217 tests passed**,0failures/errors/skips,45.12seconds,16existing warnings. `run_outputs/rsc_recovery_tests.xml` binds the review. New tests include real tiny optimization for both recovery arms against an archived control, unchanged control-file hashes, no test pixel access, and fail-closed gates for altered inputs/environment/config/source/review/authority. Existing tests exercise full12epoch schedules, frozenBN, checkpoint/RNG/optimizer provenance and before-update stream rejection. Tiny fixtures are not scientific performance evidence.

## Budget and persistence

Same original$50additionalTOTAL, $40operating+$10buffer. Fresh read before review:22.50conservativelysettled,0reserved,17.50operatingremaining. New recovery reserves at most **$3.666667** for A10G/CPU4/RAM16GiB, hardtimeout5400s+startup300s+overhead; retries0. Expected2arm duration is below that cap based on prior pilot throughput, but completion is not guaranteed. Local and remote preflight repeat the budget/duplicate checks. No ledger reset, no concurrent new job, no Git push, no Kuba writes.

All outputs have a new root; model training config retains the original protocol identity and recovery execution provenance is explicit in EXECUTION.json and the separate W&B group `elva_20261129_rsc_recovery_v1`. Best/final checkpoints, metrics, arrays and full validation montage tables must be preserved. Failure stops and records evidence without automatic retry.

## After launch

Monitor only the recorded app and own W&B. Retrieve into ignored outputs, then audit both arms independently and define a provenance-aware combined comparison against the already-audited parent control. Parent remains cancelled/incomplete. Never run its full-audit CLI or create its missing completion marker. Do not launch later campaign experiments during this bounded recovery monitor; deliver results and pause after completion/failure. No clinical/generalization claim from this repeatedly used one-fold/seed validation set.
