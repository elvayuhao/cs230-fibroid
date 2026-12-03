# Cursor task — local runner implementation only

Elva explicitly asked to continue her project in Cursor. This supersedes the
old Stage3B HOLD only for new isolated implementation, not scientific validity
checks. Verify own checkout `/Users/elvayu/cs230-fibroid-elva`, branch
`elva/cs230-uterine-fibroid`, origin `Lorain777/cs230-fibroid-elva` before edits.
STOP on mismatch. No changes to `/Users/elvayu/CS230`, Kuba, shared inputs,
global settings/security/approvals, dependencies, Git commits or pushes.

Read STATE.md, COMPLETION_PLAN.md, MEAN_TEACHER_PREPARATION.md,
EFFICIENCY_RANDOM_RESULTS.md and native_detail_v1 launch/review JSON first.
The native-detail Modal app `ap-ExJA1l77wQzdR2TdUYX1fA` is ALREADY running.
Never stop, duplicate, relaunch or change it. All16review-bound execution files
and ALL `fibroid/*.py` are frozen. Preserve all completed-source files/artifacts.
No Modal run/spawn, no W&B writes, no data upload/download or new reservation.
Budget is100USD cumulative, not new per job. Supervisor monitors active job.

## Exclusive write scope

Create ONLY these new files; stop on an unexpected existing writer/file:

- `campaigns/elva_20261127/mean_teacher_runner.py`
- `tests/test_mean_teacher_runner.py`
- `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_PROGRESS.md`
- Unique ignored test outputs in `campaigns/elva_20261127/run_outputs/`.

Do not edit STATE, existing mean_teacher_core/tests, dashboards or wrappers.
Report any required existing-core change to the supervisor. Use
`.conda-env/bin/python`; no installs. Actually implement and test, not just plan.

## Contract

Read existing `mean_teacher_core.py`, `efficiency_runner.py`, their tests and
`fibroid/paired_continuation.py`/`paired_augmentation.py` without modifying them.
Implement a complete local-testable `train_arm` for a future paired supervised
control vs Mean Teacher student. Same RANDOM initial tensors from the accepted
efficiency baseline (never full-dataW0), exact51labeled/153unused TRAIN IDs,
36validation and60unopenedtest. Production defaults: UNet1 [32,64,128,256],
AdamWlr1e-3/wd1e-4, labeledbatch16,12x291optimizerupdates, normal labeled BN.
Support tiny CPU fixtures through explicit config for tests, not relaxed
production identity checks. Exact labeled streams/augmentation must match
efficiency_runner, not just seed. New deterministic unused-TRAIN sampler uses
only image arrays; no mask/labels/myoma/voxel metadata or label-based sampling.
Keep no validation/test images in training. Production preprocessing review is
still pending; do not claim it passed from synthetic tests.

Predeclare consistency: maxweight1.0, linear ramp
`min(1, completed_updates/(3*steps_per_epoch))` evaluated BEFORE current update,
confidence0.8, EMA0.999 via core after student update. Shared mild spatial
geometry, independent photometric noise. Use core's unlabeled BN guard;
teacher eval/no gradients, buffers copied from labeled-stat student. Primary
endpoint final STUDENT; best student secondary and epoch0eligible. Retain
teacher state for resume, not sole efficacy endpoint versus non-EMA control.
No hyperparameter sweep, validation-driven rescue, threshold tuning or hidden
extra labels. Disclose extra forward compute despite equal update counts.

Track supervised/consistency losses, accepted foreground/background counts,
confidence and teacher foreground fractions, actual update count and labeled/
unlabeled input fingerprints. Empty confident sets yield finite zero loss.
Record collapse rather than modifying protocol to hide it.

Fail before creating output on wrong membership/initialization/config/duplicate
destination. Immutable config; per-epoch streams and report/checkpoint outputs.
Finite logits/loss/gradients/parameters. RNG-isolated logging and deterministic
unlabeled stream. Save student, teacher, optimizer, completed update count,
best epoch/state, RNG, stream hashes and next epoch. Explicit resume only:
validate artifacts/config BEFORE mutation; restore independent optimizer
states (avoid shallow-copy tensor aliasing). Preserve prior failure/completion.
Best AND final student full validation probabilities/montages plus six metrics
using existing evaluation/export helpers, TRAIN-only51-label small cutoff.
Inject a no-network sink for tests; no real W&B creation/publication now.

## Required tests

Real optimizer/backprop with tiny UNet and synthetic fixtures. Exact zero-weight
parity with existing efficiency_runner model/optimizer/BN and labeled stream.
Exact labeled-stream match across arms. Correct EMA/buffers/no teacher gradients.
Unused-TRAIN image-only access; reject held-out/overlap/unknown IDs before pixel
access. Shared geometry, deterministic sampling/global RNG isolation, logger
consumes RNG without affecting results. Empty confidence/NaN/collapse reporting.
Uninterrupted vs actual resume parity for student/teacher/optimizer with real
augmentation. Duplicate and malformed/missing resume preserve every existing
byte. Best/final qualitative coverage. Synthetic data only.

Run new tests plus existing mean_teacher_core/efficiency_runner regressions,
unique JUnit path. Do not weaken failures. Summarize exact file changes,
commands/counts/errors, design deviations and missing production wrapper,
auditor, resource and budget gates in CURSOR_MEAN_TEACHER_PROGRESS.md. This
implementation is NOT paid-launch approval, even if tests pass. Stop and hand
back for supervisor review; do not proceed automatically to another task.
