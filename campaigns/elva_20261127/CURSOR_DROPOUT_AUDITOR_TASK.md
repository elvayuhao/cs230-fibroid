# Next Cursor lease — full Dropout artifact auditor, local preparation only

Begin ONLY after Main explicitly accepts/releases the runner lease. Work in the
same checkout/branch; no network, Modal/W&B, paid work, package installs, Git,
security changes, real image decoding or edits to any completed source.

Exclusive NEW files:

1. campaigns/elva_20261127/audit_dropout.py
2. tests/test_audit_dropout.py
3. campaigns/elva_20261127/CURSOR_DROPOUT_AUDITOR_PROGRESS.md

Unique JUnit and fresh pytest --basetemp under campaign/run_outputs permitted.
All runner/primitive/independent components/MeanTeacher/fibroid files read-only.
If a read-only interface blocks integration, preserve a failing test and report
the exact issue; do not silently weaken comparisons or edit outside the lease.

## Read

COMPLETION_PLAN.md, DROPOUT_AUDIT_COMPONENTS_REVIEW.md,
DROPOUT_RUNNER_REVIEW_NOTES.md, all four dropout_*.py Main components/runner,
matched_dropout.py (spec only), test_dropout_artifact_components.py;
audit_native.py and audit_lr_v2.py for output/metric inventory patterns,
fibroid/continuation.py, validation_report.py, model.py, train.py.

## Implement actual read-only artifact audit

Compose the existing independent checkpoint and mask auditors. Do NOT import
training runner or matched_dropout to check their own assertions. No optimizer
construction or updates; caller RNG unchanged even on failure. Public function
returns an audit evidence dict; no automatic acceptance marker or file write,
network, publication, retry or launch. Production worker's immutable review,
mounts, bounded deadline and marker write will be a separate future task.

- Trusted expectations must come from immutable parent/W0/source/cache/split
  evidence, not merely the saved child config or an arbitrary asserted digest.
  Production entry binds dropout_parent_binding.load_parent_binding and the
  actual allowed cache loader/runtime equality, actual original W0 file hash,
  current legacy source plus every declared execution-source hash supplied by
  a separately trusted reviewed manifest. Synthetic fixtures are explicitly
  marked, cannot claim production status, and use no real images/checkpoints.
- Reject symlinks/traversal/missing/duplicate output or FAILED/PAIR_FAILED
  markers, malformed config/epoch/stream/metrics, nonfinite values, wrong study
  identity, missing arms/phases and unexpected/unbound execution files.
- Verify exact ordinary_dropout/control protocol, only allowed intervention
  differences, identical original initialization/fresh optimizer, all disjoint
  split memberships, no test pixels. Reproduce original W0 evaluation, require
  equal arm epoch0 and production resized-grid W0 Dice .5170988943 tolerance1e-4.
- Replay EVERY actual input batch using the frozen parent batch specification
  against both saved child records and independently bound archived control:
  all common raw/augmented input/target/channel/noise/sample/epoch/step hashes.
  Recompute EVERY layer's mask using dropout_mask_audit, never trust saved
  shape/seed/count or mask digest alone. Match actual291x12 count in production.
- Check every per-epoch report/history/stream digest, finite loss and metrics,
  exact update counts and final-primary/best-secondary with epoch0 eligible.
  Check each best.pt/last.pt through dropout_checkpoint_audit with externally
  derived selected epoch, metric, actual stream and trusted original state.
- Re-infer EVERY best/final validation probability volume from its actual saved
  checkpoint in eval mode with NO dropout. Same image-only full resized-slice
  inference; no validation GT-cropped windows. Require finite[0,1]/shape and
  exact same-runtime saved/fresh probabilities; do not add a tolerance merely
  to hide a mismatch. Recompute patient Dice/component recall/TRAIN-only small
  proxy/FP/foreground and aggregate metrics, all patient/slice counts, TP/FN/FP,
  wall/backgroundFP, finite loss, phase and threshold identities.
- Decode/check every montage and complete manifest coverage and probability
  inventory. Include file hashes/bytes, source/config/W0/data references,
  no-test/no-optimizer statements and honest audit timings in returned evidence.
  All best/final slices required; local gallery/publication separate and no MRI
  upload. Failed/cancelled historical parent remains incomplete.

## Tests

Generate real tiny2epochx2update outputs per arm by calling the READ-ONLY runner
from tests, then audit all saved artifacts. Verify caller RNG and model/input
immutability. Mutate files one-at-a-time to prove rejection: config, source,
split, initialization, masks/shape/seeds, tensors/BN/optimizer steps/moments,
selected epoch/history, probabilities, patient and slice metrics, missing
montages/probability files, FAILED marker, symlink/path escape. No auditor
optimizer, no launch/acceptance marker, no image/network exposure. Test epoch0
best selection and both complete phases, not just final.

Run new tests and all Dropout suites to fresh unique JUnit/basetemp. Preserve
failed reports; record counts/hashes, full limitations and any unimplemented
production interface honestly. Hand back for independent review before any
next worker/resource/budget task. Same84settled/0reserved/6operating+10buffer;
this local task is NOT permission for a paid smoke or production submission.
