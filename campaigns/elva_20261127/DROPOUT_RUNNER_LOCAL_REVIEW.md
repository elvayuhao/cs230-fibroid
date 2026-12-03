# Ordinary Dropout runner — local preparation accepted, 1 December 2026

Separate source inspection and regression execution by Main (same assistant,
not an independent human). This accepts the local runner lease, NOT a paid job,
production source review, completed scientific experiment or full artifact audit.

## Evidence

Independent8-module run:135passed,0failures/errors/skips,4.59seconds.
Report `run_outputs/dropout_independent_20261201T0643_tests.xml` SHA
2103ec3e076ba27bb56d01c972d737d0528ba1b53762c7bb320a98f2396d85f1.
All six execution/component source hashes below were unchanged before/after tests.

| File | SHA256 |
|---|---|
| dropout_runner.py | 97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428 |
| tests/test_dropout_runner.py | e72c7da74e32ad1ea04fb94bfbf2c3dccd6dab3f813bed98963aa7bed558a48f |
| matched_dropout.py | 3182a5a45c4415dce67a05ce6af877a47749cfc5978b4282c9919af7a2bc3ca9 |
| dropout_mask_audit.py | bf135e13dceb390de860a29c695512d11409747c92e2c54b9911b3794409b555 |
| dropout_checkpoint_audit.py | d4d79c41b9add94127f70bd78d3d4de9cd4b624db59a44aae3643363cf524d42 |
| dropout_parent_binding.py | 2fd550d3b8d3fe162b9b3a2e959dc92c254e31a981a70bea552fc286d1e83995 |

## Inspected behavior

Both real tiny arms optimize from identical standard-UNet state with fixedBN,
freshAdamW, same input streams and private all-ReLU elementwise p0/.1 masks.
Actual train/eval/export paths produce epoch0, history, complete best/final
checkpoints, volumes and montages. Full parent preflight occurs before study
mkdir and actual batches are checked again before each optimizer update.
Global Python/NumPy/Torch RNG and sink isolation are exercised. Exact weight,
optimizer and frozenBN evidence is independently checked; full saved tiny
best/final probability arrays are re-inferred exactly, not just metric labels.

Source review corrections were tested, not waived: archived additional_epochs
plus separate split, absolute production scalars at builder/direct entry,
originalW0 file/state identity, explicit test exposure field, actual256geometry,
finite/aligned case values, exact labels==3 myoma, preserved labelrange0..4,
trusted checkpoint inventory and non-fractional optimizer counts. Full-forward
and mask-replay timings are distinct; no pure-overhead/runtime estimate claim.
All earlier runner/supervisor failure reports remain preserved.

## Remaining limits and next lease

The runner's passed-in cache proof is still only a digest equality check, as
documented in source. A future reviewed production wrapper MUST use the new
immutable parent/cache loader, actual tensor inventory revalidation and canonical
volume ownership, and bind all source/config/runtime identities. No free-form
proof dict or synthetic path may bypass these gates. Resource timing must include
all mask and input replay plus full checkpoint re-inference; tiny timing is not
a paid timeout estimate. Private logging, worker/launcher, immutable archive,
fresh ledger/app/output identity and reserve remain unimplemented/unapproved.

Runner three-file lease is accepted/released as LOCAL PREPARATION ONLY. All
existing sources become read-only to Cursor after its progress note is finalized.
Next task is CURSOR_DROPOUT_AUDITOR_TASK.md, exclusive NEW audit_dropout.py,
tests/test_audit_dropout.py, CURSOR_DROPOUT_AUDITOR_PROGRESS.md plus uniqueJUnit.
Main must not edit these concurrently after Cursor starts. Full auditor handoff
needs separate inspection/tests before worker/resource review. No paid launch.
