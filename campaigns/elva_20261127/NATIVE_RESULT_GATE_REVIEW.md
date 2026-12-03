# Native result metadata inspector — prepared, not executed on a completed pilot

30 November 2026. The active two-arm native-detail job remains unchanged.
This is a separate same-assistant code review, not a second human or clinical review.

`native_result_gate.py` is an isolated, read-only helper. It has no Modal call,
training, W&B publication, file-writing, or acceptance-marker entrypoint. It is
intended for after the existing cloud app stops and its launch-bound full CUDA
auditor produces `NATIVE_AUDIT.json`.

It checks the exact stopped app, unchanged $100 authority and settled job entry;
review/source-inventory/cache/W0 bindings; disjoint 204/36/60 splits; two identical
configs except the intended view; 12 epochs/291 updates and 3,492 replayed batches
per arm; saved-checkpoint full-output re-inference evidence for both phases;
original-W0 eligibility in best selection; and complete remote artifact inventory.
Downloaded metadata must match the cloud auditor's byte hashes. It independently
recomputes patient Dice, component recall, defined small-voxel proxy, false positives,
foreground fractions, and paired mean Dice differences from the patient records.
Native views may have different initial Dice despite identical W0 tensors.

The report is explicitly `completed_metadata_verified_not_supervisor_acceptance`.
Remote inventory existence is not a new local re-inference or weight inspection.
The original cloud auditor remains required, actual saved checkpoints still need
final supervisor inspection, and no `supervisor_acceptance.json` or publication
receipt is created by this helper. It must not be used as a shortcut to acceptance.
The future numerical publisher has NOT been implemented or executed by this turn.

## Tests and bindings

- 74 focused tests passed across the new inspector (31), existing native dashboard,
  paired dashboard and metadata-sync guard tests. No failures/errors/skips.
- Report: `run_outputs/native_result_gate_v2_tests.xml`.
- Inspector SHA256: `2da20e718a2eecd54c409561918fa2a9a9761c53447cab1f37710b978c78dfd4`.
- New test SHA256: `09469e6b462930dbcbfe879a78404fc2dff1f1cbaa09e7c9e73d176f7bda7de6`.
- The first test run had one expectation mismatch: the existing budget guard
  correctly rejected a changed cap with `RuntimeError`, while the test expected
  other exception types. The test now explicitly accepts that rejection class;
  budget validation was not relaxed. Original failed report retained separately.

All 16 active production files and original fibroid training digest
`4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540` were rechecked
unchanged. No new paid job, source-data write, Git push, or medical-image upload.
