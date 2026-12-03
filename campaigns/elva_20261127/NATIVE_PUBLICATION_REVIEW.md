# Native-detail numerical publisher — prepared, not executed on the live pilot

30 November 2026. Separate inspection by the same assistant, not a human or
clinical review. The two-arm training source, configuration, and budget are unchanged.

`publish_native_detail.py` is new and outside the 16-file frozen execution set.
It must not run successfully until BOTH arms, the full launch-bound CUDA artifact
audit, actual checkpoint inspection, app shutdown, and same-ledger settlement
have been accepted. It never creates `supervisor_acceptance.json` and never
launches a Modal function, trains, reads test pixels, or uploads medical images.

## Acceptance and one-time publication

- Calls the separate `native_result_gate.inspect` to recompute aggregate numbers
  and verify completed evidence. This does not replace CUDA replay/re-inference.
- Requires supervisor acceptance bound to the final audit, stopped/settled flags,
  `actual_checkpoints_inspected=true`, and all four actual checkpoint file hashes,
  model tensor hashes and epochs matching the artifact audit. These assertions
  must be written only after inspection; do not create them merely to pass a gate.
- Production invocation reads the same app list, original ledger, own remote
  inventory, and remote review/audit hashes; it checks local execution/source
  hashes. It has no ledger, input-volume, or cloud-function write API.
- Rechecks the exact own W&B project as PRIVATE without changing settings.
  An exclusive local receipt and `resume='never'` prevent blind duplicate writes.
  Failure or interrupted publication remains recorded. A readback failure requires
  diagnosis/readback-only repair, not republishing the run.

## Numerical presentation

Thirteen epoch rows include view-specific epoch0, every training epoch, all six
metrics plus lesion counts/cutoff, and training loss where available. The single
table log contains four best/final aggregate rows,144 patient rows,72 paired
patient rows, and two paired-Dice summaries. Final epoch12 is primary; best is
secondary. Patient bootstrap is exploratory, with no correction for model
selection or seed variability. Native-grid scores are not treated as a matched
comparison with earlier resized-grid runs. Tiny FP components and the nonclinical
small-voxel proxy remain explicit. No MRI files or rendered medical images are
uploaded by this publisher; existing private per-arm qualitative tables are separate.

The readback checks actual numerical curves and table dimensions. It does NOT
claim to re-download and compare every table cell: the cells are constructed
directly from the accepted local payload. Verification failure preserves an
`uploaded_readback_failed` receipt. The future real post-completion execution
still needs inspection of the actual accepted artifacts before calling this tool.

## Tests and SDK compatibility

- 93 focused tests passed:19 new publisher tests plus74 existing result-gate,
  dashboard and sync tests. No failures/errors/skips in the final run.
- JUnit `run_outputs/native_publication_preparation_v3_tests.xml`, SHA256
  `95711168f00f08165c0cd6114fd3484f03e40a7d4ca832a23047e5cc3a10389a`.
- Publisher SHA256 `7f643987e2b9234f3a930ae6afa6f9827e67a031a56b0e7f608aa4b7173d9bfd`.
- New tests SHA256 `73f12a99fdde98b3bf08e58cac4de12ee7780723dde45360a3f967686b725c2a`.
- Fake-client tests use synthetic JSON/checkpoint names, never patient data or
  network writes. They cover missing acceptance, active app, public-project
  refusal, checkpoint binding, numerical arithmetic, global-RNG isolation,
  duplicate prevention, failed upload/readback retention and table/history checks.
- Initial test report is preserved:7 failures arose because a fake client did
  not import W&B before its vendored GraphQL module. The new helper now initializes
  the installed SDK before that import; it does not install or alter dependencies.
- Inspected the installed SDK's positional-dict-only `Summary.update` signature,
  corrected the new publisher accordingly, and made the fake match that API.
- Read-only inspection of the already-published own efficiency run confirmed
  14 history rows,13 epoch rows and real table `nrows/ncols` metadata. No repeat
  publication. Private-project GraphQL check also succeeded read-only.

All16 review-bound production file hashes and original fibroid training SHA
`4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540`
were rechecked unchanged. This is helper preparation, not acceptance of incomplete
training, not a new paid experiment, and not a replacement for the517 launch tests.
