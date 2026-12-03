# Runtime evidence helper — local preparation, not cloud diagnosis

## Scope and authorship

Main took over only after explicitly stopping the unresponsive Cursor request,
revoking its lease and clearing the recovered draft. Main wrote and inspected
the complete new helper and tests; there is no independent Cursor review claim.
No failed launch-bound source was edited. This helper is not in the failed
source maps, archives, wrapper, worker or launcher and must never be inserted
retroactively into ordinary_dropout_v1.

## Implemented behavior

- Fixed real entry point accepts only a fresh output directory. It checks
  original module origins/hashes and the frozen fibroid digest, verifies fixed
  mount roots, reads hash-bound parent JSON metadata, and calls the original
  runtime measurement. It rechecks sources, roots and parent metadata afterward.
- Expected and actual environment/compute values, exact typed field differences,
  parent-file bindings and raw runtime value type names are saved to one bounded
  `RUNTIME_OBSERVATION.json`. New observations never reconstruct missing v1 data.
- Exclusive descriptor-relative directory/file creation rejects symlinks and
  overwrite. File/directory fsync and exact-byte readback precede the unchanged
  parent guard. On mismatch the original guard still raises. Additional typed
  comparisons prevent Python's True==1 equality from silently accepting a
  differing JSON type. No GPU-name or numerical compatibility relaxation.
- Measurement and persistence failures retain the original exception and any
  secondary IO failure. Partial diagnostic identities are preserved, not retried
  or removed. No acceptance/completion marker is emitted even on matching data.
- Explicit synthetic entry has synthetic provenance. The fixed entry does not
  accept caller-supplied expected/observed values or bypass flags. Tests patch
  only local boundaries and do not become production evidence.

## Tests and retained failure

Final report: `run_outputs/runtime_evidence_final_20261202T213900_tests.xml`,
61 actual testcases, zero failures/errors/skips, actual timestamp
2026-12-02T13:33:24.711733-08:00, SHA
`c56c6ccb43f764adaca0eaa96b5d8f164722ab755f6e8091b413e51eb355db02`.
This is 32 new helper cases plus 29 existing parent-binding/production-data
cases, not the full repository suite. A fresh subprocess whose import finder
rejects every Modal module also imported the helper successfully and confirmed
the seven source-digest entries and absence of a submitting CLI.

Helper SHA `2f23d6c8e7ced06315a855866d8efdff125fffc9f548f2393c8c2086f9f8e3ec`.
Own test SHA `3110955b8946bc4d0fa488d60c02de875c4900c6eebeeb16ef8c0c05f902a549`.
Both hashes were unchanged before/after the final run. The original failed
launch source review still matches all 188 bound files. Final read-only free
space check was 15.377 GiB; no cleanup or user-file deletion was performed.

First 31 synthetic cases passed. Real local CPU metadata then exposed that
`torch.__version__` is a `TorchVersion` string subclass, not an exact builtin
str. `runtime_evidence_actualtype_v1_20261202T213500_tests.xml` retains that one
failure, SHA `f0bea38d28881835e168f451399e256af17a555ce2e5454ccefacd1fee5d61cf`.
The repair only permits faithful JSON string serialization, records the raw
type, and passes untouched observed objects to the original guard. It does NOT
explain or repair the failed cloud compute mismatch. Corrected v2's 61 passes
are separately retained (SHA c79dc32518d574eb9480753271c61f5623b07fec33c12a20eb39a78c25fd7c04).

## What remains unknown and required

The failed v1 packet omitted actual compute values. Its specific differing field
remains unknown; no new source-only conclusion or local CPU observation can
recover it. No runtime GPU diagnostic, paid function, training, checkpoint/MRI
decode, W&B operation, budget change or external inference occurred in this work.

A future new metadata-only diagnostic needs its own source/resource review,
immutable archive, exact provider-image/dependency bindings, fresh idle/ledger/
output checks, bounded reserve, durable IDs and post-run inspection. It may
establish a new runtime observation, not retrospectively identify the v1 value.
A production repair additionally needs diagnosis, separate new identity and
full real-loop tests/review. It must preserve the strict original guard.

The saved same-ledger balance is 130.633333 conservatively settled, 0 reserved,
9.366667 operating plus 10 buffer under approved 150/140/10. Allocations are not
invoices. The 44.966667 full-pair reserve does not fit. Proposed cumulative 200
is not approved. No automatic reclaim, history reset or buffer use is allowed.
