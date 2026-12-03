# Production worker — independent LOCAL preparation acceptance

Main inspected the complete worker, the real pipeline/auditor phase schema,
mount/data binding and reservation contract. No paid run or production result is
accepted by this review. The worker lease may be released after accurate handoff;
the worker and tests then become read-only.

## Evidence

- Independently executed 22 modules: **526 passed**, zero failures/errors/skips.
- Report: `run_outputs/dropout_worker_integration_20261201T0853_tests.xml`
- Report SHA256: `ec46a0ab18a90fa755ab72f97b6a4aa217406bb2db30b88bb816a9acb198f2e1`
- Worker SHA256: `5dea73ae0205f2599b30821e3d50f52512facbf187cba5490f2036ddbfe1fc23`
- Cursor test SHA256: `99977d206fe0cca6eaa1c6db246dfc4338e3b4dfec0a5e69ce41eebd0dc204c3`
- Main test SHA256: `4d8ff47295579ae0555f4b7a84e97cd67f4e6ce11a4f4e00e63ea5d37363cbe9`
- Source/test hashes were identical before and after the independent run.
- Final handoff rerun also passed all526 with unchanged hashes:
  `run_outputs/dropout_worker_integration_final_20261201T0856_tests.xml`, SHA256
  `bc82b6343aaa0b683ca66c7603f2847ddac467331a35d2b2fd40fd81e4503575`.
- This includes 26 worker tests and 15 Main supervisor tests, plus the prior
  485 integration cases. Actual tiny paired updates/full artifact re-inference
  run locally on synthetic fixtures; no local MRI or live network used.

## Independently caught and repaired

The first worker expected `n_patients/n_slices`, although the actual full auditor
returns `volumes/montages`. The repaired production check requires exactly
36/824 for every arm/phase, 3492 input AND mask batch checks, disabled evaluation
dropout, exact status/execution/study/results identity, and actual JSON readback.
The real tiny-loop auditor schema is covered independently; adapted in-memory
production counters are only schema tests, never production evidence.

Artifact symlinks are refused, sole reservation content must remain unchanged,
default private-sink networking is explicit, and post-pipeline failure markers
including dangling symlinks are refused. Failure evidence and original exceptions
are preserved. Only a pending-supervisor completion record can be emitted.

All earlier failed reports are preserved; see
`DROPOUT_PRODUCTION_WORKER_REVIEW_NOTES.md`. No accepted old source was changed.
All 17 completed smoke file hashes and frozen fibroid digest
`4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540`
were rechecked unchanged.

## Not launch approval

Wrapper/launcher, actual staged subprocess packaging, complete suite and separate
source inspection, immutable archive, approved budget amendment, fresh idle
app/ledger/output checks, full bounded reservation and durable launch identity
remain required. Current authority stays 100/90/10; 85.666667 conservatively
settled, 0 reserved, 4.333333 operating available. The proposed 150 cumulative
cap has not received numeric authorization. No new external inference before
the user-requested experiment-stage handoff; Step4 remains scientifically gated.
