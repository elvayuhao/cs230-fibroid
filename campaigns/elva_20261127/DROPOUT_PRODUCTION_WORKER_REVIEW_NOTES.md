# Production worker independent review — not accepted

Main inspected the worker and real auditor/pipeline schemas. The worker lease
remains exclusive to Cursor's three files; Main added only the independent
`tests/test_dropout_production_worker_supervisor.py` module.

## Findings

1. The real auditor returns `phases[phase].volumes` and `.montages`, not the
   qualitative-index fields `n_patients` / `n_slices`. The first worker would
   reject a successful real production audit. A real tiny paired optimizer loop
   plus full auditor produced this schema independently; its in-memory adapted
   schema fixture is explicitly NOT production evidence.
2. Require exactly 36 volumes / 824 montages per arm and phase, 3492 checked
   input batches AND mask batches, evaluation dropout disabled, expected pipeline
   status/execution and fixed study/results paths. Positive-only coverage is not
   full production coverage. Do not weaken accepted auditor/source guards.
3. Artifact inventory must reject file, directory and dangling symlinks, not
   silently skip them and then claim a full inventory.
4. Check sole reservation content is unchanged across the pipeline. Two separately
   valid reservation snapshots are insufficient to prove the same reservation.
5. Worker orchestration uses the private network sink. Top-level `network: false`
   would be misleading; distinguish direct worker sockets from nested private I/O.
6. Reject failure markers including dangling symlinks after pipeline completion,
   and preserve original failure/checkpoint evidence.

## Preserved runs

- `dropout_worker_supervisor_20261201T0848_tests.xml`: 5 failed / 10 passed.
  One positive schema fixture initially did not JSON-normalize the actual returned
  tuple/list fields; Main corrected only that fixture to model disk readback.
- `dropout_worker_supervisor_v2_20261201T0849_tests.xml`: 5 failed / 10 passed.
  Confirms actual field mismatch and three silent symlink omissions. Network
  positive case remains blocked by the field mismatch. Negative cases that fail
  at the earlier schema mismatch are not evidence their intended guard works;
  rerun after the positive real-schema case passes.

Both reports are retained. No production acceptance, paid job, budget amendment,
MRI access or external inference. Authority remains 100/90/10, with the numeric
150 proposal unanswered. Complete source inspection and fresh independent tests
are required before releasing this lease; wrapper/launcher/staging and all paid
launch gates remain separate.

## Follow-up v3

`dropout_worker_supervisor_v3_20261201T0851_tests.xml`: 3 failed / 12 passed.
The real tiny auditor schema now passes; symlinks, reservation drift and honest
network checks pass. Three unresolved guards remain: partial pipeline status,
different study identity, and different audit execution are incorrectly accepted.
The Main schema fixture now models the production private-sink network envelope
explicitly; no actual network occurred. Repair the worker only, not these tests.

## Resolution

All findings above repaired and independently verified. Two Main 22-module
integration runs each passed526/0failures/errors/skips, including all15 supervisor
cases. Final report `dropout_worker_integration_final_20261201T0856_tests.xml`
SHA256 `bc82b6343aaa0b683ca66c7603f2847ddac467331a35d2b2fd40fd81e4503575`.
Read DROPOUT_PRODUCTION_WORKER_LOCAL_REVIEW.md for exact unchanged source/test
hashes and LOCAL-only acceptance. All failed reports remain preserved.
