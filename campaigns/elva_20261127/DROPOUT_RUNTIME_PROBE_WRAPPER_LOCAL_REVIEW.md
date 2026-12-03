# Metadata diagnostic wrapper — local preparation only

Main implemented the NEW `dropout_runtime_probe_wrapper.py` and own tests without
modifying any of188failed-launch source/test/fibroid files or the recorded new
worker/helper/package bytes. No active Cursor lease or independent Cursor review
is claimed. No remote SDK import/build/submission, live ledger mutation or MRI
access occurred in this work. All SDK/process/volume executions were inert local
doubles; the isolated scientific-worker tests use actual CPU runtime metadata
and explicitly synthetic parent records.

## Implemented boundary

- Fixed new dropout_runtime_probe_v1 /20261202_dropout_runtime_probe_v1, not a
 retry or continuation of ordinary_dropout_v1.
- Exact48-file worker source stage, plus one separately hash-bound control source
 outside that stage:49image source files total. Worker hash remains frozen.
 External worker/control review hashes bind source archive/full-test/source-review
 evidence; this local preparation does not supply final launch review authority.
- Same pinned Python3.11/scientific packages and original4thread/backend setup.
 A10G, CPU(4,4), RAM(16384,16384), timeout600s, startup300s, retries0,
 max_containers1, include_sourceFalse. Shared input read-only; own output only;
 no secret/W&B upload. The pinned wandb package is retained for environmental
 parity, not imported in the scientific worker.
- Wrapper alone reserves the proposed1.00conservative allocation before worker
 startup, preserving the exact known150authority/130.633333settled baseline.
 No history reset, invoice claim,200authority inference or buffer use.
- Exclusive new control/output claims, exact-byte ledger compare/atomic update,
 isolated48-file worker subprocess with480second work deadline, bounded log,
 periodic commits and terminate10s/kill5s. The provider600second timeout remains
 an outer ceiling, not a measured runtime guarantee.
- Failed/uncertain reservation commit prevents worker startup. Later commit
 uncertainty stops the child, prevents any further explicit commit/settlement
 and preserves the claim for reconciliation. A live/unknown child is not settled.
 Normal success/failure settles only the exact sole owned1.00reservation after
 artifact preservation and confirmed child stop; one settlement, no rollback or
 retry. The provider can independently auto-commit at container exit: local
 commit uncertainty must never be interpreted as proof of remote absence.
- Worker results are metadata-only/pending supervisor, never accepted production
 evidence. Actual raw observation hash and launch/source/claim bytes are checked.
 Original errors and secondary IO errors are preserved. Strict mismatch remains
 a diagnostic failure with evidence, not a waived guard.

## SDK integration defect found and repaired locally

Initial27wrapper cases and170case integration passed, but read-only inspection of
the installed SDK identified a real missing constraint in the inert test double:
non-serialized functions must be module-global (`modal/app.py`962 and
`modal/_utils/function_utils.py`77/270). The initial nested callback would be
rejected by the real SDK before running a worker. No SDK call was attempted.

A stricter regression reproduced37pass/1fail, retained in
`runtime_probe_sdk_global_regression_20261202T222430_tests.xml`, SHA
`1c23c6dd019a976ac0db6259e89629b30c65232a52ce5c4a55e224a74800dc99`.
The repair uses a genuine module-global callback decorated inside build_app;
no serialized=True escape or altered qualname. The installed SDK's
`import_single_function_service` explicitly handles that form, including its
app fallback. The callback obtains the fixed own volume lazily only when invoked
in the provider process. Scientific worker remains a separate SDK-free process.
Tests execute only the installed pure is_global_object AST without SDK import,
check the real callback identity, exercise its lazy boundary with an inert SDK,
and perform a fresh staged control import while blocking Modal/W&B.

## Final local evidence

Six focused modules: **172passed,0failures/errors/skips** =40wrapper+47worker+
85prior scientific/runtime/parent/data cases. This is not the full repository
launch suite or independent external review. Report
`run_outputs/runtime_probe_lifecycle_final_20261202T222700_tests.xml`, actual
timestamp2026-12-02T14:08:20.811104-08:00, SHA
`b18c5d4469c7aa82b4ad76ba6fbb316077a0104ea00006503d274ae54fed64c7`.
Filenames are unique report identifiers; the actual XML timestamp is authoritative.

Wrapper source SHA
`f5b8c6ec427b4e68e78b3cae7c9156aea46271750f3443d03836c861f943f821`;
own tests SHA
`8df9546a2b1619904afbb46a3fbf5d2c84f31d70e8516a4befb739a671001775`.
Worker remainsb8e6a0e9dc430f90c16eead1c3b086351d997bb21715dc2e7f3b67adce278240;
own worker tests477004248b8833bd1b4135d65f443cc121e959fa47519b567ea6f8a7b41579cd.
All188frozen failed-launch files unchanged;17.304GiBfree at final check.
No cleanup/deletion, Git push, dataset download or new cloud call.

Recorded wrapper/test are now read-only absent a separately scoped repair review.
The new HOST submitter is still missing: no live loader/preflight, durable
host attempt/app/FunctionCall receipt path, actual final worker/control archives,
fullsuite or final independent launch/resource acceptance exists for this probe.
Do not call build_app with a live SDK or run the callback as a substitute.
Before a paid diagnostic: implement/review/test the host path, final exact archives
and evidence, recheck authenticated own apps/ledger/output absence and sole budget,
then bind durable IDs once. Never duplicate an uncertain dispatch.

The failed-v1 differing compute field remains UNKNOWN; no new observation could
reconstruct it. Current budget remains150total/130.633333settled/0reserved/
9.366667operating+10buffer, based on the saved independent ledger readback.
The full repaired pair44.966667still does not fit;200proposal unanswered.
Step4scientifically gated, MTuntrained, external inference and Overleaf deferred.
