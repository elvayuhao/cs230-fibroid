# Next isolated lease — bounded production wrapper, LOCAL implementation only

Start after accurately updating/releasing the worker progress handoff. Read
STATE, DROPOUT_PRODUCTION_WORKER_LOCAL_REVIEW.md, the production contract,
DROPOUT_SMOKE_RESULTS.md, and the completed smoke/native wrappers as read-only
references. Worker was independently accepted LOCAL ONLY with 526 tests.

Exclusive NEW writable files:

1. `campaigns/elva_20261127/modal_dropout.py`
2. `tests/test_modal_dropout.py`
3. `campaigns/elva_20261127/CURSOR_DROPOUT_WRAPPER_PROGRESS.md`

Only these three files plus unique JUnit/fresh basetemp under own run_outputs.
Use apply_patch and .conda-env/bin/python. All worker/contract/pipeline/17 smoke
sources/fibroid/other tests are read-only. No launcher implementation in this
lease, no subagents, no actual Modal imports that hydrate/call/build/deploy jobs,
no network/W&B, no real MRI, no real ledger read/write, no Git or approval-setting
changes. Local fake-SDK and synthetic-filesystem tests only. Do NOT run modal run
or a function. Missing launcher remains a fail-closed preparation gate.

Implement the actual bounded wrapper source, not another trainer:

- Fixed ordinary_dropout_v1 / 20261201_ordinary_dropout_v1. App and Function
  include_source=False; explicit 18 Python files from the accepted contract plus
  fibroid Python files under /opt/elva, pinned existing scientific image/runtime.
  No broad checkout mount or automatic source serialization. Use one A10G,
  timeout79740/startup300, CPU4/RAM16384MiB hard caps, retries0/max_containers1.
  Exact input volume readonly and own output volume; only the existing `wandb`
  secret reference, never read/print credentials. Own private entity/project/base
  URL must match accepted logger. Do not relax the PrivateSink checks.
- Declare image staging of the two exact accepted resource JSON files from local
  run_outputs into a separate /opt/elva resource-evidence directory. They are NOT
  execution Python source and not already uploaded to output. Verify both hashes
  against contract constants before any staging; in a future reviewed execution
  install exact bytes under own campaign/staged_dropout_resource_evidence with
  canonical-child/no-symlink checks. Existing bytes must match; never overwrite
  mismatched evidence. This step is source implementation only now, not upload.
- Before reserving/starting worker, verify expected review SHA, all18 staged
  sources/fibroid, mounts, parent/native/staged smoke evidence and resource bounds;
  re-read SAME ledger, reject any open reservation or reused output identity.
  Current100/90/10 budget must reject44.966667 against4.333333 available. Never
  invent150authority or modify budget_v2. A later authorized budget amendment
  requires separate new reviewed integration, not an implicit bypass here.
- Append exactly one bounded reservation and commit it before starting worker.
  Preserve all ledger history. Destination ownership starts only after exclusive
  mkdir; never write failures into a pre-existing unrelated output. Copy exact
  review/source evidence, then invoke only the reviewed pure worker subprocess
  with fixed review path and expected hash, fixed PYTHONPATH/environment. Do not
  reuse smoke weights. Pipeline outputs remain OWN/study/results.
- Bounded polling/periodic commits; deadline leaves time for graceful terminate,
  bounded wait then kill/wait fallback and final commit/settlement. No retry,
  resume, second subprocess, unbounded waits or extra paid function.
- Require exit0 plus valid PRODUCTION_COMPLETE_PENDING_SUPERVISOR.json, exact
  execution/job/review/source/pipeline identities and no FAILED markers. Do not
  claim supervisor acceptance or create AUDIT_PASSED/PILOT_COMPLETE. Return only
  complete_pending_supervisor. Any wrapper failure must preserve pending worker
  evidence under a unique rejected name so no authoritative success survives.
- On failure preserve checkpoints/logs/original exception. Secondary failure-record,
  commit, teardown or settlement errors must not mask the original; retain/report
  secondary failures explicitly. Do not falsely close reservation when settlement
  could not be safely committed. Conservative settlement follows existing ledger
  convention with one entry and no double settlement; allocations are not invoice.
- local_entrypoint may define the intended one spawn and print durable FunctionCall
  JSON, but tests MUST NOT execute a real spawn. Future launcher will check full
  tests/review/archive/budget/idle/output identity before allowing this entrypoint.

Tests should run wrapper lifecycle bodies against fake Modal declarations,
fake subprocess/clock/volume and synthetic files. Cover exact decorator/package
allowlist, staging bytes/hash/symlinks, no reserve or worker call after guards
fail, unchanged100cap refusal, no implicit duplicate, reserve-before-subprocess,
success pending-only identity, nonzero/timeout/partial completion, original-error
preservation with secondary I/O/teardown failure, and conservative one-time
settlement. AST-only tests are not enough for lifecycle behavior. Do not alter
other files to make mocks pass; report genuine interface blockers.

No paid-launch approval from these tests. Actual staged import test, full suite,
independent source review, immutable archive and launcher remain future gates.
Archive/review hashes must avoid circular hashing: a future immutable source
archive must be built before the final review that binds its digest, not contain
that final self-referential review. Record this in handoff for Main's launcher.
Finish with exact source/test hashes and reports; await independent acceptance.
