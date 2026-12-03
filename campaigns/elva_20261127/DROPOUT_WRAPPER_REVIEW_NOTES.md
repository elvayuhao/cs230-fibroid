# Ordinary Dropout wrapper — independent review, NOT accepted

Main inspected the entire first wrapper/test draft and ran 21 independent
offline cases. Report `run_outputs/dropout_wrapper_supervisor_20261201T0905_tests.xml`:
**19 failed, 2 passed**. The valid real-worker-schema positive passed, as did
current-cap refusal; the failing negatives therefore did reach the intended
guards. Keep this report. No actual SDK call, patient pixels, live ledger mutation
or paid job occurred. Cursor retains its exclusive wrapper/source/test/progress
lease; Main's `tests/test_modal_dropout_supervisor.py` is read-only to Cursor.

## Required repairs

1. Remove `skip_budget_fit_check` from production code. Synthetic fitting ledgers
   already exercise success without bypassing the unchanged 100/90/10 checks.
2. Pending completion must bind the actual frozen worker schema: exact source
   map/training source/pipeline bytes, pipeline payload and study/results paths,
   full current artifact inventory excluding the pending record itself, unchanged
   sole reservation, and no forbidden acceptance markers. Status/path alone are
   insufficient. Hash checks must reject missing inventory, altered files and
   unlisted extra files; no silent symlink omission.
3. A failed final output commit or settlement commit cannot return success or
   leave authoritative pending success. Preserve rejected pending evidence and
   keep the reservation open/without a closed-job entry when commit certainty is
   absent. Roll back local uncommitted closure so a later commit cannot silently
   persist it. Do not mask the original exception with secondary failures.
4. Attach ALL secondary commit/teardown/settlement failures to the original error
   and durable failure record when possible. Do not close a reservation if a child
   could still be running. Terminate failure must still attempt bounded kill/wait;
   poll failure itself must not overwrite the original exception.
5. Evidence canonical-path checks must cover the campaign root and every source
   parent, not only the final file. Legitimate /runs mount aliases must still be
   independently bound to the reviewed canonical volume, never blanket-refused.
6. Deadline starts at body entry, including guards/staging/commit time, and leaves
   bounded teardown/commit room. Missing launcher remains fail-closed.
7. Fresh staged remote import must work without local run_outputs. The initial
   unconditional local-evidence verification at module import would look for
   absent files in /opt/elva/campaigns/.../run_outputs. Stage exact evidence for
   local image construction; runtime imports must use only the reviewed image
   evidence, not silently fall back to checkout data or skip checks.

Main independently reproduced (7) with a fresh staged subprocess, fake SDK and
no checkout run_outputs: `dropout_wrapper_staged_20261201T0908_tests.xml`,
1 failure, `Local supervisor resource evidence missing` during remote-style
module import. All scientific imports were from the temporary staged tree.
The supervisor module now includes this 22nd regression. Its absent-launcher
sentinel is explicitly a packaging fixture, NOT launcher existence/approval.

Run own tests plus the Main supervisor module together. Do not weaken assertions,
edit accepted old files, add numeric authority, or claim readiness from source
presence. A real staged subprocess, full suite, separate source review, archive,
launcher and explicit budget increase remain gates after this local review.

## Second independent pass — 21 passed / 3 failed

`dropout_wrapper_supervisor_v2_20261201T0911_tests.xml` now covers 24 cases.
The original 21 lifecycle guards pass after the repairs. Three remaining issues:

- The blanket ancestor-symlink check rejects the legitimate provider `/runs`
  alias. Bind the logical root to the independently approved canonical volume,
  then guard real campaign/child paths. Do not accept arbitrary child aliases or
  derive approval from the same untrusted requested path.
- Local image construction silently skips missing required smoke evidence. It
  must fail locally; remote import must be distinguished explicitly, not by
  absence of files alone.
- The staged subprocess now exposes a genuine source-closure blocker:
  `audit_dropout.py` imports `audit_pilot.py`, which is absent from the fixed
  18-file contract allowlist. Do not edit the frozen contract/worker/auditor or
  silently copy a broad directory, fake the missing module, remove this test or
  claim readiness. Preserve this failure and report the exact missing dependency.
  Resolving the packaging manifest requires a separately reviewed explicit
  source-binding change; it is not authorized by the current three-file lease.

The lease can repair the first two items and accurately document the source
closure blocker while retaining all tests and failed reports. No paid launch.

## Third pass — reservation ownership and rollback exceptions

`dropout_wrapper_supervisor_v3_20261201T0915_tests.xml`: 22 passed / 6 failed.
Three new guards prove that early failures (duplicate output, wrong review hash,
existing reservation) incorrectly settle a SAME-JOB reservation belonging to a
prior invocation from `finally`. Track this invocation's successful reservation
acquisition explicitly, compare its exact row before settlement, and never
commit/close another invocation's ledger after preflight rejection. These are
synthetic ledgers only; no live budget changed.

The fourth new failure proves rollback write failure masks the primary volume
commit exception. Preserve primary identity and attach rollback failure details;
uncertain ledger state must not subsequently be committed as success.

One of the six failures was Main's positive mount fixture emitting canonical
paths where the frozen worker emits its reviewed logical paths. Main corrected
only its synthetic fixture, not the production path guard. The final failure
remains the real missing audit_pilot source-closure blocker. Current supervisor
module has 28 cases; run all without removing/xfailing the packaging failure.

Cursor combined44-case report `dropout_wrapper_own_main_20261201T091750_tests.xml`
has37passed/7failed. The two extra own-test failures are genuine missing surface
declarations: Main read the wrapper tail and it currently ends after the lifecycle
finally block, with no `@app.function`, `experiment`, or local entrypoint. Restore
the exact bounded declarations; do not weaken FakeApp registration assertions.
Remaining five are the four ownership/rollback cases and the staged dependency.

## Fourth independent pass — commit ownership and uncertain rollback

`dropout_wrapper_supervisor_v4_20261201T0927_tests.xml`: 23 passed / 7 failed
across 30 cases. The basic prior-reservation settlement guard and restored Modal
surface have improved. Remaining lifecycle failures are specific refinements of
the original requirements, not permission to relax them:

- Three preflight rejection paths still call volume.commit despite acquiring no
  reservation/output identity. They must not commit another invocation's state.
- A reservation modified during the worker is rejected but then settled from
  finally. Compare the exact acquired reservation snapshot before any settlement;
  an unknown/changed row must remain open and unchanged.
- Two failure-injection cases (initial reservation commit and settlement commit)
  prove that failed local rollback is followed by a later commit, which can
  persist an uncertain reservation or closed ledger. Mark uncertainty explicitly,
  retain the primary exception plus rollback details, and prohibit any later
  commit/settlement from this invocation. The synthetic cloud snapshots must
  never contain an uncommitted closure.
- The seventh failure remains the unchanged audit_pilot packaging blocker.

Main's 30-case module remains read-only to Cursor. Keep all failed reports.
Use apply_patch for the three leased files; no Python read/replace/write edits.

## Fifth independent pass — lifecycle repaired, packaging remains blocked

Main independently reran both modules with the completed repairs:
`dropout_wrapper_independent_v5_20261201T0931_tests.xml`, 46 cases / 45 passed /
1 failed / 0 errors / 0 skipped. XML SHA
`cd8746860138aa0faabc484e39f36218a13c725064d57dd72b997765b1a00eea`.
The sole remaining failure is the genuine frozen18-file import closure, not an
ignored/xfail test. Wrapper SHA
`02ca48fcce3383e7cb71321f66a1e4eb305795ea75890cf4cbc6e5a8f382bd1a`,
own test SHA `fa96dbafdf0395cfb15c64b955054df977d83412a469f721f9ab8524677f5bbe`.
Exact acquired-reservation checks, preflight no-commit, and uncertain-rollback
no-later-commit cases now pass. No live ledger/MRI/network or paid call.

The current wrapper draft may be handed back for a separately scoped packaging
review, but is NOT fully accepted or launch-ready. All old contract/worker/
pipeline/auditor/fibroid files stay read-only. Proposed next local preparation:
an additive packaging contract that preserves the exact old18 map, explicitly
binds the missing audit_pilot bytes and the new packaging helper as a separate
reviewed map, and refuses altered/missing/extra source. This is not authorization
to activate a larger image manifest yet. Its implementation, independent tests
and source-binding inspection must precede any new wrapper/launcher integration.

Main then independently ran the prior22 accepted modules plus both wrapper
modules: `dropout_wrapper_integration_20261201T0933_tests.xml` has 572 cases /
571 passed / 1 failed / 0 errors / 0 skipped (SHA
`714eb6e8501f9a5bf59ee173bdf0402dcae39a5ef09d69b04980d32d0507f72d`).
Only the same staged missing-audit_pilot import failed; no old integration
regression occurred. Source/test hashes stayed identical to the fifth pass.
The missing dependency is still an unwaived gate. CURSOR_DROPOUT_PACKAGING_TASK
provides an isolated pure-validation lease, not image activation or paid approval.
