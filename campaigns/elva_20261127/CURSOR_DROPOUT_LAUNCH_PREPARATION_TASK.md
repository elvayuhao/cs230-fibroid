# Next lease — real offline launch preparation and immutable stage

Start ONLY after Main accepts the packaging integration and delivers this task.
Read STATE, DROPOUT_PACKAGING_INTEGRATION_LOCAL_REVIEW.md, accepted packaging
helper/production contract/worker/wrapper, and existing launch_smoke patterns.
Release the old integration progress lease first; wrapper and tests then RO.

Exclusive THREE NEW files:

1. campaigns/elva_20261127/launch_dropout.py
2. tests/test_launch_dropout.py
3. campaigns/elva_20261127/CURSOR_DROPOUT_LAUNCH_PREPARATION_PROGRESS.md

Unique own-campaign JUnit/fresh basetemp and synthetic test-created artifacts
are permitted. All other execution/test source is read-only, including accepted
helper, wrapper, contract, worker, pipeline, budget_v2, audit_pilot and fibroid.
Use apply_patch, .conda-env/bin/python, --basetemp (not -o basetemp), offline fake
fixtures only. No live SDK import/network/build/hydrate/spawn/upload, actual
ledger writes, MRI/cache/checkpoint reads, Git/subagents/settings changes.

Implement a REAL useful local preparation module/CLI, not a placeholder that
merely satisfies source-file presence. In this lease it must have NO paid
submission execution path. Preparation is explicitly not launch readiness.
Future submission integration and numeric budget adapter remain separate gates.

## Required functionality

- Fixed own checkout/branch/execution identity, exact accepted20-source set and
  frozen fibroid; no generic caller-selected experiment, resource sweep or
  alternate output volume. Pure logic can use injected synthetic roots in tests,
  but the CLI's production paths must be fixed and guarded.
- Read-only collection of actual candidate hashes. Validate every selected
  source parent/file canonical and nonsymlink, audit_pilot fixedhash, frozen
  fibroid digest. Require a real launch_dropout implementation, never insert a
  missing-file sentinel. Keep base18 and additive20 review maps distinct.
- Create a NEW isolated own-campaign stage, fail on existing/dangling-symlink
  targets, no overwrites or broad checkout copy. Copy only exact20+flat frozen
  fibroid and the two known exact hash-bound smoke JSON bytes at the local paths
  required by wrapper image construction. No other run_outputs data, tokens,
  MRI or provider configuration. Rehash all copied bytes with the accepted
  staged-source helper. Keep >=5GiB free and use a small explicit size bound.
- Build a deterministic immutable source archive from this exact allowlist
  (no symlinks, absolute/traversal names, extras, variable ownership/times).
  Archive first; its external SHA is referenced by a LATER final review that is
  NOT inside the archive. No self-hash cycle or fake final review. No overwrite.
- Return/write an honest PREPARATION_ONLY manifest with candidate source maps,
  archive/stage/evidence digests and explicit missing production gates. No
  COMPLETE, AUDIT_PASSED, supervisor_acceptance or launch_approved markers.
  Preparing a candidate is allowed despite budget being insufficient; never
  represent preparation as permission to submit.
- Provide a separate pure prelaunch-validation entry that checks exact review,
  passing test/source-review/archive/evidence hashes and fresh supplied idle
  app/ledger/output facts, using unchanged current100/90/10 rules. It must reject
  the actual85.666667settled/0reserved/4.333333remaining against44.966667reserve.
  Supplied facts are NOT a claim that a live freshness check was performed.
  Missing/None/old/duplicate identity/open reservations/changed files fail closed.
  No new budget authority: proposed150 has no explicit numeric approval.
- Pure prelaunch validation must not import Modal or create source/approval
  artifacts on failed checks. Even a synthetic passing result is only local
  validation, not a paid launch or real authorization.

## Tests and handoff

Use actual temporary stage/archive round-trip with source closures (fake compact
fixtures for most unit cases, one real exact20 scientific import in an isolated
stage with ALL Modal imports blocked and staged-only module origins). No real
metadata/data loading or optimizer. Test canonical/symlink/size/free-space guards,
source/evidence corruption, archive determinism, no-overwrite, fake sentinel,
current budget refusal, all missing evidence and no side effects on rejection.
Keep earlier tests unchanged. Inspect source and report actual counts/hashes.
Main must independently review before any archive/review is used for production.

Remaining after this lease: live fresh idle/ledger/output checks, separately
reviewed numeric amendment if explicitly approved, full repository tests/source
review, final immutable archive/external review, actual submission integration,
full reserve and durable app/FunctionCall identity. No paid job in this task.
No new external inference before the experiment-stage handoff. Keep progressing
on this actual free implementation rather than waiting at an approval prompt.
