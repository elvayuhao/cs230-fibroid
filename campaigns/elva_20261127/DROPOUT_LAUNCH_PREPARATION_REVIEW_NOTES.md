# Launch preparation review — NOT accepted yet

Main inspected the entire initial launcher and own tests. Independent 14-case
offline supervisor run `dropout_launch_supervisor_20261201T1017_tests.xml`:
5 passed, 9 failed. No live SDK, MRI, ledger mutation or paid job. Keep the report.
Main-owned `tests/test_launch_dropout_supervisor.py` is read-only to Cursor.
Corrected v2 `dropout_launch_supervisor_v2_20261201T1019_tests.xml` has
14 cases / 2 passed / 12 failed, SHA
`943b1d65bb1a38b8eceeec2ac8f03110cf830e8535cf926fb000abf9ae771c5c`.
The three single-mutation archive cases now independently expose actual source,
evidence and fibroid snapshot drift; they are not merely deterministic-byte tests.
Three archive tests initially mutated on both deterministic builds; Main corrected
its fixture to mutate ONCE so a differing second mutation cannot incidentally
hide missing source binding. CLI spy now records invocation then raises ValueError,
so rejection must happen before invoking prepare, not at result dereference.

Continue SAME exclusive launcher/test/progress lease; old sources remain RO.
No new task or paid-launch authority. Address these actual required guards:

1. Validate lexical absolute/canonical paths and ALL existing ancestors before
   any writes. Never normalize away an input symlink with `.resolve()`. Current
   stage alias writes bytes then rejects; manifest/evidence grandparent aliases
   pass. Validate checkout, selected evidence, stage/archive/manifest destinations
   and their ancestors, including dangling symlinks, no-overwrite and collisions.
2. CLI must use fixed own checkout/branch/paths. Current `--checkout-root` skips
   Git checks and caller-selected output paths are unrestricted. Keep injected
   synthetic roots at API/test boundary, not exposed as production bypass flags.
3. Precompute bounded exact source/evidence byte sum BEFORE mkdir/copy. Current
   limit is checked after oversized bytes already copied. Retain >=5GiB throughout;
   validate positive finite size bounds. No cleanup of user files on failure.
4. Offline stage must support ACTUAL LOCAL wrapper construction: frozen wrapper
   reads `campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json`
   and `.../run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json`, then maps into
   image `/opt/elva/resource-evidence`. Current helper stages image-layout only,
   so local image declaration from archive fails. Keep exactly two JSON payloads
   at the real local layout; do not edit frozen wrapper. Add fresh staged fake
   SDK LOCAL construction proof (scientific NoModal proof is still required).
5. Archive must bind ORIGINAL collected stage snapshot, not merely rehash whatever
   bytes exist. Current builder reads mutated source/evidence into archive; two
   deterministic builds can repeat the same wrong bytes. Require complete exact
   filesystem inventory, no unlisted files/symlinks, actual immutable source,
   fibroid and both fixed evidence hashes immediately before archive and manifest;
   validate actual archive member bytes against that snapshot. No review inside
   archive. No source/test-only claim. Never delete a failed determinism probe;
   preserve diagnostics under new identities.
6. Pure prelaunch validation currently accepts apps=[] and no freshness metadata;
   checks only caller hash strings, not actual archive/JUnit/source-review/evidence
   bytes. Add explicitly required supplied timestamped snapshots (bounded age,
   future/None/missing reject; supplied facts still NOT live verification), known
   own app/ledger/output identities, exact ledger/output/source bindings, and actual
   archive/report/source-review files. XML counts/full-suite/source review must
   reconcile against review; no echoed invented hashes or partial focused suite
   masquerading as full repository pass. Keep missing/None/stale/duplicate/open
   reservations and current85.666667 budget rejection fail-closed. Synthetic fitting
   ledger is allowed only as fixture, not new numeric authorization. No writes or
   Modal import on rejection. Existing contract/budget_v2 must remain unchanged.
7. Remove vacuous assertions (`or True`); positive tests must exercise real prepare
   stage/archive roundtrip and negative tests actual guards. Preserve all failures.

Main will inspect the new APIs and independently extend evidence/freshness tests
after implementation, then run the full focused integration. Not yet accepted.
No further subagent/Explorer delegation; use direct reading and implementation.

## Follow-up evidence review

Main separately reproduced the actual local staged wrapper import failure in
`dropout_launch_local_stage_20261201T1020_tests.xml` (1 fail, exact missing local
supervisor JSON, inert fake SDK only). The current helper now uses correct local
paths; positive stage/import round-trip must pass after the manifest bug is fixed.
The new manifest check searches a spaced string inside space-stripped JSON, so
it always rejects even `complete_marker:false`; compare structured boolean instead.
Main fixed its vacuous-assertion scanner to inspect AST Assert/BoolOp, not search
a literal string that the scanner itself can contain; own scanner needs the same
semantic correction, not weakening an actual assertion.

Main's additional13case `tests/test_launch_dropout_evidence_supervisor.py` is
read-only to Cursor. `dropout_launch_evidence_20261201T1023_tests.xml` has
7passed/6failed. Valid1483-case synthetic evidence and six missing/stale/future
freshness cases pass. Genuine remaining failures accept: non-tar archive whose
hash is echoed consistently; XML1483 header with no actual cases; an actual failed
testcase hidden behind zero-failure header; source-review status `failed`; changed
staged smoke JSON despite intact separate original JSON; unrelated app ID. Bind
archive exact members and bytes to current actual stage; inspect XML cases and
failure/error/skipped elements/counts (do not trust header only); require passed
source review; fixed own prior smoke app ID in supplied snapshots; verify the
stage's two evidence files as well as separately supplied source evidence. Keep
the original14cases plus new actual local-import case and these13evidence cases.
All fixtures are synthetic/local, not full production validation. No oldsource
edits, no paid job, no new numeric authority.

Second evidence run after those6repairs:16cases/13passed/3failed,
`dropout_launch_evidence_v2_20261201T1026_tests.xml` SHA
`9a7d0d2cda611beef664d0291a1e42ba806c8dc09ee317b6a5bc51c991ba1ec5`.
Actual tar closure still silently ignores extra symlink entries (filtering only
isfile), repeated member names (set deduplication), and extra stage-root files.
Reject ALL unexpected types/names/traversal/duplicates before any extraction;
canonical allowed directory entries may be present but no arbitrary directory,
symlink/hardlink/device entry. Compare complete stage inventory to archive
allowlist, not just the campaign Python subset. The same Main evidence module
now contains these three additional regression cases. No new lease or scope.

Final source-read follow-up: file-entry checks now pass, but directory entries
still bypass name/traversal/duplicate checks. Main evidence v3 adds two cases:
`../outside-stage` directory and duplicate existing directory; both must reject
under the same already-required exact/no-traversal archive policy. Validate ALL
member names (absolute, dotdot, canonical form, unique names) and require directory
entries exactly/only the ancestor directories of allowlisted files, not arbitrary
dirs. No tar extraction to disk. Current52passing subset is not acceptance until
these two guards and independent full focused integration pass. Preserve v3.
