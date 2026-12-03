# Durable dispatch integration — independent review, NOT accepted

Main read the initial493-line source/363-line own tests and the23-line separate
host-evidence correction. First independent11cases:2passed/9failed, XML
`run_outputs/dropout_dispatch_supervisor_20261201T112031_tests.xml`.
Real staged-wrapper composition and disk app-before-spawn/both-before-exit pass;
event failure preserves the successfully written IDs. No real provider/network,
ledger mutation or MRI involved. Own first7pass/3fail is preserved separately.

Repair SAME three-file lease only; Main tests are read-only. All earlier frozen
transport/submission/image/worker/budget/fibroid remain unchanged. No paid launch.

1. IDs must be monotonic: app receipt cannot replace another existing app; call
   receipt must require a durable matching prior app; the current `or` permits
   conflicting raw_app_id because app_id is None. Existing call IDs cannot be
   replaced by another call. Preserve the old bytes on refused updates.
2. Bind receipt sink to exact owned event path, existing initial owner event and
   immutable full attempt evidence, including old host evidence AND separate
   six-file evidence. Current sink accepts a foreign arbitrary event file and
   changed host_evidence under the same attempt ID. Validate before AND after
   each write/readback, and handle race/ownership/ancestor alias failures.
3. Readback must reconcile event attempt IDs, app/call IDs, order and evidence,
   not merely search event names. Foreign or inconsistent events must fail.
4. Reject MemoryReceiptSink subclasses or arbitrary non-filesystem sinks BEFORE
   creating an attempt/provider effect. Current subclass actually reaches spawn.
   If injecting a filesystem sink, enforce exact owned paths/bindings, not just
   isinstance(ReceiptSink); no fake acceptance shortcut.
5. Six-file archive byte closure is useful but actual host JUnit evidence is
   absent: require and inspect actual report bytes/cases/failures/skips and bind
   report digest/count/source/test map to the external review. Synthetic test
   fixtures remain explicitly synthetic, never production evidence. No edits
   to the accepted old two-file validator or image maps.
6. Whole integration still needs failure durability: preserve primary and
   secondary transport/receipt/context-exit/readback errors with observed IDs;
   do not leave disk state implying success after an exception. Early app event
   failure must prevent spawn; post-spawn receipt/exit/readback failures remain
   uncertain. Do not suppress errors after later writes. No retry/delete claims.

Use compact own+Main tests, seconds-unique campaign XML/basetemp, retain5GiB.
Do not modify Main tests to make negatives pass. All historical failure reports
remain. Full Dropout unlaunched,150notapproved,Step4gated,MTuntrained; new external
application remains after the experiment-stage handoff.

## Additional actual failure reproduction

Main extended supervisor module to14cases and independently reproduced all3
integrated failure negatives: spawn+exit loses error text on disk; exit-only and
final-readback exceptions leave `ids_bound_pending_receipt`, not uncertain.
Report `dropout_dispatch_failure_20261201T111911_tests.xml` has0pass/3fail
(11deselected). This directly tests requirement6 above, not new scope. Preserve
error causes/secondary failures and observed IDs on disk and raised exception;
final-readback failure belongs inside the guarded lifecycle too. Keep claims.

The first Main report filename112031 is a label, not authoritative wall time;
actual report XML records test time. Its SHA is
42b57a22b9c98c57859ecead6d11cdb07461fa5dcf9abc926d9b5c16b4747b0d.

## Second independent diagnostic

After the first repairs Main independently ran20cases:13passed/7failed, report
`dropout_dispatch_supervisor_v2_20261201T112145_tests.xml` (filename label only;
XML timestamp is authoritative). All original11 now pass; spawn+exit and exit
failure durability also pass. Remaining genuine issues:
- final successful-transport readback still outside guarded lifecycle;
- host JUnit trusts suite totals: actual failure/skipped children, zero testcases,
  and mismatched declared/actual counts pass. Inspect individual cases, reject
  errors/failures/skips and reconcile counts, not only declared suite fields;
- deleted event log silently recreated; initial owner event must be required;
- events_path symlink alias accepted because resolve() erases it. Check supplied
  lexical path/ancestors, exact intended file, no symlink before resolution.

Same lease,20Main cases read-only. These are local diagnostics, not acceptance.

## Third independent diagnostic

Main independently confirms the original20cases now PASS. Extended24case
supervisor run has20pass/4fail, XML
`dropout_dispatch_supervisor_v3_20261201T112501_tests.xml`. Before acceptance,
final readback must revalidate the immutable review/job/archive/source fields
against the original expected snapshot after context exit; presently a context
exit substitution of review_sha256, immutable_archive_sha256 or job is accepted.
Also reconcile EVERY app/call receipt event, not just the first: a later same-
owner receipt with conflicting call ID currently passes. Preserve these failures.
Check review tests_skipped against actual zero-skips report as well. Same3file
lease,24Main cases read-only; no changes to any earlier accepted source.
