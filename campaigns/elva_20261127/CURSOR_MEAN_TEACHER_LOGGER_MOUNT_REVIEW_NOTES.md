# Supervisor notes — logger mount integration, 2026-12-01 05:20 UTC

Keep the existing three-file logger/test/progress lease. All supervisor tests,
runner/data/mount/parent helpers and active native execution files are read-only.

1. The full 05:15 suite has 252 tests / 1 failure. This is the supervisor-owned
   production-control fixture still replacing only `OUTPUT_ROOT`. Main has now
   repaired that fixture to bind the complete synthetic logical/canonical mount.
   Preserve the failed XML. Do not weaken the production mapping to satisfy an
   obsolete fixture; no additional investigation of the previous suite is needed.
2. Main's new `tests/test_mean_teacher_logger_mount_supervisor.py` tests all four
   successful arm/path combinations and intermediate campaign/execution/results
   symlinks. Those pass. Two lifecycle checks fail: `PrivateSink.finish` accepts an
   arbitrary alias into the legitimate arm, and canonical-form finish does not
   recheck that the logical mount still points to the independently approved root.
   Evidence: `run_outputs/mean_teacher_logger_mount_supervisor_v1_tests.xml`,
   11 tests, 2 failures. Preserve it. Reuse the strict own-arm resolver before any
   finish-stage query/image/export and require the returned root equals `self.out`.
   Do not replace it with broad `Path.resolve()` equality.
3. Add corresponding regressions in your leased test file and rerun all twelve
   Mean Teacher test modules with a NEW unique campaign JUnit path (include the
   new supervisor module). No network, real pixels, paid launch or global approval
   changes. Record exact source/test hashes and preserved failures in the new
   progress note, then hand back for a separate review pass.

The read-only verification snippet's `assert ... or True` is not meaningful
evidence; omit it. Fixed review SHA and exact canonical-cache prefix checks are
the relevant checks. No production source bypass was observed from that snippet.

This is local preparation only. The same native cloud audit remains pending.

## Blocking follow-up during review

Your later `if not coherent` / `live_approved.exists()` compatibility branch is
NOT accepted. It permits an unreviewed output root precisely when the approved
mount is missing. Remove that fallback entirely; incoherent root constants must
always fail closed. Main already fixed its fixture to bind ALL four synthetic
root constants, so no compatibility workaround is needed. Add a regression for
an OUTPUT_ROOT-only override with a missing approved volume and require rejection
before SDK calls or receipt creation. Preserve the failed full 05:15 report;
the skipped 05:16 command is not success evidence. Do not add any test bypass.
