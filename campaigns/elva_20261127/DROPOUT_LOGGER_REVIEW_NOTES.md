# Dropout logger first-draft notes — not accepted

Keep current exclusive logger3filelease. First0725report has35failures/28passed,
preserve it. Main has not changed your leased files. All tests are fake-client
and synthetic only; no network/real MRI/publication.

1. `fibroid.experiment.stable_hash` deliberately returns16hexcharacters, and
   `p.validate_split` uses that archived schema. Do not require64or change the
   frozen split implementation. Production must bind the ACTUAL split_ids.json
   via existing validate_split(out,cfg) before any private query/run creation,
   not merely accept a plausible hash string; also verify atfinish. Runner
   writes split_ids/config before constructing the sink. Fix fixtures to write
   their exact synthetic split before init, no production bypass.
2. Keep `primary_endpoint == final_epoch_12` for production; it is correct for
   the frozen builder. Main found/repaired the separate auditor's synthetic-only
   endpoint assumption after its lease release; that source remains read-only
   to you. Latest independent suite278passed; read current local review.
3. This new-run workflow has no implicit resume. Refuse any preexisting
   wandb.json or starting receipt before SDK/init calls; keep it for manual
   review. Do not automatically reinitialize/resume even the same run ID or
   overwrite a receipt. Amend the current test that expects two init calls to
   assert rejection/no second init. A future explicitly reviewed resume policy
   would be a separate action, not a permissive copied MeanTeacher branch.
4. Validate dropout_kind against frozen builder, and include actual split,
   config, initialized-parameter digest evidence in provenance. Bind source/rawW0
   exactly; checks here supplement, never replace immutable worker review.
5. Future actual production worker must not route synthetic artifacts through
   an injected identity-validation bypass. The tiny SDK integration test currently
   monkeypatches validate_config and mountresolver; label its scope honestly and
   retain separate non-bypassed positive/negative config/mount/manifest tests.

After repair run all leased logger tests under uniqueJUnit/freshbasetemp, then
handoff for separate Main inspection/tests. Remaining6operating+10buffer;
source preparation is not permission for a paid smoke or upload.

## Production interface correction, 07:33UTC

The real frozen production builder does NOT put initialization_sha256 in cfg.
It is documented as a synthetic-only config field. Requiring it in the logger
would abort every real run; do not change the accepted runner or add a caller
bypass. The runner writes preflight_binding.json before constructing the sink,
including w0_parameter_digest, passed status, production fixture_mode, actual
batch count and zero-exposure evidence. Read/bind that actual saved preflight
before any SDK query/init; record its file hash and digest in logger provenance.
Check TRAINING_COMPLETE.w0_parameter_digest against it on finish. If a digest
is optionally present in cfg, require equality, but do not require its presence.

Add a non-bypassed constructor/config test built with the actual production
build_dropout_config and its archived parent shape (no synthetic-only key),
real 204/36/60 split membership fixture and correct saved preflight. Negative
tests must reject missing/drifted preflight before all SDK calls. Keep the tiny
integration's identity monkeypatch scope explicit; it alone cannot establish
production interface compatibility. Main found this via line-by-line review,
not an actual paid failure. Same logger3file exclusive lease remains active.
