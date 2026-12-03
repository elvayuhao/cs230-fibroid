# Supervisor source observations during artifact-auditor preparation

These are concrete observations from the in-progress source, not a completed
artifact acceptance or a claim that adversarial tests have already passed.
Read only; Cursor retains its existing three-file editing lease. Do not change
runner/core/data/sink/mount helpers, supervisor files, or any frozen source.

1. `validate_optimizer_for_resume` in the existing runner checks state keys
   against all parameters BEFORE its epoch-zero empty-state branch. A genuine
   eligible `best.pt` at epoch0 therefore needs a separately correct auditor
   check. Do not change the runner or discard epoch0 eligibility to pass tests.
   Validate empty AdamW state plus complete parameter-group mapping/settings at
   zero, and exact per-parameter shapes/dtypes, moments and integer steps later.
2. Teacher state currently gets finite/BN checks, but not the exact full UNet
   key/shape/dtype checks applied to student. Missing/reshaped finite teacher
   weights must fail. Check both best and final saved teachers.
3. Validate best checkpoint's actual epoch/updates against the selected best
   epoch and steps/epoch, not just its `best_epoch` label. Validate final cursor,
   data-stream bindings and artifact digests. Reject partial/failure markers.
4. Recompute and compare ALL exported aggregate metrics (component recall,
   small proxy/cutoff, FP and foreground as well as Dice), not only per-patient
   Dice/lesions/FP. Check exact slice-row cardinality, duplicate rows and valid
   image contents, not just a deduplicated key set and file existence.
5. Require immutable parent labeled-stream evidence in production. Validate
   both expected configs match on all controlled factors and explicit disjoint
   memberships. Exact case identity/order must match each role before pixels.
   The expected values must originate in a separately reviewed binding.
6. Every unlabeled raw-record field that is recorded must be checked against
   regeneration; currently some step/epoch/raw fingerprint/hash fields are
   trusted or only indirectly checked. Historical teacher probabilities cannot
   be reconstructed without historical teacher states: retain that limitation,
   do not falsely claim their recomputation.
7. The supplied probability tolerance must be finite, nonnegative and bounded
   by independently trusted same-runtime policy; an arbitrary large value or
   infinity must not bypass saved-checkpoint re-inference.
8. Prove your tiny nonzero-consistency fixture really has nonzero consistency
   loss/gradient, not merely `consistency_max_weight=1` and extra forwards with
   every voxel masked out. For the no-update audit test patch the actual
   `torch.optim.AdamW.step`, not just base `Optimizer.step` (overridden method).

Add focused corruption tests in your leased test file for these observations.
Preserve earlier failing JUnit files and stop with a tested handoff. Main will
perform a separate independent review; none of this permits a paid launch.

## Independent follow-up after the v2 handoff (Dec1 04:38UTC)

The eight-suite independent run passed **179 tests** in
`run_outputs/mean_teacher_auditor_independent_20261201T0434_tests.xml`.
However, the NEW supervisor-owned
`tests/test_mean_teacher_audit_supervisor.py` proves seven contradictory
artifact-provenance cases are still accepted (all seven tests failed with
`DID NOT RAISE`). Preserve
`run_outputs/mean_teacher_audit_supervisor_v1_tests.xml`.

1. Final manifest `last_file_sha256`, `last_student_digest`, and
   `last_teacher_digest` are not compared with actual last.pt.
2. Manifest `epoch_zero_sha256` and each epoch's `history_row_sha256` are
   not checked. Check all reconstructible report/row/count/digest bindings,
   including the final endpoint, not just best.pt.
3. An invented contradictory checkpoint `artifact_digests` is ignored.
   Current reviewed runner writes `None`; enforce that exact schema rather
   than silently accepting arbitrary claims. Do not change the runner to
   manufacture new evidence.
4. AdamW param-group betas can change from the reviewed defaults without
   rejection. Validate all scientifically meaningful fixed settings against
   the actual reviewed AdamW construction (betas, eps, amsgrad, maximize;
   distinguish legitimate runtime implementation flags).

Continue ONLY the existing three leased files. Supervisor tests/notes and
runner/core/data/sink/mount/STATE/dashboard/fibroid remain read-only. Add
your own regression tests where useful and run the supervisor tests without
editing them, with a unique v2-or-later JUnit name. Preserve failures and
hand back again for independent review. These are synthetic preparation
findings, not a failure of the active native cloud experiment.
