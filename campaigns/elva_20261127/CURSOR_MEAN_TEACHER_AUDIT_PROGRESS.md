# Cursor Mean Teacher artifact auditor — progress handoff

Local synthetic preparation only. Not launch approval. No Modal/W&B/network/
Git/real-patient pixels. Lease limited to the three auditor files below.
Runner/core/data/mount/sink/supervisor/STATE/dashboard/fibroid untouched.
Native cloud audit continues separately and was not touched.

## Exclusive lease

1. `campaigns/elva_20261127/mean_teacher_artifact_audit.py`
2. `tests/test_mean_teacher_artifact_audit.py`
3. `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_AUDIT_PROGRESS.md`

## Follow-up provenance fixes (supervisor v1: 7 silent accepts)

1. Final manifest `last_file_sha256` / `last_student_digest` /
   `last_teacher_digest` compared to actual `last.pt`.
2. Manifest `epoch_zero_sha256` and each epoch `history_row_sha256` (plus
   epoch-report/file/count bindings) checked against reconstructible artifacts.
3. Checkpoint `artifact_digests` must be exactly `None` (reviewed runner
   schema); invented contradictory claims rejected. Runner not changed.
4. AdamW scientific settings validated: betas `(0.9, 0.999)`, `eps=1e-8`,
   `amsgrad=False`, `maximize=False` (reviewed construction defaults).
   Runtime implementation flags distinguished from protocol knobs.

Prior v2 hardening (epoch0 optimizer, teacher schema, aggregates, parent
streams, bounded atol, nonzero consistency, AdamW.step spy) retained.

## Commands and results

Preserved failures:

- `run_outputs/mean_teacher_audit_supervisor_v1_tests.xml` (**7 failed**)
- `run_outputs/mean_teacher_artifact_audit_v1_fail_record.xml`
- Independent 179-pass suite left untouched

Combined retest (unique v2):

```bash
.conda-env/bin/python -m pytest \
  tests/test_mean_teacher_artifact_audit.py \
  tests/test_mean_teacher_audit_supervisor.py \
  -q --tb=line \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_audit_supervisor_v2_tests.xml
```

**37 passed**, 0 failed, ~3.78s.

## Remaining gates

Immutable production review/manifest, mount wiring, private W&B sink,
wrapper/launcher, budget reservation, paid-launch authorization after
native_detail.

## Stop

Handing back for independent supervisor re-check. No paid launch.
