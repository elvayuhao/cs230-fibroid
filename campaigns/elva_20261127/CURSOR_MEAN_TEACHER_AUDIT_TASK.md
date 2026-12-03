# Next Cursor task — actual artifact auditor, local synthetic fixtures only

Supervisor independently inspected the mount helper and reran seven suites:
156 passed,0failures/errors/skips; JUnit
`run_outputs/mean_teacher_mount_independent_20261201T0404_tests.xml`.
The mount helper is accepted as a preparation component only. Production root
mapping/immutable review integration is still required; no launch approval.

Exclusively create THREE NEW files in own checkout:

1. `campaigns/elva_20261127/mean_teacher_artifact_audit.py`
2. `tests/test_mean_teacher_artifact_audit.py`
3. `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_AUDIT_PROGRESS.md`

Read completely: MEAN_TEACHER_PRODUCTION_PLAN.md, mean_teacher_runner.py,
mean_teacher_core.py, mean_teacher_data.py, mean_teacher_mount_contract.py,
tests/test_mean_teacher_runner.py, tests/test_mean_teacher_supervisor.py.
Existing files are READ-ONLY. No edits to runner, core, data, sink, mount,
supervisor tests, STATE, dashboards, fibroid, or launch-bound sources.

Implement an independent READ-ONLY completed-artifact audit, not another trainer:

- Validate immutable expected config/init/split/count bindings supplied by a
  future separately reviewed entrypoint, same accepted RANDOM init, no W0.
  Distinguish full production counts51/153/36/60,12x291 updates from explicit
  synthetic fixture configs. Never infer trusted expected hashes from the
  artifacts under audit. No CLI or on-disk acceptance marker for now.
- Both arms complete, no FAILED/PAUSED/partial output; finite and exact schema
  for saved student/teacher/optimizer tensors; actual AdamW steps/counts and
  student BN num_batches_tracked consistent with labeled forwards ONLY.
  Teacher absent in control; teacher BN copies match student at checkpoints.
  Best includes epoch0 and must agree with history/checkpoint/summary; final
  STUDENT fixed endpoint. Preserve initial-eligible best behavior.
- Recompute history/manifest/file hashes and cumulative forward counts, not
  just trust declared totals. Verify model checkpoint tensor digests and
  best/last provenance. Do not call resume validator blindly: it intentionally
  rejects completed runs. Reuse only safe low-level helpers if appropriate.
- Independently regenerate EVERY labeled sampler/augmentation row and input
  fingerprint, comparing the two contemporaneous arms AND provided immutable
  accepted parent labels25 streams. Rebuild unused-TRAIN sampling and both
  actual student/teacher photometric views and shared geometry; compare saved
  fingerprints. No unused labels, validation/test training, or test opens.
- Recompute all best/final patient metrics from saved probability volumes,
  verify complete slice/image inventories, finite[0,1]probabilities and correct
  patients/geometry. Re-infer every best/final STUDENT probability volume from
  its checkpoint using validation images; compare exact same-runtime results
  or an explicit justified tested tolerance. No optimizer steps during audit.
- Be explicit about evidence limits: final checkpoints plus saved per-step
  hashes do NOT independently reconstruct every historical EMA teacher state
  or teacher probability. Check available actual buffers/steps/finite states,
  source-bound real-loop behavior, and disclose what cannot be reconstructed.
  Do not claim full trajectory proof from JSON declarations.
- Pure audit returns checked evidence and missing production gates; it must
  neither overwrite training outputs nor create an acceptance/launch marker.

Tests must run actual tiny CPU train_arm fixtures for control and nonzero
MeanTeacher, then audit them successfully; include corruption of checkpoint,
optimizersteps/BN, init/split, history/manifest, input streams, probability,
missing best/final slice output, false COMPLETE and attempt to use full-dataW0.
Instrument no optimizer update and no forbidden data reads during audit.
Do not weaken assertions or modify existing trainer to make tests pass; report
any genuine required evidence gaps. Keep all failures and unique ignored JUnit.

Use only project .conda-env/bin/python. No Modal calls, W&B/network, real
patient pixels, downloads, Git, security changes, paid jobs or active-source
edits. Native_detail_v1 remains active/frozen. Stop with handoff for review.
