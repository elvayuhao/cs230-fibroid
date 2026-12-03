# Next bounded Cursor task: production control protocol guard

Local preparation only. No paid launch, network, real patient data, W&B run,
Modal call, Git operation or approval/security changes. Native_detail_v1 is
still in its separately frozen cloud audit. Do not touch its 16 files or
fibroid source. Preserve all failures and completed experiments.

## Previous handoff accepted as preparation

The artifact auditor repairs were independently source-inspected and all nine
Mean Teacher preparation suites passed **193 tests**, zero failures/errors/skips:
`run_outputs/mean_teacher_full_preparation_20261201T0445_tests.xml`.
This is NOT launch approval, production integration or a completed GPU study.
The three-file artifact-auditor lease is now RELEASED; keep it read-only.

## Exact new editing lease

You may edit ONLY:

1. `campaigns/elva_20261127/mean_teacher_runner.py`
2. `campaigns/elva_20261127/mean_teacher_wandb.py`
3. `tests/test_mean_teacher_runner.py`
4. `tests/test_mean_teacher_wandb.py`
5. NEW `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_CONTROL_PROGRESS.md`

Unique ignored JUnit reports are allowed. These are future Mean Teacher
preparation modules, not active/native or completed launch-bound execution
files. All other files are read-only, especially supervisor tests/notes,
artifact auditor/core/data/mount helpers, STATE, dashboard and fibroid.
Main will not concurrently edit these five files until handoff.

## Read and fix the concrete mismatch

Read `MEAN_TEACHER_PRODUCTION_PLAN.md`, `MEAN_TEACHER_WANDB_REVIEW.md`, the
runner/sink implementations and relevant tests fully before editing.
Supervisor-owned `tests/test_mean_teacher_production_control_supervisor.py`
uses the REAL production config guards (51/153/36/60 IDs and normal model
widths), not a tiny-mode bypass. It exposes that both validators currently
require `consistency_max_weight=1.0` even for `supervised_control`, despite
the fixed two-arm protocol requiring control0 and MeanTeacher1.

Fix arm-specific production validation in BOTH runner and sink:

- supervised_control must have max consistency weight0;
- mean_teacher must have max consistency weight1;
- all OTHER production defaults remain strictly matched, including noise,
  threshold, BN mode, primary endpoint, seed, LR, updates and architecture;
- do not change PRODUCTION_DEFAULTS or silently rewrite a supplied config;
- do not set control weight1 merely to evade the check;
- no permissive skip/override, no weakening counts/init/privacy/path guards;
- validate failures before optimizer/output/network side effects.

Existing small synthetic nonproduction experiments may use their explicitly
configured consistency weights as before. Do not change the scientific loop,
EMA mechanics, data loading, resume policy or mount logic in this task.

## Required evidence

Run the supervisor file unchanged, preserving its failing
`run_outputs/mean_teacher_production_control_supervisor_v1_tests.xml`.
Add both production-arm acceptance/rejection cases and proof that control
acceptance does not create a W&B run. Test drift of all fixed production
fields; retain all existing actual-loop, zero-consistency parity, RNG/logging,
resume, image/privacy and unused-label guards. Use project Python, synthetic
CPU data only; all SDK calls mocked. Run full Mean Teacher preparation suites
with a unique JUnit report (no overwritten failures). No long/GPU jobs.

Stop with exact changed-file/hash/test evidence and remaining production
gates. Main will independently review. This does not authorize another paid
job, claim the active native audit passed, or make Kuba's gated steps complete.
