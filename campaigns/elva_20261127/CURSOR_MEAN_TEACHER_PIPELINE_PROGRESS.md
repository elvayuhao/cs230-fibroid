# Cursor Mean Teacher sequential pipeline — progress handoff

Local synthetic preparation only. Not launch approval, budget reservation, or a
paid job. Logger-mount lease remains released/read-only. Native cloud job has
finished; Main audits its checkpoints independently — this work did not touch
native/fibroid sources.

## Exclusive lease (NEW files only)

1. `campaigns/elva_20261127/mean_teacher_pipeline.py`
2. `tests/test_mean_teacher_pipeline.py`
3. NEW `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_PIPELINE_PROGRESS.md`

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`
- HEAD: `5fa7f8f`

## What was implemented

- Pure pair-config builder (synthetic + production paths) with control weight0 /
  MT weight1, copied provenance/environment/compute, no mutation of parent
  inputs/defaults/init tensors.
- Sequential real `train_arm` composition (control then treatment), NullSink by
  default, fresh optimizers from the same cloned init; no resume/retry hooks.
- Preflight before any output/sink/optimizer: absent study root required; binding
  /membership/protocol checks; full-record parent labeled-stream replay via
  `p.batches`.
- After both arms: real `audit_mean_teacher_study`. Returns evidence dict only —
  no `MEAN_TEACHER_AUDIT.json` / `AUDIT_PASSED`.
- Control failure skips treatment; training/audit failures write
  `PAIR_FAILED*.json` inside the owned study root without clearing artifacts.
- Timings labeled as synthetic/local wall-clock, not production resource proof.
  Carries EMA reconstruction limitation and no-clinical-benefit caveat.

## Review corrections applied

1. Reject **any** pre-existing study root (non-empty, **empty**, or **dangling
   symlink**).
2. Production cannot disable `forbid_w0` or nonzero-consistency guards.
3. Network scope reported honestly: pipeline opens no sockets; injected non-Null
   sinks may network (NullSink stays offline).
4. Caller RNG restored for the full composition; tests compare torch ByteTensor /
   numpy key array with `torch.equal` / `np.array_equal` (no misaligned draws).

## Changed-file SHA-256

```
13c1c7cb1c8e0221f163044dfd398e5da5aed4d50b4e41896b0de5dee51a7cc4  mean_teacher_pipeline.py
9dfaa97a57e4f1c747bf9c17b47a5aefb036fd45754e3750f6059adedf62fd42  test_mean_teacher_pipeline.py
```

## Preserved failure reports (untouched)

| Report | Result | SHA-256 |
| --- | --- | --- |
| `run_outputs/mean_teacher_pipeline_20261201T0535_tests.xml` | 2 failed / 11 tests | `1b7c20cd0d5f0cb7dc737701df576b864de8f2c20e111770a8e37ed58499ef7e` |
| `run_outputs/mean_teacher_pipeline_20261201T0536_tests.xml` | 1 failed / 11 tests | `ad09772d3cc0202c503b9508b93f5e5a853b0b49031d0e54a34b324d52cfa4ef` |

## New unique evidence

```bash
.conda-env/bin/python -m pytest tests/test_mean_teacher_pipeline.py -q --tb=short \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_pipeline_20261201T0542_tests.xml
# 12 passed

.conda-env/bin/python -m pytest \
  tests/test_mean_teacher_core.py \
  tests/test_mean_teacher_data.py \
  tests/test_mean_teacher_data_supervisor.py \
  tests/test_mean_teacher_mount_contract.py \
  tests/test_mean_teacher_parent_binding.py \
  tests/test_mean_teacher_runner.py \
  tests/test_mean_teacher_supervisor.py \
  tests/test_mean_teacher_wandb.py \
  tests/test_mean_teacher_artifact_audit.py \
  tests/test_mean_teacher_audit_supervisor.py \
  tests/test_mean_teacher_production_control_supervisor.py \
  tests/test_mean_teacher_logger_mount_supervisor.py \
  tests/test_mean_teacher_pipeline.py \
  -q --tb=line \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_pipeline_full_20261201T0542_tests.xml
# 277 passed
```

| Report | Result | SHA-256 |
| --- | --- | --- |
| `mean_teacher_pipeline_20261201T0542_tests.xml` | 12 passed | `547e8b1b4109038c4f8e2619d76e9cce09cdc79ba84009102198b232ede3e6aa` |
| `mean_teacher_pipeline_full_20261201T0542_tests.xml` | 277 passed | `b5722f083f22b4feab7ef814fec4b7c1fa07ef41e9db10a6c832a84a31024ed3` |

Prior accepted mount independent suite left untouched:
`mean_teacher_mount_independent_20261201T0530_tests.xml` /
`5b36de43eb27c0fb6b596c2c9518bf5b66a1991ce5c8f981726ad7c62ca1790d`.

## Remaining gates

Worker/packaging entrypoint, immutable production review/manifest, shared-input
mount for the future worker, private sink injection review, budget reservation,
paid-launch authorization after native checkpoint audit. This handoff does not
authorize an external run.

## Stop

Handing back for independent supervisor review. No paid launch.
