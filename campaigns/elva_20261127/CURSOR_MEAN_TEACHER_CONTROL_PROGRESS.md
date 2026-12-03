# Cursor Mean Teacher control protocol guard — progress handoff

Local synthetic preparation only. Not launch approval, production integration,
or a completed GPU study. No Modal/W&B/network/Git/real-patient pixels. Native
cloud audit continues separately and was not touched. Artifact-auditor lease
remains released/read-only.

## Exclusive lease (this task)

1. `campaigns/elva_20261127/mean_teacher_runner.py`
2. `campaigns/elva_20261127/mean_teacher_wandb.py`
3. `tests/test_mean_teacher_runner.py`
4. `tests/test_mean_teacher_wandb.py`
5. NEW `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_CONTROL_PROGRESS.md`

Unique ignored JUnit reports under `campaigns/elva_20261127/run_outputs/` only.
Supervisor tests/notes, auditor/core/data/mount helpers, STATE, dashboard,
fibroid, and native16 remain read-only.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`
- HEAD: `5fa7f8f`

## Fix

Arm-specific production identity for `consistency_max_weight`:

- `production_consistency_max_weight(arm)` → `supervised_control=0.0`,
  `mean_teacher=1.0`
- `validate_protocol_config` (runner) and `validate_config` (private sink)
  skip matching the shared table entry for that key; require the arm-expected
  weight instead
- `PRODUCTION_DEFAULTS['consistency_max_weight']` remains `1.0` (Mean Teacher
  table default); configs are not rewritten
- All other production defaults, counts, init, privacy, and path guards retained
- Scientific loop, resume/mount, other helpers unchanged

## Changed-file SHA-256

```
78417742f8ba95f14ef6687e2af7ae18592b08bc36d5406ebc663f6e022e55f5  mean_teacher_runner.py
c12f8f63d4cf10c55115b5b7ef788f1aafc2b5be7d33e14f3770ce5756d8d527  mean_teacher_wandb.py
8410dc6f72710ff665978214acb0a474774f46a1cc34760b099499d447e5b345  test_mean_teacher_runner.py
008ec295fa8c5b990a130c80b8d8fcb17ed70e4ebc652433e402b43931a1db39  test_mean_teacher_wandb.py
```

## Preserved failure reports (untouched)

| Report | Result | SHA-256 |
| --- | --- | --- |
| `run_outputs/mean_teacher_production_control_supervisor_v1_tests.xml` | 2 failed / 2 tests | `0576527a5a4e3b9916fc0e7fe5880a17ca56020ffcbfdebbad33bb7aeeb61e52` |
| `run_outputs/mean_teacher_control_leased_20261201T0504_tests.xml` | 3 failed / 97 tests (brittle assertion cases before fix) | `63c4e033ac7bef3572c13b4055096e566de31012ca652ff91c79fa719c5d4984` |

## New unique JUnit evidence

```bash
.conda-env/bin/python -m pytest tests/test_mean_teacher_runner.py tests/test_mean_teacher_wandb.py -q --tb=short \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_control_leased_20261201T0508_tests.xml
# 96 passed

.conda-env/bin/python -m pytest tests/test_mean_teacher_production_control_supervisor.py -q --tb=short \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_production_control_supervisor_v2_tests.xml
# 2 passed

.conda-env/bin/python -m pytest \
  tests/test_mean_teacher_core.py \
  tests/test_mean_teacher_data.py \
  tests/test_mean_teacher_data_supervisor.py \
  tests/test_mean_teacher_mount_contract.py \
  tests/test_mean_teacher_runner.py \
  tests/test_mean_teacher_supervisor.py \
  tests/test_mean_teacher_wandb.py \
  tests/test_mean_teacher_artifact_audit.py \
  tests/test_mean_teacher_audit_supervisor.py \
  tests/test_mean_teacher_production_control_supervisor.py \
  -q --tb=line \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_full_preparation_20261201T0508_tests.xml
# 226 passed, 0 failed/errors/skips
```

| Report | Result | SHA-256 |
| --- | --- | --- |
| `mean_teacher_control_leased_20261201T0508_tests.xml` | 96 passed | `51e44394d8b267ef2e316995ff9bbc59c11e86e04f953607be649e77a0dfca03` |
| `mean_teacher_production_control_supervisor_v2_tests.xml` | 2 passed | `2f10b064bae65101a70a5faf1618ec9ff0ca140be7485f1a72574d0bd8583e6e` |
| `mean_teacher_full_preparation_20261201T0508_tests.xml` | 226 passed | `c8facd5dda4f96526a6fe75f73fee448ef7e589fd9cef02697888882c2630bd0` |

Coverage added in leased tests: control0 accept / reject unit weight;
MT1 accept / reject zero weight; shared-default drift; control validate without
creating a W&B run; reject-before-init; validate-before-`out.mkdir`.

## Remaining production gates

Immutable production review/manifest, mount wiring into launcher, private W&B
sink injection review, wrapper/launcher, budget reservation, paid-launch
authorization after native_detail. This handoff does **not** authorize another
paid job or claim the active native audit passed.

## Stop

Handing back for independent supervisor review. No paid launch.
