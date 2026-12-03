# Cursor Mean Teacher DATA PREFLIGHT — progress handoff

Local synthetic preparation only. Not a launcher, trainer, auditor, or
acceptance marker. No Modal/cloud/GPU/W&B/Git/real-pixel loads. No edits to
runner/core/frozen modules, supervisor-owned files, STATE, dashboard, or
`mean_teacher_wandb.py`.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`
- Interpreter: `.conda-env/bin/python` only

## Exclusive lease (edited)

1. `campaigns/elva_20261127/mean_teacher_data.py`
2. `tests/test_mean_teacher_data.py`
3. `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_DATA_PROGRESS.md`

Read/run only (not edited): `CURSOR_MEAN_TEACHER_DATA_REVIEW_NOTES.md`,
`tests/test_mean_teacher_data_supervisor.py`.

## Supervisor findings addressed

1. Unused-image access rows include canonical `path` plus
   `archive_sha256_before` / `archive_sha256_after` (verified; was already fixed).
2. Production entry compares each approved absolute path (evidence, cache,
   parent inventory) to its strict resolve and refuses symlink components /
   aliases before calling the lower-level preflight.
3. `_safe_cache_path` rejects **any** symlink before resolve (including
   within-root), requires safe IDs, expected `.npz` name, and a regular file.
4. All inventory cache paths/hashes are validated before the first patient NPZ
   decode; late missing unused paths fail with zero `np.load` calls. Test
   exclusion uses verified allowlists plus instrumented access paths.
5. Invalid labeled `role` is rejected before any decode. Own tests instrument
   both file opens and NPZ member reads.
6. Architecture probe preserves caller Torch RNG around the UNet schema check.

Production hash/count/canonical-root bindings were not relaxed.

## Commands and results

Preserved prior evidence:

- `run_outputs/mean_teacher_data_v1_tests.xml`
- `run_outputs/mean_teacher_data_supervisor_v1_tests.xml` (6 failed / 2 passed)

Combined retest (unique v2 report):

```bash
.conda-env/bin/python -m pytest \
  tests/test_mean_teacher_data_supervisor.py \
  tests/test_mean_teacher_data.py \
  -q --tb=short \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_data_supervisor_v2_tests.xml
```

**32 passed**, 0 failed, ~3.81s.

## Remaining gates (out of this lease)

- Production wrapper/launcher and packaging
- Independent artifact auditor
- Private own W&B sink (Main; do not touch `mean_teacher_wandb.py`)
- Failure-analysis/external dashboards (Main)
- Resource/budget reservation and paid-launch authorization after native_detail

## Stop

Reviewed handoff for independent supervisor re-check. No production launch.
