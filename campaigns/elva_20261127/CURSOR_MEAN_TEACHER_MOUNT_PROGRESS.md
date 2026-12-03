# Cursor Mean Teacher mount contract — progress handoff

Local synthetic preparation only. Not production integration, not launch
approval, not an acceptance marker. No Modal/W&B/network/Git/real-pixel loads.
No edits to data/runner/core/source/STATE/dashboard/supervisor files. Active
native_detail_v1 left untouched.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`
- Interpreter: `.conda-env/bin/python` only

## Exclusive new files

1. `campaigns/elva_20261127/mean_teacher_mount_contract.py`
2. `tests/test_mean_teacher_mount_contract.py`
3. `campaigns/elva_20261127/CURSOR_MEAN_TEACHER_MOUNT_PROGRESS.md`

Unique JUnit: `run_outputs/mean_teacher_mount_contract_v1_tests.xml`

Prior data handoff evidence preserved (read-only):
`run_outputs/mean_teacher_post_data_independent_tests.xml` (141 passed).

## What this helper does

Pure local **review-bound mount contract**:

- Caller `requested_root` must equal independently reviewed logical root.
- Strict resolution of the requested root must equal an independently
  supplied `approved_canonical_root` (never inferred as the source of truth
  from the same untrusted input).
- Accepts a documented provider mount symlink (logical `/runs` → physical
  `/__modal/volumes/...` style fixture) when that mapping is explicitly
  reviewed.
- Rejects wrong targets, unapproved aliases, relative roots, parent
  traversal, missing/non-regular children, child symlinks (including
  within-root), and escaped paths.
- Records requested/canonical roots and verified child identity; no writes.
- Documented logical-path constants are listed for a future immutable
  production manifest; this module alone is **not** wired into production
  data/runner entrypoints and does not weaken child-path/hash guards.

## Commands and results

```bash
.conda-env/bin/python -m pytest tests/test_mean_teacher_mount_contract.py -q --tb=short \
  --junitxml=campaigns/elva_20261127/run_outputs/mean_teacher_mount_contract_v1_tests.xml
```

**15 passed**, 0 failed, ~0.03s.

## Remaining gates (out of this lease)

- Bind approved canonical mapping inside an immutable reviewed production
  manifest and wire through production data entry without relaxing guards
- Production wrapper/launcher, artifact auditor, private W&B sink
- Resource/budget reservation and paid-launch authorization after native_detail

## Stop

Handing back for independent supervisor review. No paid launch.
