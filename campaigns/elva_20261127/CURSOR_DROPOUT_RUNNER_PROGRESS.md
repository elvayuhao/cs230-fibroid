# Cursor ordinary Dropout runner — progress handoff

Local synthetic preparation only. Not launch approval, budget reservation,
production wrapper, full cache rehash, or a paid job. MeanTeacher lease remains
released/read-only. Independent mask/checkpoint auditors and Main supervisor
tests are read-only to this lease.

## Exclusive lease (NEW files only)

1. `campaigns/elva_20261127/dropout_runner.py`
2. `tests/test_dropout_runner.py`
3. NEW `campaigns/elva_20261127/CURSOR_DROPOUT_RUNNER_PROGRESS.md`

Unique JUnit reports under this campaign's `run_outputs` are allowed. Everything
else is read-only.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`
- HEAD: `5fa7f8f`

## What was implemented

- Ordinary `control` p=0 and `ordinary_dropout` p=0.1 arms with real AdamW /
  DiceBCELoss / MatchedDropout after every standard-UNet ReLU.
- Archived parent schema: budget reads `additional_epochs` only (no invented
  `epochs`); membership from separate `split` + `split_hash`, not embedded
  `train_ids` lists.
- Absolute production fixed scalars in **both** builder and direct arm entry
  (`fold/seed/matched_dropout_seed/sampling/augmentation/test_pixels_loaded/
  legacy source/W0 identities`, rates, BN, channels, slices, auxiliary=0).
  Wrong parent metadata cannot authorize drift. `test_pixels_loaded` must be
  explicit (not defaulted).
- Production geometry: batches and all train/val cases require actual 256×256,
  floating image dtype, labels in `range(5)` (matches frozen
  `p.load_verified_data`, including label 4), `myoma == (labels == 3)`, finite
  positive `voxel_ml`, target channel inventory 3 on production batches.
- Preflight before any study mkdir; existing/empty/dangling roots rejected;
  caller RNG restored on pair failure.
- Honest timing: `forward_with_masks_seconds` vs separate `mask_replay_seconds`;
  synthetic timings labeled non-production.
- Checkpoints compare parameter inventory to trusted initial/architecture keys
  (no BN-subset tautology); optimizer steps use exact non-fractional equality.
- Cache proof remains digest-string equality only — full immutable parent/cache
  binding is a separate Main helper / future production gate (not claimed here).

## Review corrections applied (second draft)

1. Absolute fixed protocol in builder + direct entry (sampling/augmentation/
   seed/matched_dropout_seed/legacy source/W0/test_pixels_loaded explicit).
2. Production 256² geometry for batches and all cases; value-level checks, not
   shape-only; label inventory preserves `range(5)`.
3. Checkpoint inventory vs trusted keys; exact non-fractional AdamW steps.
4. Cache binding honesty: not labeled as full rehash.
5. Fixture `tmp_path` under fresh campaign `--basetemp` (no colliding
   `dropout_runner_case_*` roots).

## Changed-file SHA-256

```
97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428  dropout_runner.py
e72c7da74e32ad1ea04fb94bfbf2c3dccd6dab3f813bed98963aa7bed558a48f  test_dropout_runner.py
```

## Preserved failure reports (untouched)

| Report | Result | SHA-256 |
| --- | --- | --- |
| `run_outputs/dropout_runner_20261201T0634_tests.xml` | 3 failed / 10 tests | `3a711d67e594c27d99bde12f44defa968263385e788de26fd2f84460de556efd` |
| `run_outputs/dropout_runner_supervisor_v2_20261201T0631_tests.xml` | 10 failed / 1 pass (9 genuine guards + 1 fixture error later repaired by Main) | `240b1ad0d0f3097d932007969d8d41111764e916f54378b4e98e8a2c0302557f` |
| `run_outputs/dropout_runner_combined_20261201T0637_tests.xml` | 5 failed / 72 passed (mid-repair supervisor additions) | `c3d193a5be24531f7f6e6ab826ff8d7d7b2955b9f2f0844ac91ea3e55246a2cb` |
| `run_outputs/dropout_runner_combined_20261201T0639_tests.xml` | 1 failed / 77 passed (label-4 inventory) | `ae4055dc830940f39f0f89a674ff862537e54dd6b308403f3d3bd85d285c5ebe` |

## New unique evidence

```bash
.conda-env/bin/python -m pytest \
  tests/test_dropout_runner.py tests/test_dropout_runner_supervisor.py -q \
  --basetemp=campaigns/elva_20261127/run_outputs/pytest_dropout_runner_20261201T0641 \
  --junitxml=campaigns/elva_20261127/run_outputs/dropout_runner_20261201T0641_tests.xml
# 27 passed
# SHA-256 fbc980714496a66b5a625960b1ab132a7085eadc2131e3409034fead158e3144

.conda-env/bin/python -m pytest \
  tests/test_dropout_runner.py tests/test_dropout_runner_supervisor.py \
  tests/test_matched_dropout.py tests/test_dropout_mask_audit.py \
  tests/test_paired_continuation.py -q \
  --basetemp=campaigns/elva_20261127/run_outputs/pytest_dropout_combined_20261201T0640 \
  --junitxml=campaigns/elva_20261127/run_outputs/dropout_runner_combined_20261201T0640_tests.xml
# 78 passed
# SHA-256 6bf265a6347359a82591a03bd9ee415b4bd47ab200f0749f848823a063f47c36
```

## Remaining gates (not claimed)

- Independent full checkpoint/data/probability/output audit wiring to this runner
- Main immutable parent/cache binding helper + production wrapper/launcher
- Resource measurement / budget review / immutable archive
- Any paid Modal/W&B launch

Ledger posture unchanged: settled/reserved as previously recorded; only \$6
operating capacity; do not consume the \$10 buffer. No paid launch authorized.
