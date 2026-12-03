# Cursor Dropout private logger — progress handoff

LOCAL PREPARATION ONLY. Fake-client / synthetic tests; no network, W&B login,
MRI decode, paid smoke, ledger mutation, or launch approval. Auditor / runner /
components / MeanTeacher / fibroid / `dropout_production_data.py` remain
read-only to this lease.

## Exclusive lease (NEW files only)

1. `campaigns/elva_20261127/dropout_wandb.py`
2. `tests/test_dropout_wandb.py`
3. `campaigns/elva_20261127/CURSOR_DROPOUT_LOGGER_PROGRESS.md`

Unique JUnit under `campaigns/elva_20261127/run_outputs/` allowed.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`

## What was implemented

- `PrivateSink(out, cfg)` / `log` / `finish` / `fail` compatible with frozen
  Dropout runner lifecycle (`TRAINING_COMPLETE` before finish; `COMPLETE` after).
- Import creates no run/network. Lazy fake/real SDK only at explicit construction.
- Own entity/project/API base; `ordinary_dropout_v1` / control|ordinary_dropout;
  exact `DROPOUT_KIND`; production `primary_endpoint=final_epoch_12`; raw W0 +
  legacy source binding; initialized parameter digest provenance (64 hex).
- Strict `/runs` → own volume `vo-8YwJhQf3TIVnwSXuB37IAH` via reviewed mount
  helper; coherent root constants; logical/canonical arm identity; no symlink
  children; recheck mount at finish.
- **Actual `split_ids.json`** bound (counts / disjoint / `p.validate_split` ==
  config hash) **before** any `private_project` / `wandb.init`. Archived
  `stable_hash` remains 16 hex — not changed.
- **No implicit resume:** any preexisting `wandb.json` or `wandb_starting.json`
  refused and preserved for manual review (no second init / resume options).
- PRIVATE project checked before init and before each MRI Image/Table/artifact
  transfer; fake failure paths prove zero image/network calls when guards fail.
- Both best/final qualitative tables; contiguous slice/patient order; unique
  safe montage paths; summary marks pending independent artifact acceptance;
  curves explicitly pending; no comparison/acceptance publication.

## Review corrections (first draft → this handoff)

1. Bind real `split_ids.json` before W&B; fixtures write split before init.
2. Refuse all preexisting receipts (no MeanTeacher-style resume).
3. Exact `dropout_kind`; W0 digest from runner `preflight_binding.json` (not
   synthetic-only `initialization_sha256` in production cfg).
4. Tiny SDK integration test labeled as deliberate validate_config/mount/
   preflight monkeypatch scope — not a production bypass API.
5. **Production interface correction (07:33UTC):** do not require
   `initialization_sha256` in cfg. Bind actual preflight (passed, production,
   3492 batches, zero exposure, `w0_parameter_digest` + file SHA) before SDK;
   compare summary digest on finish; optional cfg digest must agree if present.
   Non-bypassed `build_dropout_config(production)` + 204/36/60 test added.

## Changed-file SHA-256

```
1bcf32ff6de9dd78a55be76fd486f1212bf45869fcd2dd64c54c67b805f1ac71  dropout_wandb.py
5ba2b160305965fa54e5053b6142d879f8a698a9f8ec1f8965c09004f0dca1f2  tests/test_dropout_wandb.py
```

## Preserved failure / prior reports (untouched)

| Report | Result | SHA-256 |
| --- | --- | --- |
| `dropout_wandb_20261201T0725_tests.xml` | 35 failed / 28 passed (first draft) | `a8b7806f3c9d8cae5c789e67295406e2dd15d8b8094a0a187512d09a2f830f64` |
| `dropout_wandb_20261201T0732_tests.xml` | 1 failed / 67 passed (mid-repair) | `60a8fbb4155094c5010a8ac531ebb91834e6253566232d2128c9828e260e3e93` |
| `dropout_wandb_20261201T0733_tests.xml` | 68 passed (pre-interface fix) | `d5a1f247935d9785c663bbf5de52f08af0fea7930221ff0ced4d650619df6762` |

## New unique evidence

```bash
.conda-env/bin/python -m pytest tests/test_dropout_wandb.py -q \
  --junitxml=campaigns/elva_20261127/run_outputs/dropout_wandb_20261201T0741_tests.xml \
  --basetemp=campaigns/elva_20261127/run_outputs/pytest_dropout_wandb_20261201T0741
```

- **77 passed**, 0 failed/errors/skips
- JUnit SHA256: `3ee5623224e38f5cebf7aa6e2d764f47373cd3c4e4774d9f548dff3ef5cf8762`

## Boundaries remaining (honest)

- No real W&B, Modal, MRI, or cloud timing in this lease.
- Production worker must still supply immutable mounts/source allowlist,
  measured resource smoke, and independent artifact acceptance before upload.
- Future explicit resume policy would be a separate reviewed action.
- Only 6 operating + 10 buffer; this handoff does not authorize spend.

## Status

Ready for separate Main inspection/tests. **LOCAL PREPARATION ONLY** — not
logger acceptance, paid smoke, or production upload authority.
