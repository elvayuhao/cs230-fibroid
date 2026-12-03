# Stage 1 execution note — BN recalibration diagnostic

**Status:** implemented and locally tested; **NOT launched** (awaiting independent review).  
**Date:** 2026-11-16  
**Repo:** `/Users/elvayu/cs230-fibroid-elva` (`elva/cs230-uterine-fibroid`)  
**Exact prompt:** see [STAGE1_PROMPT.md](STAGE1_PROMPT.md)

## What was implemented

New files only (completed training code / completed pilot launcher left unmodified):

| File | Role |
|---|---|
| `fibroid/bn_recalibrate.py` | Train-only BN running-stat recalibration + validation before/after + W&B analysis logging |
| `fibroid/modal_bn_recalibrate.py` | Bounded Modal launcher (A10G, 1800s timeout, 300s startup, retries=0) |
| `tests/test_bn_recalibrate.py` | Unit + budget/identity/continuation guards |

Behavior summary:

- Fresh standard 1-channel U-Net per source; source checkpoint files never mutated.
- Sources: immutable W0 + completed best checkpoints A/B/C.
- Calibration: fold-0 **TRAIN** slices only, batch 16, shuffle=False, no aug/suppress/optimizer/grad.
- `model.eval()` with BatchNorm modules temporarily in train + `momentum=None`; momenta/eval restored via `try`/`finally`.
- Finite checks on predictions, numeric metrics, BN buffers; NaN baseline Dice fails closed before parity abs-delta.
- W&B: never calls `make_validation_report(..., run=run)`; overlays collected separately; phases logged with monotonic steps; run id/url persisted in local summary.
- New outputs under `/runs/elva_campaign_20261116/bn_recalibration_v1` (refuse overwrite).
- Budget: **same** persistent ledger (`BUDGET_LEDGER_runtime.json`); job `bn_recalibration_v1`; reserve 2100s at conservative $2/h ≈ **$1.166667**.

### Continuation / pre-launch guards (fail closed)

Before any reservation:

1. Existing runtime ledger file must already exist — **no silent fresh $40 ledger**.
2. No open reservations of any job.
3. `bn_recalibration_v1` must not already appear in reservations or settled entries.
4. Output root must **not exist** (checked before reserve).
5. Provenance: **40-hex** source commit + **16-hex** dirty digest.

## Local test evidence

Command:

```sh
.conda-env/bin/python -m pytest tests/ -q --tb=line
```

Result: **32 passed** in ~3.7s (prior 18 remain green; Stage-1 coverage includes BN, finite/NaN, W&B-safe path unit logic, and continuation guards).

```
................................                                         [100%]
32 passed in 3.70s
```

Continuation-specific tests:

- `test_continuation_refuses_missing_ledger`
- `test_continuation_refuses_open_reservation`
- `test_continuation_refuses_duplicate_bn_job`
- `test_continuation_checks_output_root_before_reserve`
- `test_budget_and_identity_guard` (40/16-hex + prior $7.166667 totals preserved)

## Provenance for proposed launch

- Source commit: `5fa7f8f888c9cc51bee53bf05db074dfe2749a4e`
- Dirty digest must be a **16-hex** `dirty_diff_hash()` from the launch machine immediately before submit (embedding it in this note would change the digest).
- Prior ledger conservative charge: **$7.166667**
- Remaining operating envelope before this job: **$32.833333** (+ $10 buffer untouched)
- This job worst-case accounting reservation: **$1.166667** (retained on crash)
- Remaining after successful reservation settle (conservative): ≈ **$31.666667**

## Proposed launch command (DO NOT RUN until reviewed)

```sh
DIRTY=$(.conda-env/bin/python -c "from fibroid.experiment import dirty_diff_hash; print(dirty_diff_hash())")
echo "dirty_hash=$DIRTY"   # must be 16 lowercase hex
.conda-env/bin/modal run --detach -m fibroid.modal_bn_recalibrate::bn_recalibrate \
  --source-commit 5fa7f8f888c9cc51bee53bf05db074dfe2749a4e \
  --dirty-hash "$DIRTY"
```


## Explicit non-actions

- No Modal / paid GPU launch performed.
- No Stage 2 implementation.
- No git push.
- No writes to `/Users/elvayu/CS230`, Kuba remotes/W&B, shared `umd-fibroid` cache, old checkpoints, or billing settings.
- Dirty user work preserved.
