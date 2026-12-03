# Cursor Dropout smoke worker — progress handoff

LOCAL PREPARATION ONLY. Synthetic mount/loader/profile monkeypatches; no
network, Modal job, W&B, MRI decode, ledger mutation, or launch approval.
Main-owned contract/wrapper/launcher/resource components/logger/runner/
auditor/MeanTeacher/fibroid remain read-only to this lease.

## Exclusive lease (NEW files only)

1. `campaigns/elva_20261127/dropout_smoke_worker.py`
2. `tests/test_dropout_smoke_worker.py`
3. `campaigns/elva_20261127/CURSOR_DROPOUT_SMOKE_WORKER_PROGRESS.md`

Unique JUnit under `campaigns/elva_20261127/run_outputs/` allowed.
Main-owned `tests/test_dropout_smoke_worker_supervisor.py` is read-only.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`

## What was implemented

- Pure `worker(review_path, expected_review_sha256)` with wrapper CLI:
  `python -m campaigns.elva_20261127.dropout_smoke_worker --review <ownpath>
  --expected-review-sha256 <hash>`.
- Uses Main `dropout_smoke_contract` exactly: `NAME=dropout_smoke_v1`, 17
  `FILES`, `TIMEOUT=1800`/`STARTUP=300`/`RESERVE≈1.666667`,
  `verify_source_files` / `check_prior` / `check_open_reservation` (ledger
  read-only), fixed canonical `/runs/.../dropout_smoke_v1/review.json`.
- No Modal import; does not import `modal_dropout_smoke` or
  `launch_dropout_smoke` (allowlisted for packaging only).
- Known `prepare_production_data` → `profile_pair(real_data, updates=8)` →
  independent 240 reload/inventory compare; peak RSS (OS units), GPU, free
  storage, conservative full-12-epoch two-phase projection; exact
  `private_logging_bound` 3060s schema for `dropout_resource_bounds`.
- Completion at own execution root `SMOKE_COMPLETE.json` with status
  `dropout_resource_smoke_complete_pending_independent_review`,
  `execution=dropout_smoke_v1`, `smoke_weights_reused=false`. No production
  acceptance / `reviewed_real_dropout_resource_smoke` flag.
- Identity guards: refuse existing COMPLETE / WORKER_STARTED / profile /
  FAILED; preserve FAILED on error.

## Main review corrections (this handoff)

1. **Compute flags:** `apply_deterministic_runtime` now matches archived
   parent control (`cudnn_allow_tf32=True`, `matmul_allow_tf32=False`,
   deterministic True, benchmark False, 4 threads). Real
   `runner.measured_compute()` checked without mocking that helper.
2. **Logging bound schema:** removed embedded
   `private_logging_was_measured` from the bound dict; disclaimer is
   top-level on the worker report so `estimate_with_logging_deadlines`
   accepts the exact expected schema.
3. **Write honesty:** replaced blanket `writes:false` with
   `shared_input_writes:false`, `ledger_writes:false`,
   `own_output_writes:true`.

## Gaps observed in Main RO components (no edits)

- `dropout_smoke_core.profile_pair` still lists
  `missing_worker_measurements`; worker supplies load/reload/RAM/GPU/storage
  and logging bound separately — Main may clear that list after independent
  evidence review.
- `prepare_production_data` does not time the 240-case load; worker wraps
  timing externally (intentional composition).
- `dropout_resource_bounds` still requires separately reviewed
  `kind=reviewed_real_dropout_resource_smoke`; worker correctly emits raw
  pending-review evidence only.
- Leased staging check remains source-text / import-attribute only; Main
  will add a real staged subprocess import test independently.
- Future wrapper hard-timeout 1800+300 and reserve 1.666667 remain proposal /
  contract constants, not launch approval.

## Changed-file SHA-256

```
8ec07e26c1e8e63436519cc815e957fd65a2f030d818c1bf4c5d86f3dc7d1779  dropout_smoke_worker.py
6267b9c1fe701dfc468032eb3f0705ea5d583b593567f72c8bdf370b4cb746bc  tests/test_dropout_smoke_worker.py
```

## Preserved failure / prior reports (untouched)

| Report | Result | SHA-256 |
| --- | --- | --- |
| `dropout_smoke_worker_20261201T0815_tests.xml` | 2 failed / 18 passed | `4436a2b2b7146165c46cde35ec77c63d35bc6b6bc07e26afc63dfec4a89e6d7b` |
| `dropout_smoke_worker_20261201T0816_tests.xml` | 20 passed (pre-Main-review) | `2380a11d1db35d59b7dd34be42588faec43e593fdfcb73f7824d959f59bec344` |
| Main supervisor `v1_20261201T0750` | preserved by Main | (Main-owned) |

## New unique evidence

```bash
.conda-env/bin/python -m pytest \
  tests/test_dropout_smoke_worker.py \
  tests/test_dropout_smoke_worker_supervisor.py -q \
  --junitxml=campaigns/elva_20261127/run_outputs/dropout_smoke_worker_20261201T0820_tests.xml \
  --basetemp=campaigns/elva_20261127/run_outputs/pytest_dropout_smoke_worker_20261201T0820
```

- **24 passed**, 0 failed/errors/skips (leased + Main supervisor)
- JUnit SHA `569f4191706a45b529c72d915a09e55fc1ebb266edeb8f0f191960ff26842ef0`

## Budget / launch scope (unchanged)

- Cap still 100 total / 84 settled / 0 reserve; proposed 125 unanswered.
- No paid job, ledger write, Git, or approval-setting changes.
- Actual bounded Modal wrapper launch and Main independent full-suite /
  source archive remain separate.

## Handoff

Lease ready for Main independent source + staged-import + full Dropout suite
review. Do not treat local synthetic tests as cloud measurement or launch
permission.
