# Explicit $150 budget adapter — LOCAL ONLY / RELEASED

**LOCAL preparation only.** Exclusive 3-file lease is **RELEASED** for Main
independent source inspection. Not a live remote-ledger amendment or launch.
`budget_v2` and all prior frozen sources/tests remain untouched (no chmod).

## Lease files (released)

1. `campaigns/elva_20261127/budget_v3.py`
   SHA `09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77`
2. `tests/test_budget_v3.py`
   SHA `8b5c0f6ad11fcc54a8890295bd6a54bd758a4afa0d7427cf59033e06b028a300`
3. This progress file

Main supervisor SHA `1078222743b75a680d556c680ed6b185b75cd01b266f67e8f79bda989c88eaee`
(read-only; not leased).

## Authority (pure adapter)

- Approved cumulative **150 / 140 operating / 10 buffer**
- Auth ID `20261202_user_total_150`; quote `批准累计$150，按审查流程继续`
- Trusted prior ledger SHA `3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3`
- Trusted authorization JSON SHA `09ace13759e48af8d7b856dc3bc264fd320ea9cf095394630aca9d95a7723f2a`
- `amendment(prior_bytes, authorization_bytes)` pure; no IO / network / ledger write
- Runtime `totals` / `validate_authority` / `refresh` / `preflight` (CAP=140; never buffer)

## Repair after Main 25pass/8fail (33cases)

Preserved failure XML: `run_outputs/budget_v3_main_20261202T194827_tests.xml`

Fixed on same lease:
- preflight compares typed summaries via `require_money` (rejects str coercion)
- refresh refuses malformed summary types/nonfinite/negatives before update; may
  only recompute type-legal but stale summaries after append/reserve/settle
- second authorization event requires `authorization_schema` == fixed schema

## Compact own+Main evidence

- XML `run_outputs/budget_v3_own_main_20261202T194411Z_tests.xml`
  SHA `6aedaf994478196e114cd588e28580c09dfb133ea884f0ed5ee9b0098cd3bda2`
- Result: **67 passed / 0 fail / 0 error / 0 skip** (own + Main 33)
- basetemp `run_outputs/budget_v3_own_main_basetemp_20261202T194411Z`
- Preserved Main fail XML SHA `6deaeda03956c58477bc49bb8efe2b922e2e9b2e11a4db58dbde86a629ebc22a`
- `.conda-env/bin/python` only; synthetic/local only

Baseline amendment arithmetic: 85.666667 settled / 0 reserved / 54.333333
operating; preflight `44.966667` → `9.366667` remaining. Not a reservation.

## Limitations

No production-chain import yet; Main separately reviews integration so old 100
checks cannot be bypassed silently. No paid job. Step4 gated; MT untrained;
external inference still after experiment-stage handoff.
