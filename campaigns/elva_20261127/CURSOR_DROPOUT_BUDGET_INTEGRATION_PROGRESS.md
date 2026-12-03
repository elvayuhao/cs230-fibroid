# Cursor Dropout approved-$150 integration — ACCEPTED LOCAL ONLY / RELEASED

**ACCEPTED LOCAL PREPARATION ONLY.** Exclusive budget-integration lease is
**RELEASED**. The seven unlaunched sources and associated fixture/integration
tests from that lease are **read-only by lease/hash** (no chmod). This handoff
is not launch readiness, not a remote ledger amendment, and not a paid job.

Main independent evidence (not full-repository / not launch):
`DROPOUT_BUDGET_INTEGRATION_LOCAL_REVIEW.md` and
`run_outputs/dropout_budget150_independent_20261202.json`.

## Frozen lease artifacts (read-only by lease/hash)

Seven sources (hashes from Main before==after map):

1. `campaigns/elva_20261127/dropout_production_contract.py`
   SHA `33c6f69356be8aa2308592ee03fede933074def75619494ec9f37a3c4db4ab24`
2. `campaigns/elva_20261127/dropout_packaging_contract.py`
   SHA `dd209d0cfdb86cd071ff15ff3af1ba91514e3d95511e14919f292261737931df`
3. `campaigns/elva_20261127/modal_dropout.py`
   SHA `9ebc18fa66ec378c6d82b039d9c4d800ca3b4ec7c46e70a78fb7060aa36c5188`
4. `campaigns/elva_20261127/launch_dropout.py`
   SHA `95bd59df5ece5b9b3f3e9a8b182054d45aed7521df5754c983556ae3a10745c9`
5. `campaigns/elva_20261127/dropout_submission.py`
   SHA `14431beff9ed7d91c5e80e84fdef94b441e951b44a91c0ff6a9e4e06d98bbd9d`
6. `campaigns/elva_20261127/dropout_provider_transport.py`
   SHA `ff096d262b26b9ffac5b769a8228b8d8b40fd91cc30f517a080c5c29fc815c85`
7. `campaigns/elva_20261127/dropout_dispatch_integration.py`
   SHA `32fbcc1bc510c2bbcff79b8e5c1552ac607b4d668105cc4a2e6ea819b39e25b6`

New integration + Main supervisor (RO after this handoff for the integration lease):

- `tests/test_dropout_budget150_integration.py`
  SHA `e127daa12aecaf0dab3eebab4356702c7d8edefcf59c33b6671ab504fd64ada3`
- `tests/test_dropout_budget150_supervisor.py`
  SHA `c4a10e2e099ef0263a9e36248acf947ba3746847a232fd324bc519080e662d48`
- `tests/test_modal_dropout_supervisor.py`
  SHA `356b99485f3d6f9ebc04066cc83057085102bc54cc54100bf3d52e7eb31ecd22`

Frozen budget adapters (never writable on this lease):

- `budget_v3.py` SHA `09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77`
- `budget_v2.py` SHA `63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2`

This progress file is the released handoff record.

## What changed (actual)

- Explicit `budget_v3` (150/140/10) in all seven unlaunched layers; frozen
  `budget_v2` retained for historical authority checks.
- Base map **19** = old18 + `budget_v3.py`; packaging **21** = base19 +
  `audit_pilot.py` + packaging helper; host six remain outside the image map.
- Unamended actual-shaped 100-ledger refused before attempt/provider/build/
  reservation; positive fixtures retain real `85.666667` spent history prefix;
  insufficient capacity uses append-only synthetic charges after immutable history.
- Wrapper reserve/settle via `budget_v3.refresh`; settlement path
  `130.633333` / `9.366667` operating with buffer `10` untouched.
- Staged inert-SDK wrapper import kept distinct from Main MetaPathFinder NoModal
  scientific stage; missing `budget_v3` / `audit_pilot` fail separately; legacy
  base18 not conflated with base19.

## Independent Main evidence (local scope only)

- XML `run_outputs/dropout_budget150_chain_independent_20261202T200510_tests.xml`
  SHA `501fec2b6c6bf9e7b8b68001453d53c9dcc95863f92315a70aef0e4de13ce6c2`
- **479 passed / 0 fail / 0 error / 0 skip** across Main’s independent offline
  **22 modules** (18 prior fixture scope + new integration + Main30 + budget_v3
  two modules). Timestamp `2026-12-02T11:58:43.046008-08:00`.
- **69** image/host/related-test hashes unchanged before/after
  (`source_test_hashes_unchanged: true`).
- Maps: base19 / packaging21 / separate host source+tests 6.
- Authorization SHA `09ace137…723f2a`; prior ledger SHA `3323fc47…09ca3`;
  `production_ledger_mutated: false`; `paid_submission: false`;
  `full_repository_suite: false`.

This 479 result is **independent local-scope evidence**, not a full-repository
suite and not launch acceptance.

## Preserved Cursor development failures / intermediates

Per Main review: 97cases/2fail (`195255Z`), 146cases/3fail (`195329Z`),
corrected 160pass (`195419Z`), 111cases/1fail (`195437Z`), plus subsequent
focused reports; Main earlier 23/25/27/30-case development reports retained.
No waived/skip/xfail negatives. Out-of-lease `/tmp` tee and Python source
rewrites were declined.

## Not claimed

- Full Dropout **NOT** launched.
- Remote ledger still unamended 100/90/10 until separately applied/read back.
- Host transport still returns synthetic offline markers on the old path;
  truthful live wiring requires a **new** scoped lease.
- No live SDK/network/paid submission from this lease.

## Next

`CURSOR_DROPOUT_LIVE_WIRING_TASK.md` — new exclusive lease for truthful live
host wiring under inert tests only; remote ledger still untouched; no paid job
until later Main gates.
