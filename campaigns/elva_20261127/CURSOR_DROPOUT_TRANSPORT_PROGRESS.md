# Cursor Dropout provider transport — ACCEPTED LOCAL ONLY / RELEASED

**ACCEPTED LOCAL PREPARATION ONLY.** Exclusive 3-file lease is **RELEASED**.
Source and own tests are read-only by lease/hash (no chmod).

Main: eight modules **120passed/0fail/error/skip**; 30 source/test hashes
unchanged before/after. See `DROPOUT_TRANSPORT_LOCAL_REVIEW.md`.

## Frozen lease files (read-only by lease/hash)

1. `campaigns/elva_20261127/dropout_provider_transport.py`
   SHA `9144d7d0d0dc2eaa4248aa287d423feeeffc06c41a02f289e24710e0d3a87313`
2. `tests/test_dropout_provider_transport.py`
   SHA `26d847c84068bad15942cbf486989c08f5168f80fa68c764f34e95ed481d7d42`
3. This progress file (released handoff)

## Independent acceptance evidence

- XML `run_outputs/dropout_transport_independent_20261201T1107_tests.xml`
  SHA `d4f825856d50d0adfa39a08ad36f4306a1fe0433384a163fd861b083ba06200f`
- Main test SHA `ba4a948eaca7be0d7bf4ba9b444ab336c6451ecc4b929ace787b773cf4aab4f5`
- Preserved prior XMLs: 1053 / 1057 / 1059 / 1101 / v2-1103 / Cursor 1105 intermediate

## Scope (unchanged)

Inert loader/sink control flow only. MemoryReceiptSink ≠ durable production IDs.
Fake-only orchestrate_submission remains locked. Budget 100/90/10; $150 unapproved.
Full Dropout **NOT** launched.

Next preparation: `CURSOR_DROPOUT_DISPATCH_INTEGRATION_TASK.md` (new 3 files only;
real fsynced ReceiptSink + six-file host evidence; inert doubles; no live loader).
