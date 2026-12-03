# Cursor Dropout submission orchestration — ACCEPTED LOCAL ONLY / RELEASED

**ACCEPTED LOCAL PREPARATION ONLY.** Exclusive 3-file lease is **RELEASED**.
Source and own tests are frozen read-only after Main independent review.

Main: six modules **86passed/0fail/error/skip**; 20image+host+6tests hashes
unchanged before/after. See `DROPOUT_SUBMISSION_LOCAL_REVIEW.md`.

## Frozen lease files (read-only)

1. `campaigns/elva_20261127/dropout_submission.py`
   SHA `a06cb54ac3cb6dfbc037d5ba6fb7bca0af6c0fb6d2bf3f2cc4a237d65e748405`
2. `tests/test_dropout_submission.py`
   SHA `a6c4d880d3e794e320a2872a32070b48984aa78cfea857ef3909ce4945d6e74b`
3. This progress file (released handoff)

## Independent acceptance evidence

- XML `run_outputs/dropout_submission_independent_20261201T1047_tests.xml`
  SHA `68f44ec2e6f2b289a57a60b19403bc8d08e218dea68dddcd796617d5e34bd1c2`
- Main lifecycle tests SHA `238144fac1829ed2391d93da62960578fe7a1d3e37cda0aaba2020cc4ba725bd`
- Main evidence tests SHA `8f65e10b1f6e837e3b2f56fcd99522818d9082d7447ab6701dcec9de0fd7ea69`
- Preserved prior fail XMLs: 1037 / 1041 / 1044

## Scope (unchanged)

Fake-only lifecycle. Real adapter locked. Synthetic host evidence ≠ production.
Budget 100/90/10; $150 unapproved. Full Dropout **NOT** launched.

Next preparation: separate `CURSOR_DROPOUT_TRANSPORT_TASK.md` (inert SDK doubles
only; must not bypass fake-only orchestrator or authorize live invocation).
