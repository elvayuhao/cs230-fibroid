# Cursor Dropout durable dispatch integration — ACCEPTED LOCAL ONLY / RELEASED

**ACCEPTED LOCAL PREPARATION ONLY.** Exclusive 3-file lease is **RELEASED**.
Source and own tests are read-only by lease/hash (no chmod).

Main: 10 modules **154passed/0fail/error/skip** (34 dispatch + 120 prior
transport/submission/launcher). See `DROPOUT_DISPATCH_LOCAL_REVIEW.md`.

## Frozen lease files (read-only by lease/hash)

1. `campaigns/elva_20261127/dropout_dispatch_integration.py`
   SHA `4b74fe4fa95592eaa20b59ab66fb9279ee2b5e825fba2d5bd46ab53795a0febb`
2. `tests/test_dropout_dispatch_integration.py`
   SHA `aec9a09b6f72889bd4b4c30c2525e5e5df5410aee5b3098702e41da7f4337721`
3. This progress file (released handoff)

Main supervisor test SHA
`7754ce06e1470d5ec718b1099d264e6712760c16befda57ad898613008347ca7`
(read-only; not lease-owned).

## Independent acceptance evidence

- XML `run_outputs/dropout_dispatch_independent_20261201T112644_tests.xml`
  SHA `f893382b04443ed98bcc7306d1b8a50b09f21b8c51aa015d30f157060f7f7609`
- 33 source/test hashes (20image+3host+10test) unchanged before/after
- Free disk at acceptance **5.214916GiB**; retain 5GiB — no further pytest/
  stage/archive/download on this lease

## Preserved historical failure reports

own111614Z; Main112031; Main111911; Mainv2-112145; Mainv3-112501;
Cursor intermediates 112351Z / 112500Z; corroborating Cursor112607Z 34pass.

## Scope (unchanged)

Inert loader/sink composition only. No default live loader or submitting CLI.
Fake-only orchestrate_submission remains locked. Outside frozen 20/18 maps.
Budget 100/90/10; $150 unapproved. Full Dropout **NOT** launched.

Next: `CURSOR_DROPOUT_READINESS_TASK.md` (two new text files only; read-only
inventory; no pytest/stage/archive).
