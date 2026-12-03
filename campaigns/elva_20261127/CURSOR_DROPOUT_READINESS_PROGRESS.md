# Cursor Dropout launch-readiness inventory — RELEASED (text lease)

**ACCEPTED as bounded read-only inventory only. Exclusive 2-file text lease is
RELEASED.** No source/test code was added or edited on this lease. No chmod.
No pytest / stage / archive / download. No subagents / SDK / network / ledger /
MRI / Git / deletions.

## Lease files

1. `campaigns/elva_20261127/DROPOUT_LAUNCH_READINESS_INVENTORY.md`
2. This progress file

Prior dispatch lease marked **ACCEPTED LOCAL ONLY / RELEASED** in
`CURSOR_DROPOUT_DISPATCH_INTEGRATION_PROGRESS.md` (source/own-test RO by
lease/hash). See Main `DROPOUT_DISPATCH_LOCAL_REVIEW.md` (154pass/0fail).

## What was done

- Confirmed actual SHAs for dispatch/transport/submission/launcher/wrapper/
  packaging/worker/contract/pipeline/budget against accepted local reviews.
- Documented real composition path:
  gates → six-file+JUnit → attempt → FS sink → fixed transport (inert loader) →
  guarded readback; Fake-only `orchestrate_submission` remains locked.
- Listed missing paid-launch gates: 150+amendment, live wiring, full-repo suite,
  final production archives/reviews, fresh live observations, 44.966667 reserve
  fit, durable real IDs.
- Storage: acceptance **5.214916GiB** free / retain **5GiB** — heavy IO forbidden.

## Budget / science status (honest)

- Authority still **100/90/10**; **85.666667/0/4.333333+10**; **150 unapproved**.
- Full Dropout **NOT** launched; Step4 gated; MT untrained; no new external
  inference; smoke not to be retried; no formal training-completion claim.

## Concrete next for Main

Read inventory §5. Prefer RO storage/budget planning. Next code/review lease must
be newly authorized and scoped (budget amendment design **or** live-wiring design
**or** final archive schema) — not silent unlock. Paid spawn only after all gates.

## Size check

Combined inventory+progress target ≤64KiB (verify at handoff).
