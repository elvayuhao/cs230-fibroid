# Cursor Dropout pipeline — progress handoff

**LOCAL ONLY.** Local preparation composition accepted by Main’s independent
disk review. Not launch approval, not clinical evidence, not a completed
twelve-epoch Dropout experiment. No Modal/network/MRI/ledger/Git/paid jobs
from this lease. Smoke is stopped/accepted as a distinct resource only.
Full Dropout 44.97 reserve exceeds 4.33 remaining operating; proposed 150 total
remains unconfirmed.

## Lease status: RELEASED

Exclusive lease on these three files is **released** after this handoff.
Awaiting the next isolated preparation task. No further regression loops.

1. `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/dropout_pipeline.py`
2. `/Users/elvayu/cs230-fibroid-elva/tests/test_dropout_pipeline.py`
3. `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/CURSOR_DROPOUT_PIPELINE_PROGRESS.md`

Main supervisor
`/Users/elvayu/cs230-fibroid-elva/tests/test_dropout_pipeline_supervisor.py`
was read-only throughout.

## Checkout

- Path: `/Users/elvayu/cs230-fibroid-elva`
- Branch: `elva/cs230-uterine-fibroid`
- Interpreter: `/Users/elvayu/cs230-fibroid-elva/.conda-env/bin/python`
- No other checkout modified.

## Accepted source SHA-256 (Main before/after unchanged)

```
7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d  /Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/dropout_pipeline.py
8a837d3ba27742a7071ffba8c6f372f7b9c9f2cf43aba3105acdd4bdc8c324a1  /Users/elvayu/cs230-fibroid-elva/tests/test_dropout_pipeline.py
```

On-disk leased test module kept at the hash above (**21 collected cases**);
source not edited further for this handoff.

## What local composition does

- Public `run_dropout_pipeline` is synthetic-only: `run_dropout_pair` under
  `results/`, then `audit_dropout_study`; COMPLETE only after exact full-audit
  status `dropout_artifacts_checked_local_preparation`, both arms
  (`set(arms) == set(ARMS)`), and `optimizer_updates_performed_by_auditor == 0`.
- Production enters only via `run_production_pipeline`: measured runtime/CUDA,
  known `prepare_production_data`, exact `production_sink_factory` identity,
  private compositor.
- `verify_reviewed_sources` rejects every symlink path component and
  non-canonical `source_root`.
- Failure recording is best-effort and preserves the original exception
  (attaches `pipeline_failure_record_error` if I/O fails).
- Invalid authoritative `PIPELINE_COMPLETE.json` is renamed to uniquely named
  `PIPELINE_COMPLETE_rejected_<uuid>.json` (never unlinked); failure never
  leaves authoritative COMPLETE.

## Main independent acceptance

Main wrote
`/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/DROPOUT_PIPELINE_LOCAL_REVIEW.md`
(**LOCAL review valid**).

- **18 modules: 414 passed / 0 failures / 0 errors / 0 skips**
- Integration report (valid):
  `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_integration_20261201T0825_tests.xml`
  (report SHA `f1904f82af65e9a605118ccd1a96a31e34d309a90ad44bedb22ac565125f7408`)
- **Scoped counts from real JUnit (authoritative): own 21 + Main supervisor 8**
  - Own:
    `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_20261201T082008_tests.xml`
    → 21 passed / 0 failed / 0 errors / 0 skips
  - Main supervisor:
    `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_supervisor_20261201T082008_tests.xml`
    → 8 passed / 0 failed / 0 errors / 0 skips
- Earlier “own 15” was an outdated pre-guard snapshot (`…0851…`); do not use it
  as the current count. Current disk test file is the 21-case hash `8a837d3…`.
- Main’s 8-case supervisor all pass after the five genuine guard fixes
  (incomplete/wrong auditor status; empty arms; nonzero optimizer updates;
  failure-record OSError no longer hiding original; intermediate source
  symlink rejected). Failed pre-fix
  `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_independent_v1_20261201T0815_tests.xml`
  retained.
- Stream-corruption supervisor probe previously PASS:
  `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_supervisor_failure_20261201T0814_tests.xml`

## Preserved earlier owncampaign reports

| Report | Result |
| --- | --- |
| `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_20261201T0840_tests.xml` | pre-repair failure retained |
| `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_20261201T0850_tests.xml` | stream-fixture failure retained |
| `/Users/elvayu/cs230-fibroid-elva/campaigns/elva_20261127/run_outputs/dropout_pipeline_20261201T0851_tests.xml` | outdated own-15 snapshot only |

## Remaining gates (explicitly not done)

Immutable worker/wrapper/launcher, staging test, final source review, full
launch tests, idle-app/ledger/output checks, bounded reservation /
CAMPAIGN_HOLD, cloud/supervisor acceptance. Accepted resource smoke must never
initialize production. Mandatory Dropout before optional MeanTeacher.
Counterfactual Step 4 remains scientifically gated. **No paid job authorized.**
