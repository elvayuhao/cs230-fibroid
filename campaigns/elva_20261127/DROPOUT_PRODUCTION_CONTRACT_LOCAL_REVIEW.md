# Ordinary Dropout production contract — accepted local preparation only

Main independently inspected the repaired source and executed 20 modules:
**485 passed, 0 failures/errors/skips**. The report is
`run_outputs/dropout_contract_integration_20261201T0838_tests.xml`, SHA256
`1664893a3051cb205c59d86fe6f905e2686b4632ba82fd59fcf8f6734c276a2a`.
This includes 47 Cursor contract tests and 24 independent Main regressions.
Filename tags are not execution timestamps; the JUnit XML records actual time.

Hashes were unchanged before and after the independent run:

- `dropout_production_contract.py`: `f79fe0cea2a7f75f7b483f2c1a0e0968ac0c1c8356b29e2e3d8d93539200f11b`
- `tests/test_dropout_production_contract.py`: `fa6379a8757a90b0a5b76fac595fa146ca86e355790fb74bf9d5bef949106656`
- `tests/test_dropout_production_contract_supervisor.py`: `bb3be45ac4f7bc4338196f1af672796bbf344e089f6ba47712e7483efef157d2`

Verified required evidence cannot be omitted or None, actual source/evidence
files are hash-bound, prior output directories/files/dangling symlinks are
refused, and the worker requires exactly one open reservation across the entire
ledger with no same-job closed history. The complete local fixture exercises
all 18 source paths and 21 prior-evidence paths, then rejects a changed source.
Actual saved resource JSON schema and resource proposal pass without alteration.
No test is permission to launch, and synthetic fixture sources are not deployed.

Preserved failures: initial independent report had 11 failures/4 passes; v2 had
1 failure/22 passes, catching an introduced other-job open-reservation regression.
Both are retained, with repairs explained in the review notes. None is a cloud
training failure, and no budget/history was changed.

Accepted only as local preparation. All 17 completed smoke files and original
fibroid digest remain frozen. Current cap remains $100/$90 operating/$10 buffer;
the $44.966667 production reserve cannot fit the $4.333333 operating remainder.
Proposed $150 still needs explicit numeric confirmation and a separately
reviewed history-preserving amendment. Production worker/wrapper/launcher,
immutable staged evidence, staging tests, full launch tests/source review,
fresh idle/output/ledger checks, reserve and durable identity are still missing.
No completed 12-epoch Dropout result or claim that all Kuba steps are complete.

The contract now specifies `staged_dropout_resource_evidence/` under the own
campaign root for exact supervisor/raw-smoke bytes. This is a future staging
requirement, not a claim that those files have been uploaded to the cloud.
