# Dropout train-and-audit pipeline — local review only

Main independently inspected the actual pipeline source and ran18modules:
**414passed,0failures/errors/skips**. Report
`run_outputs/dropout_pipeline_integration_20261201T0825_tests.xml`,
SHA f1904f82af65e9a605118ccd1a96a31e34d309a90ad44bedb22ac565125f7408.
The filename tag is not an execution timestamp; XML records the actual time.

Inspected hashes were unchanged before/after the integration test:

- dropout_pipeline.py:7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d
- tests/test_dropout_pipeline.py:8a837d3ba27742a7071ffba8c6f372f7b9c9f2cf43aba3105acdd4bdc8c324a1
- tests/test_dropout_pipeline_supervisor.py:646d57b3aecc71eca452457e9df4c83b20bf27b7f387b8491dc6256cdbaa1d48

The composition runs real tiny paired optimizer loops, exports both best/final,
then calls the separately reviewed full artifact auditor. Production uses the
known mounted-data loader and exact bounded private sink, not arbitrary data or
logger callbacks. Actual runtime/CUDA is measured; synthetic entry is explicit.
Source-manifest paths/hashes are checked, including intermediate symlinks.

Main's earlier independent8-case test exposed5real guard failures: partial
auditor status, absent arms, nonzero auditor optimizer updates, failure-record
I/O hiding the original exception, and intermediate-source symlinks. The failed
`dropout_pipeline_independent_v1_20261201T0815_tests.xml` is retained. All now pass
without changing those supervisor tests. Invalid completion evidence is renamed
uniquely rather than deleted; failure records do not mask the original error.

This accepts **local implementation only**, not launch, clinical evidence, or a
completed twelve-epoch Dropout experiment. Production still needs a fixed
immutable worker/wrapper/launcher, staging test, separate final source review,
full launch tests, fresh idle-app/ledger/output checks and bounded reservation.
The accepted resource smoke is distinct and must never initialize production.
Current100total authorization has only4.333333operating available;44.966667full
reserve does not fit. Proposed150total remains unconfirmed. No ledger change or
paid production call is authorized by this document. Counterfactual Step4 remains
scientifically gated and optional MeanTeacher follows mandatory Dropout.
