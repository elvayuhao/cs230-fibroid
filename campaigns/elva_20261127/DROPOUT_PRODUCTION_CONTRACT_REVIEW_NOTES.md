# Production contract — independent review in progress, no launch approval

**Resolved for local preparation:** subsequent independent20-module run has
485passed/0failures/errors/skips, including47Cursor+24Main contract tests. Read
DROPOUT_PRODUCTION_CONTRACT_LOCAL_REVIEW.md for exact hashes and acceptance scope.
The v2other-job open-reservation regression is also fixed; both failed reports
remain unchanged. The paragraphs below preserve the original review findings.

Main inspected the first Cursor implementation and independently executed the
new supervisor regression module. Original report
`run_outputs/dropout_contract_supervisor_20261201T0832_tests.xml` has 15 tests:
11 failures and 4 passes. All failures are retained. This is local preparation;
no paid call, reservation, ledger amendment, MRI inference or publication.

Reproduced blockers:

- `validate` permitted omitting source/campaign roots, resource proposal and four
  concrete test/archive/source-review bindings, skipping the corresponding
  production checks. Required inputs must fail closed when absent or `None`.
- Output directory, ordinary file and dangling symlink identities were not
  checked: capacity validation supplied `output_exists=False` unconditionally.
  Preserve and reject any prior output identity, even empty or dangling.
- Worker sole-reservation validation permitted a closed historical reservation
  for the same job alongside the active one. Duplicate identity must be refused.

Passing original regressions verify the actual saved smoke metadata schema and
resource proposal, plus refusal of nonfinite ledger summaries without mutation.
Supervisor tests now also cover explicit `None` for all seven required inputs
(22 cases total); the original 15-case report is not retroactively relabeled.

Cursor retains only its three-file production-contract lease; Main's independent
test module and this note are read-only to Cursor. Repairs were delivered in UI;
await fresh tests, source inspection and accurate handoff before local acceptance.
Budget remains $100 total/$90 operating/$10 buffer. Proposed $150 is unanswered;
the $44.966667 production reserve must continue to be refused at current capacity.

Integration note for the future worker: accepted supervisor JSON currently lives
at local `run_outputs/dropout_smoke_v1_supervisor_review.json`, while raw smoke
completion is under `run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json`.
Do not assume the local supervisor file already exists on the cloud volume.
Specify and hash-verify an immutable staged evidence layout in the future
worker/wrapper review. Never alter accepted evidence to make a guard pass.
