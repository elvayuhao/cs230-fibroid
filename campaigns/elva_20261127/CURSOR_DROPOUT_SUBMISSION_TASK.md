# Next exclusive lease — submission orchestration, OFFLINE implementation only

Start only after Main delivers acceptance of launch preparation. First update
CURSOR_DROPOUT_LAUNCH_PREPARATION_PROGRESS.md to accepted LOCAL ONLY/released.
Read STATE, DROPOUT_LAUNCH_PREPARATION_LOCAL_REVIEW.md, current task, accepted
launcher/packaging/wrapper/contract and existing own launch_smoke/launch_native
patterns. Do not repeat completed experiments or create any cloud app now.

Exclusive THREE NEW writable files:

1. campaigns/elva_20261127/dropout_submission.py
2. tests/test_dropout_submission.py
3. campaigns/elva_20261127/CURSOR_DROPOUT_SUBMISSION_PROGRESS.md

All prior source/tests are read-only, including launch_dropout.py and tests,
wrapper/helper/contract/worker/pipeline/auditors/budget_v2/smoke/fibroid. No Main
test edits. Apply_patch only; .conda-env/bin/python. Unique own-campaign JUnit and
fresh --basetemp required; no /tmp/default temp or -o basetemp. No subagents or
Explorer delegation. Last7.281GiBfree; keep5GiB. Use compact synthetic fixtures,
do not rerun688integration repeatedly. No real MRI/cache/checkpoint reads, no
actual SDK import/build/hydrate/spawn/upload/network, no actual ledger mutation,
Git operations, settings changes or public MRI hosting during this lease.

## Actual implementation, not a placeholder

Implement the host-side submission orchestration for the reviewed fixed ordinary
Dropout job, exercised only with strict fake adapters in tests. It must be a real
durable lifecycle that can later be independently integrated, not a function
returning 'ready' or a TODO. This lease DOES NOT authorize calling it on real
provider state. Do not add a CLI that submits by default. No production submission
at all until separate Main review/full suite/source archive/budget gates.

- Compose accepted offline prelaunch validation with a fixed provider boundary.
  Before any potentially paid/image-building call require real-byte-bound final
  review, source/test/archive/evidence, exact identity, supplied fresh idle/ledger/
  absent-output observations and explicit live-observation provenance (test mocks
  must be labeled synthetic). Avoid trusting caller booleans as actual authority.
  Use known originalW0, same fixedresources20file image, no source changes/smokeW0.
- Budget100/90/10 and actual85.666667settled/0reserved MUST reject44.966667reserve
  before provider import/build/spawn and before marking an attempt. Do not invent
 150approval, spendbuffer, add authority override, edit budget_v2 or amend a ledger.
  A future approved amendment requires separate new adapter/integration review.
- This NEW HOST module is not a scientific worker dependency. Preserve exact20
  staged image and base18 review map. Bind host module bytes externally to a new
  submission review/host archive and tests, without circular selfhash. Do not
  silently append this module to the frozen image allowlist or oldsource review.
  Source presence alone is not source review or permission to submit.
- Use fixed own checkout/branch/output/W&B/private identity. No arbitrary job,
  GPU, volume, namespace or output caller override. Any real SDK import must be
  deferred behind every gate; tests install inert fakes without real SDK import.
  Current lease execution is fake-only, regardless of potential future code path.
- Preserve a durable local attempt identity BEFORE the provider submission step,
  no overwrite/symlink/duplicate attempt or existing app/call/output identity.
  Create immutable receipt snapshots as events, not a fabricated completed run.
  Record actual returned app/FunctionCall IDs immediately. Once submission may
  have happened but response/receipt fails, mark unknown/pending reconciliation;
  NEVER retry/spawn again or declare no-job merely from local launcher exit.
- Wrapper owns cloud reservation-before-worker and conservative settlement.
  Host must not double reserve/settle/write authoritative ledger. No training or
  audit success claim from .spawn/app context/final-log return. Failures preserve
  original exception and secondary persistence errors without destroying IDs or
  diagnostics. No automatic cancellation or blind retries.
- Required fake lifecycle tests: insufficient real-budget-shaped fixture ->
  ZERO provider activity; missing/stale/drifted reviews/sources/evidence; existing
  attempt/file/dangling symlink; exact invocation/resources/image identity;
  returned IDs bound to durable record; exception before dispatch vs uncertain
  dispatch; persistence failure after ID response; second invocation refused;
  no accidental SDK import/network/ledger changes; successful fake submission
  explicitly synthetic/pending audit, never completion or production evidence.

Inspect local reference code/installed SDK files read-only if needed, never call
live SDK during tests. Keep actual observed schema/API details grounded in those
references, not guessed. A tested provider boundary alone is not launch readiness;
record any remaining integration gap honestly. Main will inspect source and
independently test handoff before new authority or a real call. Continue safe local
implementation, not wait at a prompt. No new external inference before experiment
handoff; Step4 remains gated. Progress must distinguish implemented/tested/reviewed/
submitted/trained/audited, never mark all Kuba steps complete.
