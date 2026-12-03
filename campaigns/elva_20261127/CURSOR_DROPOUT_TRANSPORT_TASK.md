# Next exclusive lease — fixed provider transport, offline implementation only

Start after Main communicates acceptance in DROPOUT_SUBMISSION_LOCAL_REVIEW.md.
First mark CURSOR_DROPOUT_SUBMISSION_PROGRESS.md accepted LOCAL ONLY/released;
old submission source/tests become read-only. Do not change prior accepted files.

Exclusive THREE NEW writable files:

1. campaigns/elva_20261127/dropout_provider_transport.py
2. tests/test_dropout_provider_transport.py
3. campaigns/elva_20261127/CURSOR_DROPOUT_TRANSPORT_PROGRESS.md

Also unique compact own-campaign fixtures/JUnit/fresh --basetemp. Apply_patch,
.conda-env/bin/python, no default/tmp fixtures or -o basetemp. Keep5GiBfree (last
7.688GiB). No subagents/Explorer, Git/settings, real SDK import/build/hydrate/spawn/
upload/network, ledger mutation, MRI/cache/checkpoint reads. All test executions
use inert SDK doubles. No real job, no default submitting CLI.

## Narrow missing piece

The accepted host lifecycle is intentionally fake-only. Implement the missing
fixed provider transport and receipt ordering against the actual installed SDK
surface, tested with doubles; do not relabel a FakeProviderAdapter as real or
subclass it to evade the fake-only check. Do NOT modify accepted orchestrator to
unlock it. This is a separately reviewed component for later production wiring,
not a complete launch path. Keep old image20/base18 and all scientific sources
unchanged; new host transport stays outside that image and needs its own external
source/test binding at final integration.

Read accepted host/launch/wrapper and local SDK sources, not the network. Grounded
installed API references (Main read them, did not import/call SDK):

- `.conda-env/lib/python3.11/site-packages/modal/app.py`: app_id property around295;
  run context around435, kwargs detach, interactive, environment_name.
- `_functions.py` spawn around2223 returns FunctionCall, object_id in `_object.py`
  around304; no get/wait is required to submit.
- Frozen modal_dropout.py app name and experiment signature, launch at873.

Implement actual transport control flow with an explicitly injected SDK/module
loader and receipt sink for inert tests. No default live loader, caller boolean
approval, unlock token, or automatically reachable live import in this lease.
Missing loader/evidence/receipt callback must fail before any factory activity.
Every invocation must run the accepted actual-byte/evidence/budget checks first
and verify an existing durable matching owned attempt (fsynced before any loader,
app context/build or spawn). A fitting SYNTHETIC ledger is test-only; actual
100/90/10 ledger85.666667settled must reject44.966667 before any loader call.
Do not invent150authority or an adapter/amendment to bypass budget_v2.

Fixed reviewed wrapper/module/function, exact review bytes+SHA, own20source map,
App name, environment main, detach=True, interactive=False. No arbitrary app/job/
function/namespace/resource/output override. Loader interface must identify
module origin and expected source digest; reject stale/non-staged/shadowed origins
before opening context. Verify the fixed resource/declaration contract with inert
SDK doubles that import the REAL frozen staged wrapper, not a fake function whose
metadata merely echoes expected constants. Reuse existing fake-SDK staged wrapper
test helpers if suitable, without editing them or reading realMRI.

Inside context: capture and durably report app_id as soon as assigned, BEFORE
spawn. If app-ID persistence fails, refuse spawn but retain partial identity and
explicit uncertain app lifecycle; never auto-cancel/retry. Call experiment.spawn
ONCE with exact review_json and SHA. Capture FunctionCall.object_id and durably
report BOTH IDs BEFORE leaving context. If response/object-ID/persistence/context
exit fails after potential dispatch, attach bounded observed IDs and original/
secondary diagnostics; never retry, infer completion or lose IDs. Handle exit
error without masking a primary spawn error. No .get(), extra spawn, cloud ledger
write, cancellation, auto-resume or success from an 'App completed' log.

Return only submitted/pending-supervisor semantics; every fake result explicitly
synthetic, never paid/trained/audited. A transport test result is not independent
production acceptance. Full production wiring remains locked until separate review
and numeric authority, even if this module passes all local tests.

Tests: current budget zero loader/provider; absent/foreign/mismatched/undurable
attempt; source/review/provenance drift; incorrect context args; actual staged
wrapper declaration capture; app receipt before spawn; exactly one spawn/exact
arguments; IDs persisted before exit; failures at enter, app receipt, spawn, call
ID, call receipt and exit; primary+secondary errors; repeat invocation refused;
no real SDK/network/ledger side effects. Compact fixtures only; do not repeat688.

Main must independently inspect/test before releasing this lease. Distinguish
implemented/tested/reviewed/submitted/trained/audited. No new external inference
before experiment-stage handoff; Step4 stays scientifically gated.
