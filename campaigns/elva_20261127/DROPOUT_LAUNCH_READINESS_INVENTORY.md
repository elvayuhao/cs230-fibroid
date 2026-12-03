# Ordinary Dropout — bounded launch-readiness inventory (read-only)

Inventory only. Not paid-launch approval, not full-repo suite evidence, not
training completion. No new code. Disk policy: acceptance free **5.214916GiB**,
retain **5GiB** — no pytest/stage/archive/download on this lease.
(Cursor reported an intermediate ~6.82GiB read-only observation. Main's later
canonical-checkout recheck at 2026-12-01T11:37:21Z measured **5.193851GiB** with
both statvfs and shutil; use the fresh measured value, not that intermediate
claim, for any storage decision. No files were deleted.)

Authority: `budget_v2.TOTAL/CAP/BUFFER = 100.0/90.0/10.0` (source SHA
`63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2`).
Ledger narrative (STATE/reviews): **85.666667 settled / 0 reserved /
4.333333 operating + 10 buffer**. Next full-pair reserve estimate **44.966667**
does **not** fit current operating. Proposed **150** cumulative is **not**
approved. Numeric reply alone does not make `budget_v2` accept 150 — a separate
history-preserving amendment/adapter must be reviewed; do not invent/execute it.
Never auto-spend buffer. Never retry completed smoke.

User sequence (STATE/COMPLETION_PLAN): remaining feasible Kuba experiments/audits
first; new external frozen-model inference **after** experiment-stage handoff.
Full Dropout **NOT** launched; Step4 scientifically gated; optional MT untrained.
Existing 26-patient FUAS preview is not the new external phase.

---

## 1. Verified source signatures (RO hash match to accepted local reviews)

| Layer | Path | SHA256 (actual) | Local review / independent XML |
| --- | --- | --- | --- |
| Dispatch | `dropout_dispatch_integration.py` | `4b74fe4fa95592eaa20b59ab66fb9279ee2b5e825fba2d5bd46ab53795a0febb` | `DROPOUT_DISPATCH_LOCAL_REVIEW.md`; XML `dropout_dispatch_independent_20261201T112644_tests.xml` SHA `f893382b…7f7609` (**154**=34+120) |
| Dispatch own tests | `tests/test_dropout_dispatch_integration.py` | `aec9a09b6f72889bd4b4c30c2525e5e5df5410aee5b3098702e41da7f4337721` | same |
| Dispatch Main tests | `tests/test_dropout_dispatch_supervisor.py` | `7754ce06e1470d5ec718b1099d264e6712760c16befda57ad898613008347ca7` | same (RO) |
| Transport | `dropout_provider_transport.py` | `9144d7d0d0dc2eaa4248aa287d423feeeffc06c41a02f289e24710e0d3a87313` | `DROPOUT_TRANSPORT_LOCAL_REVIEW.md`; XML `…1107…` SHA `d4f82585…ba06200f` (**120**) |
| Transport own | `tests/test_dropout_provider_transport.py` | `26d847c84068bad15942cbf486989c08f5168f80fa68c764f34e95ed481d7d42` | same |
| Submission | `dropout_submission.py` | `a06cb54ac3cb6dfbc037d5ba6fb7bca0af6c0fb6d2bf3f2cc4a237d65e748405` | `DROPOUT_SUBMISSION_LOCAL_REVIEW.md`; XML `…1047…` (**86**) |
| Submission own | `tests/test_dropout_submission.py` | `a6c4d880d3e794e320a2872a32070b48984aa78cfea857ef3909ce4945d6e74b` | same |
| Launcher | `launch_dropout.py` | `f583ce4a081f8f4fc9f0718f28b7d4d0bd62b4d348538cf4e5e0cac82bd26bf2` | `DROPOUT_LAUNCH_PREPARATION_LOCAL_REVIEW.md`; XML `…1030…` (**688** focused) |
| Launcher own | `tests/test_launch_dropout.py` | `1b95f0649b0efb9d5c2c5c661162b021c93f33094cfabd7b1be726a69db22f66` | same |
| Wrapper | `modal_dropout.py` | `2270b63e120f4e7f4c157fddcf4d6e0017174739a3d214e8b02635ddbf5ab2b6` | packaging-integration local review; XML `…1005…` (**634**) |
| Packaging helper | `dropout_packaging_contract.py` | `a47c0053fafdae685bdfc648f11000dda34c272fdb2552be94f6922dc989e454` | packaging local/integration reviews |
| Worker | `dropout_production_worker.py` | `5dea73ae0205f2599b30821e3d50f52512facbf187cba5490f2036ddbfe1fc23` | worker local review (**526**) |
| Contract | `dropout_production_contract.py` | `f79fe0cea2a7f75f7b483f2c1a0e0968ac0c1c8356b29e2e3d8d93539200f11b` | contract local review (**485**) |
| Pipeline | `dropout_pipeline.py` | `7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d` | pipeline local review (**414**) |

Maps (actual): `packaging_candidate_rels()` **20**; `c.FILES` **18**. Host trio
(submission/transport/dispatch) **not** in either map — intentional separate
host evidence (exact-six). Smoke resource job completed/reviewed separately
(`DROPOUT_SMOKE_V1_REVIEW.md` / `DROPOUT_SMOKE_RESULTS.md`); **do not rerun smoke**.

Preserved failure identities remain under `run_outputs/` (dispatch 111614Z /
112031 / 111911 / v2 / v3; prior transport/submission/launcher tags). Not waived.

---

## 2. Actual host execution path (code, not summary language)

**Path A — durable host dispatch (accepted LOCAL prep composition):**

1. `require_filesystem_receipt_sink` — refuse `MemoryReceiptSink`/non-FS **before**
   attempt/provider.
2. `require_not_in_frozen_maps` + budget 100/90/10 unchanged.
3. `sub.validate_submission_gates(...)` — accepted gates (review/source/archive/
   host two-file/freshness/budget fit).
4. `verify_host_dispatch_six_file_evidence(...)` — exact six host source+test
   archive + external review + actual JUnit case inspection.
5. `sub.create_attempt_identity` → bind `host_dispatch_evidence` via owned rewrite
   without clearing pristine attempt status / old `host_evidence`.
6. Default `FilesystemReceiptSink` (or injected FS sink with exact owned paths).
7. `tr.run_fixed_provider_transport(...)` — exclusive transport claim; injected
   `SdkModuleLoader` only (no default live loader; module has **0** `import modal`).
8. Disk `persist_app_id` before spawn; `persist_submission_ids` before context exit.
9. Final `readback_dispatch_receipts` **inside** guarded lifecycle; revalidates
   immutable review/job/archive/host fields; reconciles **every** app/call receipt
   event. Failures → `uncertain_pending_reconciliation` + observed IDs; claims kept.

Entrypoint signature (actual):
`run_durable_host_dispatch(*, loader, output_dir, review, review_json,
expected_review_sha256, ledger, …, host_dispatch_{review,archive,junit}_path,
receipt_sink=None, now_unix=None)`.

Fixed transport surface (actual `FIXED_TRANSPORT`): app
`umd-fibroid-elva-ordinary-dropout-v1`, module `campaigns.elva_20261127.modal_dropout`,
entrypoint `launch`, function `experiment`, invocation `spawn`, env `main`,
GPU `A10G`, cpu/mem (4,4)/(16384,16384), retries 0, timeout 79740 + startup 300,
`include_source=False`, volumes `umd-fibroid` / `umd-fibroid-elva-runs`,
packaging_candidate_count 20 / base_source_file_count 18. Control-flow metadata
only under inert loader — **not** proof of a live SDK call.

**Path B — fake-only submission orchestrator (locked):**

`orchestrate_submission` requires `isinstance(provider, FakeProviderAdapter)`
(line ~671). `DeferredRealProviderAdapter.submit` raises locked (no UNLOCK token
in module). Fixed provider metadata ≠ live SDK. Do not treat Path B as live wiring.

**Offline launcher (accepted LOCAL prep):** `prepare_offline` / `prelaunch_validation`
/ `main` — stage/archive/JUnit/source-review/freshness with **supplied** app/ledger
observations. Reviews explicitly: supplied facts ≠ live checks. Current disk floor
forbids new stage/archive now.

---

## 3. Implemented & locally tested vs absent / unauthorized / unverified live

| Item | Status |
| --- | --- |
| Exact20 packaging + wrapper staged import (fake SDK) | Implemented; LOCAL accepted |
| Production contract/worker/pipeline synthetic | Implemented; LOCAL accepted |
| Offline launcher stage/archive/prelaunch validators | Implemented; LOCAL accepted |
| Host submission gates + exclusive attempt/fsync | Implemented; LOCAL accepted; Fake-only orchestrate |
| Fixed transport control flow + inert loader/sink | Implemented; LOCAL accepted |
| Durable FS receipt sink + six-file host+JUnit + readback | Implemented; LOCAL accepted (154 focused) |
| Default live SdkModuleLoader / Modal import in host modules | **Absent by design** (dispatch/transport `import modal` count 0) |
| Unlock of `DeferredRealProviderAdapter` / live `orchestrate_submission` | **Locked / unauthorized** |
| Submitting CLI on dispatch path | **Absent** |
| Explicit numeric 150 + reviewed budget amendment/adapter | **Absent / unauthorized** |
| Full repository test suite as launch evidence | **Not claimed** (focused module chains only) |
| Final immutable production archive + external review binding image20+host6 | **Absent** (synthetic fixtures labeled; not production evidence) |
| Fresh live app/ledger/output identity observations | **Unverified live** (fixture-supplied only in prep) |
| Full bounded reserve 44.966667 under current 100/4.333333 operating | **Blocked by budget math** |
| Durable real app/FunctionCall IDs from live provider | **Unverified live** |
| Paid ordinary Dropout job | **NOT launched** |
| Optional MeanTeacher paid training | **Untrained / deferred** |
| New external dataset inference | **Deferred** (user sequence) |

---

## 4. Findings (integration/packaging inconsistencies — do not patch here)

1. **Two host APIs coexist:** Fake-locked `orchestrate_submission` vs dispatch→transport
   composition. Live paid path is neither unlocked nor defaulted; any future live
   wiring needs a **separately reviewed** lease, not a silent Path B unlock.
2. **Host six-file evidence ≠ frozen image20/base18.** Reviews require keeping maps
   distinct; production final archive must bind both layers without collapsing them.
3. **Transport `FIXED_TRANSPORT` encodes production resource/identity assumptions**
   while tests inject inert doubles. Do not treat fixed dict + synthetic IDs as
   live reservation/settlement evidence.
4. **Launcher `prelaunch_validation` accepts supplied smoke-app/ledger observations.**
   Live freshness remains a separate gate (reviews). No fake live observations here.
5. **Storage vs prep:** acceptance free disk 5.214916GiB with 5GiB floor — further
   pytest/stage/archive/download prohibited until a measured safe storage plan.
6. **Budget adapter gap:** 100-only `budget_v2` cannot “magically” accept 150 after
   a verbal/numeric reply; history-preserving amendment is a separate review item.

---

## 5. Concrete next bounded action for Main

**Safe now (read-only):** treat this inventory + released progress as the handoff;
hash-spot-check accepted sources/reviews; decide storage plan; await user numeric
reply on 150 if paid Dropout remains next experimental priority per Kuba sequence.

**Do not do now:** pytest; stage/archive/download; live SDK/network/ledger/MRI;
Git; unlock Fake-only orchestrator; invent budget adapter; claim training complete;
start external inference; rerun smoke.

**When storage ≥ safe headroom above 5GiB and authority exists, Main-owned next
implementation/review lease should be explicitly scoped**, for example (pick one,
not all): (a) history-preserving budget amendment design review against settled
ledger — still no paid job; or (b) live-wiring design review that specifies how a
non-default live loader binds to accepted gates/attempt/transport/FS sink without
weakening Fake-only Path B; or (c) final production archive/external-review schema
that binds image20 + host6 + JUnit + source review as non-synthetic evidence.
Any paid spawn still requires: numeric authority fit, full reviewed suite/source
freeze, final archives, fresh live observations, full reserve, durable real IDs.

**Handoff:** Dropout pending; Step4 gated; MT untrained; 150 unapproved; no formal
training completion claim. This text lease only.

## Main handoff review

Main read both complete documents, checked the actual entrypoint definitions,
the locked fake-only path, injected-loader interface, fixed budget source and
accepted reviews. The two documents initially total13,093bytes, below64KiB;
all33accepted image/host/test hashes and17completed-smoke source hashes were
unchanged. Fibroid source remained4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540.
Cursor's UI showed Completed and the text lease RELEASED, not an approval prompt.
This accepts an inventory only, not production readiness. No further tests,
staging, downloads, paid work, MRI access or ledger writes were performed.

Current handoff requires explicit numeric budget direction and a safe storage
plan before additional launch integration/testing. Main did not delete temporary
fixtures, failed evidence, user data or MRI. Existing output galleries are retained.
