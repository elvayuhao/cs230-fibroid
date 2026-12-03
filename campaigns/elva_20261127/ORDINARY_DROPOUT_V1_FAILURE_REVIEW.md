# Ordinary Dropout v1 — failed before training, stopped and settled

The actual production function was submitted once on2December2026. It is NOT a
completed Dropout/control experiment, despite the successful local full suite
and successful host dispatch. Never retry this identity or modify its archived
execution sources.

## Actual evidence

- App `ap-hPmvhbEuZNWEYxjhPXZQ4L`, FunctionCall
  `fc-01M8W9EY57AEK58G3WKNEVCFNN`, execution `ordinary_dropout_v1`,
  job `20261201_ordinary_dropout_v1`.
- App created13:09:35PST, stopped13:10:31PST/tasks0. Local launcher82082 exited0
  because dispatch succeeded; it did not wait for training completion.
- `run_outputs/ordinary_dropout_v1_launch.json` SHA
  7bd9f2a421694bd392ad73c806b6d0667e9d30af537d62e8202ddcc936d9678c.
- Independent raw packet/ledger/log readback
  `run_outputs/ordinary_dropout_v1_cloud_failure_readback_20261202.json` SHA
  b744680b052a037eb2270f606634ebba24b171f5ff564bff406a52173a478326.
- Worker FAILED.json SHA
  15743023dd357df7187b86cfd52bebbda97098e52c3e8ca54a96e89343c5f75c:
  `ValueError: Archived compute mismatch`. Wrapper failure SHA
  c946d42e881b579d9342e81b4f12e39d8352fd8a0c35ab5a24410470477481cd.

The traceback is `dropout_pipeline.py:448` →
`dropout_production_data.py:77` → `dropout_parent_binding.py:110`.
The unchanged parent guard compares actual measured compute with the archived
parent dictionary before W0 decode or dataset decoding/training. No epoch,
checkpoint, optimizer update, validation result or W&B efficacy publication was
produced by this failed attempt. Cloud failure/source evidence is retained.

## What is known, and what is not

The preceding environment equality check passed; compute equality failed.
The archived parent and successful resource smoke both record these five keys:

| Field | Required archived value |
| --- | --- |
| cudnn_deterministic | true |
| cudnn_benchmark | false |
| cudnn_allow_tf32 | true |
| matmul_allow_tf32 | false |
| gpu | NVIDIA A10 |

Main re-inspected the failed source: worker setup and pipeline.measure_runtime
both set the four backend flags before measurement; numerical_environment only
reads versions/CPU dispatch/thread count/CUDA build and does not set those flags.
The successful smoke uses the same compute measurement function. This source
inspection does NOT establish which value differed in the failed cloud process.
The failure packet/logs did not serialize its actual compute dictionary.
Installed SDK call-graph metadata exposes input/task/status identities, not that
missing dictionary; no new provider call was made merely to retrieve an
unavailable field. GPU-name variation is only one unproved possibility, not a
diagnosis or permission to normalize/ignore it.

Future repair must capture expected and actual runtime dictionaries plus field
differences before enforcing the same strict guard, and retain both on failure.
New observations cannot retrospectively establish missing values from this
failed process. A new diagnostic or repair needs a new identity, scoped source
review/tests/archive, explicit bounded resources and fresh app/ledger/output
checks. No blind retry or weakened mismatch rule is approved.

## Budget disposition

Same remote ledger rawSHA
050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485
records130.633333conservativelysettled/0reserved under150total/140operating/
10buffer, leaving9.366667operating+10buffer. It retains the full44.966667
reservation as this failed attempt's conservative allocation under the existing
wrapper policy. **This is not the provider's actual invoice.** No charge/history
reset, automatic reclaim or buffer expenditure was performed.

A newly reviewed full paired run still requires44.966667 maximum reservation.
The user has been asked whether to approve cumulative200(additional50,retain10
buffer); no answer at this review. Existing150authority remains. Free isolated
local work continues; no200amendment or new paid call is approved by this note.

## Local checks and presentation

Full prelaunch suite2144passed/0failed/errors/skips, stable188file hashes, report
SHA87c1df62a1db384abaf583ab846fc03cedef3eaddb254a7a2200eb9dd81d0f41.
That test evidence does not erase this cloud-only mismatch. Earlier failure
reports and test-only isolation repairs remain preserved. All188bound files
were rehashed after the separate dashboard change and remained unchanged.

New isolated `dropout_failure_dashboard.py` binds the exact launch/rawfailure/
settledledger receipts, rejects altered/missing/aliased evidence, never claims
efficacy, and refuses to regress a later cap/spend/open-reservation snapshot.
The main local Dashboard shows the failed attempt and current saved balance,
keeps historical smoke/resource evidence separate, and preserves other method
panes. MRI was not uploaded. Browser visual verification remains unavailable
because of the prior security block; no alternative surface/server was used.
Four focused modules passed48tests/0failures/errors/skips, report
`dropout_failure_dashboard_v3_20261202T212600_tests.xml` SHA
3d79ad290427f03cbf4a3bc02800e6ad03d20880baef48dd9ef3cf3c4e4581cd.
V1's26passing tests are retained; v2 referenced a nonexistent test module and
ran0tests (retained), corrected v3 used the actual existing module. Dashboard
data readback shows2144prelaunch tests, the stopped failed identity,150total,
130.633333settled/0reserved/9.366667operating+10buffer. Tests and data inspection
are not browser visual verification or a scientific completion claim.

Cursor was stopped after the unresponsive READ-ONLY request and its recovered
obsolete draft was cleared. NEW task `CURSOR_DROPOUT_RUNTIME_DIAGNOSTIC_TASK.md`
leases only three NEW runtime-evidence helper/test/progress files. Main owns
status/dashboard edits and must not edit Cursor's new lease concurrently.
No old production-source repair lease remains active; no claim of completed
Cursor independent review.
The NEW request appeared as Planning next moves, then Taking longer than
expected; no new source/progress file existed at the last check. Treat delivery
as pending, not implementation or acceptance.

## Subsequent local diagnostic handoff

The request above remained stalled and produced no files. Main explicitly
stopped it, revoked its lease and cleared the recovered draft before taking
over. Read `DROPOUT_RUNTIME_EVIDENCE_LOCAL_REVIEW.md`: new helper/test are now
implemented and locally verified with61passing cases. No independent Cursor
review, cloud diagnosis, retry or failed-source modification is claimed.
The original v1 differing field remains unknown. The new record-before-guard
helper is preparation for a separately reviewed new diagnostic identity only;
the failed v1 evidence and the budget disposition above are unchanged.
