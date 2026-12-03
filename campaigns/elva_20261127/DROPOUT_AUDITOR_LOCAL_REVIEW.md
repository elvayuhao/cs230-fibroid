# Dropout artifact auditor — local preparation accepted

## Latest additive production-interface correction (07:27UTC)

After the initial265-pass handoff, Main checked the production builder (not only
tiny fixtures) and found a naming incompatibility: frozen runner uses
`final_epoch_12` for production and `final` for synthetic, while the auditor
required `final` universally. New supervisor regression first failed, preserved
in `dropout_production_endpoint_20261201T0728_tests.xml`. Main, after the auditor
lease was released and while Cursor exclusively worked on logger files, repaired
ONLY the new auditor's mode-specific identity check. No runner/fibroid/completed
launch-bound source changed. Unexpected endpoint names still fail closed.

Latest independent12-module suite: **278passed,0failures/errors/skips** in17.443s,
`run_outputs/dropout_audit_independent_v2_20261201T0730_tests.xml` SHA
`3d1e838f6fa17de3f7debb2f9ad5c56dbaff49d36a87bdfcabcde16d63acb8c4`.
Actual XML timestamp23:26:40PST; filename is a unique report tag. Includes new
production-data12tests and42Main supervisor cases. Current accepted hashes:

- audit_dropout.py: `c1f6e570eb51e0164abc7d672b78057b8686326359973ce5c75a49e0c7bfead4`
- tests/test_dropout_auditor_supervisor.py: `6f3384a21e4b4f475fe339cf811b2aa7131ca1aed770adeaa581f6a06243ccee`

Other below hashes unchanged. Old265-pass report and old hashes remain as
historical evidence, superseded by this revision. Logger is still NOT accepted;
no cloud job, real data smoke, source archive approval or resource bound yet.

## Prior local acceptance snapshot

Main separate source inspection and test execution, 1 December 2026 at07:18UTC.
This is the same assistant's independent code path/testing, not human external
review. No actual Dropout cloud study exists yet and no launch is approved.

## Evidence

Eleven-module independent suite: **265passed,0failures/errors/skips** in21.130s.
JUnit `run_outputs/dropout_audit_independent_20261201T0721_tests.xml` (the unique
filename tag is not its execution time; XML records23:18:11PST):
`5373474d7000543f202c816ef887b261b998f61bc82357e738ce3fc75e398da3`.
Auditor and its leased/supervisor tests had identical hashes before and after.

| Source | SHA256 |
|---|---|
| audit_dropout.py | 38c244960dfb0e5fcfcc163f4f776c543aead061638a9356496e680ab932e5f9 |
| tests/test_audit_dropout.py | bbf95f4eb7bbfeb2d2fe7539d9211f62049f68646671e2eb2aff6eb6b8ae2fb6 |
| tests/test_dropout_auditor_supervisor.py | ebb1411d15902613966d3846828117418233eeec56194d5f142325df9353ded3 |
| dropout_resource_plan.py | 92ae1971c56942bc230ace77d933f459feaa7027d90e4b038323cdcbc6fc2554 |
| tests/test_dropout_resource_plan.py | de4ea10ced516375a5440cd08867f068727e7637e9dff0b21baf39c4a193ce92 |

Frozen runner/components remain those in DROPOUT_RUNNER_LOCAL_REVIEW.md.
The suite includes actual tiny optimizer loops, independent saved-checkpoint
inspection, complete best/final reinference and image decoding, plus41Main-owned
corruption/streaming/trust-boundary tests with an independently constructed
two-arm fixture. Synthetic CPU tests are NOT real-data or CUDA resource proof.

## Inspected behavior and fixes

- No training-runner/Dropout-primitive import in the auditor; independent mask
  and checkpoint components. No optimizer, socket, file write or acceptance
  marker. Caller RNG, original state and supplied membership are preserved.
- Every saved batch compared to archived parent and newly replayed actual
  tensors. Masks rederived independently; input batches are streamed, not kept
  as a whole epoch tensor list.
- Explicit split/exposure/config/W0/update/count/phase/preflight/completion
  identities; first strict maximum with epoch0 eligible, final primary.
- All epoch reports reconciled with their patient records and logged numeric
  history; running best epoch AND Dice checked.
- Every best/final probability exactly re-inferred, patient/component/small/FP/
  foreground/slice metrics independently recomputed; loss recomputed from saved
  probabilities. Complete image manifests, file inventory and hashes inspected.
- Requested device used for W0 model as well as retained checkpoints; CUDA RNG
  tensor lists compared elementwise, with GPU-free regression. Actual CUDA
  execution still belongs to the future bounded smoke.
- Production loader is the known immutable parent/cache loader, not an injected
  echo callback. Nonempty safe-path SHA256 manifest required; the mocked loader
  fixture was repaired instead of permitting an empty production manifest.

All earlier failure reports retained, including0650finite-moment expectation,
0657prefix fixture errors, corrected0702guards,0709seven curve/loss/memory
failures, and Cursor's0714fixture-mode failure. No failed scientific run erased.
The separate resource arithmetic fixture first failed exact decimal float
equality; only those arithmetic test comparisons now use pytest.approx. No
model/checkpoint/probability/hash comparison was relaxed.

## Boundaries and next work

Finite same-shaped optimizer moment changes are not arbitrary-tamper proof.
Semantic schema/steps/finite/nonnegative checks are accepted; trusted immutable
worker-produced artifact hashes are a separate future requirement. No optimizer
replay is silently claimed.

Production still needs exact canonical mount/source allowlists and externally
trusted immutable review/archive/config identity, bounded worker/logger,
real-data resource smoke and independent smoke acceptance. The new pure planner
accounts for masks, input replay, repeated validation, exports and full final
audit; it has NO observed cloud timing yet, no writes and no launch authority.
Its preflight allowance is deliberately conservative (three full passes perarm,
versus two currently required by the runner) pending final worker composition.
Only6operating dollars remain, with10buffer untouched under100cumulative cap.

The three-file auditor lease is accepted/released once Cursor writes its progress
handoff. All auditor/runner/components become read-only. Next exclusive task is
CURSOR_DROPOUT_LOGGER_TASK.md; separate source review/tests required afterward.
