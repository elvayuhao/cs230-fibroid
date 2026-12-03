# Stage 2 independent review log

## 2026-11-16 21:46 PT — implementation in progress, launch NOT approved

Cursor owns source changes in the `cs230-fibroid-elva` window / chat `Elva MRI research Stage 1`. The supervising agent is reviewing read-only and sending corrections through that chat; do not edit the same source files concurrently.

The initial implementation needs these fixes before independent tests and paid launch:

1. Map experiment arm `control` to suppressor mode `none`; keep CLI/identity arm names `control`, `random5`, `rsc5`.
2. Do not copy BatchNorm running buffers between forward and backward. This can invalidate autograd version counters. Set BN modules to evaluation mode, and assert buffers have not changed without silently repairing them. Reject mismatched resumed BN buffers.
3. Restore every module's original training flag exactly after scoring, including failures. Validate finite logits/scores/gradients before ranking. Preserve pre-existing parameter gradients. Check complete mask-stream configuration on resume.
4. Record actual per-epoch digests of ordered augmented images/targets and sample gates, not merely equal seeds. Prevent optional W&B initialization/logging from affecting the training RNG stream.
5. Persist best and final patient-level metrics, predicted and true foreground burden, same-patient overlays, finite-state and frozen-BN audits. A final Dice alone is insufficient.
6. Persist checkpoints before optional remote logging. Test uninterrupted versus resumed training, all three full optimization paths, no test-case loading, and W0-eligible best selection. Preserve legacy behavior/tests.

These corrections were submitted and explicitly delivered with Cursor's **Send Now**. They are review findings, not a claim that tests passed or the fixes are complete.

Read-only preflight at approximately 21:43 PT: only the completed Stage-1 app was listed, stopped; no Stage-2 output directory; ledger charge $8.3333333333, open reservations $0, operating capacity $31.6666666667. Workspace billing showed metered $11.91619516 and billed $0 after credits; this is not a Stage-2 cost. Recheck immediately before any launch.

Own W&B's six latest runs still show the completed BN diagnostic/comparison and earlier pilot. No Stage-2 run has been launched.

## 21:50 PT — partial corrections verified; full review still pending

The revised suppressor now maps control to none, restores mixed training flags, checks scorer finiteness, and validates mask-stream settings. Frozen-BN enforcement no longer copies buffers. An independent CPU check passed signed class-balanced gradients (mixed, all-positive and all-negative targets) plus optimizer steps for all three arms with unchanged BN buffers and trainable affine parameters.

A second review was queued in Cursor before launch: remote epoch logging must follow local checkpoint persistence; final-model diagnostics must not overwrite `val_best/*`; reuse one checked prediction pass per checkpoint and upload separate best/final overlays; save W&B identity in JSON; handle resuming after the last training epoch but before report completion; reject incomplete resume provenance; verify parameter/gradient finiteness and real-pilot patient counts. Cursor's Stage-2 unit-test command was individually approved. These are local implementation steps, not a paid launch.

## 21:54 PT — second review actively being implemented

Cursor reported 47 tests passed for its first revision. That is **not independent final approval**, and the trainer still required the second-review corrections. The queued review was delivered automatically when the first revision finished; Cursor confirmed it is rewriting diagnostics, logging and resume paths and extending tests. A redundant rerun was skipped so it could proceed with those fixes. No GPU launch is authorized yet.

Next independent reviewer should inspect the new revision, run the complete suite, and verify a real `train_arm` integration test (tiny synthetic cache/model is sufficient), not just helper tests: identical augmented streams across arms, no test cases loaded, epoch-zero W0 retained when later metrics worsen, interruption/resume parity including interruption after the final epoch but before report completion, and W&B failure/RNG isolation. Existing source-string inspection and checkpoint-helper tests alone do not establish these end-to-end guarantees. The separate three-arm optimizer/gradient smoke above did pass. Recheck billing/ledger/apps/output root immediately before the one permitted launch.

Legacy source SHA256 snapshot before Stage-2 edits (full dirty work preserved):

```
d011ce89a37a93472deaab89ae257cad79a7251a80100b740e13b0165f9c5e71  fibroid/train.py
6480d29daa6cd27c7f784aa8e6de45ca2b74e7da6a953614e86db5b1a710c31f  fibroid/model.py
01006c8597f3ee32fce0509552bb7832f921d54d0d5f59b2c7c15e8bfeb3c8b3  fibroid/suppress.py
ed791c5d57dd8a479edb9e2cecca81125589e8b63bda0362c600631f919a2f95  fibroid/data.py
4db005a0abfa028aa1e70b67a188c92390be14947d8cb85428f44837e64cef6a  fibroid/losses.py
c63b846076feadb86036ee1570c925ad6a355f80b1513b83887527a47323cdc1  fibroid/modal_campaign.py
52d641bcde3590c8efba840f46a524698a82bc81d5aed2d5efcc8a431d0fbe4c  fibroid/modal_bn_recalibrate.py
```

## 22:08 PT — independent local review passed; one scoped launch may proceed after fresh preflight

Independently reran `.conda-env/bin/python -m pytest tests/ -q --tb=short`: **57 passed in 5.67s**, including ten real `train_arm` synthetic integration tests. Read the revised trainer, suppressor, BN helper, launcher and integration tests. The harness verifies actual augmented-input stream equality for all three arms, shared random/RSC sample gates, rejection of test IDs, W0 retained as best when later validation deteriorates, interrupted/resumed model and optimizer parity, report recovery after final-epoch interruption, noisy/throwing W&B initialization and logging isolation, and missing/inconsistent resume provenance rejection. Separate signed-gradient/ranking and all-arm optimization checks passed earlier. All seven legacy source SHA256 values above remain unchanged; `git diff --check` is clean.

The logging fixes now use try/except/finally RNG restoration for W&B initialization and persist local checkpoints before epoch logging. Resume rejects missing input/gate stream provenance and inconsistent best checkpoint epoch/Dice. Best/final diagnostics are separated and cached prediction passes are reused. These tests establish local implementation checks, not scientific efficacy or GPU completion.

Fresh read-only cloud preflight at approximately 22:05 PT still found only the stopped Stage-1 app, no Stage-2 output root, no open reservation, and the same $8.333333 conservative ledger charge / $31.666667 operating capacity. Workspace metered billing remains $11.91619516 ($0 billed after credits); that is workspace billing, not a new campaign charge. Own W&B has no Stage-2 runs yet. Recheck these gates immediately before launch. Authorization remains exactly one sequential control/random5/rsc5 job with the existing $3.166667 maximum reservation, not a new budget. Record launch identity in ignored artifacts so it does not perturb the source digest.
