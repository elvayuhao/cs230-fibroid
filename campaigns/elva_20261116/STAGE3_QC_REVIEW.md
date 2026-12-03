# Stage 3A supervisor review

## Authorization and ownership

User said "continue" after the verified Stage-2 comparison and proposed training-only counterfactual-versus-sham diagnostic. Activated the bounded local plan in `STAGE3_QC_PLAN.md`; no additional paid GPU computation. Cursor chat `Elva MRI research Stage 1` in the `cs230-fibroid-elva` window owns new implementation/tests. Supervisor owns plan/review/results documents and independent verification. Do not edit implementation concurrently.

Stage 2 remains completed; its monitoring automation is paused. No restart, extra training, test evaluation, push, or changes to Kuba assets/shared input volume.

## Read-only preflight and cache preparation

Current branch `elva/cs230-uterine-fibroid`, existing dirty work preserved. Modal list showed only the stopped Stage-2 app, zero tasks. Retrieved folds.json and only the first 24 sorted fold-0 TRAIN archives from the existing shared cache into ignored `run_outputs/stage3_qc_v1/cache/`; did not open patient arrays or overwrite existing files. Shared input volume was read-only. Intended new audit destination: `run_outputs/stage3_qc_v1/audit/`.

Metadata independently reproduced 204 train / 36 validation / 60 test IDs with disjoint sets and split hash `2c2fbd385c44bd6b`. Folds SHA256 `c5d025bf53c2dec8f0af4ac7a29b568616f795310a4606f7d7b2e08b33961a4b`. The fixed candidate list is the first 24 sorted training IDs, not chosen using predictions. Minimum cohort 8, target 12; no relaxed inclusion or extra scanning without a documented revised plan.

Existing immutable source snapshots before Stage 3A implementation:

```
d011ce89a37a93472deaab89ae257cad79a7251a80100b740e13b0165f9c5e71  fibroid/train.py
6480d29daa6cd27c7f784aa8e6de45ca2b74e7da6a953614e86db5b1a710c31f  fibroid/model.py
01006c8597f3ee32fce0509552bb7832f921d54d0d5f59b2c7c15e8bfeb3c8b3  fibroid/suppress.py
ed791c5d57dd8a479edb9e2cecca81125589e8b63bda0362c600631f919a2f95  fibroid/data.py
4db005a0abfa028aa1e70b67a188c92390be14947d8cb85428f44837e64cef6a  fibroid/losses.py
c63b846076feadb86036ee1570c925ad6a355f80b1513b83887527a47323cdc1  fibroid/modal_campaign.py
52d641bcde3590c8efba840f46a524698a82bc81d5aed2d5efcc8a431d0fbe4c  fibroid/modal_bn_recalibrate.py
0926b12fb97fa0ebf392aa4a677634c6dba24f7d8a81f91360abbec25e23f6f2  fibroid/train_rsc5.py
95dde3bcf0a5d57235ca1d2756aacc06a336bc916e9892f16771848626e6f90f  fibroid/rsc_suppress.py
```

Implementation and synthetic tests pending. **Real-patient audit and W&B publishing not yet reviewed or executed.**

## First implementation review (before execution)

Read `qc_edits.py` and `qc_selection.py` while Cursor owns edits. Sent corrections through the existing Cursor chat:

- Boundary discontinuity must be the mean absolute difference of adjacent pixel pairs crossing the mask boundary, not the absolute difference of inside/outside means (which can cancel opposing edge artifacts). Require a counterexample test.
- Select the first *eligible* component in the fixed sorted order; do not exclude a patient merely because the smallest candidate fails QC when later candidates satisfy the same predeclared rules.
- Enforce minimum 8 eligible patients, not 1.
- Verify sham rings before accepting each sham, as well as wall support and myoma clearance.
- Avoid allocating full image masks and recomputing dilation for every one of 261,120 possible offsets. Precompute constraints and use translated support coordinates/valid anchors, retaining deterministic exact-shape behavior.
- Use the downloaded training-only cache and the new `audit/` child; no duplicate downloads or overwrites.

No source files edited concurrently. A synthetic-zero-input W0 benchmark verified the SHA and finite outputs, approximately 0.13 seconds per 256x256 CPU forward with four threads. This was not a real-patient audit or a scientific result.

## Feature/runner review before tests

Found and delivered additional correctness requirements:

- The edit region may be one connected component, but the original segmentation target for RSC ranking/soft Dice must include **all** myoma pixels in that slice. The initial runner incorrectly used the edit component as the whole target. Require a multi-lesion test.
- Capture module modes before eval, restore exact mixed modes on success/error, and remove the redundant training-mode forward from the Stage-2 parity helper. Preserve existing gradients and caller RNG state.
- Validate sensitivity/contrast shapes and finite values; strict JSON serialization must reject NaN/Inf.
- Save channel denominator vectors, patient archive hashes, exact edit parameters and source identity captured before processing.
- Name overlap/k as an overlap fraction; true fold enrichment uses expected random overlap k*k/C. Do not conflate them.

Independent synthetic edit checks already passed exact input/exterior preservation, finite bounded output and agreement of corrected boundary jump with a separate adjacent-pair implementation. Full review/real-data execution remain pending.

## Independent execution gate — passed

Cursor completed all requested corrections and stopped for review. Supervisor reran the full suite: **74 passed in 6.57s** (only matplotlib/pyparsing deprecation warnings). `git diff --check` passed. All nine legacy source SHA256 values above match their pre-Stage3 snapshots, including model, trainers and Stage2 suppressor. Independent synthetic feature checks also passed recomposed-forward/Stage2-ranking parity and preservation of model parameters, BN, existing gradients, module modes and RNG, including exception handling.

Reviewed final runner and selection/edit paths: full-slice myoma target is distinct from the edit ROI; fixed TRAIN-only ID gate precedes archive reads; exact W0 and folds SHA checks; strict finite JSON; original/edited arrays and launch provenance are saved. Corrected test-fixture errors did not require weakening the implementation checks.

Authorize **one local CPU audit** through Cursor with exactly `.conda-env/bin/python -m fibroid.qc_audit`, unchanged defaults, new `run_outputs/stage3_qc_v1/audit/` destination. No paid job, training, new downloads, W&B publish, or additional experiment. Stop after execution for supervisor output/visual review. Existing overview images use per-panel scaling; final visual review must use shared image/difference scales and zoomed ROIs.

## Execution and output review — complete

Cursor executed the local audit once, status complete, 12 eligible out of 15 considered; selection exclusions retained. Supervisor's separate `analyze_stage3_qc.py` recomputed 108 full model forwards and verified source/hash/mask/target/edit/finite/state invariants. All checks passed. All 12 shared-scale zoom panels were visually inspected. Existing trainers/checkpoints remained unchanged. New analysis run `rl7crvsw` was published only to Elva's project after review, with a duplicate-publication receipt guard.

Scientific decision: **hold protected-suppression training**. Median lesion/sham edit-energy ratios were 1.991x and 2.627x; simple filling produces texture artifacts and no verified healthy counterfactual. Full measurements and qualified interpretation: `STAGE3_QC_RESULTS.md`. Next amplitude-matched local diagnostic is prepared in `STAGE3B_NEXT_PROMPT.md`, not executed. No new Modal job or paid GPU use; original Stage2 monitor remains paused.

Remote W&B readback confirmed `rl7crvsw` is finished in the correct entity/project/group, with 12 patient image panels, dashboard, two tables and summary artifact. Final source SHA checks again matched all nine legacy snapshots and `git diff --check` passed. Modal app list showed only stopped Stage2, zero tasks. Cursor was sent the completed audit/scientific HOLD and explicit no-more-commands handoff; Stage3B remains proposal-only.
