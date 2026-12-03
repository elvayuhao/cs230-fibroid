# Autonomous continuation — 27 November 2026

Authority: Elva requested autonomous experiments, W&B tracking and separate qualitative dashboard tabs. Original authorization was $50. On Nov30 the user explicitly added $50 (cumulative total $100; $90 operating + $10 buffer), preserving all historical charges in the SAME ledger. See LR_V2_REVIEW.md and durable STATE for current stage and scoped review. Work only in `/Users/elvayu/cs230-fibroid-elva`, `elvayu-stanford-university/umd-fibroid`, and `umd-fibroid-elva-runs`. Shared input volume is read-only in this workflow. No changes/pushes to Kuba, no public publication of MRI images.

## Verified starting point

- 91 regression tests pass. No Modal app running at preflight.
- Persistent ledger: $11.50 conservatively settled, $0 reserved, $28.50 remaining under $40 operating cap; $10 buffer untouched. Ledger is `/runs/elva_campaign_20261116/BUDGET_LEDGER_runtime.json`. NEVER initialize/reset it.
- Shared raw UMD and cache256 exist. Do not claim increased resolution from upsampling cached data.
- Stage-2 control best validation patient Dice 0.532456; random5 0.528822; RSC5 0.522944. These are selected one-fold, one-seed validation results, not proof of generalization.
- Counterfactual energy-matched controls did not establish lesion-specific feature effects. Protected counterfactual suppression is quality-gated, not assumed beneficial.

## Sequential queue

**Nov28 repair amendment:** the anatomy/context v1 job completed but exact cross-job stream matching failed. Its single-arm artifacts remain useful; its causal method comparison is BLOCKED. See `STREAM_REVIEW.md`, `REPAIR_V2_PLAN.md` and current STATE. The old adaptive_v1 launch is superseded by a reviewed new paired-control repair pilot; local code/tests may continue, but no new GPU launch until repair review/preflight and the SAME budget guards pass. Do not loosen the old audit or relaunch an existing job identity.

1. **Sampling pilot**: fresh matched continuation control, patient-uniform sampling, and patient/component/uterine-negative balanced sampling. Same raw W0, frozen BN, 12 epochs, equal update count. This separates patient balancing from component balancing. Evaluate all 36 validation patients; never load the 60 test patients. No result selected using test labels.
2. **Anatomy auxiliary task**: same input stream/control; separate auxiliary uterine-wall/cavity heads (existing UMD labels), binary myoma loss unchanged. No hard containment constraint. Compare Dice, recall and uterine-wall false positives.
3. **Adjacent context**: 3 slices versus 1 under same continuation protocol. Center-only embedding of W0 first convolution preserves epoch-zero outputs; neighboring kernels then learn. Consider 5 only if budget/evidence justify it.
4. **Adaptive hardship schedule**: 3 normal + 6 RSC5 + 3 full-capacity epochs versus equal-budget control/continuous RSC5. Explicitly an RSC-inspired segmentation adaptation, not a replication of the original classifier.
5. **Higher-resolution patch pilot**: first audit native image/mask pairing and small-component retention using TRAINING data. Compare matched low/high-resolution patches and full-volume sliding-window inference; never use validation GT to locate inference crops. Native detail, not 256-cache enlargement. Independent audit/tests before GPU launch.
6. **External FUAS qualitative evaluation**: acquire official public archive, license/hash/file audit and T2/CE separation. Run frozen selected checkpoints on T2 only, preserving patient IDs and input/output panels. No ground truth means no Dice or claim of correctness. Review burn-in/identifiers before W&B image upload. Do not use external results as a test after adapting to those cases.
7. **Counterfactual validity then protected suppression**: improve editing only on train cases, compare equal-energy/sham/location controls. If validity remains unsupported, retain negative diagnostic result; do not silently treat synthetic edits as healthy clinical ground truth. Only after a defensible gate: protected suppression and sham-guided controls, equal steps/W0/BN.
8. **Data efficiency**: nested 10/25/50/100% train-patient subsets, from identical random initialization (or independently pretrained non-UMD weights). NEVER use full-UMD W0 for a limited-label-data claim. Equal optimizer steps, fixed held-out validation, record patient exposure. Pilot first, best method/control; reproducibility seed/fold if remaining budget permits.
9. **Semi-supervision**: optional label-hiding experiment inside TRAIN split before any external adaptation. Never count pseudo-labels as ground truth. Stop if budget/annotation validity is insufficient.

## Evidence and acceptance

All new arms start from a documented source snapshot and non-overwriting output root. Every epoch: train loss, val loss/Dice, optimizer steps, input digest, BN digest, finite checks. Best includes epoch zero. Save best/final model and full resume state. At end: all-patient probability arrays and input/GT/prediction/error panels; component recall (>=10% GT overlap), small-voxel-proxy recall, FP/patient, predicted foreground and label-specific FP. Frozen threshold 0.5; any threshold exploration validation-only and explicitly labeled exploratory.

Single fold/seed gains are provisional. Repeated use of the same validation set causes selection bias; independent final evaluation is required before a generalization claim. Keep final test pixels unopened throughout development. Raw-label anatomy is a research annotation, not clinical confirmation of fibroid type. Public datasets still require source attribution and careful image privacy review.

## Literature-to-design (not claims of exact reproduction)

- U-Net: https://arxiv.org/abs/1505.04597 — existing encoder/decoder baseline.
- nnU-Net: https://github.com/MIC-DKFZ/nnUNet — foreground sampling and patch-based processing motivation; our sampler is explicitly a custom adaptation, not full nnU-Net.
- RSC: https://arxiv.org/abs/2007.02454 — gradient-guided feature challenge; our signed per-example channel version and training schedule differ from original classification method.
- CF-Seg: https://arxiv.org/abs/2506.16213 — counterfactual segmentation motivation, not evidence these MRI edits are causal/healthy.
- Mean Teacher: https://arxiv.org/abs/1703.01780 — later optional consistency learning; not implemented yet.
- UMD: https://doi.org/10.6084/m9.figshare.23541312.v3 — existing annotated training/validation cohort.
- FUAS: https://doi.org/10.6084/m9.figshare.32508117 and https://doi.org/10.1038/s41597-026-07637-x — external qualitative cohort pending local archive audit.

## Execution discipline

Run one paid job at a time, retries=0, reserve full GPU timeout plus startup at >=$2/hour including bounded CPU/RAM. Existing open reservation/app/output blocks duplicate launch. Preserve failures/checkpoints; diagnose before any separately authorized in-scope repair launch. No automatic blind retries or unlimited sweeps. Stop at operating cap. Existing monitor may be resumed with this queue and durable state; report meaningful results/failures, not unchanged polling.
