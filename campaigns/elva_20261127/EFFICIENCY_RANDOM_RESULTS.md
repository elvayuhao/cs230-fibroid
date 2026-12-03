# Random-initialization label-budget study — audited results

Completed30November2026. Modal app `ap-UShXPhAxSPdFXbiiyE32y9` stopped at
14:30:34PST with zero tasks. No retry or new training job was launched during
acceptance. Four arms completed12epochs each and passed the separately reviewed
`audit_efficiency_v2.py`. This is a post-run artifact audit by the same assistant,
not independent human or clinical review.

[Verified W&B comparison](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/95703def2add)
contains14history records,8metric rows,288paired-patient rows and6exploratory
paired Dice contrasts. All four native training runs were read back as finished,
with epoch12 matching saved artifacts. Earlier W&B indexing lag resolved without
republishing or changing a training summary.

## Question and controlled protocol

How does the amount of labeled training-patient data affect a plain U-Net when
optimization budget and initialization are held fixed?

- Nested21/51/102/204 labeled patients from204eligibleTRAIN patients; fixed36
  validation patients;60held-out test patients never opened.
- Identical seed0 **random** weights, not the UMD-trained W0. UnusedTRAIN labels
  do not enter the smaller arm's training pipeline.
- One2Dinput slice, resized256grid, freshAdamWlr1e-3/wd1e-4, batch16,
  normaltrainableBatchNorm,12×291updates perarm. Smaller subsets repeat more often.
- Primary endpoint: finalepoch12. Secondary: validation-selected best checkpoint,
  including initialization as an eligible candidate. Threshold0.5 throughout.

## Primary endpoint: final epoch12

| Labeled patients | Patient-mean Dice | Component recall | Small proxy recall | FP components / patient | Predicted foreground |
|---:|---:|---:|---:|---:|---:|
|21 (~10%)|0.186138|26/176 (14.77%)|3/61 (4.92%)|3.4722|0.3577%|
|51 (25%)|0.322906|42/176 (23.86%)|1/35 (2.86%)|3.3333|0.6936%|
|102 (50%)|0.362615|59/176 (33.52%)|3/31 (9.68%)|2.5278|0.8619%|
|204 (100%)|0.394249|79/176 (44.89%)|10/38 (26.32%)|3.1667|0.9958%|

Mean reference foreground is0.8946% in every arm. Component detection requires
at least10% of the reference3Dcomponent to overlap predicted foreground. These
are annotation components, not independently confirmed clinical tumors. False
positive counts include very small/single-voxel prediction components.

The small proxy is **not the same subgroup across arms**: each arm uses the25th
percentile of TRAINcomponent voxel counts. Cutoffs are51,22.5,20.75,24.5resized
voxels, respectively; validation denominators are61,35,31,38. Do not interpret
these values as a shared clinical small-fibroid comparison.

## Secondary endpoint: validation-selected best

| Labeled patients | Best epoch | Dice | Component recall | Small proxy recall | FP / patient | Predicted foreground |
|---:|---:|---:|---:|---:|---:|---:|
|21|5|0.279105|103/176 (58.52%)|28/61 (45.90%)|23.7222|2.0561%|
|51|8|0.368490|85/176 (48.30%)|8/35 (22.86%)|9.4444|1.1435%|
|102|11|0.374069|95/176 (53.98%)|11/31 (35.48%)|5.7500|1.4314%|
|204|12|0.394249|79/176 (44.89%)|10/38 (26.32%)|3.1667|0.9958%|

## Interpretation, including negative findings

1. More labeled patients yielded higher **final** Dice and component recall in
   this fixed-budget pilot. The100% arm still detected only79/176reference
   components under this rule; these results are not adequate for clinical use.
2. High recall alone is misleading: the21-patient best checkpoint has58.52%
   recall but23.72false positives/patient and predicted foreground more than
   twice the reference. Its final checkpoint becomes much more conservative,
   missing many reference components. The best-to-final decline warrants learning
   curve/error analysis; it does not by itself prove a specific causal mechanism.
3. The final paired Dice differences (subset minus100%) are−0.208110,
   −0.071342 and−0.031634. Exploratory patient-bootstrap95% intervals are
   [−0.277917,−0.144084], [−0.120835,−0.024974] and[−0.061337,−0.005397].
   These intervals are conditional on this one trained seed/fold and reused
   validation set; they omit training-seed variation and selection effects.
4. At selected-best checkpoints, the25% and50% differences have intervals
   including zero. This does NOT establish equivalence or justify dropping
   labels: final-epoch results and failure profiles differ.
5. Do not call0.394 a regression from historical~0.53continuation runs: those
   started from a pretrainedW0 and used a different optimization/BN protocol.
   This study isolates label budget within random-init training, not the effect
   of RSC, counterfactuals or pretraining.
6. The previously highlighted UMD_221129_008slice11 remains completely missed
   in all eight best/final outputs:TP0,FN270. The21-patient best output additionally
   has262false-positive pixels on that slice. It is a diagnostic example, not
   a representative cohort statistic or a diagnosis of why the model fails.

## Qualitative coverage and provenance

The local dashboard **Data efficiency** tab separates all four arms and both
checkpoints, preserves patient/slice selection, and includes input, annotation,
prediction and error views for all36patients/824slices perarm/phase:
**6,592montages,288probability volumes and8checkpoints**. The initial random
checkpoint is also retained. No public MRI hosting was created.

Native W&B training runs contain the **best** checkpoint's824-row slice table.
Both best and final are available in the local dashboard; do not claim the
immutable native logger uploaded a second final-checkpoint image table.
The separate audited publisher uploaded numbers/learning-chart/evidence only,
not additional MRI images.

-10%: `iscxzs07`;25%: `n3gzfwbj`;50%: `qeju9336`;100%: `0526yie0`.
-Artifact audit: `run_outputs/remote/efficiency_random_v1/EFFICIENCY_AUDIT.json`,
 SHA256 `11861ad1a46dbd04508d172f962cfb474ecbc48c983b08143589e03ec0d10536`.
-Readback: `run_outputs/efficiency_random_v1_publication_verified.json`.
-Raw audit and publication receipt uploaded only to the own output volume;
 remote bytes match the local evidence exactly.
-All four arms share exact same-runtime initialization. The ARM64-versus-x86
 initialization audit correction is explicit in `EFFICIENCY_AUDIT_PLATFORM_REVIEW.md`;
 original launch-bound files were not changed.

## Next stage and resources

Next: finish production wrapper/full auditor and measured real-data smoke for
the native-detail patch ablation. It will compare native256footprints against
an intentionally reduced-detail view with matched targets, samples and updates,
using GT-independent full-image inference. Native-grid results must remain
separate from these resized-grid metrics. Local preparation has416full-suite
tests plus61focused native tests, but is **not yet paid-launch approval**.

Optional25%MeanTeacher comes only after its own matched review. Counterfactual
protected training remains scientifically gated by the negative Stage3B controls.
Do not claim all original project steps are finished.

Same conservative ledger:41.833333USDsettled,0reserved,48.166667USDremaining
operating capacity plus10USDbuffer under100USDauthorization. These are ceiling
charges, not a provider invoice or the displayed credit balance. No budget
increase is currently needed. Retain at least5GiB local free space; raw native
data stays in read-only cloud input and new processed data in own cloud output.
