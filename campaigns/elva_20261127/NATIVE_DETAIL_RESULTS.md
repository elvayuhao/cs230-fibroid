# Native-detail matched ablation — completed 1 December 2026

App ap-ExJA1l77wQzdR2TdUYX1fA stopped05:46:28UTC; both12epochs×291updates. Full immutable cloud auditor replays6984actual input batches and re-infers144best/final validation volumes with maximum absolute difference0. Four actual downloaded checkpoints separately inspected:50optimizer states at3492steps each,42frozenBNbuffers unchanged, finite tensors/state, rawW0/config/stream hashes matched. All3663cloud artifacts retained and raw240pairs/480files checked without test pixels. NATIVE_AUDIT SHA6b5107d64b91a9a584f2152831b7c5ba1bb7e0f75a5b07b93edffd8f99c51dae. Supervisor acceptance records separate same-assistant inspection, not clinical review.

## Accepted results

Best AND final are epoch12 for both arms, so both phases have identical metrics.

| Measure | Reduced detail | Native detail |
|---|---:|---:|
| Mean patient Dice | .316520 | .329458 |
| Reference component recall | 82/176 (.465909) | 92/176 (.522727) |
| Small-voxel proxy recall | 4/25 (.16) | 4/25 (.16) |
| FP components / patient | 157.416667 | 245.583333 |
| Predicted foreground fraction | .007304963 | .011443582 |
| Reference foreground fraction | .008996650 | .008996650 |

Small proxy: TRAIN-only25th-percentile native component volume cutoff102.25voxels. It is not clinical size, and physical voxel sizes vary. FP counts include single-voxel fragments; no unreviewed postprocessing filter applied.

Paired mean Dice difference+.012937623; exploratory10,000patient-bootstrap95%interval[-.022482276,+.049167453].13patients improved,19worsened,4tied. Onefold/seed and reusedvalidation; the interval does not account for model selection or seed variation. More recall with substantially more FP and unchanged small-proxy recall is a tradeoff, NOT established improvement.

Both arms use the same native256pixel footprint/targets/streams/augmentation and original W0. Reduced-detail applies256→128area→256bilinear before sharedaugmentation; not super-resolution. Full-image GT-independent sliding inference. Native-grid scores must not be treated as matched against previous resized-grid Dice. UMD index pairing/absent maskaffine caveat remains; no certified physical alignment or clinical/generalization claim.

Same ledger settled84USDconservatively,0reserved,6operating+10buffer under100total. These are conservative allocations, not a provider invoice. No further paid job launched. Four checkpoints retrieved92,937,792bytes, no raw/cache/probability volume download; keep5GiBfree. At06:08UTC the full local gallery is complete:3296best/finalmontages plus72uniqueactual-inputprobes,823272544bytes. Every image hash andPILverification independently repeated, all four824slice/36patient manifests complete;11.57GiBfree remains. Receipt `run_outputs/native_gallery_verified_20261201T0608.json`. Native detail dashboard rebuilt with full coverage. Actual montage/input probes visually inspected; native file-URL browser preview was security-blocked and no workaround attempted, so full interactive browser QA is not claimed.

Next mandatory paid candidate is ordinary Dropout/control after production/auditor/resource review. Optional MeanTeacher local implementation continues in Cursor. New counterfactual texture diagnostic remains scientifically gated; never label Kuba Step4 complete.

## Low-Dice inspection, not a new model-selection exercise

The local Native detail tab now derives all36patient error rows from hash-bound
accepted metrics and slice manifests, and independently checks the summed
TP/FN/FP counts against whole-patient Dice. Both best/final phases are covered.
The table distinguishes voxel precision/recall from component recall and counts.
Clicking a row chooses the largest reference slice ONLY for posthoc viewing,
never for validation inference or training sampling.

Both arms have four complete zero-overlap patients:008,122,177,269. On native
008slice11, the source/GT/prediction/error montage visibly confirms a missed
reference region:TP0/FN1907/FP40. This is not just a weak average score caused by
background slices. It does not determine the clinical type or anatomical cause.
Native246 illustrates a different failure:85,562predictedFPvoxels are on
annotatedbackground versus22,799for reduceddetail; patientDice.0024versus.0061.
Both missed foreground and background mislocalization remain. Higher native
resolution alone did not resolve these examples. No threshold, postprocessing,
validation membership or training pixels were changed after inspecting them.

These descriptive errors support a TRAIN-only annotation/preprocessing review
of analogous examples and a future separately matched precision/recall study;
they do not justify mining these reusedvalidationpatients into training.
OrdinaryDropout remains the next required experiment, with optionalMeanTeacher
separate. Counterfactual validity remains unresolved. No clinical causal claim.
