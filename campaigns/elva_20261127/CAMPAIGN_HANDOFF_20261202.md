# Elva MRI campaign handoff

## Current addendum — 3 December 2026 UTC

This addendum supersedes the historical budget/review/pause status below, not the
audited best/final metric tables. Kuba's experiments are still **not all complete**.
User approved cumulative$200/operating$190/buffer$10; the same ledger was amended
once and independently audited. After the single1.00 diagnostic, last verified
settled allocation is$131.633333, reserved$0, operating remaining$58.366667.
These are not provider invoices. Current ledgerSHAfe32899db9dd206e4f5d0e3851657353dec50aba967b7970f501a7a1a379d510.
Never rerun that amendment or the failed ordinary_dropout_v1 identity.

The new metadata-only diagnostic's B1-B4 repairs passed independent read-only
source review and221focused tests. Exact49worker/1control/2host archives are
independently byte-verified PREPARATION_ONLY. A full2696case run then exposed15
historical-budget fixture failures (2681passed); the correct frozen guard refused
new probe bytes incorrectly copied into an old synthetic test stage. User
explicitly authorized a test-fixture-only repair; all original49tests plus22new
regressions now pass and independent review accepted the repair. Completed
execution code, baseline, budget receipts and guards remain unchanged. Both
genuine earlier receipt/freshness regressions and all full-suite failures remain.

User explicitly resumed with CONTINUE BRO and storage recovered. The fresh
guarded fullsuite passed2718unique cases with0failures/errors/skips; all207bound
hashes stayed unchanged, minimumfree7.445GiB. The same independent reviewer
accepted final local source/test/archive readiness. The SAME automation is ACTIVE
and read back, with no duplicate schedule. No user/historical files were deleted.
After final binding review and fresh own checks, the metadata-only diagnostic
was submitted ONCE: appap-FQl8veTs80aQT9xZRnwsPh / callfc-01M8WX10R5EAADAGYQBXMXZQ7X.
Actual source/archive,9cloud artifacts,hostreceipts,stopped0 and closed1.00ledger
reservation passed independent review. All8environment/5compute fields matched
the archived parent; original guard passed, without pixels/W0/model/optimizer.
NEVER rerun this completed diagnostic. No new full training occurred.
The oldv1 mismatch field remains unknown; the new probe cannot reconstruct it.
Free additive ordinary_dropout_v2 runtime gate/test preparation now proceeds,
with all207previous bound files frozen and the same independent reviewer.
Paidpair still needs complete new scientific/production chain review, fulltests,
immutable archives and fresh live gates/full44.966667reserve/durable IDs.

Evidence: [independent probe review](run_outputs/runtime_probe200_independent_review_20261203.json),
[actual completed diagnostic audit](run_outputs/dropout_runtime_probe_v1_independent_acceptance_20261203.json),
[independent historical-fixture review](run_outputs/runtime_probe200_fixture_independent_review_20261203.json),
and [actual budget amendment audit](run_outputs/budget200_actual_independent_review_20261203.json).
The local dashboard now separately labels the actual200budget and unchanged
historical150failure snapshot. Browser preview remains unverified due to the
previous security block. Step4 remains scientifically gated; MeanTeacher remains
untrained. New external application and final specified Overleaf update remain
pending in order; neither is silently omitted or prematurely marked complete.

## Historical handoff — 2 December 2026, before the later approval and repairs

As of 2 December 2026, the feasible local diagnostic implementation is complete,
but **Kuba's experiment agenda is not complete**. Ordinary Dropout failed before
training; its cause is not established. A distinct metadata diagnostic is
locally tested and archived but lacks independent source acceptance. Full
repaired training also exceeds the remaining authorized operating budget.
The external-dataset phase and final Overleaf revision remain pending in the
requested order, not silently removed from the deliverables.

## Completed and pending work

| Study | Current disposition |
| --- | --- |
| RSC recovery | Both arms completed and artifact-audited; no established advantage over matched control. |
| Learning-rate diagnostic v2 | Both arms completed and audited; final lower-LR advantage remains uncertain. |
| Random-init label efficiency | All four label budgets completed and audited; larger labeled subsets improved final Dice in this single pilot. |
| Native-detail ablation | Both arms completed, four actual checkpoints accepted, complete local gallery verified; higher recall accompanies more false positives. |
| Counterfactual texture diagnostic | Completed on TRAIN cases only; low-dose median contrast negative and healthy-wall/anatomical validity unresolved. |
| Ordinary Dropout | Resource smoke completed, but full v1 failed before training and is stopped/settled. Never retry that identity. |
| Runtime metadata probe | Main implementation and 2,374-case full local suite passed; offline source archives ready, independent source review still missing. No GPU observation. |
| Protected Step4 training | Scientifically gated; not completed and not authorized by invalid counterfactuals. |
| Optional 25% MeanTeacher | 289-test local preparation only; not trained. Mandatory Dropout precedes it. |
| New external application | Deferred until the feasible experiment-stage handoff and checkpoint/preprocessing freeze. |
| Final Overleaf update | Deferred until the required experiment stage; existing online writing has not been overwritten. |

Artifact audits and Main checkpoint inspections are not clinician review or
independent human validation. Completed results and publication identities must
not be rerun, republished or unnecessarily downloaded.

## Audited best and final validation results

Component recall means at least 10% overlap of a reference 3D annotation
component with predicted foreground. FP is the number of unmatched predicted
components per patient, including isolated voxels. These are annotation-based
diagnostics, not clinical tumor sensitivity. All values are validation results.

### Continuation experiments on the resized grid

The small proxy uses TRAIN Q25 = 24.5 resized-grid voxels, with 38 validation
components in that subgroup. Mean reference foreground fraction is 0.0089461.

| Method | Phase and epoch | Dice | Recall | Small proxy | FP/patient | Predicted FG fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Matched control / LR 1e-4 | best 3 | .528682 | 77/176 | 6/38 | 5.2500 | .0095924 |
| Matched control / LR 1e-4 | final 12 | .499836 | 76/176 | 5/38 | 5.4444 | .0104021 |
| Continuous RSC | best 1 | .520097 | 83/176 | 9/38 | 5.5278 | .010423 |
| Continuous RSC | final 12 | .500012 | 78/176 | 6/38 | 6.0278 | .010067 |
| Scheduled RSC | best 3 | .528682 | 77/176 | 6/38 | 5.2500 | .009592 |
| Scheduled RSC | final 12 | .501090 | 79/176 | 5/38 | 5.1667 | .010061 |
| LR 3e-5 | best 3 | .527103 | 79/176 | 8/38 | 5.1389 | .0097767 |
| LR 3e-5 | final 12 | .516454 | 82/176 | 8/38 | 5.7778 | .0100647 |

Scheduled RSC's best predictions equal control exactly and precede suppression.
Final paired Dice differences versus control were +.000176 for continuous RSC
(exploratory 95% interval [-.013268,.014818]) and +.001254 for scheduled RSC
([-.005978,.008458]). Lower LR's final difference was +.016618
([-.010441,.050698]); its best difference was -.001580
([-.008794,.005747]). None establishes a robust benefit. Full methods and
source/audit links: [RSC results](RSC_RECOVERY_RESULTS.md) and
[LR results](LR_V2_RESULTS.md).

### Random initialization and label budget

These arms use the same random initialization, not pretrained W0. Small-proxy
cutoffs differ by arm: 51, 22.5, 20.75 and 24.5 resized voxels for 21, 51, 102
and 204 labeled patients. Their denominators differ, so small-proxy recall is
not a common clinical subgroup comparison. Reference FG is 0.8946% throughout.

| Labeled patients | Phase and epoch | Dice | Recall | Small proxy | FP/patient | Predicted FG % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 21 | best 5 | .279105 | 103/176 | 28/61 | 23.7222 | 2.0561 |
| 21 | final 12 | .186138 | 26/176 | 3/61 | 3.4722 | .3577 |
| 51 | best 8 | .368490 | 85/176 | 8/35 | 9.4444 | 1.1435 |
| 51 | final 12 | .322906 | 42/176 | 1/35 | 3.3333 | .6936 |
| 102 | best 11 | .374069 | 95/176 | 11/31 | 5.7500 | 1.4314 |
| 102 | final 12 | .362615 | 59/176 | 3/31 | 2.5278 | .8619 |
| 204 | best and final 12 | .394249 | 79/176 | 10/38 | 3.1667 | .9958 |

Higher final performance with more labels is conditional on this fixed-budget,
single-seed pilot. It is not a matched comparison against pretrained continuation.
[Complete efficiency results and paired intervals](EFFICIENCY_RANDOM_RESULTS.md).

### Native-detail matched ablation

Best and final are both epoch 12 in both arms. Small proxy is TRAIN Q25 =
102.25 native voxels, not a physical lesion-size criterion. Reference FG fraction
is .008996650. These native-grid scores are not matched to historical resized-grid
scores above.

| Arm | Phase | Dice | Recall | Small proxy | FP/patient | Predicted FG fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reduced detail | best and final | .316520 | 82/176 | 4/25 | 157.416667 | .007304963 |
| Native detail | best and final | .329458 | 92/176 | 4/25 | 245.583333 | .011443582 |

Paired Dice +.012938, exploratory 95% interval [-.022482,.049167]; 13 patients
improved, 19 worsened and 4 tied. More recall with more FP is a tradeoff, not an
established improvement. Both arms completely miss overlap in patients 008,
122, 177 and 269. These descriptive errors do not identify a clinical cause.
[Native results and audit evidence](NATIVE_DETAIL_RESULTS.md).

All studies use one fold/seed and repeatedly reused validation data. Best-model
selection and method development on that validation set limit interpretation;
patient bootstrap intervals omit training-seed variation and selection effects.
The 60 outer-test patients remain unopened. There is no clinical or external
generalization claim.

## Diagnostic and budget blockers

Ordinary Dropout v1 app ap-hPmvhbEuZNWEYxjhPXZQ4L / call
fc-01M8W9EY57AEK58G3WKNEVCFNN stopped after Archived compute mismatch, before
pixels, training or optimizer updates. Its actual differing field was not saved.
[Failure review](ORDINARY_DROPOUT_V1_FAILURE_REVIEW.md) preserves that limitation.

The new metadata probe has a $1 candidate reserve and fits the remaining
operating capacity, but its independent source/resource acceptance is missing.
Cursor returned to an obsolete task context during the read-only review attempt;
Main stopped it and verified all 199 bound hashes unchanged. No review acceptance
or launch was inferred. [Local host review](DROPOUT_RUNTIME_PROBE_HOST_LOCAL_REVIEW.md)
binds the 2,374 passing tests, immutable offline archives and actual read-only
ledger/app/output observations. A future probe cannot reconstruct old v1 values.

The same authoritative ledger has $130.633333 conservatively settled, $0 reserved,
$9.366667 operating capacity and an untouched $10 buffer within the approved
$150 total. These are allocations, not provider invoices. The failed pair's
$44.966667 ceiling was conservatively settled and has not been reclaimed.
A repaired full pair still needs $44.966667, exceeding operating capacity by
$35.60. The previously proposed cumulative $200 cap is unanswered; no increase,
history reset or automatic buffer use is assumed.

No currently reviewed paid job can launch. The next action requires independent
diagnostic-source review; full training additionally needs explicit numeric
authority and a new reviewed identity after diagnosis. Safe local implementation
and test preparation for this diagnostic are now complete. The existing
automation monitor-elva-lr-training has been paused and read back on the same
thread, with its schedule preserved. No duplicate task was created. This follows
the user's stopping condition rather than repeatedly prompting or issuing an
unreviewed GPU call. The official app tool was used after checking
[OpenAI Docs](https://learn.chatgpt.com/docs/automations?surface=app); no raw
automation configuration was edited.

## Saved figures and remaining deliveries

The [main local dashboard](run_outputs/dashboard/dist/index.html) separates
methods, best/final phases, source MRI, actual degraded-input tiles, GT,
predictions and errors. Native gallery includes all 3,296 montages plus 72 actual
input probes, already hash/PIL verified. Browser file preview was security-blocked;
no alternative browser/server bypass or interactive UI verification is claimed.

The [historical external dashboard](run_outputs/qualitative_review_v1/dist/external.html)
contains 26 FUAS patients and 638 T2 slices, with no compatible fibroid GT and
therefore no Dice. It is not completion of the newly requested external phase.
After the experiment stage is settled, freeze the accepted checkpoint, selection
rationale, threshold and preprocessing, audit another dataset's access/license,
modality/geometry/label meaning/privacy/storage, then produce a separate frozen
inference dashboard. Organ masks alone are not fibroid GT; without compatible
GT, show qualitative masks/overlays only. No external tuning or public MRI hosting.

The deferred [Overleaf project](https://www.overleaf.com/project/6b0e33fd75dd82c20f5ac7a7)
has not been updated in this turn because the experiment-stage condition is
unmet. The local draft and ZIP are stale snapshots. Before the eventual update,
read final_report_draft/REPORT_NOTES.md, back up current online source, reconcile
user edits, preserve authorship/template/AI disclosure and author-reviewed
sections, check image privacy/provenance, compile and visually inspect the PDF,
verify numbers/citations and read back the saved source. No premature overwrite,
sharing change, assignment submission or Git push has occurred.
