# Full exploratory Step 4 + Step 5 — 3 December 2026

The user explicitly requested completing both full experiments before refining
individual steps. This supersedes the experiment freeze for this NEW study only.
The completed `step4_exploratory_local_v1` remains a two-epoch TRAIN-only pilot,
never a full-study result. No old identity is retried or relabeled.

## Scientific question and interpretation

Step 4 asks whether protecting a fixed TRAIN-derived counterfactual-response
channel set improves gradient-guided channel suppression. Step 5 asks whether
the same intervention benefits from three normal, six challenged, three normal
epochs. Step 5 is the adaptive schedule, NOT Mean Teacher or data efficiency.

This is a full-duration **exploratory validation comparison**, not a claim that
the original healthy-tissue validity gate passed. The original six negative
Stage3B contrasts, unverified anatomy, unstable rankings, and negative short
pilot remain findings. We explicitly test whether this heuristic works despite
those limitations. No causal/healthy-tissue, clinical or generalization claim.
All nine results, including failures and negative effects, must be reported.
Every new JSON/checkpoint product carries mandatory, non-overridable labels:
`exploratory_full_study=true`, `train_resubstitution_only=false`,
`scientific_gate_cleared=false`, `healthy_tissue_verified=false`,
`does_not_supersede_stage3b_hold=true`. Synthetic integration products additionally
carry `synthetic_only=true`; they never establish a real full-study result.
Reject conflicting labels before writing, rather than silently correcting them.

## Fixed nine-arm design; no outcome-dependent extension or selection

| Arm | Protection | Active suppression epochs |
|---|---|---|
| clean | none | never |
| rsc_continuous | none | 1–12 |
| cf_continuous | counterfactual top13 | 1–12 |
| sham_continuous | sham top13 | 1–12 |
| random_continuous | fixed random13 | 1–12 |
| rsc_schedule | none | 4–9 |
| cf_schedule | counterfactual top13 | 4–9 |
| sham_schedule | sham top13 | 4–9 |
| random_schedule | fixed random13 | 4–9 |

Same original raw W0 (`b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3`),
UNet [32,64,128,256], fresh AdamW lr=wd=1e-4, frozen BN running statistics with
trainable affine parameters, binary BCE+Dice, fold0/seed0, batch16, exactly
12 x 291 updates per arm (3492; 31428 total). Original 204 TRAIN / 36 validation /
60 unopened test. No changed loss, sampler, augmentation, threshold, architecture
or added data. Use frozen paired augmentation/slice-uniform replacement stream.
All arms share the actual input/target/identity/gate streams; evaluation is
unmasked at threshold .5. Suppression drops exactly13 eligible bottleneck
channels for floor(B/2) examples, without rescaling, using the original signed
correct-class gradient scores. Protection counts are equal across cf/sham/random.
Scheduled arms must match clean through epoch3 and suppress only epochs4–9.
Require bit-identical model states and evaluation outputs to clean at epochs0–3
for ALL four scheduled arms. The predicate is fixed for each arm: continuous
epochs1–12, scheduled epochs4–9, clean never; unknown arms/epochs fail closed.

## Fixed rankings before validation access

Use all24 existing JSON records:12 TRAIN patients, two editors, all three doses.
Recompute normalized role contrasts using the frozen pilot parser; average the
six conditions per patient, then median across patients, deterministic channel
index tie-break. Protect top13 even when scores are negative: no redraw,
positive-only filtering, favorable dose/editor selection or ranking refresh.
For the12 ranking patients, exclude that patient's six conditions for their
training examples. For the remaining192 TRAIN patients use all12 ranking
patients. Sham uses sham0-minus-median(sham1,sham2), same aggregation. Random13
uses the original pilot seed20261203; data/gate seed remains0. Ranking channels
are frozen at W0 and may lose meaning as weights change; report this limitation.
Ranking cohort must be proven a subset of TRAIN and disjoint from validation/test.
No validation/test labels or pixels enter ranking or training. Current numeric
snapshot hashes do not retroactively prove immutable historical provenance.
Seal the full ranking artifact and its exact inputs BEFORE any validation/test
pixel or label read. Membership checks use IDs only. The later fixed production
worker must enforce and test this actual call order, not accept a caller boolean
claiming it happened. Core consumes and rebinds the sealed plan; its standalone
synthetic tests are not proof of production IO order. A missing/changed seal or
validation-loader invocation before sealing must fail before training.

## Endpoints fixed now

Primary: mean of36 patient-volume Dice at final epoch12. Best validation Dice,
including epoch0 W0, is secondary and reported separately; no best-only claims.
Step4 primary contrast: cf_continuous minus rsc_continuous. Step5 primary contrast:
cf_schedule minus rsc_schedule. Also report cf_schedule minus cf_continuous,
every arm minus clean, and cf-minus-sham/random within each schedule.
The two primary contrasts are fixed sole primary claim endpoints. Every
continuous-versus-scheduled contrast is explicitly **suppression-dose confounded**
(12 versus6 active epochs), not an isolated timing/schedule effect. Additional
contrasts are secondary diagnostics and cannot replace a negative primary result.
Paired patient bootstrap95% intervals, resampling whole patients, fixed seed and
10000 draws. Label intervals exploratory and unadjusted; no confirmatory
significance claim from this reused validation fold, single seed or multiple
comparisons. Report component recall (>=10% GT overlap), TRAIN-derived Q25
small-component voxel proxy (not clinical size), FP components/patient,
FP pixels, predicted/reference foreground and annotated wall/background errors.
No threshold tuning, test evaluation or external-data selection.

Save every epoch/stream, actual best AND final checkpoints with optimizer/RNG,
all36 patient predictions and824 input/GT/prediction/error slice views per
selection per arm, plus full input/protection/drop/BN/source identities. Never
upload MRI publicly. Keep historical/native-grid results separate. Independent
checkpoint reinference, stream/mask replay and source/artifact audit precede
acceptance and private numeric W&B/report updates. Completion markers alone
are not independent acceptance. Partial arms remain partial if the run fails.

## New implementation and review scope

First implement only `step45_science.py` and `tests/test_step45_science.py`:
pure schema/ranking/schedule primitives and actual nine-arm scientific loop,
tested on small synthetic cases with the SAME training/evaluation code. All
339 historical source/test files plus accepted pilot/protocol stay frozen.
No monkeypatch of old production functions, source aliases or broad imports of
cloud launchers. Use frozen model/loss/RSC/augmentation/evaluation components
explicitly. New worker/auditor/packaging/wrapper/host are a subsequent concrete
scope; core has no live SDK, provider, budget mutation or paid entry point.
The already authorized Cursor read-only reviewer reviews complete scope/code
and actual saved evidence; Main alone executes tests and writes receipts.

Regressions: true optimization/evaluation; exact epoch4/9 boundaries; clean
parity through epoch3; no masked evaluation; same streams and initial W0/fresh
optimizer; frozen BN; protected-channel exclusion/equal drop counts; leave-one-
patient-out membership; all doses/editors; invalid/nonfinite/tampered rankings;
best including epoch0 and finalepoch12; no mutation of initial weights; invalid
claims refused; no Modal import; missing/duplicate arms/patients/streams fail.

## Resource proposal — NOT paid launch approval

New proposed execution `step45_full_v1`, job `20261203_step45_full_v1`; output
only in own `umd-fibroid-elva-runs`. No call/reservation yet. Existing archived
12-epoch times: clean722.76s, RSC continuous863.55s, RSC schedule785.20s; these
exclude some setup/export/audit costs and do NOT measure the new protected loop.
Initial resource candidate: one sequential A10G /4 CPU /16GiB job, retries0,
43200s timeout +300s startup, max conservative reserve24.666667 USD under the
existing >=2USD/hour+.50 policy. This is a hard candidate bound, not a duration
promise or provider invoice. Source/resource review must validate feasibility;
never silently shrink epochs/arms or extend the cap in response to outcomes.
No network logger in optimization; private numeric publication after audit.
The last accepted ledger has58.366667 operating remaining, so this candidate
would leave33.7 operating +10 buffer. This is NOT a fresh live observation.

Before any paid call: reviewed actual source/dependency closure and full loop
tests, immutable image/host archives, independent final review, fresh authenticated
same-client own workspace/idle apps/ledger/output/private W&B checks, no existing
identity/open reservation, full bounded reserve and durable attempt/app/FC IDs.
Only wrapper reserves/settles. Unknown outcome preserves IDs and all errors;
no automatic retry/cancel/reopen/rollback/reclaim. Never rerun old failures,
completed diagnostic/pilot, or either budget amendment. Retain>=5GiB free.

Full Step4/5 will be called complete only after all nine full arms, paired
validation/artifacts and independent audit finish. This plan is not completion.
