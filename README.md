# Elva CS230 fibroid segmentation experiments

**Built on [Kuba Hashemian's CS230 repository](https://github.com/thecodingkuba/CS230)**,
starting from [his original baseline commit `5fa7f8f`](https://github.com/thecodingkuba/CS230/commit/5fa7f8f888c9cc51bee53bf05db074dfe2749a4e).
His original commits and MIT copyright notice are retained in this repository.
This is a standalone private continuation, not a GitHub-network fork.

Elva's private experiment checkout, extending the shared baseline by Kuba
Hashemian. The original commit history and license are preserved. This repository
contains the current Python code, tests, dashboard source, experiment notes and
LaTeX report source. It is a frozen partial-results handoff, not a claim that every
planned experiment is complete.

Kuba's published snapshot supplies the U-Net baseline, 1/3/5-slice input support,
DropBlock and random skip-hardship variants, plus the original data, loss,
metrics and training code. All files from that snapshot remain present, with
some extended by this continuation. Elva's added bottleneck suppression,
RSC-inspired experiments and audit/orchestration code are extensions, not claims
to have authored Kuba's baseline. Code availability does not imply that every
configuration was trained or evaluated in the reported campaign.

## Current status on 3 December 2026

- Completed and audited: baseline/control, random-suppression and RSC-inspired
  comparisons, schedule and learning-rate studies, efficiency comparisons,
  native-detail comparison and counterfactual texture diagnostics. See the
  linked result notes for individual scopes, negative results and interruptions.
- Ordinary Dropout: v1 failed before training. The versioned v2 implementation
  has local source reviews and 3,615 passing full-repository tests, but has
  **not launched**. The launch-evidence verifier correctly refuses an oversized
  parameter-name report and one time-varying collection/run case identity.
  The user chose to retain the frozen files and deliver current results.
- Step 4 counterfactual-guided training remains scientifically gated: the saved
  controls do not establish reliable lesion-specific effects or verified healthy
  replacement anatomy. Mean Teacher is implemented locally but untrained.
- A new external-dataset application remains pending. The historical FUAS
  preview has no compatible fibroid ground truth and supplies no external Dice.
- Automatic experimentation is paused. Historical commands are records, not
  instructions to relaunch completed or failed identities.

## Results and changes

The changes add matched continuation/augmentation streams, frozen-BatchNorm
controls, RSC-inspired and random suppression, per-patient best/final audits,
false-positive and component-recall diagnostics, private W&B logging, local
dashboards, bounded budget accounting and fail-closed execution/provenance checks.
The ordinary Dropout comparison is a regularizer baseline, not a matched test of
RSC channel ranking.

For the native-grid comparison, reduced/native-detail patient Dice was
0.316520/0.329458 at both best and final epoch 12. The paired difference was
+0.012938 with exploratory 95% interval [-0.022482, 0.049167]; benefit is not
established. Native detail increased component recall and false positives.
These are one-fold/seed, reused-validation results, not clinical or generalization
claims, and are not a matched leaderboard against historical resized-grid runs.

- [Campaign state](campaigns/elva_20261127/STATE.md) and [completion queue](campaigns/elva_20261127/COMPLETION_PLAN.md)
- [Learning-rate results](campaigns/elva_20261127/LR_V2_RESULTS.md)
- [RSC schedule results](campaigns/elva_20261127/RSC_RECOVERY_RESULTS.md)
- [Efficiency results](campaigns/elva_20261127/EFFICIENCY_RANDOM_RESULTS.md)
- [Native-detail results](campaigns/elva_20261127/NATIVE_DETAIL_RESULTS.md)
- [Texture diagnostic](campaigns/elva_20261127/COUNTERFACTUAL_TEXTURE_RESULTS.md)
- [Partial paired-pilot record](campaigns/elva_20261127/PAIRED_INTERRUPTION_REPORT.md)
- [Current report source](campaigns/elva_20261127/final_report_current_20261203/main.tex)

## Access and report delivery

- Repository: https://github.com/elvayuhao/cs230-fibroid-elva
- Working branch: `elva/cs230-uterine-fibroid`
- Own private W&B, essential results: https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/workspace?nw=vj0q070dic9
- Existing Overleaf: https://www.overleaf.com/project/6b0e33fd75dd82c20f5ac7a7

The repository was transferred to the user's `elvayuhao` account and verified in
their signed-in browser; its history and private visibility were preserved.
Private links require an authorized signed-in account. W&B was also verified in
the user's browser. Its essential-results view separates matched results from
secondary protocols and preserves all original runs.

The existing Overleaf project was backed up, reconciled with the user's edits,
updated and compiled online. The report has five main-text pages and eight total
pages including contributions, AI disclosure, references and appendices. It is
not submission-ready: the authors must finish the abstract, their interpretation
and conclusion, and confirm contributions and contact details. The repository's
older report source is a historical snapshot; the live Overleaf project is the
current edited report.

## Reproducibility and exclusions

`fibroid/` contains the model/data/training code, `campaigns/` contains versioned
experiment/audit/orchestration code, and `tests/` contains regression tests.
The recorded full-suite result belongs to the original checkout and its exact
private evidence, not a claim that a bare clone can reproduce all tests.

MRI images, checkpoints, caches, private runtime receipts, environment/credential
files, report figure binaries, compiled reports and QA renders are intentionally
excluded. Some tests and launch gates require the separately retained immutable
evidence under `run_outputs/`; missing evidence must fail closed, not be invented.
Report source requires its separately delivered, attributed figure to compile.
Do not run paid launchers or ledger amendment scripts from this handoff.

The local pre-push hook permits only this owner's repository and this branch,
and rejects non-fast-forward updates. Clones may opt into that guard with
`git config core.hooksPath .githooks`. No changes were made to Kuba's repository
or W&B project for this delivery.
