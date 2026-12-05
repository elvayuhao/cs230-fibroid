# Step 4 exploratory mechanism pilot — 3 December 2026

User renewed Step 4 explicitly: “把step4 做了，不管怎么样 做了它”. This resumes
this new isolated experiment, not the failed Dropout identities or other frozen
campaign sources. Original Stage3B negative findings remain unchanged. The edits
are synthetic perturbations, not certified healthy tissue or causal lesion removal.

## Question and scope

Does protecting channels ranked by saved lesion-minus-sham responses change
RSC training differently from equal-size random or sham-based protection?
This first local CPU experiment tests implementation and short-horizon behavior.
It is NOT the full 204-TRAIN / 36-validation, 12-epoch efficacy experiment.
No validation/test access, cloud calls, budget mutation, W&B upload or paid job.

New source scope: `step4_exploratory.py` and `tests/test_step4_exploratory.py`.
All existing sources/tests stay frozen. Main executes; the existing authorized
Cursor reviewer reviews text/source/test evidence only, without writing or running.
Outputs are exclusive to a new `run_outputs/step4_exploratory_local_v1` directory.
Never resume/overwrite that identity after failure. Retain at least 5 GiB free.

Independent Cursor plan review: ACCEPT WITH MANDATORY BOUNDS. Every JSON/checkpoint
product includes `exploratory_mechanism_pilot=true`, `train_resubstitution_only=true`,
`scientific_gate_cleared=false`, `healthy_tissue_verified=false`, and
`does_not_supersede_stage3b_hold=true`. A majority-negative protected set is flagged
`protection_sign_mostly_negative`; no redraw or modified ranking is permitted.

## Fixed existing inputs (identity verified before implementation)

Original raw W0 SHA256:
`b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3`.
Each original.npz contains the input and original/full-myoma masks together.
All 12 hashes below match the preexisting Stage3A independent audit manifest
SHA256 `61f4f83751fa30408d72f41729dfcd206c60f78c896cb599089e1c00e2f7bf9e`.
No substitute slice or download is allowed; array/mask hashes will also be saved.

| Patient suffix | Slice index | Original input+mask NPZ SHA256 |
|---|---:|---|
|003|12|a6e793f80ae4a8701333f061ddb908dd8edafea61a144f6c941d8b325eb465ce|
|004|4|5c3adeae6cbe8b2ec7187b8c43e79ab3200e523ff3be03c3cbda0ca24b85529c|
|005|5|63e7b8909e3e0709cd04709db92afd0cb0f585d9799e305b3d75474cac90bdcd|
|006|7|045c87cb1d180381a10bd1a812cde9d81a0a0abe1a244ff4ab67c530febb328c|
|007|10|699351c397f7713ab126bb309429c43e9a5f3e65c112ae34ccfb70110ce739bc|
|010|15|aa5f4f131fb779c47a15d8ad58c0351dbec4a03dfb3d5d5b74372cf94984b4f2|
|012|11|cf8e72527935665b27f425b8889d60542aaa3ed70fddc1787e0f90b4cd135bc3|
|013|5|2ce6add4e37db8308c5341769a5d97cdb993a745ccf6176efd2a569681985a72|
|017|8|b3ec26e4a5a8eeb55aa581de2304592c741fe345230f0180df9d63a6e3827793|
|018|7|7bddf55687d8ff5a9a51bb4331d777cd406e57532fa700e053e91a5377a2b6a6|
|020|2|c93f942c1212f65fbdec3f91a92f44c95f94a62840e0dc2fa91faff29bdba7ab|
|021|16|0c90071fdd46c1cfcd9d64c8edfe33c659030eb4b5fb542c4d0c3e0789307d85|

Numeric inventory SHA256 `ba8106a6492846337d8b048fa162ed915aac049f1a9e8b1136ba925365b9c048`
binds the current 24 Stage3B JSON files, not a reconstructed immutable old archive.

## Ranking fixed before this new analysis/training

Use all 12 preserved TRAIN patients, both Stage3B editors and all doses .25/.5/1.
Use the saved 256-channel normalized lesion-minus-median-three-sham vector.
First mean over all six editor/dose conditions within each patient, then median
over patients. Protect the 13 highest scores, deterministic channel-index ties.
Report their signs; selecting the highest channels does not prove specificity.
Per-example protection is ranked on the OTHER 11 patients. This exclusion only
prevents self-use in channel selection; it is not held-out model evaluation.
Sham protection uses sham0 minus median(sham1,sham2), the same aggregation/count.
Random protection uses 13 fixed seed-selected channels, no outcome-based redraw.
No selecting a favorable editor, dose, patient or normalization after results.

Report raw and normalized summaries, each editor/dose separately, patient-block
bootstrap intervals, leave-one-patient-out selection stability and saved boundary
associations. All six conditions stay together in patient resampling. These are
posthoc exploratory analyses of a reused selected cohort, not confirmatory tests.
Current JSON hash checks bind a snapshot; they alone are not historical archive
provenance. Recompute contrast vectors from saved role responses; compare original
NPZ files to the preexisting Stage3A audit manifest before reading pixels.

## Five paired arms and fixed compute

1. Clean control (no suppression).
2. Ordinary Stage2 signed-gradient RSC13 (no protection).
3. RSC13 excluding the 13 counterfactual-ranked protected channels.
4. RSC13 excluding the 13 sham-ranked protected channels.
5. RSC13 excluding 13 fixed random protected channels.

All arms start from original raw W0, fresh AdamW lr=wd=1e-4, frozen BN running
buffers and trainable affine parameters. Same original 12 selected TRAIN slices,
batch 2, two epochs, six batches/epoch, exactly 12 optimizer updates/arm (60 total).
Same seed 20261203, epoch orders and half-batch gate; no augmentation in this
small mechanism pilot. Suppressed arms mute exactly 13 eligible channels on one
example per batch, without rescaling. Evaluation is always unmasked. CPU only,
four threads, finite-gradient/parameter and BN checks. No automatic extension.

Save per-step input/target identity, gate/protection/drop lists, initial/final
parameter hashes, best-training-loss and final checkpoints and all epoch metrics.
Best is lowest mean per-slice TRAIN evaluation loss, including epoch zero; final
is epoch two. Report TRAIN resubstitution Dice, loss, FP components/foreground
and local original-input/GT/prediction/error panels. No validation Dice, clinical
accuracy, generalization, independently validated healthy-tissue or efficacy claim.
Any positive result is only motivation for a separately reviewed full study.

## Verification and continuation

Test actual tiny CPU optimization; ordinary-RSC parity; exclusion and equal drop
counts; independent random stream; shared input/gate streams; eval off; score
gradients and flags unchanged; W0/optimizer isolation; checkpoint/metrics replay;
bad membership, nonfinite values, modified bytes and duplicate output rejection.
Review complete new code and actual tests before the real-data local pilot.
Retain failed reports and exact hashes; do not relabel Main testing as independent.
The full Step4 training comparison remains a separate step after this pilot,
requiring a bounded resource plan, review and existing budget controls.
