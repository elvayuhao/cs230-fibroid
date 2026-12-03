# Paired repair v2 — interruption and preserved results

Status: **incomplete pilot; three completed arms; no automatic retry**.

## What happened

The single Modal app `ap-6GtuXJPLsk3rOmmS0rV2Gt` stopped at 2026-11-28 07:13:12 UTC with zero tasks. Its committed root failure record says `InputCancellation: Input was cancelled by user`. The launcher exited1 after a remote cancellation error. Logs show a cancellation signal at approximately07:12:48, shortly after continuous RSC started. The actor/intent cannot be independently identified from these records. There is no evidence here establishing an OOM, numerical divergence or timeout.

No new paid job was launched during closeout. Treat this as a possible intentional stop and ask Elva before paid continuation. This is an execution interruption, **not evidence that RSC is ineffective**.

## Completed results

All three arms below completed12epochs ×291updates from the same rawW0. They used204training patients,36validation patients,60unopened test patients, fold0/seed0, frozen W0 BN buffers with trainable affine parameters, learning rate1e-4 and threshold0.5. Best checkpoints all occurred at epoch3; epoch0 was also eligible. These are validation-selected, single-fold/seed descriptive results.

| Arm | Best patient Dice | Final patient Dice | Best component recall | Best small-voxel-proxy recall | Best FP/patient | Best predicted foreground fraction |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 0.528682 | 0.499836 | 77/176 (43.75%) | 6/38 (15.79%) | 5.2500 | 0.00959244 |
| Auxiliary uterine anatomy | 0.525977 | 0.489346 | 76/176 (43.18%) | 4/38 (10.53%) | 4.8333 | 0.00963116 |
| Three adjacent input slices | 0.526374 | 0.500330 | 79/176 (44.89%) | 8/38 (21.05%) | 4.7778 | 0.00955845 |

GT mean foreground fraction is0.00894609. Common epoch-zero Dice is0.5170988943. Component recall uses at least10% reference-component overlap. “Small” is a training-derived resized-voxel proxy (cutoff24.5), not a clinical size category.

Each completed arm separately passed an independent artifact audit: source/config/W0 bindings; disjoint splits; exact train/validation cache hashes; 12complete epochs and3492matched common input batches; finite model tensors/metrics; unchanged BN buffers; full resume fields; best/final probability-derived patient/component/foreground metrics; and all824validation slices at both checkpoints. Single-arm checks are **not** a full five-arm acceptance marker. No five-arm comparison was published or marked passed.

The three-slice best checkpoint descriptively has slightly more detected components and fewer false-positive components than control, but **not higher Dice**. This is not a demonstrated improvement, clinical benefit or generalization result. All three final-epoch Dice scores fall below epoch-zero Dice; further training alone has not produced sustained validation gains under this protocol.

The previously highlighted failure UMD_221129_008/slice11 is still missed: all three best checkpoints haveTP0/FN270/FP0. Context3 final hasTP0/FN270/FP2. This example is useful diagnostically, not a representative estimate of all fibroids.

## Unfinished work and preserved state

- Continuous RSC run `0834w26t` started and logged only epoch0. The committed `best.pt` is epoch0/next_epoch1 with empty optimizer state. Shared segmentation tensors match rawW0 exactly; all tensors are finite; BN buffers are unchanged. The paired model additionally has the common auxiliary head, with auxiliary_weight0 for this arm. No completed trained epoch was saved. Partial updates before cancellation cannot be excluded or reconstructed from this initial checkpoint.
- Scheduled RSC did not start. There is no result for the3normal/6RSC/3normal schedule in this pilot.
- Retained locally: six completed best/final checkpoints,216patient probability arrays,4,944input/GT/prediction/error montages, all stream/config/metric records, immutable source archive, launch provenance, cancellation record and interrupted RSC checkpoint.
- RSC initial checkpoint SHA256: `c6e4b4bbb70913f28952237b85116faf618203a7140e851148fb23a118d8e0e0`.
- The older anatomy/context v1 stream-mismatch finding remains BLOCKED. New partial v2 evidence does not retroactively validate it.

## W&B and dashboard

- [Control](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/d9twb9ck)
- [Anatomy](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/egxz9767)
- [Three-slice context](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/3ralk0x0)
- [Interrupted continuous RSC](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/0834w26t)

Context3's W&B API state is finished, with epoch0–12history and an824-row qualitative table. RSC's native API state initially lagged as running after Modal stopped and subsequently changed to **crashed**. It was not an active GPU after the app stopped. Cancellation/audit annotations were submitted separately without replacing model metrics or falsely setting a successful completion state; verified readback is recorded in `paired_interruption_wandb_verified.json` (check `all_notes_verified`, because API indexing can lag).

Final readback confirmed **all_notes_verified=true** for all four own runs. Completed training histories and numerical metrics were preserved.

Local dashboard: `run_outputs/dashboard/dist/index.html`, **Paired repair v2** tab. It separates this failed pilot from the older diagnostic runs, retains all completed viewers and marks the unfinished arms stopped. No new public medical-image hosting or external-image upload occurred during closeout.

The dashboard data assertions and nine focused dashboard/publication guard tests passed. The automation is **PAUSED**, confirmed by its native tool and saved configuration; no new monitor was created. Await clarification before paid continuation.

## Budget

The SAME authoritative runtime ledger closed the failed job's reservation: **$22.50 conservatively settled; $0open reservation; $17.50remaining under the $40operating cap; $10buffer untouched**. The failed job was conservatively charged its full$3.666667reservation, despite recorded elapsed2668.51seconds. This is not an independently verified Modal invoice. All listed apps are stopped.

## Concrete recovery plan — only if Elva confirms continuation

1. Clarify whether cancellation was intentional. Do not bypass a possible user stop.
2. Preserve all original identities and outputs. Do not rerun the three completed arms automatically, reset the ledger, or fabricate a full-pilot completion marker.
3. Review a new recovery runner/output identity for only continuous and scheduled RSC, using the same immutable rawW0,12epochs, split, hyperparameters, pinned environment and frozenBN policy. Restart from epoch0; do not pretend unsaved partial progress is resumable.
4. Validate every recovery batch's common input/target/identity/gate against the archived v2control. Verify the same W0 predictions, source/cache/compute environment and all output/resume invariants. Any new cross-container limitation must be documented; disagreement blocks a matched-method claim.
5. Recheck apps and the authoritative ledger; reserve the full bounded runtime/startup/overhead from the SAME budget. No blind retry or hidden additional spend.
6. After both arms finish, independently audit their complete outputs and carefully define a combined comparison without weakening the existing five-arm acceptance guard. Retain validation-selection and single-seed/fold caveats. Only then reconsider native patches, counterfactual validity or from-scratch label-efficiency experiments.

## Evidence files

- `run_outputs/remote/paired_repair_v2/FAILED.json`
- `run_outputs/paired_repair_v2_launch.json`
- `run_outputs/ledger_latest.json`
- `run_outputs/paired_control_v2_auditor_check.json`
- `run_outputs/paired_anatomy_artifact_checks.json`
- `run_outputs/paired_context3_artifact_checks.json`
- `run_outputs/paired_rsc_interrupted_checkpoint_check.json`
- `run_outputs/paired_interruption_wandb_verified.json`
