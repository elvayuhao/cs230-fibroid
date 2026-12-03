# RSC recovery v2 — audited results / 恢复实验结果

Updated 29 November 2026. This report covers the two explicitly restarted RSC arms, not completion of the whole research agenda.

## Conclusion / 结论

**Both recovery arms completed and passed the separate artifact audit. Neither establishes an improvement over the matched archived control.** Scheduled RSC's best checkpoint is epoch 3, before suppression starts, and all 36 saved best-checkpoint probability volumes are exactly identical to the control's. Its best score is therefore not evidence that RSC helped.

**两组实验都跑完了，且通过结果核验；但没有证明 RSC 稳定提高性能。** 分阶段 RSC 的最佳模型来自第 3 轮，此时尚未开始特征抑制；它与对照组的最佳预测逐元素完全相同。最后一轮的微小优势也不足以下结论。

## What ran

- **Control:** archived completed paired-repair-v2 control; not retrained or overwritten.
- **Continuous RSC:** suppress the selected feature channels throughout all 12 additional epochs.
- **Scheduled RSC:** 3 normal epochs, 6 RSC epochs (4–9), 3 full-capacity fine-tuning epochs (10–12).
- Same raw W0 (epoch-zero patient Dice **0.5170988943**), fold 0 / seed 0 / one input slice, 204 training and 36 validation patients; 60 test patients' pixels remained unopened.
- Frozen W0 BatchNorm buffers, trainable affine parameters, learning rate and weight decay 1e-4, batch size 16, 291 updates per epoch, probability threshold 0.5.
- RSC is our segmentation adaptation of representation self-challenging: per-example signed-gradient channel selection, 13 of 256 channels suppressed for 8 of 16 examples per active batch. This is not an exact reproduction of the original classification paper or a counterfactual-generation experiment.
- Recovery ran in a **different container**. Config, pinned compute environment, W0 and every recorded common training batch matched the archived control. The cancelled parent remains incomplete; no parent completion marker was fabricated.

## Results

All values below are **validation** results, not held-out test or external zero-shot performance. Best checkpoints were chosen on these same 36 validation patients.

| Method / checkpoint | Epoch | Patient-mean Dice | Component recall | Small-voxel-proxy recall | FP components / patient | Predicted foreground |
|---|---:|---:|---:|---:|---:|---:|
| Control / best | 3 | 0.528682 | 77/176 (43.75%) | 6/38 (15.79%) | 5.2500 | 0.9592% |
| Continuous RSC / best | 1 | 0.520097 | 83/176 (47.16%) | 9/38 (23.68%) | 5.5278 | 1.0423% |
| Scheduled RSC / best | 3 | 0.528682 | 77/176 (43.75%) | 6/38 (15.79%) | 5.2500 | 0.9592% |
| Control / final | 12 | 0.499836 | 76/176 (43.18%) | 5/38 (13.16%) | 5.4444 | 1.0402% |
| Continuous RSC / final | 12 | 0.500012 | 78/176 (44.32%) | 6/38 (15.79%) | 6.0278 | 1.0067% |
| Scheduled RSC / final | 12 | 0.501090 | 79/176 (44.89%) | 5/38 (13.16%) | 5.1667 | 1.0061% |

Mean reference foreground is 0.8946%. Component detection requires at least 10% overlap with a reference 3D component. The small-component cutoff is the training-derived 25th percentile, 24.5 resized voxels—not a clinical lesion-diameter definition. False positives include isolated single voxels. These definitions should accompany presentation of the numbers.

### Paired patient Dice differences

| Method minus control | Checkpoint | Mean difference | Exploratory patient-bootstrap 95% interval |
|---|---|---:|---|
| Continuous RSC | best | -0.008586 | [-0.026001, 0.005910] |
| Continuous RSC | final | +0.000176 | [-0.013268, 0.014818] |
| Scheduled RSC | best | 0.000000 | [0.000000, 0.000000] |
| Scheduled RSC | final | +0.001254 | [-0.005978, 0.008458] |

The zero interval for scheduled-best is a consequence of identical predictions, **not** precise evidence of a general absence of treatment effect. Other intervals include zero. Patient bootstrap here does not account for repeated checkpoint/hyperparameter selection or between-training-seed variation.

## Interpretation / 怎么解释

1. Continuous RSC's selected best checkpoint detects more reference components, but has lower Dice and more false positives than the selected control checkpoint. This is a trade-off, not an overall win.
2. The scheduled run's best checkpoint precedes the intervention. Its final advantage is only 0.001254 Dice (0.1254 percentage points), with an exploratory interval crossing zero.
3. All final Dice scores are below raw W0. More optimization did not produce a sustained validation improvement in this protocol. Overfitting or continuation hyperparameters are hypotheses, not a proven diagnosis.
4. The previously highlighted missed case **UMD_221129_008, slice 11** is still missed by all three models at best and final: TP=0, FN=270, FP=0. No method repaired this example. One visually selected case is not a population-level estimate.
5. One development fold/seed and repeated validation reuse do not establish clinical benefit, generalization, cancer detection or prevention. The task remains benign uterine-fibroid segmentation.

## Verification and saved outputs

- Both arms: 12 epochs × 291 updates. All 6,984 recovered common batches matched archived control inputs/targets/transforms/noise/gates; intended suppression schedules were checked separately.
- W0 parity, exact splits, train/validation cache hashes, source/config bindings, finite checkpoints/probabilities, frozen BN buffers, optimizer/RNG resume fields and checkpoint selection checked.
- Recomputed patient Dice, component detection, false positives, foreground burden and every displayed slice's pixel counts from saved probability arrays and reference masks.
- **4 checkpoints, 144 patient probability arrays, 3,296 input/GT/prediction/error montages** downloaded for the two recovery arms (best and final). Each arm's W&B training run has a table of all 824 best-checkpoint validation slices; both phases are available locally.
- **229 local tests passed**, 16 existing warnings; launch used the original 220-test review. Model/training source SHA remains `4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540`.
- Separate evidence: `run_outputs/remote/rsc_recovery_v2/RECOVERY_AUDIT.json`, SHA256 `f853e5bc61be1618dbe6154427bf8abc7370e06d2acff5bdfbba384749d67fcc`.
- Local dashboard: `run_outputs/dashboard/dist/index.html`, separate **RSC recovery v2** tab; historical, cancelled-parent and Kuba panes preserved. No public medical-image hosting. Summary publication uploads numerical curves/tables and audit evidence only, no new MRI images.

## Links

- [Audited comparison, curves and tables](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/7316eed660bd)
- [Continuous RSC training and qualitative table](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/d0egxgge)
- [Scheduled RSC training and qualitative table](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/ydx81luw)
- [Archived control](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/d9twb9ck)
- [Completed Modal recovery](https://modal.com/apps/elvayu20/main/ap-32oO1PfEHuRu1e5VSFPtw7)

## Next proposed matched experiment — NOT launched

First diagnose continuation over-training with a prespecified **learning-rate-only** comparison: the same raw W0, control model, no RSC, no other new augmentation, 12 equal-update epochs at 1e-4 versus 3e-5. Use the identical train/validation split, input streams, BN handling and evaluator; do not choose the result on test data. Prefer both arms in the same reviewed job if approved and within the remaining cap. Fix epoch-12 as the primary endpoint; report validation-selected best secondarily. This asks a narrower question than introducing a generator while the base continuation already degrades.

In parallel, audit training-case hard negatives and native-resolution label retention; review the missed-case boundary/sequence with a qualified reader before asserting an anatomical cause. High-resolution patches require GT-independent inference crops and matched low-resolution controls. No clinical claim from upsampling 256-cache images. No additional paid launch is authorized by this recovery monitor.

Counterfactual healthy-tissue generation remains quality-gated by plausible edits and equal-energy/location sham controls. Data-efficiency experiments must not start from W0 trained on the full UMD training set. These later research steps are **not completed** by the recovery.

## Budget and stopping

The recovery app ended normally at **16:16:53 Mountain, November 29**; launcher exit code 0. The authoritative ledger has **$29.833333 conservatively settled, $0 reserved, $10.166667 operating capacity remaining, plus the untouched $10 buffer** within the original $50 additional authorization. These are conservative ceilings, not a verified Modal invoice; do not equate them with the billing-screen balance.

No new paid job, no Git push, no modification to Kuba's code/W&B or shared input volume. The completed-job monitoring automation is removed at handoff; checkpoints and evidence remain available.
