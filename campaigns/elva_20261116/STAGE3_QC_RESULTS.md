# Stage 3A: local audit complete; improve the controls before more training

Completed 2026-11-17. **Engineering/QC checks passed; the scientific gate for protected-suppression training is on hold.** The same-shape non-lesion edits were systematically weaker than the lesion edits. Therefore the current feature differences cannot separate lesion sensitivity from generic perturbation magnitude. No new model was trained and no validation Dice improvement is claimed.

[Verified W&B analysis](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/rl7crvsw) contains the per-patient tables, diagnostic dashboard, all 12 shared-scale zoom panels and an audit-summary artifact. Original training runs were not changed.

## What actually ran

- Cursor implemented new, separate `fibroid/qc_*.py` modules and tests. Supervisor reviewed corrections, independently reran **74 tests (all passed)**, then authorized exactly one local CPU `python -m fibroid.qc_audit` run through Cursor.
- Fixed first 24 sorted fold-0 TRAIN IDs; inspection stopped after **15 considered / 12 eligible / 3 excluded**, as planned. Nine cached candidate patients were not inspected after reaching the cap. One selected 2D component per patient, observed areas 9–181 pixels; not a clinically defined small-fibroid cohort.
- Excluded UMD_221129_011 and _016 for no component within the predeclared area limits; _014 had no eligible component under the ring/sham constraints. No rules were relaxed and no prediction-based selection was used.
- Same immutable raw W0, standard one-channel U-Net in eval mode, no optimizer. Two local edit constructions: uterine-wall-ring median fill and 200-iteration harmonic fill. Each lesion support had three exact-shape translated shams inside labeled uterine wall, >3 pixels from any myoma. All pixels outside each support remained exactly unchanged.
- RSC ranking and original-image ablation used **all myoma pixels on the slice**, not just the selected edit component. Lesion/sham image edits were used for feature sensitivity only, never scored against the original mask as a segmentation-efficacy experiment.
- Split metadata remained 204 training / 36 validation / 60 test. **No validation or test pixel arrays were opened in Stage 3A.**

## Independent verification

`analyze_stage3_qc.py` independently checked source archive/W0/folds hashes, original slices/labels, full-myoma target, support translations, clearance/rings, finite and bounded outputs, exact exterior preservation, saved difference maps, RMS edit energy and adjacent-pixel boundary discontinuities. It recomputed **108 full model forwards** (12 original + 96 edited images), capturing bottleneck activations via a forward hook rather than relying on the audit's custom encoder path. All saved raw/normalized sensitivity vectors matched. Model weights/BN stayed unchanged and no parameter gradients accumulated. Original clean scores/soft Dice matched independently recomputed values. Original ablation deltas are runner outputs covered by its tests/state guards, not a separate independent reimplementation of every ablation.

All 12 zoom panels were visually inspected with a common within-patient image scale and symmetric difference scale. Median filling visibly produces flat patches; harmonic filling is smoother but also removes texture and depends on boundary intensity. Neither is a learned generative model, verified healthy anatomy, or a validated causal intervention. The largest selected support (_021) makes these patch/texture limitations especially visible. Smaller supports can be subtle, which does not establish medical plausibility.

## Descriptive results

RMS energy is computed inside the equal-area support. Ratios below compare a lesion edit with the median of its three sham edit energies; aggregate medians are across the 12 patients.

| Diagnostic | Ring-median fill | Harmonic fill |
|---|---:|---:|
| Median lesion/sham RMS energy ratio | **1.991×** | **2.627×** |
| Range of that ratio | 1.018–5.494× | 1.400–4.969× |
| Patients with positive mean raw lesion-minus-sham feature contrast | 7/12 | 10/12 |
| Mean RSC13 overlap with top13 raw-contrast channels | 1.583/13 | 1.250/13 |
| Mean overlap after activation normalization | 1.083/13 | 1.333/13 |
| Near-zero channel denominators under the predeclared flag | 0 | 0 |
| Across-patient Spearman: energy ratio vs mean raw contrast | 0.783 | 0.357 |

The energy ratios exceed 1 in every selected patient under both constructions. The correlations are descriptive, post-run diagnostics on a tiny selected sample, not significance tests or proof that magnitude explains everything.

Across the two editing methods, median per-patient channel-rank Spearman correlation was **0.824**, and median overlap between their top13 raw-contrast sets was **7.5 channels**. This suggests some construction agreement, but both methods share masks/boundaries and the amplitude confound; it is not independent causal evidence. RSC overlaps are limited in absolute terms. The uniform-set expected overlap 13²/256 = 0.660 is a descriptive reference, not a valid significance test for dependent learned channels.

On ORIGINAL training slices, median soft-Dice change from masking RSC13 was **−0.0000432**; median change for the within-patient mean of three fixed random13 masks was **−0.0000139**. Most changes were tiny; patient _005 had a larger decrease (RSC −0.00480, random mean −0.01978). These are inference-time bottleneck ablations on W0, not training gains. Clean skip pathways remain, and small original soft-Dice changes do not establish why Stage2 training failed.

## Decision and next experiment

**Keep Stage2 control epoch8 as the current pilot baseline** (validation patient Dice 0.53246). Stage3A supplies no replacement checkpoint.

Before training a lesion-evidence-protected model, repeat a bounded **local amplitude-matched sensitivity diagnostic** on these same patients, W0, supports and saved edits. Downscale all four perturbations to the smallest within-case/method RMS energy; do not amplify shams. Compare a predeclared 0.25/0.5/1.0 dose ladder with unchanged exterior pixels. These become partial perturbations, not complete lesion removal. Inspect boundary/texture differences and effect magnitude, report raw and normalized responses, and retain every dose/patient rather than picking favorable results. Exact next-step specification: `STAGE3B_NEXT_PROMPT.md` (**prepared, not executed**).

Even energy matching cannot equate tissue context, direction, texture or anatomical plausibility. If contrasts remain artifact-sensitive, revise the editing method or obtain domain-expert feedback before protected-suppression training. Any subsequent training comparison must be separately fixed and reviewed, preserve control/random/RSC/sham-guided comparators, and use no validation labels at inference. No novelty, clinical benefit, cancer-prevention or generalization claim follows from these diagnostics.

## Files, provenance and budget

- Raw audit: `run_outputs/stage3_qc_v1/audit/`; preserved, no overwrites.
- Independent evidence/plots/publication receipt: `run_outputs/stage3_qc_v1/independent_analysis/`.
- Raw W0 SHA256: `b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3`.
- Folds SHA256: `c5d025bf53c2dec8f0af4ac7a29b568616f795310a4606f7d7b2e08b33961a4b`; split hash `2c2fbd385c44bd6b`.
- Launch source commit `5fa7f8f888c9cc51bee53bf05db074dfe2749a4e`; dirty digest `463fc706023dbfea`. The analysis script/reports were added afterwards and are not part of this launch digest.
- All nine legacy source SHA snapshots remained unchanged before launch; full test suite and diff check passed. Existing user edits were preserved. No Git push or commit.
- **No new paid GPU computation or Modal app.** Final app listing shows only the stopped Stage2 app with zero tasks. Stage2 settled budget snapshot remains $11.50 conservative charge, no open reservations, $28.50 operating capacity plus $10 buffer. These are conservative accounting figures, not a fresh invoice; existing storage/transfer costs are not asserted to be zero.
- Only Elva's repo/artifacts/W&B were modified. Kuba's repo/W&B, original training runs, checkpoints and shared input volume were not changed. Existing Stage2 monitor remains paused; no additional work is scheduled.

## 中文总结

已经完成12位训练患者的图像编辑和特征检查，代码与数据安全检查通过。但暂时**不能说反事实方法有效，也不能说模型变好了**：病灶位置的图像改动比正常组织对照大约强2–2.6倍，模型的反应可能只是因为“改得更多”，而不是学到了病灶的本质。下一步应先把两边改动强度配平，再观察特征变化；目前不值得直接花钱训练更复杂的生成模型。已有最好的对照模型仍然保留，所有负结果也完整记录。
