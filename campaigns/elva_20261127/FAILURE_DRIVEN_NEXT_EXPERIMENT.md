# Failure-driven continuation — 2026-12-01 UTC

Latest user asks for actual qualitative dashboards, persistent low-Dice analysis,
all feasible Kuba stages, and frozen external inference. This supplements, not
overrides, the active native source freeze, scientific gates and cumulative cap.

## Completed in this continuation

- `run_outputs/qualitative_review_v1/dist/index.html`: 16 experiment/method
  entries, all36 validation patients, original saved best/final patient metrics;
  824 best slice views per entry and final views where available. Stage2 final
  has metrics only, not mislabeled best images. Prior atlas/Kuba panes preserved.
- Eight patients remain below0.2 for all listed pretrained continuation BEST
  results:008,122,146,177,255,269,246,082. This is a posthoc descriptive flag,
  not eight independent replications or a clinical threshold.
- Stage2control best original patientDice0.5324556, component84/176,
  small-voxel-proxy6/38 (TRAINq25=24.5resizedvoxels). Six patients have zero
  original Dice. 82/376 positive slices have no overlapping predicted pixels.
- Frozen local diagnostic at threshold0.5/.3/.1: meanDice.5324605/.5325881/.5301380;
  componentrecall.477273/.477273/.494318; FP/patient8.138889/9.527778/12.416667.
  Default remains0.5. Original CUDA metricFP8.111111 remains official; small
  MPS backend differences recorded. These are reused-validation diagnostics,
  not a selected new threshold or a new efficacy result.
- 008 has39/519voxel reference components; their10%-overlap score is only
  .00007446/.00027204. At0.1,008/122/255/269 stillDice0. This argues against
  a slight threshold miscalibration as the sole explanation, not proof of a
  specific anatomical cause. Some missed masks are rounded; shape alone is
  insufficient. 246 has8373FP voxels,8343 on annotated background; localization
  failure coexists with sensitivity failure.
- External: NEW12 FUAS patients002–013 /293T2WIJPEG slices inferred locally
  with frozenStage2control, MPS8.1sec, no optimizer/no new cloud paid job.
  Combined separate dashboard shows26uniquepatients/638slices including the
  prior14/345. EveryNPZ finite, rowpixelcounts/maxscores and montage sizes
  recomputed; exact-image duplication checked against prior reviewed batch.
  No fibroidGT means NO Dice/accuracy/recall. No MRI upload in this continuation.

## Next experiment order and reasons

Update05:52UTC: native-detail is now completed, audited and four actual checkpoints inspected. Both best and final are epoch12. Native-versus-reduced Dice delta+.0129376, exploratory paired95%interval[-.0224823,.0491675]; reference components92/176vs82/176, smallproxy4/25both, FP245.5833vs157.4167/patient. More native detail is not an established solution to persistent misses, and the many tiny FP components deserve error localization. Keep this native-grid result separate from resized-grid ranking.

The mandatory ordinary-Dropout baseline now precedes OPTIONAL MeanTeacher and any new loss paid study. This supersedes item5's lower priority below. New primitive/12real-loop tests are preparation only; onefixedp=.1versusp0 with sameW0/inputs/updates, no sweep or mixed loss intervention. Production/auditor/runtime review is still required. Cursor continues its isolated MT pipeline locally; no paidlaunch yet. New TRAIN-only texture diagnostic is reproducible but does not clear the counterfactual validity gate:8eligible/4excluded, dose-dependentcontrast, no independenthealthy-tissue review. See `COUNTERFACTUAL_TEXTURE_RESULTS.md` and `COMPLETION_PLAN.md`.

1. Finish current native-detail audit/settlement/checkpointinspection; it is
   already trained, never relaunch. Native and resized metrics are not matched.
2. Continue Cursor-owned MeanTeacher data isolation fixes and production
   preparation locally. No second paid job. A pseudo-label can repeat confident
   misses, so MeanTeacher is a label-efficiency question, not a guaranteed fix
   for these hard cases.
3. Prioritize a **TRAIN-only annotation/preprocessing review** of analogous
   small/elongated/low-contrast and uterine-wall/background-confused examples.
   Never move the eight validation cases into training or hard-mine their
   pixels. A radiologist must verify anatomy/FIGO and questionable labels;
   masks, proxy sizes and screenshots are not enough to infer clinical types.
4. Prepare a tightly matched loss-only contrast: BCE+Dice vs BCE+Tversky
   with explicitFPweight.3/FNweight.7, batch-globalreduction/smooth.5, nofocal
   exponent. `recall_loss_probe.py` implements an ISOLATED candidate; at.5/.5
   it exactly reproduces legacyDiceBCE(smooth1), including gradients. It is
   **not wired into production and not launched**. Same rawW0/freshoptimizer,
   BN/split/streams/augmentation/sampling/updates/lr/threshold across arms.
   Finalepoch12 primary, best secondary. Report pairedDice +componentrecall
   +smallproxy +FP/foreground. Higher recall with worseDice/FP is a tradeoff.
   Keep negative cases. Full loop/source/artifact/resource review and fresh
   ledger/app checks required; no paid launch approval from these primitives.
5. Close Kuba's remaining matchedDropout baseline gap using an independently
   reviewed one-factor design if capacity remains. Do not mix dropout and new
   loss in one arm. RSC schedule/data-budget baselines already completed.
6. Counterfactual-guided training still requires a redesigned TRAIN-only editor
   to beat location/energy-matched sham controls and preserve non-lesion tissue.
   PriorStage3Bnegative is a result; do not invent healthy-tissue credibility
   or mark Step4 completed. If validity cannot be established, report the gate.

## Literature and external-data screening (read 2026-12-01)

- Salehi et al., Tversky loss: https://arxiv.org/abs/1706.05721 . Motivates
  precision/recall-weighted overlap, not proof it improves this dataset.
- Abraham & Khan, Focal Tversky: https://arxiv.org/abs/1810.07842 . Separate
  future intervention; do not silently add attention architecture/focalgamma.
- FUAS: https://doi.org/10.6084/m9.figshare.32508117 , CC BY4.0. Local audited
  archive has20414JPEGs (7525T2WI), whereas metadata describes19820 frames;
  preserve this count discrepancy, do not silently identify the counts.
- UT-EndoMRIv2: https://zenodo.org/records/15750762 . Real pelvic MRI and doctor
  uterus/ovary/endometrioma labels, noncommercial scientific use/citation.
  These are NOT fibroid masks; an anatomy dataset is not a valid fibroidDice
  reference. No full8GBdownload or inference claimed in this continuation.
- FGAS: https://www.nature.com/articles/s41746-026-02780-6 . Public dataset is
  existingUMD; Tongren620patient cohort is nonpublic/request-only. No contact
  or access grant fabricated.
- SynthUterusROI: https://zenodo.org/records/18297879 . Synthetic96x96ROIs,
  clinician realism/orientation labels, not real external fibroidGT. Excluded
  from clinical/external efficacy evidence.

Budget remains100total/90operating/10buffer. Current native reservation leaves
6operating capacity. Conservative allocation is not a bill. No new numeric
authority, no Git push, no Kuba/shared-input modification.
