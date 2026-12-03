# Learning-rate diagnostic v2 — accepted validation results

Both sequential arms completed 12 epochs × 291 updates from identical raw W0, with fresh AdamW, weight decay1e-4, frozen W0 BN buffers/trainable affine, one input slice and threshold0.5. Only learning rate differed. Same204 training/36 validation/60 unopened outer-test patients; all6,984 saved minibatches matched the archived control, including augmented input streams. App `ap-eVRM8LGVyGnWZRm8TriABu` stopped normally at13:13:45PST on30November2026.

Independent artifact audit passed: `run_outputs/remote/lr_diagnostic_v2/LR_AUDIT.json`, SHA256 `86c97bc6ddf1c11fea59e5651155ceece2dca27c4c1fcedb533a0a874ec66a4a`. Checks covered source/W0/split/cache bindings, complete epochs, optimizer configuration, frozen BN, finite weights and metrics, resume provenance, recomputed patient metrics from all144 probability volumes, and all3,296 input/GT/prediction/error slice montages. All four best/final checkpoints are retained. Cancelled parent and failed LRv1 remain separate and unchanged.

## Results

Final epoch12 was prespecified as primary; validation-best is secondary. Raw W0 patient-mean Dice was0.5170988943 in both arms.

| Learning rate / checkpoint | Patient-mean Dice | Component recall | Small-voxel-proxy recall | FP/patient | Predicted foreground fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1e-4 / final12 |0.499836|76/176 (43.18%)|5/38 (13.16%)|5.4444|0.0104021|
| 3e-5 / final12 |0.516454|82/176 (46.59%)|8/38 (21.05%)|5.7778|0.0100647|
| 1e-4 / best3 |0.528682|77/176 (43.75%)|6/38 (15.79%)|5.2500|0.0095924|
| 3e-5 / best3 |0.527103|79/176 (44.89%)|8/38 (21.05%)|5.1389|0.0097767|

GT foreground fraction averaged0.0089461. Components are detected when at least10% of their GT voxels overlap predictions; false-positive components include isolated voxels. The small proxy uses the TRAIN-derived Q25 cutoff24.5 resized-grid voxels, not a clinically meaningful diameter or volume threshold. These are segmentation diagnostics, not a clinical sensitivity study.

The paired final Dice difference (3e-5 minus1e-4) was **+0.016618**, exploratory patient-bootstrap95% interval **[-0.010441,+0.050698]**. Eighteen patients improved,13 worsened and5 tied. Best-checkpoint difference was **-0.001580**, interval **[-0.008794,+0.005747]**;15 improved,15 worsened,6 tied. The intervals do not adjust for repeated validation-driven method development.

## Interpretation

Lower LR reduced late-training Dice degradation in this particular pilot, but the paired interval includes zero and FP/patient increased at the final checkpoint. Its final Dice is still slightly below raw W0, and neither arm's final checkpoint beats its own epoch3 best. Thus lower LR is a diagnostic lead, not an established robust improvement. This does not prove that learning rate is the sole cause of missed lesions or that additional epochs will help. No outer test was opened and there is no new clinical or external-generalization evidence.

The known difficult example `UMD_221129_008`,slice11 remains missed in all four checkpoint outputs:TP0/FN270/FP0. It is not rescued by this learning-rate change. Inspect the complete36-patient/824-slice sets rather than using this one image as an aggregate performance estimate. The local dashboard's Learning rate tab lets the viewer retain the same patient and slice while changing arm/checkpoint.

## Where to inspect

- [LR1e-4 training run](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/o4gln8zq)
- [LR3e-5 training run](https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/8m31ia5o)
- Numerical comparison URL is recorded in `run_outputs/remote/lr_diagnostic_v2/publication.json` after verified publication.
- Local viewer: `run_outputs/dashboard/dist/index.html` → Learning rate. Best AND final inputs/GT/predictions/errors are local; no public MRI hosting.

## Budget and next stage

The SAME cumulative authorized100USD ledger has conservatively settled37.166667USD, no LR reservation remaining,52.833333USD operating capacity and10USD buffer. These are reserved-ceiling campaign estimates, not an invoice or provider-credit balance. No additional budget increase is assumed.

Next is the reviewed random-initialization21/51/102/204-patient label-budget baseline, not another LR sweep. It cannot reuse full-data W0 for label-efficiency claims. Native-detail patches follow only after full implementation/review and raw-label/GT-independent inference checks. Counterfactual protected suppression remains validity-gated by the prior negative sham-controlled diagnostic.
