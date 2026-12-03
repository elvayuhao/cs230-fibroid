# Paper-to-experiment mapping

Reviewed 2026-11-16. These are research adaptations, not clinical tools or exact paper replications.

## Representation Self-Challenging (RSC)

- Paper: https://arxiv.org/html/2007.02454v1 (ECCV 2020), especially sections 3.1 and 3.3.
- Official implementation: https://github.com/DeLightCMU/RSC
- Reviewed source: https://raw.githubusercontent.com/DeLightCMU/RSC/master/Domain_Generalization/models/resnet.py

The paper differentiates the ground-truth class score with respect to convolutional features and mutes high-gradient features during training. Its channel variant spatially averages signed gradients per sample. Its batch-percentage variants leave some samples unchanged. The official classification code also selects samples according to the reduction in correct-class probability after masking; this is not identical to every variant described in the paper.

Our completed pilot instead used a batch-shared absolute activation-times-loss-gradient score, a fixed 25% channel mask, and no sample gate. It should be called importance suppression, not an exact RSC reproduction. Its negative result does not refute RSC.

The next training experiment should use a clearly named **channel-RSC-inspired binary-segmentation adaptation**: per-image signed correct-class logit score, spatially pooled gradients, smaller 5% channel removal and a documented batch-selection rule. Class-balanced foreground/background scoring is our adaptation to dense, imbalanced segmentation. Random suppression must match mask granularity and sample fraction. All arms start from the same W0 and share optimization/evaluation settings. The official classifier has no U-Net decoder after the feature intervention, so decoder BatchNorm behavior needs separate testing here.

## BatchNorm recomputation diagnostic

- Reference: PyTorch 2.5.1 `torch.optim.swa_utils.update_bn`, https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/swa_utils.py
- Checked against the locally installed implementation.

Borrow only its one-pass running-statistics recomputation mechanism, not SWA parameter averaging. Our diagnostic keeps all parameters fixed, leaves non-BN modules in evaluation mode, uses training images only, and evaluates the same held-out validation patients before and after. Cumulative averaging gives equal weight to batches, including the smaller final batch; this is not an exact pooled-voxel variance estimator. Improvement after this intervention would support a normalization-mismatch contribution, not demonstrate that the suppression training method is superior.

## CF-Seg

- Paper: https://arxiv.org/html/2506.16213v1
- Official code: https://github.com/biomedia-mira/CF-Seg

CF-Seg removes disease appearance using an HVAE-based structural causal model to help anatomical segmentation in chest X-rays. Our target is the fibroid itself in MRI. Removing the target and retaining its original segmentation label is not a straightforward application of that method.

A later MRI adaptation needs training-only, lesion-masked reconstruction; sham edits; preservation of non-edited anatomy; and checks for artifacts. A reconstructed region is hypothetical, not verified healthy tissue. Training ground-truth masks cannot be assumed available at validation/test inference. First investigate whether counterfactual sensitivity helps protect lesion-relevant features, using matched random and non-counterfactual controls. Generation should not precede basic failure diagnosis and a stable controlled baseline.

## Decision order

1. Complete training-only normalization diagnostic on W0/A/B/C.
2. Inspect paired patient metrics and immutable-weight audits.
3. Pre-specify the lower-rate matched control/random/RSC-inspired pilot and normalization policy.
4. Run sequentially with equal epochs and W0 eligible as a checkpoint; report final and selected results separately.
5. Only then consider MRI counterfactual quality-control experiments. Additional folds/seeds and an untouched test evaluation are required before a generalization claim.
