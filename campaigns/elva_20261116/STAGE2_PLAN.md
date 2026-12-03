# Stage 2 — controlled channel-RSC-inspired segmentation pilot

Read the shared rules in `CURSOR_NEXT_STEPS.md`, `BN_RESULTS.md`, and `PAPER_TO_EXPERIMENT.md`. This plan supersedes the provisional Stage-2 normalization policy. Implement/test first; stop for independent review before paid launch. Do not change/relaunch completed Stage 1 or old pilot outputs.

## Scientific question

With normalization running buffers controlled and a gentler continuation rate, does correct-class-gradient channel suppression improve segmentation over matched continuation and random suppression? The prior failure partly depended on normalization statistics. This pilot tests an adapted RSC mechanism, not clinical utility or an exact paper reproduction.

References: https://arxiv.org/html/2007.02454v1 section 3.3 and https://github.com/DeLightCMU/RSC . The paper describes both spatial/channel variants and a random batch-percentage variant. Its released classifier also has a probability-drop sample gate; that gate is NOT the variant selected here.

## Locked comparison

One fold (0), seed 0, one adjacent input slice, standard U-Net. Load 204 train and 36 validation cases only; assert disjointness with the 60 test IDs without loading their data. Each arm independently loads the ORIGINAL immutable W0 SHA256 `b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3` and fresh AdamW. Never continue from A/B/C.

All arms: 12 epochs, lr=1e-4, weight_decay=1e-4, batch16, same existing augmentations, FP32, same data shuffle/augmentation stream, no early stopping, no scheduler. Freeze every BN running mean/variance/counter at W0 values throughout training AND evaluation; BN affine weights/biases remain trainable. Restore mixed train/eval modes precisely after scoring. No post-hoc recalibration or new normalization architecture in this pilot.

1. `control`: no feature suppression.
2. `random5`: per-example random channel mask, exactly round(.05*C) channels (13/256); no inverse-keep scaling.
3. `rsc5`: per-example highest signed-gradient channel mask, same number and shape.

Both masking arms apply their intervention to exactly floor(.5*B) randomly selected images per minibatch, with the SAME selected image indices across these arms. This is a predeclared random batch-percentage variant, not the released probability-drop gate. Use dedicated/stateless random streams indexed by seed/epoch/batch so mask draws cannot change data augmentation/shuffle randomness. Unselected examples stay unchanged. Baseline receives identical images/targets/order. Log realized mask fractions.

## Dense correct-class score

For image i, let z be output logits and y the binary target. Compute S_i as the average, over classes actually present, of mean(z on y=1) and mean(-z on y=0). Safely omit an absent class; do not divide by zero. Differentiate sum_i S_i w.r.t. a detached bottleneck copy, with detached skip tensors. Spatial-average the **signed gradients** independently for each image, then mute highest-score channels. Do not use abs(feature*loss-gradient), global batch-shared rankings, or validation labels for masks. Scoring temporarily uses eval mode, preserves BN buffers and each module's prior mode, uses autograd.grad only for bottleneck, and does not accumulate parameter .grad. Apply detached masks to live features for the ordinary BCE+Dice training update. Suppression is disabled for all inference, including validation.

## Implementation and reproducibility

Prefer narrowly scoped new modules/opt-in arguments over copying the entire trainer. Keep all existing defaults and completed-pilot behavior unchanged. Identity must encode score type, mask granularity, batch gate, frozen-BN policy, normalization source SHA, seed, learning rate, epochs, splits, source+dirty hash and dataset fingerprint. New outputs only under `/runs/elva_campaign_20261116/rsc5_frozenbn_v1/` in Elva's output volume.

Evaluate raw W0 epoch zero in every arm and require Dice .5170988943 within 1e-4 plus finite metrics. W0 MUST be eligible for `best.pt` (save it before epoch 1); report best-including-W0 and final-epoch results separately. Save complete resumable last checkpoints: optimizer, RNG, loader generator, mask stream state/definition, epoch, best metrics, identities and W&B ID. Reject mismatched resumes or overwrites. Persist results before attempting optional W&B media uploads; logging failure must not erase metrics/checkpoints.

Tests: analytical signed-score gradients including all-background/all-foreground; exact per-example drop count and sample count; shared selection across random/RSC; zero-ratio identity; evaluation no-op; all BN buffers unchanged after full optimizer step; affine parameters trainable; no scorer parameter-gradient pollution; restoration of mixed modes on errors; matching shuffle/augmentation despite mask randomness; W0 eligible as best; resume identity/stream consistency; finite metric guards; unchanged old baseline tests. Synthetic local smoke test all 3 arms; no paid launch yet.

## Evaluation and W&B

Use Elva entity/project only. Group `elva_20261116_rsc5_frozenbn_v1`. Log common epoch-based `train/loss`, `val/loss`, `val/dice`, `best/val_dice`, mask stats and timing for comparable graphs. At best/final, report patient Dice, lesion recall, train-derived small-voxel-proxy recall, FP/patient at threshold .5, plus patient foreground fraction and fixed same-patient overlays. Preserve per-patient records. Optional fixed threshold grid [.1,.3,.5,.7,.9,.99] yields exploratory recall-versus-FP tables; do not tune outer test or declare high recall alone a win. The existing any-overlap FP metric can hide merged/overlarge predictions, so inspect Dice and foreground burden too.

## Launcher and stop conditions

Separate A10G launcher, three arms SEQUENTIALLY in one bounded call, 5400-second hard timeout + <=300 startup, cpu=(4,4), memory=(16384,16384), max_containers=1, retries=0. Same persistent $40 operating ledger, $10 buffer; current charge $8.333333 and no open reservations. Reserve full 5700s at conservative $2/h = $3.166667 before work. Require existing ledger, valid source/digest, no open reservation/duplicate job/output root. Do not reset caps. Verify app list before launch. Commit new output volume after each completed arm and on ordinary failure, never input volume. Preserve partial checkpoints if interrupted. No automatic sweeps/retries or extra folds. Stop after pilot results for review.

Deliver implementation, tests and exact launch command for review. Do not begin Stage 3. Keep code, instructions, experiment evidence and conclusions distinct; a negative result is valid.
