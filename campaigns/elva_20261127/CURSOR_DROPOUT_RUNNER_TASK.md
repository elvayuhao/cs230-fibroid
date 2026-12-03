# Next Cursor task — ordinary Dropout training loop, local preparation only

Begin ONLY after Main explicitly accepts/releases the MeanTeacher pipeline
lease. This is the next mandatory Kuba gap, ahead of optional paid MeanTeacher.
Work only in this checkout/branch. No network, Modal/W&B calls, Git operations,
security-setting changes, package installs, real patient data or paid job.
Use ONLY `.conda-env/bin/python` for Python, including read-only import probes;
no system `python3`. Keep execution inside the exact own checkout.

## Exclusive new-file lease

1. NEW `campaigns/elva_20261127/dropout_runner.py`
2. NEW `tests/test_dropout_runner.py`
3. NEW `campaigns/elva_20261127/CURSOR_DROPOUT_RUNNER_PROGRESS.md`

Unique JUnit reports under this campaign's run_outputs are allowed. Everything
else, especially all fibroid files, `matched_dropout.py`, completed launch-bound
files, MeanTeacher helpers, dashboards, STATE and this task file, is read-only.
If a read-only helper blocks integration, preserve a failing regression and
report the exact issue instead of editing it or weakening a guard.

## Read before implementation

COMPLETION_PLAN.md, matched_dropout.py and its real-loop tests;
fibroid/paired_continuation.py (reference loop/streams), continuation.py
(evaluate/export), frozen_bn.py, model.py and train.py RNG helpers.
Read lr_runner_v2.py for preserved-parent stream bindings, not monkeypatching.

## Scientific contract

Two new sequential arms: `control` p=0 and `ordinary_dropout` p=.1; fixed
elementwise inverted dropout after EVERY standard-UNet ReLU, private keyed
CPU Bernoulli masks from matched_dropout.py. This is NOT channel Dropout2d,
NOT bottleneck-only RSC, and NOT a matched attribution-ranking contrast.
Report differences of placement/cardinality/scaling explicitly; no combined
loss or other intervention. No sweep. Original raw W0, fresh AdamW each arm,
frozen BN running buffers, trainable affine. All ordinary supervised inputs,
targets, augmentation, selected samples, update counts and evaluation match.

Production config fixes fold0/seed0, 204 TRAIN /36 validation /60 unopened test,
12 epochs x291updates, batch16, lr/wd1e-4, channels32/64/128/256, threshold.5,
one resized256x256 slice. Best W0/epoch0 is eligible, final12 is primary.
No pretrained-full-data label-efficiency claim. No actual job from this module.

## Implement actual loop and output evidence

- Pure copied config builder from a reviewed parent control config; only
  explicit identity/dropout metadata differ. Validate immutable source/W0,
  environment/compute, cache inventory and disjoint split/membership.
  Distinguish tiny synthetic CPU fixtures from production in configs/results.
- Use exact `UNet(1, variant='standard')` and strict load of W0['model']; do
  NOT use `p.load_w0`, which expects AnatomyUNet's extra auxiliary keys.
  Check the p=0 ordinary UNet main outputs against the archived-style control
  in real synthetic tests. No auxiliary head, suppression or monkeypatching.
- Before any owned output, sink/model/optimizer, replay ALL parent batches
  with p.batches and compare the full common input records (training additions
  suppression_active/stats are explicitly separate). Exact count/epoch/step,
  target/noise/augmentation hashes. Reject missing/extra/mismatched evidence.
  Recheck each actual training batch before its optimizer update.
- Fail closed on any existing output path (even empty/dangling symlink),
  initialization/source/config/stream drift, unexpected geometry/target,
  nonfinite weights/gradients/logits/loss, BN buffer movement or wrong updates.
  Every training forward uses one MatchedDropout.batch context. Persist ALL
  layer names/shapes/seed/drop counts/mask hashes with each batch, plus normal
  common stream fingerprints. Do not save dense masks as huge artifact arrays.
- Preserve caller Python/NumPy/Torch/CUDA RNG; isolate sink initialization,
  logging and finish. No hidden logger randomness may change weights/masks.
  NullSink default for local offline tests; injected real sink may network,
  so do not falsely claim no network irrespective of sink.
- Real DiceBCELoss/backward/AdamW. Reuse read-only evaluation and full
  best/final qualitative exports (every validation slice +probability volume).
  Write epoch0/history/per-epoch reports, best.pt and last.pt with model,
  optimizer, RNG, config, exact update/best epoch, frozen BN and stream hash.
  Include honest measured train/eval/export/mask bookkeeping timing; tiny CPU
  fixtures are NOT production resource estimates or an allowed launch reserve.
- TRAINING_COMPLETE/COMPLETE only represent completed arm output, never
  study acceptance. No AUDIT_PASSED/production launch marker. On failure
  preserve all evidence and record FAILED only in the directory this call
  created. No retry/resume and no deletion. Full independent auditor and
  bounded production wrapper/launcher will be separately implemented/reviewed.

## Tests and handoff

Actual small CPU models/cases and 2epochs x2updates per arm, with offline sink.
Verify exact W0/eval parity, common stream equality, distinct p=.1 masks,
independent deterministic mask replay, parameter changes and optimizer counts,
frozen BN/trainable affine, complete checkpoint/probability/montage exports,
best epoch0 eligibility, strict eval(no dropout), sink RNG independence and
caller RNG preservation. Reject duplicated output/config/hash/split/stream
drift before optimizer, preserve failure artifacts, never access test pixels.
Use invalid sentinel test files and no real patient data.

Run new tests plus matched_dropout and existing relevant paired-loop tests to
new unique JUnit filenames. Record exact hashes/test counts and remaining
production/auditor/resource/budget gates. Then hand back for independent review.
No paid launch is authorized. Same ledger is84settled/0reserved, only6USD
operating capacity; do not automatically consume the10USDbuffer or new cap.
