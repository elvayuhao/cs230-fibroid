# Optional Mean Teacher — local primitives, not launch approval

Prepared 1 December 2026 UTC while native_detail_v1 remains active. No new
Modal call, W&B run, real-patient training or efficacy result. Active native
execution files and original fibroid source remain unchanged.

## Method and adaptations

The primary reference is Tarvainen and Valpola, **Mean teachers are better role
models: Weight-averaged consistency targets improve semi-supervised deep learning
results**, NeurIPS 2017, https://arxiv.org/abs/1703.01780 . The authors describe
a student trained with supervised and consistency losses, with teacher parameters
updated by an exponential moving average. Their original implementation and
training advice are at https://github.com/CuriousAI/mean-teacher ; inspected
https://raw.githubusercontent.com/CuriousAI/mean-teacher/master/pytorch/main.py .
These sources do not establish effectiveness on fibroid MRI.

`mean_teacher_core.py` is a new, isolated implementation of preparation primitives:

- Require an exact disjoint partition of TRAIN into labeled and unused/unlabeled
  IDs, before opening files. The unused-TRAIN loader decodes **only image**, never
  mask, labels, myoma or voxel metadata. It verifies the archived NPZ checksum
  before/after loading; this reads opaque compressed label bytes for integrity
  but never deserializes labels. Validation/test paths are never opened here.
- Deep-copy the student into a gradient-disabled, eval-mode teacher. After each
  optimizer update, average learned parameters with effective decay
  `min(0.999, 1 - 1/(completed_updates + 1))`; copy student buffers explicitly.
- Student BN statistics update only on the supervised labeled forward. During
  the additional unlabeled forward, temporarily use existing BN running stats
  while allowing affine gradients, restoring prior modes even on exceptions.
  Teacher BN buffers are copied from the student after the update. This is our
  deliberate BN-control adaptation, **not** the authors' original train-mode
  teacher policy. It avoids attributing extra BN updates to consistency learning.
- Teacher/student share an image-only mild affine transform (up to10degrees,
  scale0.9–1.1, normalized shifts within0.1), then receive independent brightness,
  contrast and Gaussian noise. Private CPU generators isolate RNG; predictions
  share coordinates without an approximate inverse warp. No90degree MRI rotation.
- Binary soft-target sigmoid-MSE, detached teacher probabilities, confidence
  threshold0.8, safely zero loss for no confident pixels. Log accepted foreground
  and background counts and teacher foreground fraction. Confidence masking is
  a project adaptation; high confidence does **not** prove label correctness.

## Tests and limits

Initial27new tests passed. After mild-affine and BN/parity refinements, **36tests
passed**:29new Mean Teacher tests plus7existing real efficiency-runner tests.
This is not a full-suite rerun and does not replace native launch's517tests.
JUnit: `run_outputs/mean_teacher_core_preparation_v2_tests.xml`.

Tests include an NPZ with an intentionally non-decodable object-mask and a guard
on every decoded key; invalid/overlapping/held-out IDs; changed archive hash;
symlink escape; NaN images; real student optimizer updates with EMA arithmetic;
no teacher gradient; unchanged unlabeled BN buffers; exception mode restoration;
rejection of invalid states before teacher mutation; isolated/deterministic image
views; detached/empty consistency; and **three exact zero-consistency-weight
updates matching supervised model, BN and AdamW optimizer states**.

Bindings at preparation:

- Core SHA256: `2cc1d74dfd7494028101f285a2aa7a2a483666867e57f33b81ec3a91fd752ec9`
- Tests SHA256: `0596a02e4b73da5d08206026ad90825f6e696598b14749c28d1e50a5012b5631`
- JUnit SHA256: `b1d8e8e9abec4014a8fd5fa67efe75997d6897c042f9603f26ec0c9c6b2f1ea5`

These checks use synthetic arrays and tiny local networks. They do not verify
real cloud loading, cross-platform initialization, a complete training loop,
checkpoint resume, cloud resources, full output coverage or scientific efficacy.

## Supervisor preprocessing inspection while Cursor implements the runner

Unchanged `fibroid/data.py` SHA256
`ed791c5d57dd8a479edb9e2cecca81125589e8b63bda0362c600631f919a2f95`
clips image-only0.5/99.5percentiles, normalizes by image mean/std, transposes
and resizes the entire image. Its image branch contains no annotation-based
crop, lesion selection or normalization. **Four additional synthetic tests
passed separately**, JUnit `run_outputs/unlabeled_preprocessing_independence_tests.xml`
SHA`a788a5c079aca285d462482eb446cb145274e038a36121ea3739c7118489aa55`.
At three resize sizes, all-zero, all-myoma and mixed-valid annotation arrays
produced exactly identical image tensors. Invalid mask values still correctly
fail historical cache construction. No real patients were loaded in this check.

Limit: original cache construction reads/validates annotations and the fixed
benchmark folds were originally stratified by annotated lesion burden. This is
withholding labels in an already annotated research dataset, NOT evidence that
the entire acquisition/curation process was label-free. The new unused-TRAIN
loader avoids decoding annotations during training; a production wrapper still
must bind actual cloud cache hashes and all future accesses. This source test
does not replace that production data gate or change the existing split.

Read-only accepted25% config confirms51labeled/153unused/36validation/60test,
random initial tensor SHA
`bce29134e357eafc9293d460ce3691f2a7a07a58baf0f9714f1c258a7a63b721`,
AdamWlr1e-3/wd1e-4, batch16,12x291updates. Native and historical sources remain
unchanged; no paid launch, real-data model training or label-efficiency claim.

## Cursor runner handoff and separate local review — 1 December 03:03 UTC

Cursor implemented the isolated `mean_teacher_runner.py`, runner tests and its
progress note, then stopped. Supervisor inspected the actual source, added
adversarial tests, and ran a separate test process. This is separate assistant
review, not independent human or medical review. No real patient training,
W&B creation or paid cloud job occurred.

**104 focused tests passed**, zero failures/errors/skips,3.65seconds:83local
MeanTeacher/core/efficiency/preprocessing tests plus21native-dashboard guards.
The actual loop tests cover nonzero consistency gradients, common labeled
streams, student/teacher/optimizer resume parity, Python/Torch/NumPy RNG,
logging failure isolation, epoch-zero best eligibility, no unlabeled masks,
and refusal of malformed resume artifacts before existing bytes change.
Final validation of this local runner is not a full production launch suite.

An initial additional review caught3failures: changed manifest forward counters
were accepted despite valid original history. These failures are retained in
`run_outputs/mean_teacher_counter_provenance_v1_tests.xml`. The repair recomputes
exact cumulative counts from validated per-epoch history and actual active-stream
flags, checks each manifest snapshot/top-level count before mutation, and keeps
control/zero-consistency counts at zero. Earlier failures remain preserved too.

- Runner SHA256: `34965c08267e2ba8f5ef05df8595b4f42b7ef3bf3095ace399b9d3eed82574c0`
- Runner tests SHA256: `fc399aca74b5652f2db2fa14dd2d7c6d420ead0859fbefbe455df92e4a8f8eaf`
- Supervisor tests SHA256: `a57fe8610fa20dab0fe2b64b74b604cc1764f606eb22ebb8f072d2de41b40ff7`
- JUnit: `run_outputs/mean_teacher_independent_review_20261201T0303_tests.xml`
- JUnit SHA256: `683e18e143e80b5219b89a6ae86c7eac201e39335d58e59ae1f333436e571aa6`

Cursor is now idle and its temporary exclusive editing scope is released.
The active native production source was not changed. Production-specific
wrapper, artifact auditor, raw/cache/init/split binding, bounded resource review
and actual private W&B sink remain missing. Do not treat NullSink or a synthetic
pass as paid-launch approval.

## Remaining requirements before any paid pilot

1. Finish/settle/audit the currently active native-detail experiment first.
2. Bind the exact51labeled/153unused TRAIN partition from the accepted25% baseline,
   the baseline's same random initialization (not full-dataW0), labeled sample and
   augmentation streams, normal supervised BN, AdamWlr1e-3/wd1e-4, batch16 and
   12x291updates. Verify preprocessing uses no hidden label-derived image crop or
   normalization. The current primitive alone is NOT this binding.
3. Integrate the locally tested paired supervised control and consistency loop, deterministic
   unused-TRAIN image sampling, predefined consistency ramp-up/weight, RNG- and
   logging-isolation, student+teacher+optimizer+RNG resume, all provenance and
   fail-closed membership checks into the production entrypoint. Exact runtime replay against the previously
   audited baseline is required; do not claim matching from a shared seed alone.
4. Primary comparison: final student vs matched final supervised student. If EMA
   teacher inference is also reported, keep it secondary and include an EMA-only
   supervised comparator or explicitly separate the extra averaging intervention.
   Equal optimizer updates do not imply equal FLOPs: disclose extra student and
   teacher forwards and their runtime. No silent validation-based hyperparameter
   selection, threshold rescue, foreground-collapse tuning or test exposure.
5. Independent artifact auditor and production wrapper/launcher, actual full-loop
   tests, immutable source, separate inspection, bounded resource estimate and
   fresh same-ledger/app/output checks. No launch until all pass. No blind retries.
6. Report Dice, component recall, fixed51-label-derived small proxy, FP/patient,
   foreground burden, confidence counts and student/teacher results distinctly.
   Preserve negative/collapse findings. Complete best/final qualitative outputs
   must use private own W&B/local dashboard, never public image hosting.

Current100USD authorization remains unchanged. Native reservation is still open;
no simultaneous optional job or new reservation is permitted. Any pilot exceeding
remaining operating capacity requires an explained, explicit numeric increase.
