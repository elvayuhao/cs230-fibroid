# Dropout audit components — local preparation, 1 December 2026

No Dropout cloud job has been launched. This is separate same-assistant source
inspection and tests, not an independent human or clinical review. Cursor retains
the runner/test/progress lease; Main owns the components below.

## Implemented and exercised

- `dropout_mask_audit.py`: independently derives every standard-UNet ReLU shape
  and recreates full keyed CPU mask bytes/hash/drop count; no runner or training
  primitive imports. Bounds allocations before creating masks.
- `dropout_checkpoint_audit.py`: externally trusted config/initial-state inputs,
  architecture/parameter inventory, all frozen BN tensors, every actual AdamW
  parameter state and exact step, finite moments/weights, best/final epoch and
  stream identity, and private RNG-state validation. Uses the archived
  additional_epochs schema, not an invented epochs alias. No optimizer steps,
  global RNG restoration, file writes or marker creation.
- `dropout_parent_binding.py`: fixed18parent JSON hashes from preserved recovery
  review; exact3492control batches, split, source, original W0 hash, full240case
  inventory and environment/compute equality. Cancelled parent remains incomplete.
  A separate loader hashes allowed TRAIN/validation cache files before/after
  decoding, checks256geometry/finite values, and returns actual tensor hashes.
  No test file is decoded; no source/cache writes. Future worker must still bind
  canonical volume mounts, immutable archive and actual W0 tensors and revalidate
  data tensors at arm entry. A caller-supplied proof dict alone is not this check.

## Test evidence

- Final checkpoint-schema + mask/primitive run:76passed,
  `dropout_checkpoint_audit_v2_20261201T0633_tests.xml`,
  SHA8806f3089aed2130c9a2385eb8e584aaac14e9ffea26e272b1609ce5adeffa84.
- Parent/cache components plus those76:93passed, no failures/errors/skips,
  `dropout_binding_v1_20261201T0637_tests.xml`,
  SHA63f9acdbed1d13f08ff96105644c8d231b886c33a1bcb93d9487294a61e2d51b.
  Real archived JSON is read; cache/image cases are synthetic only.
- Actual two-arm tiny training integration:
  `dropout_artifact_components_v1_20261201T0639_tests.xml`,1passed. Separately
  inspected4savedbest/final checkpoints,8batch mask inventories,4exact saved
  probability re-inferences and8decoded montages/counts. Not efficacy evidence.
- Earlier failed runner/supervisor reports retained. The first21-case repair run
  passed, then5additional data-rejection regressions exposed remaining gaps.
  Those and the subsequent label4 compatibility regression are now repaired;
  separate final8-module135-test run passed. See DROPOUT_RUNNER_LOCAL_REVIEW.md
  for source-bound LOCAL PREPARATION acceptance, not launch approval.

## Gates still pending

Full production artifact auditor must compose trusted source/W0/cache/split
bindings, actual input/mask replay, every best/final saved probability re-inference,
all metrics/qualitative coverage, output identity and complete checkpoints. These
components and tiny integration test are NOT that full acceptance mechanism.
Also pending: reviewed production worker/launcher/private numerical logger,
measured real-data runtime/resource evidence including mask replay and full audit,
immutable source archive, fresh app/ledger/identity checks and bounded reserve.

Current authority remains100cumulative/90operating/10buffer;84conservatively
settled,0reserved,6operating available. No automatic buffer use or cap increase.
Ordinary Dropout remains before optional MeanTeacher. Counterfactual Step4 stays
scientifically gated. Do not call all Kuba steps complete.
