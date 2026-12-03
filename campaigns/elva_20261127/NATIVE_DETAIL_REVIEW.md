# Native-detail production review — preparation, not submission

Separate source inspection by the same assistant, not an independent human,
radiologist or clinical review. This document does not itself submit a job.
Exact execution/test/resource evidence must be bound in the reviewed JSON and
scoped launch approval before `launch_native_detail.py` may submit once.

## Scientific comparison

Two sequential arms from original rawW0/fresh AdamW,12epochs×291updates,batch16,
lr/weight_decay1e-4,frozen BN running buffers/trainable affine,fold0/seed0.
204TRAIN/36fixed validation/60unopenedtest. Both sample identical native256pixel
footprints, labels, centers and keyed augmentation. Reduced-detail applies
area256→128 then bilinear128→256 BEFORE common augmentation; native preserves
the original crop. This is a detail-removal ablation, not super-resolution.

Validation slides over whole images using dimensions only, never annotation
locations. Outputs/metrics are on native voxel grids; comparing their Dice
directly against old resized-grid scores is not a matched claim. Same W0 tensors
do not imply identical initial Dice when views differ. Native pixel footprints
have varying physical sizes across acquisitions. Image/mask pairing follows
UMD voxel indices; absent mask affine is not independently certified alignment.

Training-source SHA4014c054...4540 and all19completed smoke review-bound files
remain unchanged. New production modules are isolated under this campaign.

## New production paths inspected

- `native_production_contract.py`: exact16file allowlist, fixed18.25hour timeout,
  300second startup,37.166667USDfull reservation, original evidence hashes,
  private own W&B, no smoke-weight reuse, full passing tests, no source auto-mount.
- `native_production_worker.py`: ordinary Python worker with no Modal dependency;
  repeats smoke metadata checks and inspects both actual smoke checkpoint tensors,
  eight optimizer steps and frozenBN before training. Those states are discarded.
  Loads exact originalW0; raw/cache/source/split preflight; two real training arms;
  full `audit_native.py` tensor replay and checkpoint re-inference before acceptance.
- `modal_native_detail.py`: explicit package mounts under/opt/elva, read-only raw
  input, own output only, scoped include_source=False; A10G/CPU4/RAM16GiBmax;
  retries0/maxcontainers1. One child sequentially trains+audits; periodic commits,
  internal deadline120seconds before hard timeout, owned-child termination on
  failure, preserved failure markers and conservative reservation settlement.
- `launch_native_detail.py`: exact own checkout/branch/origin, no existing local
  identity or remote output, all apps stopped, smoke settled, no open reservation,
  same ledger/caps/history, fresh PRIVATE W&B, original hashes and fresh full
  tests. Exclusive source archive and durable app/FunctionCall provenance.

The full artifact auditor is unchanged from the tested native preparation. It
verifies actual optimizer counts, W0/best eligibility, BN, split/cache/source,
independent sampler and every actual input tensor, probability-derived metrics,
all qualitative files, and re-inference of every best/final probability volume.
Tensor replay and full audit runtime are included in the resource headroom, not
launched later without a budget. Export/model-input probes remain annotation-
independent and distinguish source MRI from the degraded tile actually consumed.

## Privacy, W&B, storage

Own project `elvayu-stanford-university/umd-fibroid` was read back asPRIVATE.
PrivateSink checks that property before run creation and immediately before any
MRI upload; no setting is changed. Best/final all-slice tables and actual-input
tile probes remain available in private W&B and own cloud output. A subsequent
local dashboard tab will use selective retrieval, retaining5GiBlaptopfree.
No public hosting. Cloud production requires20GiBfree output headroom; no raw
or processed native arrays are bulk downloaded to the laptop. No Git pushes.

## Evidence and disposition

Resource smoke succeeded on240cases; both views8updates, finite measurements,
6.51GBpeakprocessRSS/2.89GBpeakGPUallocated. Full extrapolation5.92hours;
bounded65,700secondstimeout+300startup →37.166667USDreserve. Sameledger before
production:46.833333settled,0reserved; after reservation6USDoperating+10buffer
remain under100cumulative authorization. Actual invoices may be lower.

Focused new tests cover real smoke optimizer/checkpoint inspection, malformed
review/source/budget/private-project guards and staged subprocess imports with
Modal blocked. Full regression success and final exact hashes must be recorded
before launch. No result is claimed from source presence or submission.

On success, publish best ANDfinal patient Dice/component recall/defined small
proxy/FP per patient/foreground plus paired results after audit. Onefold/seed and
repeated validation limit inference; no clinical or generalization claims. A
negative native-detail result is retained. Counterfactual protected training
remains gated by negative Stage3B; no test-set tuning or uncontrolled retries.
