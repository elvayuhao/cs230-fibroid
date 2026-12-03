# Native-detail ablation — local implementation, not launch approval

## Current update — 30 November, native resource smoke v3

The efficiency study is now completed, independently audited and published. The
native production orchestrator (`native_pipeline.py`) and full artifact auditor
(`audit_native.py`) are implemented and tested. The full auditor independently
replays actual input tensors and re-infers every saved best/final probability
volume from its checkpoint. Neither file alone approves a production launch.

A **separate bounded resource-smoke v3** has been durably submitted as app
`ap-RshDGpjXPA9XdSPGKEpA01`; consult STATE.md and NATIVE_SMOKE_V3_REVIEW.md for
current status. It audits240rawTRAIN/validation cases and profiles8updates/view,
not the full12epochexperiment. The first package-mount failure and second
plain-subprocess dependency failure are preserved; both happened before data
processing. V3 has explicit Python-only mounts and a Modal-free worker, verified
in an actual staged subprocess with SDK imports blocked.466fulltests passed;
this is source/test evidence, not yet a completed real-data resource audit.

All19review-bound campaign files and the originalfibroidsource are frozen while
the smoke runs. Still required: measured real-data success, final source/cache
audit, resource/budget decision and a separately reviewed **production** GPU
wrapper/launcher. No production-native Dice or improvement can be claimed yet.
The remaining sections below describe earlier implementation/test snapshots.

Prepared during the running random-initialization efficiency experiment. No new
cloud app, native-data download, budget reservation, training claim or Git push.
All six efficiency launch-bound files and the fibroid digest remain unchanged.

## Implemented in separate modules

- `native_training_core.py`: actual AdamW-compatible optimization loop, keyed
  patch/augmentation streams, matched native-footprint targets, frozen BN running
  buffers with trainable affine parameters, full-image label-independent sliding
  inference, native-grid component/false-positive/foreground metrics, and complete
  model/optimizer/RNG/stream checkpoint restoration.
- `native_store.py`: allowlisted TRAIN/validation raw-pair audit and normalization,
  exclusive own-output cache creation, source and processed hashes, bounded disk
  use, private-copy-on-write memory maps, split-scoped access, bounded open arrays,
  and a TRAIN-only positive-coordinate pool and component-size quartile. No test
  folder is needed or opened. Positive coordinates retain every positive pixel
  in compact int32 arrays; no silent annotation subsampling.
- `native_runner.py`: complete per-arm optimization through initial/best/final
  evaluation, same-pilot reference checks, exact stream matching before updates,
  protected W&B logging, and all-slice qualitative exports. A separate deterministic
  inference tile shows the native source beside the actual degraded/native input;
  it is selected by image geometry, never the annotation. Both best/final slice
  tables are prepared for the own private W&B project.
- `native_artifact_audit.py`: separate artifact-checking helpers replay patch
  sampling independently, check optimizer/BN/checkpoint provenance, recompute
  patient and pixel metrics from every stored probability volume, and verify actual
  input-view tiles. These helpers do not write a full acceptance marker: the
  production source/raw-cache/W0/launch binding still must be implemented.

The two views use the same 256-native-pixel footprint. The reduced-detail arm is
area-downsampled to 128 and bilinearly returned to 256 **before** common spatial,
brightness, contrast and noise augmentation. This intentionally changes image
detail but not targets, patch locations, augmentation draws or optimizer counts.
This is not a claim that interpolation restores resolution or a paper replication.

## Local evidence

`run_outputs/native_preparation_full_suite_tests.xml`: **416 passed**, no failures
or skips;16existing Matplotlib/plot-layout warnings,55.89seconds. Focused native
runner/auditor/store/core tests: **61 passed** in
`run_outputs/native_runner_auditor_v3_tests.xml`. These are preparation results,
not approval to launch paid training.
Tests include real two-arm optimizer updates, frozen BN and affine gradients,
pairing failure before an update, checkpoint/optimizer/stream restoration, actual
NIfTI-byte decoding through cache to optimization and full-image inference,
GT-independent prediction, no-test access, source/processed integrity, geometry,
storage/memory bounds, and existing dashboard guards.

An earlier focused run found five dtype-related failures: percentile/clip scalar
promotion produced float64 native arrays on this NumPy runtime. The new cache now
explicitly casts normalized image storage to float32; the active frozen helper
was **not** modified. Preserve `native_store_core_tests.xml` as failed preparation
evidence; v2 had39passing tests, v3 has43 after compact-coordinate validation and
the existing dashboard checks. No GPU experiment failed from this issue.

The new artifact auditor also caught that the reused legacy RNG utility captures
Torch/NumPy but not Python's `random` state. The NEW native core now explicitly
captures/restores Python state and protects it around logging, with a test that
consumes all three random streams. This strengthened the new checkpoint rather
than deleting the auditor check. Existing frozen training files were untouched;
retain the earlier one-failure native-auditor preparation report.

## Still required before any native GPU launch

1. Complete the active four-arm efficiency study, retrieve all artifacts, pass its
   separately reviewed v2 audit, verify its numerical publication, and settle the
   same budget ledger. Do not overlap paid jobs.
2. Finish the production two-arm entrypoint, bounded cloud wrapper/launcher and
   full-pilot auditor using the tested per-arm pieces. Bind source, raw/cache
   manifest, original W0, exact204/36/60 split, resource bounds and output identity.
   `verify_sources` now supplies the final raw rehash; it still must be wired into
   the production completion gate. No implicit retry or reused incomplete output.
3. Audit all204TRAIN and36validation native pairs on the read-only cloud input;
   write processed arrays only to own cloud output. Do not bulk-download raw data
   to the laptop. Keep its5GiB disk buffer.
4. Measure a bounded real-data smoke case/runtime/memory footprint, then set a
   conservative timeout/reservation. A tiny synthetic test is not a throughput
   estimate. Keep total authorized100USD/90operating/10buffer unless a new number
   is explicitly authorized.
5. Train both views from identical raw W0/fresh optimizer. Initial predictions can
   differ across views and from old resized-grid W0 Dice: do not force the old
   .5170988943 value on a different grid/preprocessing. Save epoch0-eligible best
   and final checkpoints, all probability volumes, and all qualitative slices.
6. Label qualitative figures accurately: the full source MRI is not necessarily
   the exact degraded tile consumed by the reduced-detail model. Include explicit
   source-versus-model-view examples. Keep native-grid metrics separate from old
   resized-grid results; threshold .5 and training-derived size-proxy definition
   must be recorded.

UMD mask affines can be absent; voxel-index alignment follows the original data
protocol. Geometry/shape checks do not certify clinical anatomical alignment.
One fold/seed and repeated validation selection remain limitations. No protected
counterfactual training is authorized past its failed validity gate merely to
complete a checklist.
