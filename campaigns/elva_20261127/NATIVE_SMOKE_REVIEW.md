# Native resource smoke v1 — scoped prelaunch review

This is a separate source-inspection pass by the same assistant, not an
independent human/clinical review. It authorizes only the bounded resource smoke
after the exact JSON/test/source/budget checks below. It does **not** approve the
two-arm 12-epoch native-detail training job, any counterfactual intervention, or a
claim of improved segmentation.

## What this call actually does

The preceding random-initialization label-budget study is stopped, fully audited,
published and read back. Its audit is SHA
`11861ad1a46dbd04508d172f962cfb474ecbc48c983b08143589e03ec0d10536`.
The same parent split is retained:204TRAIN,36validation,60test IDs. The60test
patients' pixels and labels are never opened.

This smoke reads240allowlisted image/mask pairs from the read-only `/data/UMD`
input. It verifies shape, finite values, label values, spacing and source hashes;
normalizes without resizing; and creates an exclusive mmap cache only under
Elva's output volume. Cache arrays are capped at24GiB with5GiB free-space protection.
The positive-coordinate pool is TRAIN-only and capped at512MiB. Raw masks may lack
affines: voxel-index pairing is a dataset convention, not a newly certified
physical/anatomical alignment.

It then runs **eight optimizer updates per view**, each from the identical original
W0 with a fresh optimizer. Both views use the same native256footprints, labels,
sampling and augmentation draws. The reduced-detail view is256→128area→256bilinear
before shared augmentation; the other retains native detail. Frozen W0 BN buffers
and trainable affine parameters are preserved. The two actual streams must match
on every intentionally shared field. Smoke checkpoints are retained but **must
never initialize production training**.

For resource profiling, each updated smoke model runs full-image sliding inference
on the three validation patients with the largest geometry-defined tile workloads.
No lesion labels/scores select these cases. Validation labels never train the model.
The smoke reports timing, tile/voxel counts, peak process/GPU memory and storage,
not Dice or an efficacy ranking. A full validation probability footprint above2GiB
fails the current retention guard. Training-time extrapolation includes16full
validation passes per arm, threefold headroom and30minutes for export, independent
input replay, audit and network. This estimate is not automatic timeout approval;
the measured report must be inspected before production resource/budget review.

## Code and evidence inspection

- The production orchestration and full auditor are implemented separately. The
  latter independently replays all actual model-input tensors, checks all model
  checkpoint/optimizer/BN states, and re-infers every saved best/final probability
  volume before recomputing metrics. Their presence is not production launch approval.
- `native_store` hashes original and processed arrays, checks split-specific
  identities, uses private-copy-on-write mmap and bounded caches, and rehashes at
  completion. The raw input mount is explicitly read-only.
- The smoke uses a fixed original W0 file SHA, unchanged fibroid source SHA,
  original split SHA and complete execution-file inventory. Raw/cache output
  identities are exclusive; failure preserves partial arrays/checkpoints.
- `modal_native_smoke` has oneA10G, CPU4/RAM16GiB maxima, hard1800second timeout,
  startup300seconds, retries0 and onecontainer. Its subprocess is terminated before
  the hard deadline, and exceptions retainFAILED evidence. No W&B secret is needed:
  resource smoke emits no patient-image upload or training-result publication.
- `launch_native_smoke` checks own repository/branch/origin/account, previous
  published audit, same ledger, no active app/open reservation or duplicate identity,
  complete passing tests, scoped hold approval, and immutable source archive. It
  uses detached durable `.spawn()` and records app/FunctionCall IDs. Unknown
  submission status must be inspected, never retried automatically.
- Full fresh suite: **460passed,0failures/errors/skips**,49.22seconds,16existing
  Matplotlib/layout warnings. JUnit SHA
  `4f98d9df5961031c090d8190177d9445efed79feeac7ce4a896b6a7d9d58936a`.
  The42focused new pipeline/launch tests include real NIfTI→cache→two optimizer
  arms→checkpoint→re-inference, replayed tensor tamper, unrelated valid probability
  detection, failed logging retention, bounds, original-W0 rejection and contract
  changes. Imports/compile andgitdiffwhitespacechecks passed. No frozen legacy file
  was edited. Training source stays4014c054…4540.

## Cost and launch boundary

Fresh read: SAMEledger41.833333settled,0reserved; current app inventory contains
only stopped0-task apps. The full smoke reservation is **USD1.666667**
((1800+300)/3600×USD2+USD0.50overhead), leaving46.50operating capacity plus10buffer
under the existing100total/90operating authorization. This is a conservative
campaign ledger, not a provider invoice. No new cap or ledger reset.

After success, inspect all240cache records, resource measurements and hashes before
reviewing a different production identity. On failure preserve evidence and settle
the same reservation; diagnose and review any new repair explicitly, not a blind
retry. No native12-epoch job is authorized by this smoke review. Counterfactual
training remains scientifically gated by Stage3B; previous failed/cancelled records
and Kuba's repository/W&B remain untouched. No Git push.
