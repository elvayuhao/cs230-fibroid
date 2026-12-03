# Optional Mean Teacher production handoff — NOT launch approval

Current native_detail_v1 must finish, stop, settle and pass full artifact and
supervisor acceptance first. Cursor currently owns only the local runner,
its tests and progress report; do not concurrently edit them. Read STATE.
The independent supervisor tests are read/run-only for Cursor.

## Frozen scientific contrast

One future sequential call: supervised_control, then mean_teacher.51labeled
TRAIN/153unused TRAIN,36fixedvalidation/60unopenedtest. Use the saved RANDOM
initialization from accepted efficiency_random_v1, not full-dataW0 and not a
new local-platform seed draw. Final STUDENT epoch12 primary, validation-selected
beststudent secondary. No EMA-teacher performance headline without separating
the averaging intervention; this pilot need not report teacher inference.

Both arms:1channel UNet[32,64,128,256], AdamWlr1e-3/wd1e-4,batch16labeled,
12x291updates, normal supervised BN statistics/trainableaffine. Exact approved
labeled ordering, sampling/augmentation tensors and runtime settings must match
the accepted25%baseline; test equality, do not infer it from a shared seed.
MeanTeacher additionally consumes16image-only unusedTRAIN slices/update,
shared mild geometry/independent photometry, confidence.8, maxweight1.0 linearly
ramped over first3epochs, nominalEMA.999 after updates, copiedstudentBNbuffers,
teacher eval/no gradients, unlabeledstudent uses frozenrunningBN only. No extra
teacher-selected threshold or validation-driven tuning. Extra FLOPs disclosed.

## Accepted baseline bindings, verified locally Nov30 evening

Paths below are relative to own cloud campaign `efficiency_random_v1/`:

- EFFICIENCY_AUDIT.json SHA11861ad1a46dbd04508d172f962cfb474ecbc48c983b08143589e03ec0d10536
- results/random_initialization.pt fileSHA3411f657d419970baa7516146cfe8bb04fb4b28c927c3e8a084fd8219d149915
- Random MODEL tensorSHAbce29134e357eafc9293d460ce3691f2a7a07a58baf0f9714f1c258a7a63b721
- results/labels25/config.json SHA75d94a6b7ebad4e5496a51509f65837f2e0088a6efc2b482ce0bb8f3ad0f87c9
- results/labels25/COMPLETE.json SHA20d11f3534cbee13245737145e69bd713b4a6763b7df55527ae7bd26c3975791
- results/parent_split.json SHA5b6885e219fc12718684a5c63a0c1c675645f1651a86a36edf7ad8c8e90c8754
- results/subsets.json SHA24e18059913a53ff0c69161710e226f0a0bd62bc60d1d9d37dd85d25454aa16c

Verify all again remotely before use. Prior completed jobs and audits are never
modified. The new study requires its OWN output identity/review/artifact audit.
Use only original shared cache read-only, own output writes. Load51labels and
36validation labels separately;153unusedTRAIN NPZ files must decode onlyimage.
All file/decoded-member accesses, paths, hashes and TRAINmembership must be
auditable. No test file open. Historical cache/fold curation used annotations;
describe label withholding in a research dataset, not label-free acquisition.

## Remaining implementation and review

1. Cursor completes runner fixes and focused tests, including supervisor
   corruption checks and an actual NONZERO consistency-gradient fixture.
   Supervisor separately reruns/inspects; tests alone do not approve launch.
2. New production data loader/paired entrypoint, private-own-W&B sink exporting
   BOTHbest/final all-slice tables, bounded wrapper/launcher and artifact auditor.
   Preserve all active/previous review-bound modules. Explicit staged allowlist,
   no auto-mount import of unrelated state; worker can be ordinary Python without
   Modal dependency. Test real subprocess packaging, actual optimizer/inference,
   privacy/source/leakage/duplicate/reservation/failure guards, and full regression.
3. Auditor independently replays labeled and unlabeled sample/view tensors,
   verifies full actual optimizer/teacher/BN/update provenance and finite states,
   checks original RANDOMinit, exact51/153/36/60partition, all best/final output
   coverage and probability-derived metrics, and re-infers student outputs from
   saved checkpoints. Parent labeled stream equality and contemporaneous-control
   matching required. No acceptance from JSON-only submission markers.
4. Source inspection by a separate review pass, immutable archive plus exact
   tested hashes and source bindings. Freshapp/authoritativeledger/outputidentity
   checks before a single durable detachedspawn. NO automaticfailed-runretry.
5. Complete/audit then publish/readback own numerical comparisons; add separate
   local Semi-supervised tab. Keep all input/GT/prediction/errors private/local.

## Resource evidence and proposed bound

Accepted labels25 history totals720.730794seconds for12epochs, largest60.225545s,
on A10G with4CPUthreads; fourbaselinearms together2930.980637s. This is actual
historical baseline timing, NOT a measured MeanTeacher runtime. Two-arm control
plus extra student/teacher work should be estimated conservatively, accounting
for CPUview generation, hashing, exports and FULLartifactaudit, not just GPU
training. Proposed upper bound7200s+300startup with4CPU/16GiBmax/retries0/A10G
would reserve4.666667USD using current2USD/hour+0.50 conservative policy. It is
only a planning bound; production review must confirm resources fit and may
decline or require a separately reviewed bounded smoke. No reservation now.

Existing100USDtotal/90operating/10buffercap remains. Native has37.166667reserved,
46.833333settled,6operatingcapacity at current snapshot. Do not alter that active
schema, reset history, or reinterpret this plan as authorization above100.
Counterfactual protected training remains gated by negativeStage3B.
