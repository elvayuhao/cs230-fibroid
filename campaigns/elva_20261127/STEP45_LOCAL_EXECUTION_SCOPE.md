# Proposed local full-study execution — 3 December 2026

This is a new PLAN for independent review, not execution approval. It supplements
the accepted nine-arm scientific protocol without shortening arms/epochs or
changing endpoints. The science pair has source-local acceptance in
`step45_science_independent_acceptance_20261203.json`, source SHA
2746b4f3eee6833b9d952f15c0733366a4d37adc5a18e5a12800da3959d828a0
and test SHA db9935b2d37999e8ae983faf0d66197abd237b6c4aca0642ab715fb84c260f35.
That receipt and accepted v1 archive stay immutable. The repaired pair needs
a new independent source review before execution.

## Why a local path is now feasible

Main found the existing204 TRAIN cache files at fixed repo-relative
`campaigns/elva_20261127/run_outputs/paired_preflight/train_cache` and36 validation
cache files at fixed repo-relative
`campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache`.
These are exact allowlists; no caller path injection or alternate root.
The original trusted paired-repair manifest contains exactly these240 files.
All240 exist, are not symlinks, and match their archived sizes, totalling
497882486 compressed bytes. See `step45_local_cache_inventory_20261203.json`.
This is metadata only: validation files have NOT been opened or decoded in
this new study. Actual SHA256 and array acceptance are still required after
the TRAIN-only ranking seal. No test file may be opened.

This removes any need for bulk downloads or a new paid provider submission.
The prior cloud43200s/$24.666667 design remains an unlaunched proposal. No SDK,
ledger/reservation, remote build/spawn, W&B call or budget amendment is needed
for the proposed local run. Existing budget remains unchanged.

## New exact implementation scope after science acceptance

Add `step45_local.py`, `tests/test_step45_local.py`, `audit_step45.py` and
`tests/test_audit_step45.py` only. Main writes/tests; authorized Cursor reviews
all complete text and actual compact evidence. No changes to old sources or
the finished pilot. The science core now has independent source-local acceptance
(53 CPU tests); a separate actual nine-arm MPS synthetic run also passed under
strict deterministic algorithms (216 updates,54.29s), Main-only evidence.
Preserve those exact accepted bytes/hashes. Explicitly reopen ONLY the new
step45_science.py and its own test module for three local-execution integration
repairs: capture MPS RNG when that is the chosen device; attach required labels
to JSON stdout records too; preserve KeyboardInterrupt/SystemExit alongside
failure-record errors using BaseExceptionGroup. No training-algorithm, ranking,
epoch, loss or metric change. Add genuine regressions before these narrow repairs.
The new auditor, not an altered training algorithm, supplies numeric primary
contrasts, bootstrap and suppression-dose-confounded secondary labels. Independently
review all four new files plus these exact two source/test deltas before execution.

The local orchestrator has fixed paths/cohort/execution identity
`step45_full_local_v1`, output only in this checkout's private run_outputs.
No resume, output overwrite, old-pilot rerun, arbitrary input/model/loader/root
injection, cloud fallback or scientific-claim switch. A reviewed resource record
chooses CPU or MPS once BEFORE any real-data training; it is not an outcome-based
choice. Device availability, deterministic behavior, full-size synthetic update
speed/memory and actual tiny nine-arm parity must pass first. No silent CPU/MPS
fallback. This is a NEW matched local environment shared by all nine arms, not
an exact comparison to old CUDA runs. Old strict runtime guards remain unchanged;
do not pretend a new environment equals the archived CUDA environment.

## Required concrete call order

1. Validate exact source/review/resource/protocol identities, branch, >=5GiB free,
   exclusive new attempt/output identity and no concurrent local experiment.
2. Read fixed parent JSON metadata and all24 saved TRAIN numeric JSONs with their
   exact accepted hashes; verify204/36/60membership using IDs only. Recompute all
   conditions and seal the ranking bytes exclusively, fsync/readback/hash. Retain
   source/ancestor/file identities and original Stage3B/pilot findings.
3. Only after that seal, open exact allowlisted204TRAIN+36validation NPZ files;
   hash actual raw bytes before decode and after, validate shape/dtype/labels/
   membership/order against the full archived manifest. No test cache enumeration
   or loading. Read original raw W0 by exact file hash (never pilot weights).
4. Record the actual local environment, compute flags/device/deterministic state,
   apply the frozen local resource contract, and run the accepted scientific
   loop once. Full12x291x9; same streams; real initial validation W0 parity check.
   Shared actual deadline is fixed by local throughput/resource review; preserve
   checkpoints/failure if exceeded, no automatic shortened trial or restart.
5. Independent-code artifact audit: exact nine arms and13epochs, all31428updates,
   all best/final checkpoints withoptimizer/BN/RNG; replay3492 common actual input
   batches and check every arm's recorded gates/protection/drop count/exclusion.
   This verifies recorded mask invariants; it is NOT reconstruction of every
   intermediate gradient or optimizer update from scratch. Separately re-infer
   all18 actual best/final checkpoints on36validationpatients, compare saved
   probability bytes within a predeclared tolerance, metrics, and complete
   824slice panels per selection/arm. Bind actual W0/inputs/sources/ranking again.
6. Compute the two fixed primary final-epoch paired contrasts, best secondary,
   all controls and suppression-dose-confounded continuous/schedule diagnostics,
   patient-level10000draw bootstrap95% intervals. All negative results retained.
   Any failed audit blocks acceptance; partial execution is never full completion.
   Same Cursor reviewer inspects JSON/source/hash evidence; actual binary
   checkpoint/image inspection and reinference are Main-only, clearly attributed.

No retuning after validation, public MRI upload, report/W&B efficacy claim,
cloud reservation or paid job follows automatically. Private delivery/report
updates follow actual full completion and audit. The9-arm study remains
exploratory with unverified edit validity, onefold/seed and reused validation.

## Resource/evidence gates still open

Small-dimension MPS parity above is PRE-REPAIR evidence for source2746b4f3.
After the three narrow science repairs, rerun the chosen-device tiny nine-arm
parity, then lock the backend from the completed full-shape resource evidence.
No real validation decode before that lock. Full-shape synthetic CPU/MPS
measurement has completed (no MRI/cloud); read
`run_outputs/step45_local_resource_candidate_20261203.json` and its bound raw
measurements. MPS warm maxima .7603s clean /3.5968s protected imply23.15hours
training plus1hour candidate setup/export/audit allowance; fixed48hour deadline
candidate,4CPUthreads,18GiBphysicalRAM,15GiBminimuminitialfree/5GiBretained.
Short synthetic timing is not sustained thermal throughput or a duration
guarantee. Post-repair parity and resource/source review still precede real IO.
Candidate backend/hard deadline/output bound require concrete evidence and
review, not a presumed speedup. Retain>=5GiB throughout; avoid swapping an
unbounded all-arm prediction cache into memory. Keep only one active arm/model;
stream artifacts to disk. Source/full-loop/dependency checks must pass. For this
new local study, any full-repository evidence design must preserve every test
without editing the two old frozen display-ID fixtures or treating the old v2
evidence rejection as passed; separately review same-process collection/run
identity binding if used. No legacy host verifier bypass or old paid relaunch.

## Additional full-repository evidence PLAN — review before implementation

Within the existing new tests/test_step45_local.py only, add a pytest evidence
plugin used by Main OUTSIDE the live entry. One process collects and runs the
unfiltered fixed `tests` namespace, records every exact raw node ID and its
SHA256 without shortening/normalizing/renaming, and records all setup/call/
teardown outcomes. Bind exact argv, no -k/-m/ignore/deselection/addopts, fixed
test-file namespace/current source hashes, actual raw JUnit SHA and unique
one-to-one JUnit classname/name results. The historic oversized/time-dependent
parameter display IDs are retained unchanged; allow bounded32MiB raw XML and
record IDs from the SAME process to avoid a second time-dependent collection.
This is a separately reviewed NEW local evidence schema, never a retrofit pass
for the rejected old Dropout-v2 verifier. Main writes compact unique metadata,
raw node inventory and JUnit; no test/collection calls inside run_local().
The fixed local verifier validates these exact durable artifacts, source/test
inventory and outcomes before real IO, rather than trusting count/status flags.

Exact Main activation: `.conda-env/bin/python -B` imports pytest and the NEW
`FullSuiteEvidence` class from `tests.test_step45_local`, then calls
`pytest.main(['tests','-q','-p','no:cacheprovider','--junitxml='+fixed_unique_xml,
'--basetemp='+fixed_unique_basetemp], plugins=[FullSuiteEvidence(...)])` once.
No frozen conftest/config edits. Main rejects PYTEST_ADDOPTS/PYTEST_PLUGINS and
uses PYTEST_DISABLE_PLUGIN_AUTOLOAD=1; records actual effective args/plugins.
The primary identity is each exact raw nodeid UTF-8 string AND its SHA256.
Collection attaches that digest as a reserved JUnit property without changing
the nodeid or test. Collected count must equal testcase count, each digest/raw
nodeid appears exactly once, no classname/name collisions or mapping mismatch.
Reject duplicate reserved properties. Setup/call/teardown must all pass once.
32MiB is a hard raw XML bound: an oversized XML refuses acceptance, retains
the failed raw artifact for diagnosis, and emits no accepted evidence manifest.
Never truncate XML/IDs or accept a partial file; no deletion of failed evidence.
