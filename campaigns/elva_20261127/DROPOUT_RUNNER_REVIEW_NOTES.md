# Supervisor notes on the first Dropout runner draft — 1 December 2026

This is source review of an unfinished local implementation, not acceptance.
Cursor retains its exclusive three-file runner/test/progress lease. Main is
not editing those files. All previously completed training sources remain frozen.

Address these contract gaps before handing off. Do not weaken a guard to get a
test passing; preserve each failed JUnit and use new report identities.
Keep ad-hoc synthetic output directories inside the own campaign's run_outputs,
using a fresh temporary directory there rather than default system temp paths.
No need to repeat exploratory import probes; write and run the bounded tests.

1. **Real parent compatibility.** The archived `p.make_config` uses
   `additional_epochs`, and carries no `train_ids`/`validation_ids`/`test_not_loaded`.
   The first draft indexes `epochs` and those memberships directly. Use the
   real parent config schema plus separately verified split evidence. Explicitly
   document any normalized internal key mapping and verify every unchanged
   parent field (including fold, sampling, augmentation, auxiliary weight,
   compute/source) rather than comparing only an optional key subset. Synthetic
   tests should include a faithful archived-style config, not just a fabricated
   schema that happens to satisfy the new code.
2. **Identity must bind actual inputs, not asserted labels.** Production currently
   checks the string `w0_sha256`, but the supplied state dict can be arbitrary.
   Require a trusted immutable original W0 file/state binding, rehash actual
   source/cache/split evidence and compare compute/environment before training.
   Config digests alone are not validation of actual state or data. Production
   must fail closed if this evidence is absent; a future wrapper cannot silently
   turn an unchecked arbitrary tensor argument into accepted original W0.
3. **No direct-entry bypass.** `train_dropout_arm` is callable with mutable cfg
   and does not repeat all fixed production protocol checks. Revalidate fixed
   epoch/update/batch/rate/threshold/fold/seed/channel/slice/BN/auxiliary settings,
   actual geometry and trusted provenance at each public production entry point.
   Test mutations after config construction; no optional skip flag in production.
4. **Preflight before any owned output.** `run_dropout_pair` creates study_root
   before either full parent-stream preflight. Validate both configurations,
   initialization, disjoint membership and all parent batches before mkdir,
   sink, model or optimizer. A bad parent should leave no new study root. Actual
   per-update checks must still run after preflight. Preserve caller RNG also on
   pair-level failure and keep existing-root rejection including dangling links.
5. **Full stream and finite evidence.** Preserve/verify all common input fields,
   including one-channel full-input/relative-noise/channel metadata, excluding
   only documented parent suppression fields. Require finite initial weights,
   logits/probabilities/metrics, binary aligned targets and actual expected
   geometry, not just channel count. Checkpoints need finite optimizer state as
   well as model parameters, exact complete parameter inventory and BN invariance.
6. **Honest timing.** The first draft's `mask_bookkeeping_seconds` measures the
   entire model forward, while the explicit post-forward mask replay is outside
   it. Rename to forward-with-masks timing and measure replay separately; do not
   claim pure mask overhead without an actual isolated measurement. Synthetic
   timing is not a resource estimate or budget approval.

Main has separately started `dropout_mask_audit.py` and its tests. It recreates
each CPU keyed mask directly from the specification and independently derives
all ReLU shapes/names from trusted topology/input geometry, without importing
the training primitive or runner. Treat these two files as read-only to Cursor.
This is only mask evidence; full checkpoint/data/probability/output audit,
production wrapper, resource measurement, immutable archive and budget review
are still required. No paid job is approved; $6 operating capacity remains.

## Independent rejection evidence

`tests/test_dropout_runner_supervisor.py` is Main-owned/read-only to Cursor.
The first draft failed all nine supervisor checks: eight wrong fixed production
settings were accepted, and a bad parent preflight created the study root before
rejecting. Preserve `run_outputs/dropout_runner_supervisor_v1_20261201T0620_tests.xml`.
These are local preparation defects, not a failed paid experiment. Run this
suite together with the leased tests after repair, to a new JUnit. Do not edit
supervisor expectations; report a necessary API/fixture adaptation to Main.
For pytest use a fresh `--basetemp` under campaign/run_outputs as well as a unique
JUnit there. Earlier default pytest temporary fixtures were synthetic only;
future tests should keep their whole output footprint inside the own checkout.

Independent mask audit + original primitive tests: **37 passed** in2.26seconds,
`run_outputs/dropout_mask_audit_v1_20261201T0617_tests.xml`. No MRI, no optimizer
in the auditor, no caller RNG drift and no acceptance marker. Actual tiny model
training in the tests generated the evidence. This is not production timing.

## Second draft review (06:31UTC)

The additional_epochs/separate-split API repair is correct direction. Main adapted
its supervisor fixture to that schema, with a positive unmodified-config test.
The new v2 report preserves 10 failures/1 pass: nine genuine missing guards
(eight fixed-config mutations still accepted by builder, and production16x16
batch accepted), plus one supervisor fixture missing split_hash. Main fixed that
fixture separately; do not count the fixture error as a training-code defect.
Re-run the now11-case supervisor suite together with your leased tests.

- Validate the fixed production scalar protocol in BOTH builder and direct arm;
  include matched_dropout_seed=0, sampling, augmentation, test_pixels_loaded=0,
  exact legacy source and originalW0 identities. Merely comparing a child to a
  wrong parent or live source to an asserted cfg is not a trusted binding.
- Production images/labels must actually be256x256 (also validate all validation
  cases), finite/aligned and correct dtype; targets must have the expected
  channel inventory. Test direct production geometry rejects16x16.
- Current cache proof remains an unchecked dict with a digest string. Main will
  implement the separate immutable parent/cache binding used by the future
  production wrapper; until wired and reviewed, this remains a production gate.
  Do not label the present function a full actual cache rehash.
- `_checkpoint`'s set(model)==set(BN)|(set(model)-set(BN)) is a tautology when
  BN is a subset. Compare to trusted architecture/initial-state inventory.
- Actual optimizer step comparisons must reject fractional values, not int()
  truncate. Independent checkpoint auditor separately checks exact states.

Main checkpoint audit uses the real additional_epochs schema, not an epochs
alias. Its initial39tests plus mask/primitive37 passed (76 total) before that
schema adaptation; a fresh combined report will bind the final version.
Do not edit either independent auditor or Main supervisor tests.

## Remaining five rejection regressions

The prior11 supervisor cases now pass. New16-case report
`dropout_runner_supervisor_v3_20261201T0640_tests.xml` retains5failures/11passes:
the test_pixels_loaded field must be explicit (remove the newly introduced
default-to-zero compatibility branch; Main fixed its positive metadata fixture),
and production case validation must reject integer images, labels outside0..4,
myoma not exactly labels==3, and nonfinite/nonpositive voxel_ml. These all affect
the stated finite/aligned actual data contract, including validation. Keep all
failed reports; do not modify Main's expectations to hide rejection failures.

Main new `dropout_parent_binding.py` is read-only to Cursor. It independently
binds18archived JSON files/3492control batches, preserves cancelled-parent
incompleteness, and has real hash-before/decode/hash-after allowed-cache loading
with no test reads.17tests + checkpoint/mask/primitive76 =93passed in
`dropout_binding_v1_20261201T0637_tests.xml`. This is not yet wired production
acceptance. Separate `test_dropout_artifact_components.py` independently ran
both tiny arms and checked4savedcheckpoints/8batchmasks/4exactprobability
re-inferences/8montages,1passed. Neither creates an acceptance/launch marker.

Compatibility follow-up: all16 rejection tests pass after repair, but a positive
test for existing cache label4 fails (`dropout_runner_supervisor_v4_20261201T0642_tests.xml`).
Preserve the frozen loader's allowed range(5), not a newly invented0..3 subset.
This is maintaining the archived data protocol, not relaxing label validation:
label7 must still be rejected; myoma must still equal labels==3. Do not reclassify
anatomy label4 or silently exclude patients.
