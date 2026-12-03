# Full auditor first-draft review — not accepted

Main inspection at 06:52UTC, during the active Cursor three-file auditor lease.
These notes do not release the lease or approve any paid work. Preserve the
0650 report (23 passed, one failed finite optimizer-moment mutation test).

Required before handoff, with actual regression tests:

1. The W0 reproduction model in `audit_dropout_study` is never moved to the
   requested device, unlike the best/final models. Production CUDA inference
   must use the same device for model and inputs. CPU synthetic success alone
   does not exercise this path.
2. Production trust binds parent streams and split, but supplied TRAIN/validation
   tensors are not revalidated against the allowed immutable cache. Do not
   return a production audit on mere membership/digest strings. Use the existing
   independent loader and compare actual tensor content, labels, geometry and
   voxel metadata, or fail closed until this binding is supplied. No real MRI
   decoding during local preparation; tests must use synthetic injected loaders.
3. `epoch_XX.json` is checked only for existence. Reconcile each report's actual
   fields/metrics/finite values with history, configuration and selected epoch.
   The selected best epoch must be the actual first strict maximum under the
   runner's epoch0-eligible selection rule, not just an in-range number.
4. Best/final reports are not fully checked: aggregate component/small/FP/
   foreground fields and finite loss must be independently reconciled, as must
   every per-slice metric and identity. Add corruption tests for aggregates,
   per-epoch JSON and selected epoch with an otherwise plausible metric.
5. Require explicit `test_pixels_loaded == 0`, not a default zero. Independently
   bind all fixed production protocol fields to the archived parent and intended
   Dropout spec, not merely cross-arm equality of arbitrary trusted configs.
6. Document the optimizer audit boundary accurately: finite same-shaped moment
   changes cannot be mathematically detected without trusted prior artifact
   hashes or a training replay. Negative second-moment rejection is valid, but
   not a replacement claim of arbitrary tamper detection. Keep the failed
   finite+1 report; distinguish semantic validation from a future immutable
   worker-produced artifact hash binding. Do not add optimizer updates to audit.

Main-owned components and tests remain read-only; change only the leased three
auditor files. Preserve every failed report and use fresh JUnit/basetemp paths.

## Additional second-draft checks

Main-owned `tests/test_dropout_auditor_supervisor.py` first25-case run exposed
20missing rejections,5passed (0657-tag report). This is not acceptance; tests use
their own real tiny two-arm fixture, not the Cursor-owned fixture. Coverage is
aggregate corruption across epoch0/epoch1/best/final, preflight exposure/W0/batch
counts, completion config/W0/qualitative count/final-primary identity, duplicate
montage paths/wrong phase, and unbound execution source. Repair source, not tests.

Production must call the known hash-bound `load_production_data` implementation
directly; do not accept an arbitrary `expected['production_cache_loader']`
callable that can simply echo the supplied tensors. Local tests can monkeypatch
that known function at the module boundary with synthetic data, while production
has no callable-injection argument. Keep actual parent, cache and runtime guards.

CUDA RNG state is a list of tensors: Python list `==` triggers ambiguous tensor
truth evaluation. Add elementwise `torch.equal` checking with a GPU-free unit
test, alongside real CUDA placement tests when later available. Main's26th
supervisor regression exercises equal/different synthetic CUDA-state lists.

Main fixture correction: the initial0657 run's three best-summary mutations
added `val/*` keys to a `best/*` namespace instead of altering existing fields.
Those three failures concern unchecked extra keys, not proof of incorrect best
aggregate calculation. Main corrected the fixture to mutate the actual `best/*`
values; the other17missing rejections remain genuine at that snapshot. Preserve
the original report, and do not describe all20 as equivalent source defects.

## Final curve, memory and trust-boundary pass

Independent v3 report `dropout_auditor_supervisor_v3_20261201T0706_tests.xml`
passed26. Main added seven real regressions: history component/FP/loss fields
must match epoch reports, running best Dice must match the selected trajectory,
best/final loss must be recomputed from saved probabilities, and actual input
replay must remain streaming rather than materializing all291batches. V4 report
`dropout_auditor_supervisor_v4_20261201T0709_tests.xml` has7failures/26passed;
Cursor independently reproduced the same seven. Preserve both reports. The
new implementation appears to repair those paths; final independent rerun is
still required after the source handoff.

Do not relax production source-manifest guards to satisfy the mocked loader
fixture: `reviewed_execution_sources` must be a NONEMPTY mapping of safe source
paths to valid SHA256 strings, not merely a dict. An empty mapping checks no
execution source. Make the synthetic production-boundary fixture supply a valid
nonempty manifest; it deliberately fails later on missing W0 and does not need
to weaken the entry contract. Add rejection coverage for empty/malformed
manifests. The future worker still must supply an immutable, canonical exact
allowlist and the original fibroid source binding.
