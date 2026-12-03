# Native resource smoke v3 — completed, 30 November 2026

App `ap-RshDGpjXPA9XdSPGKEpA01` stopped at15:28:53PST with0tasks. No failure marker.
All240TRAIN/validation raw pairs were processed;60test patients remained unopened.
The9,936,559,360-byte native cache remains only in Elva's cloud output volume.
Local retrieval was small JSON metadata, not a raw/cache/checkpoint download.

Both detail views started from the exact original W0 tensor digest
`83fb6e5d50dad8c072ce41987bdda9643711bfc44c670b6a1459400c7ac096a6` and completed8optimizer
updates. All eight paired plans/targets/augmentation/source-image fingerprints match;
the deliberately different model-input view hashes are not forced equal.

| Resource observation | Reduced detail | Native detail |
| --- | ---: | ---: |
| Eight optimizer updates, seconds |26.9655|18.2479|
| Process peak RSS, bytes |6,371,426,304|6,505,738,240|
| GPU peak allocated, bytes |2,894,277,632|2,894,277,632|
| Largest full-volume inference, seconds |3.8072|2.8753|

The three inference workloads were selected by image geometry alone:287,092,286.
Full validation spans15,309sliding tiles and1,262,985,216probability bytes. Cache
preparation took467.6894seconds. Eight updates are a noisy, startup-influenced
resource measurement, NOT a model-performance comparison or proof that one view
trains faster. No Dice efficacy claim or new W&B run was produced by this smoke.

## Independent metadata review

`audit_native_smoke_metadata.py` checks the exact launch review/source/W0/splits,
240case inventory, native geometry and array byte accounting, independent full-image
tile census, all16stream records, finite resource measurements, stopped app and
settled existing budget.23focused guard tests pass. Full smoke execution source
remains unchanged;466was its launch-test count, not the count of later helper tests.

The initial metadata check rejected a3.64e-12-second floating summation-order
difference after JSON sorted the two arm keys. The isolated inspector now allows
only absolute1e-8-second extrapolation roundoff; timeout/headroom/reserve and all
hash/tensor comparisons remain exact. A dedicated test rejects material changes.

The output is explicitly `resource_metadata_verified_not_production_approval`.
It does NOT claim local re-execution of the remote cache or smoke checkpoints.
The new production worker will independently inspect the actual smoke checkpoint
weights/optimizer8steps/frozenBN, then discard those states. Production loads
only original rawW0 with fresh optimizers, rehashes raw/cache files, and later
replays every production batch and re-infers every best/final output.

## Measured bound and budget

Extrapolated training+inference21,294.47seconds (~5.92hours). Threefold headroom
plus1,800seconds for export/replay/network yields65,700seconds (18.25hours).
This is a conservative bound, not a delivery promise; tiny resource profiles can
misestimate long jobs. The production call would additionally have300seconds
startup and reserve37.166667USD using the existing conservative2USD/hour+0.50rule.

Same authoritative ledger:46.833333settled,0reserved,43.166667operating capacity
plus10buffer. A new37.166667reservation would leave6USDoperating capacity and
the10buffer, under100total/90operating. No new budget is requested or inferred.
These allocations are not verified provider invoices.

Production remains subject to separate implementation review, full tests,
immutable source archive, fresh idle-app/ledger/output-identity checks and a
durably recorded single launch. No previous failure is retried or erased.
