# Paired repair v2 — pre-launch implementation review

Status: approved for the **new `paired_repair_v2` identity only**, after a separate source-review pass and tests. This is an engineering review by the implementing assistant, not a third-party scientific review. The legacy anatomy/context comparison remains **BLOCKED**; its hashes and audit are not changed.

## Evidence inspected

- Source SHA (all `fibroid/*.py`): `4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540`.
- Full regression run: **165 passed, 0 failures/errors/skips**, 46.36 seconds, 16 pre-existing plotting/deprecation warnings. JUnit: `run_outputs/paired_v2_tests.xml`.
- Actual new training loop tested for all five arms, 12 epochs each on small CPU fixtures: equal paired batches, intended context differences only, frozen W0 BN buffers with trainable affine, finite gradients, RSC gates, W0 checkpoint eligibility, complete qualitative exports, exact model/optimizer restore and no test-image opening. Fixture scores are not research results.
- Adversarial tests reject corrupted paired streams **before optimizer.step**, source/W0/cache/split drift, missing control, duplicate output, stale review, generic hold clearance and corrupt resume streams. Logging randomness cannot change final weights/optimizer/RNG; logging failure preserves checkpoints and does not mark completion.
- New actual-runner CPU preflight: **204 train patients, 291 batches, 4,656 examples**, channels1/3 center/target/noise/transforms/identities exactly paired; 41.19 seconds. No validation/test pixels in this gate. Local arm64, not a substitute for the required pinned remote gate.
- Training-cache manifest SHA: `bff09a0e87b8257e66281d65fd5cabdd496c79d97dfc920c2b6c9159657df150`. Production hashes files before/after loading and rechecks all loaded train/validation files before each arm and at completion. Test IDs are used for exclusion only, never to open test files.
- Compared archived v1 files against local source: `continuation.py`, `data.py`, `rsc_suppress.py`, `model.py` and `train.py` are byte-identical to the prior launch. New functionality is isolated in paired modules.

## Protocol and launch review

Same-job sequential control/anatomy/context3/continuous-RSC/scheduled-RSC; raw W0, 204/36/60 split, 12 epochs ×291 updates, batch16, lr1e-4/wd1e-4, frozen BN, threshold.5. New control is mandatory. CUDA deterministic cuDNN setting and CPU execution contract are recorded, not assumed equivalent to v1. Full CPU pairing gate runs before constructing any training model or optimizer. Every non-control batch checks the completed control's recorded common fields before updating weights. Full-input hashes may differ for context; common center and target hashes may not.

No auto-resume or retry, no implicit overwrite, no Git push. Shared input volume is only read by this source. Output is exclusively `/elva_campaign_20261127/paired_repair_v2` in Elva's volume; scientific arm outputs are under `results/`. W&B uses only Elva's entity/project. Images remain in the existing own-project/local workflow; no new external/public upload.

Fresh app and ledger checks remain required by local and remote guards. Scope binds source, manifest, JUnit report and review SHA, allowing only this identity while retaining `CAMPAIGN_HOLD.resolved=false` for old launchers. Reservation at most **$3.666666667** from the SAME $40 operating cap / $50 additional TOTAL authorization. Latest read: $18.833333 settled, no reservation, $21.166667 available. Invoiced billing is not visible; these are conservative ledger bounds.

## Runtime feasibility, not a completion guarantee

Observed prior 12-epoch loop totals: control550.5s, anatomy667.4s, context780.1s. Historical 3-arm Stage2 app including RSC completed in1613.7s total. Allowing roughly900s each for the two new RSC arms plus600s for full CPU gate/exports/uploads gives about4398s, below the internal5310s termination boundary and5400s hard timeout. CPU dispatch and network variation remain risks; timeout preserves outputs and stops, with no automatic relaunch. Do not truncate selected arms after viewing outcomes.

## Remaining acceptance gates

Remote pinned x86_64 CPU contract and real-data full epoch gate, all-arm W0 Dice parity, all12epochs, frozen BN, exact common streams, finite model/probabilities, complete best/final outputs, and independent probability-derived metric audit must still pass. Until then, all results are pending, not evidence of an improvement. Single-fold/seed repeated validation selection remains exploratory.
